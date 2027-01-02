# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for hoisted tiered MoE offloading components and dispatch."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import struct
import subprocess
import sys
from types import SimpleNamespace
import dataclasses

import pytest
import safetensors.torch
import torch

from hyperflare_recipes.components.moe import PreparedRoutedExperts
from hyperflare_recipes.components.tiered_moe.packer import (
    check_placement_sizes,
    expert_size_digest,
    load_offload_checkpoint,
)
from hyperflare_recipes.components.tiered_moe_offload import (
    ALIGN_4K,
    DEFAULT_PREDICTOR_REPOSITORY,
    DEFAULT_PREDICTOR_REVISION,
    DEFAULT_PREDICTOR_REVISIONS,
    EMBED_RESHAPER_KEYS,
    OffloadedLayerScales,
    PreparedTieredRoutedExperts,
    SHADOW_ATTN_DIM,
    SHADOW_CTX_KEYS,
    SHADOW_CTX_OPTIONAL_KEYS,
    SHADOW_LAYER_NVME_KEYS,
    SHADOW_LAYER_REQUIRED_KEYS,
    SHADOW_SHARED_KEYS,
    TieredExpertExtentPacker,
    TieredMoeAttachment,
    TieredMoeConfig,
    TieredMoeRuntime,
    TrellisSlabLayout,
    default_predictor_revision,
    parse_hf_weights_uri,
    resolve_predictor_weights,
    validate_offload_checkpoint,
)
from hyperflare_recipes.parameters import TieredMoeOffloadParameters
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation.execution import AsyncTransferChannel, TunedBinding, TuningGraph
from ignition.preparation.rebuild_manifest import weight_views


def _dummy_scales(layer: int = 0) -> OffloadedLayerScales:
    return OffloadedLayerScales(
        a1_gscale=torch.ones(4, dtype=torch.float32),
        w1_alphas=torch.ones(4, dtype=torch.float32),
        a2_gscale=torch.ones(4, dtype=torch.float32),
        w2_alphas=torch.ones(4, dtype=torch.float32),
        num_experts=4,
        hidden_size=64,
        intermediate_size=32,
        layer=layer,
    )


def _fake_prepared_experts(num_experts: int = 4, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    w1 = torch.randint(0, 256, (num_experts, 16, 16), dtype=torch.uint8, generator=gen)
    w2 = torch.randint(0, 256, (num_experts, 16, 16), dtype=torch.uint8, generator=gen)
    w1s = torch.randint(0, 256, (num_experts, 4, 16), dtype=torch.uint8, generator=gen)
    w2s = torch.randint(0, 256, (num_experts, 4, 16), dtype=torch.uint8, generator=gen)
    a1g = torch.linspace(1.0 + seed, 2.0 + seed, num_experts, dtype=torch.float32)
    w1a = torch.linspace(2.0 + seed, 3.0 + seed, num_experts, dtype=torch.float32)
    a2g = torch.linspace(3.0 + seed, 4.0 + seed, num_experts, dtype=torch.float32)
    w2a = torch.linspace(4.0 + seed, 5.0 + seed, num_experts, dtype=torch.float32)

    @dataclass(frozen=True)
    class _FakeGeometry:
        num_experts: int

    @dataclass(frozen=True)
    class _FakeImplPlan:
        num_experts: int

    @dataclass(frozen=True)
    class _FakeOuterPlan:
        geometry: _FakeGeometry
        _impl: _FakeImplPlan

    impl_plan = _FakeImplPlan(num_experts=num_experts)
    outer_plan = _FakeOuterPlan(geometry=_FakeGeometry(num_experts=num_experts), _impl=impl_plan)
    impl = SimpleNamespace(
        plan=impl_plan,
        nvfp4_csf=None,
        representation=None,
        w1_fp4=w1,
        w2_fp4=w2,
        w1_blockscale=w1s,
        w2_blockscale=w2s,
        a1_gscale=a1g,
        w1_alphas=w1a,
        a2_gscale=a2g,
        w2_alphas=w2a,
    )
    return SimpleNamespace(
        plan=outer_plan,
        _impl=impl,
        num_experts=num_experts,
        hidden_size=64,
        intermediate_size=32,
    )


def test_offloaded_layer_scales_hides_runtime_from_weight_views():
    scales = _dummy_scales(layer=3)
    fake_runtime = SimpleNamespace(tag="runtime", extra_tensor=torch.zeros(16))
    scales.bind_runtime(fake_runtime)

    assert scales.runtime is fake_runtime
    assert "runtime" not in {f.name for f in dataclasses.fields(scales)}
    assert "_runtime" not in {f.name for f in dataclasses.fields(scales)}

    views = list(weight_views({"scales": scales}))
    names = {name for name, _, _ in views}
    assert names == {
        "scales.a1_gscale",
        "scales.w1_alphas",
        "scales.a2_gscale",
        "scales.w2_alphas",
    }


def test_tiered_runtime_from_weights_handles_glm_qwen_and_direct_layouts():
    fake_rt = SimpleNamespace(marker="bound")
    bound_scales = _dummy_scales(layer=0)
    bound_scales.bind_runtime(fake_rt)

    @dataclass
    class _GlmLayer:
        mlp: object

    @dataclass
    class _QwenLayer:
        moe: object

    glm_weights = SimpleNamespace(layers=[
        _GlmLayer(mlp=SimpleNamespace(dense=True)),
        _GlmLayer(mlp=SimpleNamespace(experts=bound_scales)),
    ])
    qwen_weights = SimpleNamespace(layers=[
        _QwenLayer(moe=SimpleNamespace(experts=bound_scales)),
    ])
    direct_weights = SimpleNamespace(layers=[bound_scales])
    plain_weights = SimpleNamespace(layers=[
        _QwenLayer(moe=SimpleNamespace(experts=SimpleNamespace(not_offloaded=True))),
    ])

    assert TieredMoeRuntime.from_weights(glm_weights) is fake_rt
    assert TieredMoeRuntime.from_weights(qwen_weights) is fake_rt
    assert TieredMoeRuntime.from_weights(direct_weights) is fake_rt
    assert TieredMoeRuntime.from_weights(plain_weights) is None


@pytest.mark.parametrize("location", ["layers", "mtp"])
def test_compiled_tiered_lookup_stops_at_first_bound_expert(location):
    first, later = _dummy_scales(0), _dummy_scales(1)
    first.bind_runtime(SimpleNamespace(bias=torch.tensor([3])))
    later.bind_runtime(SimpleNamespace(bias=torch.tensor([9])))
    children = {"empty": None, "router": SimpleNamespace(experts=first), "later": later}
    weights = SimpleNamespace(
        layers=[children] if location == "layers" else [],
        mtp=children if location == "mtp" else None,
    )

    def lookup(x):
        return x + TieredMoeRuntime.from_weights(weights).bias

    compiled = torch.compile(lookup, backend="eager", fullgraph=True, dynamic=False)
    torch.testing.assert_close(compiled(torch.tensor([2])), torch.tensor([5]))


def test_prepared_routed_experts_dispatches_offloaded_scales_and_validates(monkeypatch):
    scales = _dummy_scales(layer=2)
    source = torch.zeros((4, 64), dtype=torch.bfloat16)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    weights = torch.full((4, 2), 0.5, dtype=torch.float32)
    output = torch.zeros((4, 64), dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="must be bound to a TieredMoeRuntime"):
        PreparedRoutedExperts(source, scales, ids, weights, output, session=None, name="l2.experts")

    fake_rt = SimpleNamespace(name="rt")
    scales.bind_runtime(fake_rt)

    for bad_kw in (
        {"router": object()},
        {"route_output": torch.zeros((4, 2, 64))},
        {"a_scales": torch.ones((4, 4))},
        {"routing": object()},
        {"activation_mode": "custom"},
    ):
        with pytest.raises(ValueError, match="tiered MoE offloading does not support"):
            PreparedRoutedExperts(
                source, scales, ids, weights, output, session=None, name="l2.experts", **bad_kw,
            )

    captured = {}

    def _fake_init(self, src, rt, layer, r_ids, r_weights, out, **kwargs):
        captured.update(src=src, rt=rt, layer=layer, r_ids=r_ids, r_weights=r_weights, out=out, kwargs=kwargs)

    monkeypatch.setattr(PreparedTieredRoutedExperts, "__init__", _fake_init)
    inst = PreparedRoutedExperts(
        source, scales, ids, weights, output, session="sess", name="l2.experts",
        workspace="ws", a4_prefill=True, a4_prefill_terms=2, reserve_sms=2,
    )
    assert isinstance(inst, PreparedTieredRoutedExperts)
    assert captured["rt"] is fake_rt
    assert captured["layer"] == 2
    assert captured["kwargs"]["session"] == "sess"
    assert captured["kwargs"]["name"] == "l2.experts"
    assert captured["kwargs"]["workspace"] == "ws"
    assert captured["kwargs"]["a4_prefill"] is True
    assert captured["kwargs"]["a4_prefill_terms"] == 2
    assert captured["kwargs"]["reserve_sms"] == 2


def test_prepared_tiered_routed_experts_validates_and_forwards_a4_prefill_terms(tmp_path, monkeypatch):
    import hyperflare_recipes.components.tiered_moe.experts as experts_mod

    staged_calls = []
    monkeypatch.setattr(
        experts_mod,
        "PreparedRoutedExperts",
        lambda *a, **kw: staged_calls.append(kw) or SimpleNamespace(plan="stub_plan"),
    )
    cfg = TieredMoeConfig(
        num_layers=2,
        num_experts=64,
        hidden_size=64,
        intermediate_size=32,
        top_k=4,
        extents_dir=tmp_path / "extents",
        predictor_mode="none",
        s_active_decode=16,
        s_active_prefill=32,
    )
    rt = SimpleNamespace(
        stream_handle=0,
        layout=SimpleNamespace(slab_bytes=4096, b_w1=1024, b_w2=1024, b_w1s=512, b_w2s=512),
        config=cfg,
        layer_scales=(_dummy_scales(layer=0), _dummy_scales(layer=1)),
        horizons_for_layer=lambda _layer: (-1, -1),
        router_weights=(),
        router_biases=(),
        staged_experts_weights=object(),
    )
    src = torch.zeros((4, 64), dtype=torch.bfloat16)
    ids = torch.zeros((4, 4), dtype=torch.int32)
    wts = torch.ones((4, 4), dtype=torch.float32)
    out = torch.zeros((4, 64), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="requires a4_prefill=True"):
        PreparedTieredRoutedExperts(
            src, rt, 0, ids, wts, out,
            session=SimpleNamespace(), name="tiered.bad", a4_prefill=False, a4_prefill_terms=2,
        )
    with pytest.raises(TypeError, match="integer"):
        PreparedTieredRoutedExperts(
            src, rt, 0, ids, wts, out,
            session=SimpleNamespace(), name="tiered.bool", a4_prefill=True, a4_prefill_terms=True,
        )
    with pytest.raises(ValueError, match="1 or 2"):
        PreparedTieredRoutedExperts(
            src, rt, 0, ids, wts, out,
            session=SimpleNamespace(), name="tiered.range", a4_prefill=True, a4_prefill_terms=3,
        )

    PreparedTieredRoutedExperts(
        src, rt, 0, ids, wts, out,
        session=SimpleNamespace(), name="tiered.ok", a4_prefill=True, a4_prefill_terms=2,
    )
    assert staged_calls[-1]["a4_prefill"] is True
    assert staged_calls[-1]["a4_prefill_terms"] == 2


def test_tiered_staging_preserves_a4_prefill_scales_capability(tmp_path, monkeypatch):
    from dataclasses import dataclass

    import hyperflare_recipes.components.tiered_moe.packer as packer_mod
    import hyperflare_recipes.components.tiered_moe.runtime as runtime_mod

    @dataclass(frozen=True)
    class _FakeGeom:
        num_experts: int

    @dataclass(frozen=True)
    class _FakeImplPlan:
        num_experts: int

    @dataclass(frozen=True)
    class _FakeOuterPlan:
        geometry: _FakeGeom
        _impl: _FakeImplPlan

    @dataclass(frozen=True)
    class _FakeImpl:
        plan: _FakeImplPlan
        a1_gscale: torch.Tensor
        w1_fp4: torch.Tensor
        w1_blockscale: torch.Tensor
        w1_alphas: torch.Tensor
        a2_gscale: torch.Tensor
        w2_fp4: torch.Tensor
        w2_blockscale: torch.Tensor
        w2_alphas: torch.Tensor
        representation: object = None
        nvfp4_csf: object = None
        a4_prefill_scales: bool = False

    monkeypatch.setattr(packer_mod, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(packer_mod, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(runtime_mod, "persistent_empty", lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device))
    monkeypatch.setattr(runtime_mod, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(runtime_mod, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(
        runtime_mod.fused_moe,
        "PreparedExperts",
        lambda *, plan, _impl: SimpleNamespace(plan=plan, _impl=_impl),
    )

    cfg = TieredMoeConfig(
        num_layers=1,
        num_experts=2,
        hidden_size=64,
        intermediate_size=32,
        top_k=1,
        extents_dir=tmp_path / "extents",
        predictor_mode="none",
        s_active_decode=2,
        s_active_prefill=2,
    )
    packer = packer_mod.TieredExpertExtentPacker(cfg)
    impl_plan = _FakeImplPlan(num_experts=2)
    outer_plan = _FakeOuterPlan(geometry=_FakeGeom(num_experts=2), _impl=impl_plan)
    # Calibrated b12x A16 experts with a4_prefill_scales=True produce a 1-element shared a1_gscale.
    src_impl = _FakeImpl(
        plan=impl_plan,
        a1_gscale=torch.tensor([2.5]),
        w1_fp4=torch.zeros((2, 64, 32), dtype=torch.uint8),
        w1_blockscale=torch.zeros((2, 64, 4), dtype=torch.uint8),
        w1_alphas=torch.tensor([3.0, 4.0]),
        a2_gscale=torch.tensor([5.0, 6.0]),
        w2_fp4=torch.zeros((2, 64, 16), dtype=torch.uint8),
        w2_blockscale=torch.zeros((2, 64, 2), dtype=torch.uint8),
        w2_alphas=torch.tensor([7.0, 8.0]),
        a4_prefill_scales=True,
    )
    prepared = SimpleNamespace(
        plan=outer_plan,
        _impl=src_impl,
        num_experts=2,
        hidden_size=64,
        intermediate_size=32,
    )
    scales = packer.ingest_layer(0, prepared, device=torch.device("cpu"))
    assert packer.layout is not None
    assert packer.layout.template_a4_prefill_scales is True
    assert scales.a1_gscale.shape == (2,) and scales.a1_gscale.is_contiguous()
    assert torch.equal(scales.a1_gscale, torch.tensor([2.5, 2.5]))

    rt = runtime_mod.TieredMoeRuntime.__new__(runtime_mod.TieredMoeRuntime)
    rt.config = cfg
    rt.layout = packer.layout
    rt.device = torch.device("cpu")
    rt.staged_experts_weights = None
    staged = rt.ensure_staging()
    assert staged._impl.a4_prefill_scales is True
    # Mirror demand_and_wait.cu staged scale gather (stg_a1g[u] = layer_a1g[e]) for nonzero expert e=1.
    active_expert_ids = torch.tensor([1], dtype=torch.int64)
    rt.stg_a1g[0] = scales.a1_gscale[active_expert_ids[0]]
    rt.stg_w1a[0] = scales.w1_alphas[active_expert_ids[0]]
    rt.stg_a2g[0] = scales.a2_gscale[active_expert_ids[0]]
    rt.stg_w2a[0] = scales.w2_alphas[active_expert_ids[0]]
    assert float(staged._impl.a1_gscale[0]) == 2.5
    assert float(staged._impl.w1_alphas[0]) == 4.0
    assert float(staged._impl.a2_gscale[0]) == 6.0
    assert float(staged._impl.w2_alphas[0]) == 8.0


def test_tiered_packer_scale_cache_transition_and_mixed_capability_rejection(tmp_path, monkeypatch):
    from dataclasses import dataclass
    import json

    import hyperflare_recipes.components.tiered_moe.packer as packer_mod

    @dataclass(frozen=True)
    class _FakeGeom:
        num_experts: int

    @dataclass(frozen=True)
    class _FakeImplPlan:
        num_experts: int

    @dataclass(frozen=True)
    class _FakeOuterPlan:
        geometry: _FakeGeom
        _impl: _FakeImplPlan

    @dataclass(frozen=True)
    class _FakeImpl:
        plan: _FakeImplPlan
        a1_gscale: torch.Tensor
        w1_fp4: torch.Tensor
        w1_blockscale: torch.Tensor
        w1_alphas: torch.Tensor
        a2_gscale: torch.Tensor
        w2_fp4: torch.Tensor
        w2_blockscale: torch.Tensor
        w2_alphas: torch.Tensor
        representation: object = None
        nvfp4_csf: object = None
        a4_prefill_scales: bool = False

    monkeypatch.setattr(packer_mod, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(packer_mod, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    impl_plan = _FakeImplPlan(num_experts=2)
    outer_plan = _FakeOuterPlan(geometry=_FakeGeom(num_experts=2), _impl=impl_plan)

    def _make_prepared(*, a4: bool, a1g: torch.Tensor, a2g: torch.Tensor):
        impl = _FakeImpl(
            plan=impl_plan,
            a1_gscale=a1g,
            w1_fp4=torch.zeros((2, 64, 32), dtype=torch.uint8),
            w1_blockscale=torch.zeros((2, 64, 4), dtype=torch.uint8),
            w1_alphas=torch.ones(2),
            a2_gscale=a2g,
            w2_fp4=torch.zeros((2, 64, 16), dtype=torch.uint8),
            w2_blockscale=torch.zeros((2, 64, 2), dtype=torch.uint8),
            w2_alphas=torch.ones(2),
            a4_prefill_scales=a4,
        )
        return SimpleNamespace(
            plan=outer_plan,
            _impl=impl,
            num_experts=2,
            hidden_size=64,
            intermediate_size=32,
        )

    extents_dir = tmp_path / "extents"
    cfg = TieredMoeConfig(
        num_layers=2,
        num_experts=2,
        hidden_size=64,
        intermediate_size=32,
        top_k=1,
        extents_dir=extents_dir,
        predictor_mode="none",
        s_active_decode=2,
        s_active_prefill=2,
    )

    # 1. Mixed-capability layers must be rejected with the offending layer index.
    mixed = packer_mod.TieredExpertExtentPacker(
        TieredMoeConfig(
            num_layers=2,
            num_experts=2,
            hidden_size=64,
            intermediate_size=32,
            top_k=1,
            extents_dir=tmp_path / "mixed",
            predictor_mode="none",
            s_active_decode=2,
            s_active_prefill=2,
        )
    )
    mixed.ingest_layer(0, _make_prepared(a4=False, a1g=torch.ones(2), a2g=torch.ones(2)), device=torch.device("cpu"))
    with pytest.raises(ValueError, match="layer 1.*a4_prefill_scales"):
        mixed.ingest_layer(1, _make_prepared(a4=True, a1g=torch.tensor([2.0]), a2g=torch.tensor([7.0, 8.0])), device=torch.device("cpu"))

    # 2. Pack two uncalibrated layers ([1, 1]) to disk.
    uncal = packer_mod.TieredExpertExtentPacker(cfg)
    for layer in range(2):
        uncal.load_or_ingest(
            layer,
            lambda: _make_prepared(a4=False, a1g=torch.ones(2), a2g=torch.ones(2)),
            device=torch.device("cpu"),
        )
    uncal.finalize()

    # 3. Re-export into the same offload directory with calibrated A4 prefill ([2] scalar a1_gscale, [7, 8] a2_gscale).
    cal_loads: list[int] = []
    cal = packer_mod.TieredExpertExtentPacker(cfg)
    cal_l0 = cal.load_or_ingest(
        0,
        lambda: cal_loads.append(0) or _make_prepared(a4=True, a1g=torch.tensor([2.0]), a2g=torch.tensor([7.0, 8.0])),
        device=torch.device("cpu"),
    )
    assert cal.can_reuse_cached_scales(1) is False
    cal_l1 = cal.load_or_ingest(
        1,
        lambda: cal_loads.append(1) or _make_prepared(a4=True, a1g=torch.tensor([3.0]), a2g=torch.tensor([9.0, 10.0])),
        device=torch.device("cpu"),
    )
    cal.finalize()
    assert cal_loads == [0, 1]
    assert torch.equal(cal_l0.a1_gscale, torch.tensor([2.0, 2.0]))
    assert torch.equal(cal_l1.a1_gscale, torch.tensor([3.0, 3.0]))
    assert torch.equal(cal_l1.a2_gscale, torch.tensor([9.0, 10.0]))

    # 4. Subsequent calibrated run reuses the freshly replaced layer_scales.pt and matches fresh prep exactly.
    reuse_loads: list[int] = []
    cal_reuse = packer_mod.TieredExpertExtentPacker(cfg)
    cal_reuse.load_or_ingest(
        0,
        lambda: reuse_loads.append(0) or _make_prepared(a4=True, a1g=torch.tensor([2.0]), a2g=torch.tensor([7.0, 8.0])),
        device=torch.device("cpu"),
    )
    assert cal_reuse.can_reuse_cached_scales(1) is True
    reuse_l1 = cal_reuse.load_or_ingest(
        1,
        lambda: reuse_loads.append(1) or _make_prepared(a4=True, a1g=torch.tensor([3.0]), a2g=torch.tensor([9.0, 10.0])),
        device=torch.device("cpu"),
    )
    assert reuse_loads == [0]
    assert torch.equal(reuse_l1.a1_gscale, cal_l1.a1_gscale)
    assert torch.equal(reuse_l1.a2_gscale, cal_l1.a2_gscale)

    # 5. Legacy geometry-only manifest + bare-list layer_scales.pt is rejected and replaced on calibrated export.
    manifest_path = extents_dir / "extents_manifest.json"
    legacy_meta = json.loads(manifest_path.read_text())
    legacy_meta.pop("scales_version", None)
    legacy_meta.pop("a4_prefill_scales", None)
    manifest_path.write_text(json.dumps(legacy_meta))
    torch.save(
        [{"a1_gscale": torch.ones(2), "w1_alphas": torch.ones(2), "a2_gscale": torch.ones(2), "w2_alphas": torch.ones(2)}] * 2,
        extents_dir / "layer_scales.pt",
    )
    legacy_cal = packer_mod.TieredExpertExtentPacker(cfg)
    legacy_cal.load_or_ingest(
        0,
        lambda: _make_prepared(a4=True, a1g=torch.tensor([2.0]), a2g=torch.tensor([7.0, 8.0])),
        device=torch.device("cpu"),
    )
    assert legacy_cal.can_reuse_cached_scales(1) is False
    legacy_l1 = legacy_cal.load_or_ingest(
        1,
        lambda: _make_prepared(a4=True, a1g=torch.tensor([3.0]), a2g=torch.tensor([9.0, 10.0])),
        device=torch.device("cpu"),
    )
    legacy_cal.finalize()
    assert torch.equal(legacy_l1.a2_gscale, torch.tensor([9.0, 10.0]))
    saved_blob = torch.load(extents_dir / "layer_scales.pt", map_location="cpu", weights_only=True)
    assert isinstance(saved_blob, dict) and saved_blob["version"] == packer_mod.SCALES_CACHE_VERSION
    assert saved_blob["a4_prefill_scales"] is True

    # 6. Cached 1-element a1_gscale entries are also normalized on load_cached_layer.
    saved_blob["layers"][1]["a1_gscale"] = torch.tensor([4.5])
    torch.save(saved_blob, extents_dir / "layer_scales.pt")
    norm_cached = packer_mod.TieredExpertExtentPacker(cfg)
    norm_cached.load_or_ingest(
        0,
        lambda: _make_prepared(a4=True, a1g=torch.tensor([2.0]), a2g=torch.tensor([7.0, 8.0])),
        device=torch.device("cpu"),
    )
    cached_l1 = norm_cached.load_cached_layer(1, device=torch.device("cpu"))
    assert cached_l1.a1_gscale.shape == (2,) and cached_l1.a1_gscale.is_contiguous()
    assert torch.equal(cached_l1.a1_gscale, torch.tensor([4.5, 4.5]))


def test_prepared_tiered_routed_experts_selects_tiled_prefill_against_s_active_decode(tmp_path, monkeypatch):
    import hyperflare_recipes.components.tiered_moe.experts as experts_mod

    monkeypatch.setattr(experts_mod, "PreparedRoutedExperts", lambda *a, **kw: SimpleNamespace(plan="stub_plan"))

    def _make_runtime(s_active_decode: int, s_active_prefill: int, top_k: int) -> SimpleNamespace:
        cfg = TieredMoeConfig(
            num_layers=2,
            num_experts=64,
            hidden_size=64,
            intermediate_size=32,
            top_k=top_k,
            extents_dir=tmp_path / "extents",
            predictor_mode="none",
            s_active_decode=s_active_decode,
            s_active_prefill=s_active_prefill,
        )
        return SimpleNamespace(
            stream_handle=0,
            layout=SimpleNamespace(slab_bytes=4096, b_w1=1024, b_w2=1024, b_w1s=512, b_w2s=512),
            config=cfg,
            layer_scales=(_dummy_scales(layer=0), _dummy_scales(layer=1)),
            horizons_for_layer=lambda _layer: (-1, -1),
            router_weights=(),
            router_biases=(),
            staged_experts_weights=object(),
        )

    def _build(rt: SimpleNamespace, tokens: int, top_k: int) -> PreparedTieredRoutedExperts:
        src = torch.zeros((tokens, 64), dtype=torch.bfloat16)
        ids = torch.zeros((tokens, top_k), dtype=torch.int32)
        wts = torch.full((tokens, top_k), 1.0 / top_k, dtype=torch.float32)
        out = torch.zeros((tokens, 64), dtype=torch.bfloat16)
        return PreparedTieredRoutedExperts(src, rt, 0, ids, wts, out, session=None, name="l0.experts")

    # Preset where s_active_decode < tokens * top_k <= s_active_max at tokens <= 8 must select tiled prefill.
    rt_asym = _make_runtime(s_active_decode=32, s_active_prefill=64, top_k=8)
    fit_decode = _build(rt_asym, tokens=4, top_k=8)
    assert fit_decode.is_tiled_prefill is False
    assert fit_decode.s_active == 32

    exceed_decode = _build(rt_asym, tokens=6, top_k=8)  # 48 > 32, even though 48 <= 64 and 6 <= 8.
    assert exceed_decode.is_tiled_prefill is True
    assert exceed_decode.s_active == 64

    exceed_tokens = _build(_make_runtime(s_active_decode=32, s_active_prefill=64, top_k=2), tokens=9, top_k=2)
    assert exceed_tokens.is_tiled_prefill is True
    assert exceed_tokens.s_active == 64

    # Shipped qwen38 (96/128, top_k=10) and glm53 (64/64, top_k=8) presets stay on the decode path up to 8 tokens.
    qwen_decode = _build(_make_runtime(s_active_decode=96, s_active_prefill=128, top_k=10), tokens=8, top_k=10)
    assert qwen_decode.is_tiled_prefill is False
    assert qwen_decode.s_active == 96

    glm_decode = _build(_make_runtime(s_active_decode=64, s_active_prefill=64, top_k=8), tokens=8, top_k=8)
    assert glm_decode.is_tiled_prefill is False
    assert glm_decode.s_active == 64


def test_tiered_moe_attachment_disabled_is_a_clean_noop(tmp_path):
    params = TieredMoeOffloadParameters(offloaded_expert_bytes=1234)
    att = TieredMoeAttachment.configure(
        params,
        model_tag="glm53",
        num_layers=42, num_experts=288, hidden_size=4096, intermediate_size=2048, top_k=8,
        kernel_cache=tmp_path,
    )
    assert not att.enabled
    assert att.packer is None
    assert att.runtime is None
    assert att.identity_fields() == {}
    assert TieredMoeAttachment.identity_fields_for(params) == {}
    assert att.bind_weights(object(), device=torch.device("cpu"), core_storage=None) is None
    buffers = {"a": torch.zeros(1)}
    att.register_buffers(buffers)
    assert list(buffers) == ["a"]

    existing_graph = TuningGraph(graph="g", outputs=("out",), status_buffer="st")
    existing_binding = TunedBinding(buffer="out", tuning_graph="g")
    extras = att.export_kwargs(
        stream=None, graph_pool=None, core_storage=None, serving_graph_names=("decode1",),
        tuning_graphs={"existing": existing_graph},
        tuned_bindings={"decode1": (existing_binding,)},
    )
    assert extras["tuning_graphs"] == {"existing": existing_graph}
    assert extras["tuned_bindings"] == {"decode1": (existing_binding,)}
    assert extras["async_transfers"] == ()
    assert att.zero_ranges() == ()
    assert att.resources() == ()
    assert att.close_resources() == ()
    att.close()


def test_tiered_moe_attachment_enabled_configures_and_merges_export_kwargs(tmp_path):
    params = TieredMoeOffloadParameters(
        enabled=True,
        predictor_mode="none",
        offloaded_expert_bytes=10 << 30,
    )
    att = TieredMoeAttachment.configure(
        params,
        model_tag="qwen38",
        num_layers=4, num_experts=8, hidden_size=64, intermediate_size=32, top_k=2,
        kernel_cache=tmp_path, s_active_decode=16, s_active_prefill=32,
    )
    assert att.enabled
    assert att.packer is not None
    assert att.config is not None
    assert att.config.extents_dir == tmp_path / "tiered-moe-extents" / "qwen38"
    assert att.identity_fields() == {"tiered_moe_offload": "none", "tiered_moe_weights": ""}

    existing_tuner = TuningGraph(graph="g0", outputs=("o0",), status_buffer="s0")
    existing_bind = TunedBinding(buffer="o0", tuning_graph="g0")
    new_tuner = TuningGraph(graph="g1", outputs=("tiered_moe_dir_meta",), status_buffer="tiered_moe_init_status")
    new_bind = TunedBinding(buffer="tiered_moe_dir_meta", tuning_graph="tiered_moe_init")
    new_channel = AsyncTransferChannel(
        name="tiered_moe", device_pool="tiered_moe_device_pool",
        control_buffer="tiered_moe_control", completion_slots=64, ring_capacity=64,
    )
    closed = []
    att.runtime = SimpleNamespace(
        build_startup_tuning_graph=lambda **kw: ({"tiered_moe_init": new_tuner}, {"decode1": (new_bind,)}),
        async_transfer_channel=lambda: new_channel,
        zero_ranges=lambda: ((0x1000, 4096),),
        close=lambda: closed.append(True),
    )

    extras = att.export_kwargs(
        stream=None, graph_pool=None, core_storage=None, serving_graph_names=("decode1",),
        tuning_graphs={"existing": existing_tuner},
        tuned_bindings={"decode1": (existing_bind,)},
    )
    assert set(extras["tuning_graphs"]) == {"existing", "tiered_moe_init"}
    assert extras["tuned_bindings"]["decode1"] == (existing_bind, new_bind)
    assert extras["async_transfers"] == (new_channel,)
    assert att.zero_ranges() == ((0x1000, 4096),)
    assert att.resources() == (att.runtime,)
    assert att.close_resources() == (att.runtime,)
    att.close()
    assert closed == [True]


def test_packer_load_or_ingest_uses_cache_fast_path_or_streams_and_cleans_up(tmp_path, monkeypatch):
    cfg = TieredMoeConfig(
        num_layers=2, num_experts=4, hidden_size=64, intermediate_size=32, top_k=2,
        extents_dir=tmp_path / "extents",
    )
    packer = TieredExpertExtentPacker(cfg)
    cached_scales = _dummy_scales(layer=1)
    ingested_scales = _dummy_scales(layer=0)
    calls = []

    monkeypatch.setattr(packer, "can_reuse_cached_scales", lambda idx: idx == 1)
    monkeypatch.setattr(packer, "load_cached_layer", lambda idx, device: calls.append(("cached", idx)) or cached_scales)
    monkeypatch.setattr(packer, "ingest_layer", lambda idx, full, device: calls.append(("ingest", idx, full)) or ingested_scales)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(("empty_cache",)))

    out0 = packer.load_or_ingest(0, lambda: calls.append(("load_fn", 0)) or "full_l0", device=torch.device("cpu"))
    assert out0 is ingested_scales
    assert calls == [("load_fn", 0), ("ingest", 0, "full_l0"), ("empty_cache",)]

    calls.clear()
    out1 = packer.load_or_ingest(
        1, lambda: pytest.fail("load_fn must not run when cached scales exist"), device=torch.device("cpu"),
    )
    assert out1 is cached_scales
    assert calls == [("cached", 1)]


def test_packer_ingest_finalize_and_reuse_existing_roundtrip(tmp_path):
    extents_dir = tmp_path / "extents"
    cfg = TieredMoeConfig(
        num_layers=2, num_experts=4, hidden_size=64, intermediate_size=32, top_k=2,
        extents_dir=extents_dir, s_active_decode=4, s_active_prefill=4,
    )
    l0 = _fake_prepared_experts(num_experts=4, seed=11)
    l1 = _fake_prepared_experts(num_experts=4, seed=29)

    packer = TieredExpertExtentPacker(cfg)
    s0 = packer.ingest_layer(0, l0, device=torch.device("cpu"))
    s1 = packer.ingest_layer(1, l1, device=torch.device("cpu"))
    dir_path, seg_paths, layout = packer.finalize()

    assert layout.slab_bytes == ALIGN_4K
    assert len(seg_paths) == 1
    assert dir_path.stat().st_size == 2 * 4 * 24

    seg_bytes = seg_paths[0].read_bytes()
    assert len(seg_bytes) == 2 * 4 * layout.slab_bytes
    for idx in range(8):
        seg_idx, pad, rel_off, nbytes = struct.unpack("<IIQQ", dir_path.read_bytes()[idx * 24 : (idx + 1) * 24])
        assert (seg_idx, pad, rel_off, nbytes) == (0, 0, idx * layout.slab_bytes, layout.slab_bytes)

    # Verify packed byte layout for layer 1, expert 2.
    off = (4 + 2) * layout.slab_bytes
    raw = seg_bytes[off : off + layout.b_w1 + layout.b_w2 + layout.b_w1s + layout.b_w2s]
    expected = torch.cat([
        l1._impl.w1_fp4[2].reshape(-1),
        l1._impl.w2_fp4[2].reshape(-1),
        l1._impl.w1_blockscale[2].reshape(-1),
        l1._impl.w2_blockscale[2].reshape(-1),
    ]).numpy().tobytes()
    assert raw == expected

    # Second packer over the same directory reuses segments and cached scales for layer >= 1.
    packer2 = TieredExpertExtentPacker(cfg)
    s0_reuse = packer2.ingest_layer(0, l0, device=torch.device("cpu"))
    assert packer2._reuse_existing is True
    assert packer2.can_reuse_cached_scales(1) is True
    s1_reuse = packer2.load_cached_layer(1, device=torch.device("cpu"))
    assert torch.equal(s0_reuse.a1_gscale, s0.a1_gscale)
    assert torch.equal(s1_reuse.w2_alphas, s1.w2_alphas)
    dir_path2, seg_paths2, layout2 = packer2.finalize()
    assert dir_path2 == dir_path
    assert seg_paths2 == seg_paths
    assert layout2.slab_bytes == layout.slab_bytes


def test_tiered_moe_offload_parameters_validation_and_reproduction_args(tmp_path):
    off = TieredMoeOffloadParameters(offloaded_expert_bytes=50 << 30)
    assert off.predictor_mode == "auto"
    assert off.adjust_weights_bytes(100 << 30, SimpleNamespace()) == (100 << 30)
    assert off.reproduction_args(SimpleNamespace()) == []
    assert off.status_parts(SimpleNamespace()) == []

    sm120 = (SimpleNamespace(capability=(12, 0)),)
    sm103 = (SimpleNamespace(capability=(10, 3)),)

    shared_ext = TieredMoeOffloadParameters(enabled=False, extents_dir=str(tmp_path))
    shared_ext.validate(ParameterContext(world_size=1, gpus=sm120))
    assert shared_ext.reproduction_args(SimpleNamespace()) == ["--offload-extents-dir", str(tmp_path)]
    assert shared_ext.status_parts(SimpleNamespace()) == ["shared slab extents"]
    with pytest.raises(UsageError, match="SM120/SM121"):
        shared_ext.validate(ParameterContext(world_size=1, gpus=sm103))
    bad_mode = TieredMoeOffloadParameters(enabled=False, predictor_mode="direct")
    with pytest.raises(UsageError, match="require --enable-offload"):
        bad_mode.validate(ParameterContext(world_size=1, gpus=()))
    bad_only = TieredMoeOffloadParameters(enabled=False, offload_only=True)
    with pytest.raises(UsageError, match="--offload-only requires --enable-offload"):
        bad_only.validate(ParameterContext(world_size=1, gpus=()))

    on = TieredMoeOffloadParameters(
        enabled=True, extents_dir=str(tmp_path), offloaded_expert_bytes=50 << 30,
    )
    assert on.resolved_predictor_mode() == "none"
    assert on.adjust_weights_bytes(100 << 30, SimpleNamespace()) == (50 << 30)
    assert on.adjust_weights_bytes(100 << 30, ParameterContext(world_size=2, gpus=())) == (75 << 30)
    assert on.reproduction_args(SimpleNamespace()) == ["--enable-offload", "--offload-extents-dir", str(tmp_path)]
    assert on.status_parts(SimpleNamespace()) == ["tiered MoE offload (none)"]

    on_glm = TieredMoeOffloadParameters(
        enabled=True, offloaded_expert_bytes=50 << 30, default_predictor_model="glm53",
    )
    assert on_glm.resolved_predictor_mode() == "learned"
    assert on_glm.reproduction_args(SimpleNamespace()) == ["--enable-offload"]
    assert on_glm.status_parts(SimpleNamespace()) == ["tiered MoE offload (learned)"]

    no_mixed = SimpleNamespace(mixed_prefill=SimpleNamespace(enabled=False))
    with_mixed = SimpleNamespace(mixed_prefill=SimpleNamespace(enabled=True))

    on.validate(ParameterContext(world_size=1, gpus=sm120, root=no_mixed))
    on.validate(ParameterContext(world_size=2, gpus=sm120 * 2, root=no_mixed))
    on_glm.validate(ParameterContext(world_size=1, gpus=sm120, root=no_mixed))
    with pytest.raises(UsageError, match="--offload-predictor learned requires --offload-predictor-weights"):
        TieredMoeOffloadParameters(enabled=True, predictor_mode="learned").validate(
            ParameterContext(world_size=1, gpus=sm120, root=no_mixed),
        )
    with pytest.raises(UsageError, match="SM120/SM121"):
        on.validate(ParameterContext(world_size=1, gpus=sm103, root=no_mixed))
    with pytest.raises(UsageError, match=r"^--enable-offload cannot accompany --mixed-prefill$"):
        on.validate(ParameterContext(world_size=1, gpus=sm120, root=with_mixed))


def test_tiered_moe_config_bounds(tmp_path):
    with pytest.raises(ValueError, match="num_layers"):
        TieredMoeConfig(0, 8, 64, 32, 2, tmp_path)
    with pytest.raises(ValueError, match="num_experts"):
        TieredMoeConfig(2, 1025, 64, 32, 2, tmp_path)
    with pytest.raises(ValueError, match="staging capacity"):
        TieredMoeConfig(2, 8, 64, 32, 2, tmp_path, s_active_prefill=257)
    with pytest.raises(ValueError, match="unsupported predictor_mode"):
        TieredMoeConfig(2, 8, 64, 32, 2, tmp_path, predictor_mode="invalid")
    with pytest.raises(ValueError, match="predictor_mode='learned' requires predictor_weights_path"):
        TieredMoeConfig(2, 8, 64, 32, 2, tmp_path, predictor_mode="learned")
    with pytest.raises(ValueError, match="unsupported router_score_mode"):
        TieredMoeConfig(2, 8, 64, 32, 2, tmp_path, router_score_mode="bogus")
    with pytest.raises(ValueError, match="invalid tensor-parallel rank/world_size"):
        TieredMoeConfig(2, 8, 64, 32, 2, tmp_path, rank=2, world_size=2)
    cfg_sqrt = TieredMoeConfig(2, 8, 64, 32, 2, tmp_path, router_score_mode="sqrtsoftplus", rank=1, world_size=2)
    assert cfg_sqrt.router_score_code == 2


def test_deepseek41_tp2_offload_planning_and_rank_extent_namespacing(tmp_path: Path):
    from dataclasses import replace
    from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment
    import hyperflare_recipes.recipes.deepseek41.recipe as ds41_recipe

    # Without --tiered-moe-offload, TP2 is excluded from candidate world sizes.
    default_params = ds41_recipe.RECIPE.parameters
    ctx = ParameterContext(
        recipe=ds41_recipe.RECIPE,
        checkpoint=ds41_recipe.RECIPE.checkpoints[0],
        root=default_params,
        defaults=default_params,
        gpus=(SimpleNamespace(capability=(12, 0)),) * 2,
    )
    assert 2 not in default_params.filter_world_sizes((2, 3, 4, 6), ctx)

    # With --tiered-moe-offload, TP2 is allowed and per-rank resident weight estimate fits on 96 GiB.
    off_params = replace(
        default_params,
        tiered_moe_offload=replace(default_params.tiered_moe_offload, enabled=True),
    )
    ctx_off = replace(ctx, root=off_params, world_size=2)
    assert 2 in off_params.filter_world_sizes((2, 3, 4, 6), ctx_off)
    off_params.validate(ctx_off)
    est_tp2 = ds41_recipe.RECIPE.weights_bytes(ds41_recipe.RECIPE.checkpoints[0], 2, off_params)
    assert 5 << 30 < est_tp2 < 20 << 30

    # TP2 ranks get distinct per-rank extent directories even when sharing --offload-extents-dir.
    pred_path = tmp_path / "predictor.safetensors"
    pred_path.write_bytes(b"")
    params_dir = replace(
        off_params.tiered_moe_offload,
        extents_dir=str(tmp_path / "ext"),
        predictor_weights=str(pred_path),
    )
    att0 = TieredMoeAttachment.configure(
        params_dir, model_tag="deepseek41", num_layers=40, num_experts=384, hidden_size=5120,
        intermediate_size=1152, top_k=6, kernel_cache=tmp_path, router_score_mode="sqrtsoftplus",
        rank=0, world_size=2,
    )
    att1 = TieredMoeAttachment.configure(
        params_dir, model_tag="deepseek41", num_layers=40, num_experts=384, hidden_size=5120,
        intermediate_size=1152, top_k=6, kernel_cache=tmp_path, router_score_mode="sqrtsoftplus",
        rank=1, world_size=2,
    )
    assert att0.config is not None and att1.config is not None
    assert att0.config.extents_dir == tmp_path / "ext" / "tp2_rank0"
    assert att1.config.extents_dir == tmp_path / "ext" / "tp2_rank1"
    assert att0.config.router_score_code == 2


def _build_synthetic_shadow_recur_ckpt(
    *,
    num_layers: int = 5,
    num_experts: int = 8,
    hidden_size: int = 32,
    d_model: int = 16,
    r_in: int = 8,
    e_dim: int = 8,
    embed_r: int = 16,
) -> dict[str, torch.Tensor]:
    raw: dict[str, torch.Tensor] = {
        "knapsack.layer_weights": torch.full((num_layers,), 1.0 / num_layers, dtype=torch.float32),
        "knapsack.priority_order": torch.arange(num_experts, dtype=torch.int32).unsqueeze(0).expand(num_layers, num_experts).clone(),
        "predictor.k_dma": torch.tensor([2], dtype=torch.int32),
        "predictor.k_nvme": torch.tensor([4], dtype=torch.int32),
        "shared.p_in": torch.zeros((d_model, hidden_size), dtype=torch.bfloat16),
        "shared.e_up": torch.zeros((d_model, e_dim), dtype=torch.bfloat16),
        "shared.gru_ns": torch.ones((d_model,), dtype=torch.bfloat16),
        "shared.gru_nu": torch.ones((d_model,), dtype=torch.bfloat16),
        "shared.gru_gz_w": torch.zeros((d_model, 2 * d_model), dtype=torch.bfloat16),
        "shared.gru_gz_b": torch.zeros((d_model,), dtype=torch.bfloat16),
        "shared.gru_gr_w": torch.zeros((d_model, 2 * d_model), dtype=torch.bfloat16),
        "shared.gru_gr_b": torch.zeros((d_model,), dtype=torch.bfloat16),
        "shared.gru_gc_w": torch.zeros((d_model, 2 * d_model), dtype=torch.bfloat16),
        "shared.gru_gc_b": torch.zeros((d_model,), dtype=torch.bfloat16),
        "shared.da_nw": torch.ones((d_model,), dtype=torch.bfloat16),
        "shared.da_qw": torch.zeros((SHADOW_ATTN_DIM, d_model), dtype=torch.bfloat16),
        "shared.da_kvw": torch.zeros((2 * SHADOW_ATTN_DIM, d_model), dtype=torch.bfloat16),
        "shared.da_ow": torch.zeros((d_model, SHADOW_ATTN_DIM), dtype=torch.bfloat16),
    }
    for prefix in ("shared.b0", "shared.b1", "shared.b2", "shared.b3", "shared.nv"):
        raw[f"{prefix}.nw"] = torch.ones((d_model,), dtype=torch.bfloat16)
        raw[f"{prefix}.gw"] = torch.zeros((d_model, d_model), dtype=torch.bfloat16)
        raw[f"{prefix}.gb"] = torch.zeros((d_model,), dtype=torch.bfloat16)
        raw[f"{prefix}.uw"] = torch.zeros((d_model, d_model), dtype=torch.bfloat16)
        raw[f"{prefix}.ub"] = torch.zeros((d_model,), dtype=torch.bfloat16)
        raw[f"{prefix}.dw"] = torch.zeros((d_model, d_model), dtype=torch.bfloat16)
    for layer_i in range(num_layers - 1):
        raw[f"L{layer_i}.lora_a"] = torch.zeros((r_in, hidden_size), dtype=torch.bfloat16)
        raw[f"L{layer_i}.lora_b"] = torch.zeros((d_model, r_in), dtype=torch.bfloat16)
        raw[f"L{layer_i}.p_in_b"] = torch.zeros((d_model,), dtype=torch.bfloat16)
        raw[f"L{layer_i}.e_emb"] = torch.zeros((num_experts, e_dim), dtype=torch.bfloat16)
        raw[f"L{layer_i}.film_g"] = torch.zeros((4, d_model), dtype=torch.bfloat16)
        raw[f"L{layer_i}.film_b"] = torch.zeros((4, d_model), dtype=torch.bfloat16)
        raw[f"L{layer_i}.q_dma_w"] = torch.zeros((num_experts, d_model), dtype=torch.bfloat16)
        raw[f"L{layer_i}.q_dma_b"] = torch.zeros((num_experts,), dtype=torch.bfloat16)
        raw[f"L{layer_i}.meta"] = torch.tensor([1.0, 1.0, 2.0, 0.0, 2.0, 0.0, 1.0], dtype=torch.float32)
        if layer_i + 4 < num_layers:
            raw[f"L{layer_i}.nv_film_g"] = torch.zeros((d_model,), dtype=torch.bfloat16)
            raw[f"L{layer_i}.nv_film_b"] = torch.zeros((d_model,), dtype=torch.bfloat16)
            raw[f"L{layer_i}.q_nvme_w"] = torch.zeros((num_experts, d_model), dtype=torch.bfloat16)
            raw[f"L{layer_i}.q_nvme_b"] = torch.zeros((num_experts,), dtype=torch.bfloat16)
    for el in range(min(4, num_layers)):
        raw[f"embed_L{el}.fc1_w"] = torch.zeros((embed_r, hidden_size), dtype=torch.bfloat16)
        raw[f"embed_L{el}.fc1_b"] = torch.zeros((embed_r,), dtype=torch.bfloat16)
        raw[f"embed_L{el}.fc2_w"] = torch.zeros((num_experts, embed_r), dtype=torch.bfloat16)
        raw[f"embed_L{el}.fc2_b"] = torch.zeros((num_experts,), dtype=torch.bfloat16)
        raw[f"embed_L{el}.meta"] = torch.tensor([1.0, 2.0, 0.0, 2.0], dtype=torch.float32)
    return raw


def test_validate_offload_checkpoint_accepts_shadow_recur_and_rejects_malformed():
    valid = _build_synthetic_shadow_recur_ckpt()
    assert len(SHADOW_SHARED_KEYS) == 44
    assert len(SHADOW_LAYER_REQUIRED_KEYS) == 8
    assert len(SHADOW_LAYER_NVME_KEYS) == 4
    assert len(EMBED_RESHAPER_KEYS) == 4

    info = validate_offload_checkpoint(
        valid, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
    )
    assert info == {"d_model": 16, "e_dim": 8, "d_attn": 256, "max_embed_r": 16}

    knapsack_only = {
        "knapsack.layer_weights": valid["knapsack.layer_weights"],
        "knapsack.priority_order": valid["knapsack.priority_order"],
    }
    assert validate_offload_checkpoint(
        knapsack_only, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=False,
    ) == {"d_model": 0, "e_dim": 0, "d_attn": 0, "max_embed_r": 0}
    with pytest.raises(ValueError, match="not a valid ShadowRecurDepthAttn file"):
        validate_offload_checkpoint(
            knapsack_only, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )
    with pytest.raises(ValueError, match="knapsack.priority_order"):
        validate_offload_checkpoint(
            knapsack_only, num_layers=5, num_experts=16, hidden_size=32, require_shadow_recur=False,
        )

    ids = torch.arange(8, dtype=torch.int32).repeat(5, 1)
    at_limit = torch.tensor([2.0**124] * 3 + [2.0**123] * 2)
    above_limit = at_limit.clone()
    above_limit[-1] += 2.0**103  # One FP32 step above a sum of 2**126.
    for key, value, message in (
        ("layer_weights", torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0]), "positive normal FP32"),
        ("layer_weights", torch.tensor([1.0, 1e-40, 1.0, 1.0, 1.0]), "positive normal FP32"),
        ("layer_weights", torch.tensor([1.0, float("nan"), 1.0, 1.0, 1.0]), "positive normal FP32"),
        ("layer_weights", torch.tensor([3e38, 2e38, 1.0, 1.0, 1.0]), "finite sum"),
        ("layer_weights", torch.full((5,), 2.0**125), "finite sum"),
        ("layer_weights", above_limit, "finite sum"),
        ("priority_order", torch.zeros((5, 8), dtype=torch.int32), "every expert once"),
        ("priority_order", ids + 1, "every expert once"),
        ("priority_order", ids + 0.5, "every expert once"),
        ("layer_weights", torch.full((5,), complex(1, float("nan"))), "real numbers"),
        ("priority_order", ids + 1j, "real numbers"),
    ):
        with pytest.raises(ValueError, match=message):
            validate_offload_checkpoint(
                {**knapsack_only, f"knapsack.{key}": value},
                num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=False,
            )
    for key, value in (
        ("layer_weights", torch.ones(5, dtype=torch.float64)),
        ("layer_weights", torch.full((5,), 2.0**123)),
        ("layer_weights", at_limit),
        ("priority_order", ids.to(torch.int16)),
    ):
        validate_offload_checkpoint(
            {**knapsack_only, f"knapsack.{key}": value},
            num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=False,
        )

    missing_layer = {k: v for k, v in valid.items() if not k.startswith("L2.")}
    with pytest.raises(ValueError, match="missing required ShadowRecurDepthAttn layer tensors for L2"):
        validate_offload_checkpoint(
            missing_layer, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    partial_nvme = dict(valid)
    del partial_nvme["L0.q_nvme_b"]
    with pytest.raises(ValueError, match="partial NVMe horizon tensors for L0"):
        validate_offload_checkpoint(
            partial_nvme, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    bad_attn = dict(valid)
    bad_attn["shared.da_qw"] = torch.zeros((128, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="shared.da_qw"):
        validate_offload_checkpoint(
            bad_attn, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    stray_key = dict(valid)
    stray_key["L0.unexpected_tensor"] = torch.zeros((8,), dtype=torch.int32)
    with pytest.raises(ValueError, match="unsupported tensors: L0.unexpected_tensor"):
        validate_offload_checkpoint(
            stray_key, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )


def test_placement_table_must_match_expert_sizes():
    sizes, rates = (8192, 16384), [torch.tensor([0, 1, 0]), torch.tensor([1, 1, 0])]
    rows = [row.tolist() for row in rates]
    layout = TrellisSlabLayout(rate_bytes=sizes, max_slab_bytes=16384, total_model_bytes=73728)
    metadata = {"rate_sha256": expert_size_digest(sizes, rows)}
    check_placement_sizes(metadata, layout, rates, world_size=1)
    # A table describes whole experts, so ranks that hold half of each accept the same file.
    half = dataclasses.replace(layout, rate_bytes=(4096, 8192), max_slab_bytes=8192, total_model_bytes=36864)
    check_placement_sizes(metadata, half, rates, world_size=2)
    # A missing digest skips the size comparison.
    check_placement_sizes({}, layout, rates, world_size=1)

    for other_layout, other_rates, world_size in (
        (dataclasses.replace(layout, rate_bytes=(4096, 16384)), rates, 1),
        (layout, rates[::-1], 1),
        (layout, rates[:1], 1),
        (layout, rates, 2),
        (half, rates, 1),
    ):
        with pytest.raises(ValueError, match="other expert sizes"):
            check_placement_sizes(metadata, other_layout, other_rates, world_size=world_size)
    with pytest.raises(ValueError, match="experts of one size"):
        check_placement_sizes(metadata, object(), rates, world_size=1)


@pytest.mark.parametrize("data", [
    pytest.param(b"", id="empty"),
    pytest.param(struct.pack("<Q", 8) + b"{", id="truncated-header"),
    pytest.param(safetensors.torch.save({"knapsack.layer_weights": torch.ones(5)})[:-1], id="truncated-data"),
    pytest.param(b"\xff" * 16, id="binary"),
    pytest.param(struct.pack("<Q", 8) + b"[]      ", id="array-header"),
    pytest.param(struct.pack("<Q", 8) + b"null    ", id="null-header"),
])
def test_load_offload_checkpoint_rejects_invalid_safetensors(tmp_path, data):
    path = tmp_path / "predictor.safetensors"
    path.write_bytes(data)
    with pytest.raises(safetensors.SafetensorError):
        load_offload_checkpoint(
            path, object(), [], world_size=1, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=False,
        )


def test_load_offload_checkpoint_preserves_tensors_without_metadata(tmp_path):
    path = tmp_path / "predictor.safetensors"
    expected = _build_synthetic_shadow_recur_ckpt()
    safetensors.torch.save_file(expected, path)
    raw, info = load_offload_checkpoint(
        path, object(), [], world_size=1, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
    )
    torch.testing.assert_close(raw, expected, rtol=0, atol=0)
    assert info == {"d_model": 16, "e_dim": 8, "d_attn": 256, "max_embed_r": 16}


def test_export_reads_the_table_and_its_digest_from_one_file(tmp_path):
    sizes, rates = (4096, 8192), [torch.tensor([0, 1, 0]), torch.tensor([1, 1, 0])]
    layout = TrellisSlabLayout(rate_bytes=sizes, max_slab_bytes=8192, total_model_bytes=36864)
    order = torch.tensor([[0, 1, 2], [2, 0, 1]], dtype=torch.int32)
    path = tmp_path / "table.safetensors"

    def load(digest, table=order):
        safetensors.torch.save_file({"knapsack.priority_order": table}, path, metadata={"rate_sha256": digest})
        return load_offload_checkpoint(
            path, layout, rates, world_size=1, num_layers=2, num_experts=3, hidden_size=32, require_shadow_recur=False,
        )[0]

    digest = expert_size_digest(sizes, [row.tolist() for row in rates])
    assert torch.equal(load(digest)["knapsack.priority_order"], order)
    with pytest.raises(ValueError, match="other expert sizes"):
        load("0" * 64)
    with pytest.raises(ValueError, match="every expert once"):
        load(digest, torch.zeros_like(order))


@pytest.mark.parametrize("key", ["shared.p_in", "shared.e_up", "L0.lora_a", "embed_L0.fc1_w", "L0.gone"])
def test_predictor_checkpoint_rejects_complex_tensors(key):
    raw = _build_synthetic_shadow_recur_ckpt()
    raw[key] = raw.get(key, torch.zeros(1)).to(torch.complex64)
    with pytest.raises(ValueError, match=f"{re.escape(repr(key))} must hold real numbers"):
        validate_offload_checkpoint(raw, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True)


def test_runtime_checks_the_table_against_whole_expert_sizes(tmp_path, monkeypatch):
    """The runtime passes its rank's layout, the packer's rates and the world size to the table check."""
    import hyperflare_recipes.components.tiered_moe.runtime as runtime

    class Loaded(Exception):
        pass

    load = runtime.load_offload_checkpoint

    def load_then_stop(*args, **kwargs):
        load(*args, **kwargs)
        raise Loaded

    monkeypatch.setattr(runtime, "load_offload_checkpoint", load_then_stop)
    monkeypatch.setattr(runtime, "init_tiered_kernel", lambda _path: SimpleNamespace())
    monkeypatch.setattr(runtime, "persistent_zeros", lambda shape, **kw: torch.zeros(shape, dtype=kw["dtype"]))
    monkeypatch.setattr(runtime, "persistent_copy", lambda tensor, **kw: tensor.clone())
    monkeypatch.setattr(runtime, "persistent_empty", lambda shape, **kw: torch.empty(shape, dtype=kw["dtype"]))
    # Two ranks hold half of each expert. TrellisMX sizes split into three equal streams of 32-bit words.
    layout = TrellisSlabLayout(rate_bytes=(12288, 24576), max_slab_bytes=24576, total_model_bytes=73728)
    rates = [torch.tensor([0, 1, 0, 1], dtype=torch.int32)]
    directory, segment = tmp_path / "directory.bin", tmp_path / "seg0.bin"
    directory.write_bytes(bytes(24))
    segment.write_bytes(bytes(12288))
    packer = SimpleNamespace(finalize=lambda: (directory, (segment,), layout), segment_names=("seg0.bin",),
                             trellis_layers=(), layer_scales=(), expert_rates_cpu=rates)
    storage = SimpleNamespace(
        RESERVATION_BYTES=1 << 40,
        device_allocate=lambda _name, *, shape, dtype, **kw: torch.zeros(shape, dtype=dtype),
        host_allocate=lambda _name, *, shape, dtype, **kw: SimpleNamespace(
            host_view=torch.zeros(shape, dtype=dtype), device_view=torch.zeros(shape, dtype=dtype)))
    table = tmp_path / "table.safetensors"

    def build(digest):
        safetensors.torch.save_file({"knapsack.layer_weights": torch.ones(1)}, table, metadata={"rate_sha256": digest})
        runtime.TieredMoeRuntime(
            config=TieredMoeConfig(
                num_layers=1, num_experts=4, hidden_size=64, intermediate_size=32, top_k=2, world_size=2,
                extents_dir=tmp_path / "ext", predictor_mode="none", predictor_weights_path=table),
            packer=packer, router_weights=(), device=torch.device("cpu"), kernel_cache=tmp_path / "cache",
            core_storage=storage)

    rows = [row.tolist() for row in rates]
    with pytest.raises(Loaded):
        build(expert_size_digest((24576, 49152), rows))
    with pytest.raises(ValueError, match="other expert sizes"):
        build(expert_size_digest((12288, 24576), rows))


def test_predictor_weights_hf_uri_and_pinned_auto_download(tmp_path, monkeypatch):
    assert parse_hf_weights_uri("/tmp/local.safetensors") is None
    assert parse_hf_weights_uri("hf://org/repo/glm53/model.safetensors") == (
        "org/repo", "glm53/model.safetensors", None,
    )
    assert parse_hf_weights_uri("hf://org/repo/glm53/knapsack.safetensors@abc123") == (
        "org/repo", "glm53/knapsack.safetensors", "abc123",
    )
    with pytest.raises(ValueError, match="must have the form"):
        parse_hf_weights_uri("hf://org/repo")
    with pytest.raises(ValueError, match="empty revision"):
        parse_hf_weights_uri("hf://org/repo/file.safetensors@")

    downloads: list[dict[str, object]] = []

    def _fake_download(**kwargs):
        downloads.append(kwargs)
        out = tmp_path / Path(kwargs["filename"]).name
        out.write_bytes(b"ok")
        return str(out)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)

    # Local path and demand/direct modes never touch the network.
    assert resolve_predictor_weights("none", None, model_tag="glm53", hub_cache=tmp_path) is None
    assert resolve_predictor_weights("direct", None, model_tag="glm53", hub_cache=tmp_path) is None
    assert resolve_predictor_weights("learned", "/tmp/x.safetensors", model_tag="glm53") == Path("/tmp/x.safetensors")
    assert downloads == []

    # Auto-resolved learned mode pulls the pinned checkpoint from local-inference-lab/hyperflare-offload-predictors.
    params = TieredMoeOffloadParameters(enabled=True, default_predictor_model="glm53")
    assert TieredMoeAttachment.identity_fields_for(params) == {
        "tiered_moe_offload": "learned",
        "tiered_moe_weights": f"{DEFAULT_PREDICTOR_REPOSITORY}@{DEFAULT_PREDICTOR_REVISION}:glm53/model.safetensors",
    }
    resolved = TieredMoeAttachment.resolve_parameters(params, model_tag="glm53", hub_cache=tmp_path)
    assert resolved.predictor_mode == "learned"
    assert resolved.predictor_weights == str(tmp_path / "model.safetensors")
    assert downloads == [{
        "repo_id": DEFAULT_PREDICTOR_REPOSITORY,
        "filename": "glm53/model.safetensors",
        "revision": DEFAULT_PREDICTOR_REVISION,
        "cache_dir": str(tmp_path),
    }]

    # Explicit hf:// URI supports arbitrary repos and knapsack-only files.
    downloads.clear()
    knap = resolve_predictor_weights(
        "none",
        "hf://local-inference-lab/hyperflare-offload-predictors/qwen38/knapsack.safetensors@rev42",
        hub_cache=tmp_path,
    )
    assert knap == tmp_path / "knapsack.safetensors"
    assert downloads == [{
        "repo_id": "local-inference-lab/hyperflare-offload-predictors",
        "filename": "qwen38/knapsack.safetensors",
        "revision": "rev42",
        "cache_dir": str(tmp_path),
    }]

    with pytest.raises(ValueError, match="no published offload predictor"):
        resolve_predictor_weights("learned", None, model_tag="unknown_model", hub_cache=tmp_path)


def test_recipes_and_parameters_remain_lazy_without_torch_import():
    code = (
        "import sys; "
        "import hyperflare_recipes.parameters; "
        "import hyperflare_recipes.recipes.glm53.recipe; "
        "import hyperflare_recipes.recipes.qwen38.recipe; "
        "import hyperflare_recipes.recipes.deepseek41.recipe; "
        "import hyperflare_recipes.recipes.kimi31.recipe; "
        "bad = [m for m in ('torch', 'transformers', 'flare_heliopause', 'pynvml', 'huggingface_hub') if m in sys.modules]; "
        "assert not bad, f'eagerly imported: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_recipe_prepare_resolves_default_learned_predictor_before_rank_launch(tmp_path: Path, monkeypatch):
    from dataclasses import dataclass, replace
    from types import SimpleNamespace
    import hyperflare_recipes.components.tiered_moe.runtime as runtime_mod
    import hyperflare_recipes.recipes.deepseek41.bootstrap as ds41_bootstrap
    import hyperflare_recipes.recipes.deepseek41.recipe as ds41_recipe
    import hyperflare_recipes.recipes.glm53.bootstrap as glm53_bootstrap
    import hyperflare_recipes.recipes.glm53.frontend as glm53_frontend
    import hyperflare_recipes.recipes.glm53.recipe as glm53_recipe
    import hyperflare_recipes.recipes.qwen38.bootstrap as qwen38_bootstrap
    import hyperflare_recipes.recipes.qwen38.recipe as qwen38_recipe

    @dataclass(frozen=True)
    class _StubConfig:
        parameters: object
        kernel_cache: object
        devices: tuple[int, ...] = (0,)
        hosts: object = None
        minimum_pages: int = 0
        expert_activation: str = "a16"
        expand_expert_scales: bool = False
        chat_template: object = None
        draft_snapshot: object = None
        geometry: object = None
        draft_checkpoint: object = None
        draft_is_embedded: bool = False
        sm103: object = None
        lcm_shards: object = None
        trellismx_sidecar_sha256: object = None
        trellismx_source: object = None
        policy: object = None
        is_sm121: object = None
        online_mxfp8: bool = False

    def _fake_resolve(mode, weights, *, model_tag=None, hub_cache=None, include_default_knapsack=False):
        assert weights is None
        assert mode == "learned" or (mode == "none" and include_default_knapsack)
        return tmp_path / f"{model_tag}_model.safetensors"

    monkeypatch.setattr(runtime_mod, "resolve_predictor_weights", _fake_resolve)

    # Exercise qwen38.recipe.prepare with default --tiered-moe-offload (auto -> learned).
    qwen_seen = {}
    qwen_params = replace(
        qwen38_recipe.RECIPE.parameters,
        tiered_moe_offload=replace(qwen38_recipe.RECIPE.parameters.tiered_moe_offload, enabled=True),
    )
    qwen_plan = SimpleNamespace(
        parameters=qwen_params,
        speculation=None,
        world_size=1,
        gpus=(),
        hub_cache=tmp_path,
        checkpoint=qwen38_recipe.RECIPE.checkpoints[0],
        minimum_pages=0,
    )
    monkeypatch.setattr(
        qwen38_recipe,
        "common_preparation_kwargs",
        lambda plan, **kw: {"parameters": plan.parameters, "kernel_cache": kw["kernel_cache"]},
    )
    monkeypatch.setattr(qwen38_bootstrap, "PreparationConfig", _StubConfig)
    monkeypatch.setattr(
        qwen38_bootstrap,
        "prepare_model",
        lambda snapshot, config, **kw: qwen_seen.setdefault("config", config),
    )
    qwen38_recipe.prepare(tmp_path, qwen_plan, compile_forwards=False, kernel_cache=tmp_path, progress=None)
    assert qwen_seen["config"].parameters.tiered_moe_offload.predictor_mode == "learned"
    assert qwen_seen["config"].parameters.tiered_moe_offload.predictor_weights == str(tmp_path / "qwen38_model.safetensors")
    assert qwen_plan.parameters.tiered_moe_offload.predictor_mode == "auto"
    assert qwen_plan.parameters.tiered_moe_offload.predictor_weights is None
    assert qwen38_recipe.QWEN4_35B_RECIPE.parameters.tiered_moe_offload.default_predictor_model is None
    assert qwen38_recipe.QWEN4_35B_RECIPE.parameters.tiered_moe_offload.resolved_predictor_mode() == "none"

    # Exercise glm53.recipe.prepare with default --tiered-moe-offload (auto -> learned).
    glm_seen = {}
    glm_params = replace(
        glm53_recipe.RECIPE.parameters,
        tiered_moe_offload=replace(glm53_recipe.RECIPE.parameters.tiered_moe_offload, enabled=True),
    )
    glm_plan = SimpleNamespace(
        parameters=glm_params,
        speculation=None,
        world_size=1,
        gpus=(),
        hub_cache=tmp_path,
        checkpoint=glm53_recipe.RECIPE.checkpoints[0],
        minimum_pages=0,
    )
    monkeypatch.setattr(
        glm53_recipe,
        "common_preparation_kwargs",
        lambda plan, **kw: {"parameters": plan.parameters, "kernel_cache": kw["kernel_cache"]},
    )
    monkeypatch.setattr(glm53_frontend, "chat_template_asset", lambda *a, **kw: None)
    monkeypatch.setattr(glm53_bootstrap, "PreparationConfig", _StubConfig)
    monkeypatch.setattr(
        glm53_bootstrap,
        "prepare_rank",
        lambda snapshot, config, **kw: glm_seen.setdefault("config", config),
    )
    glm53_recipe.prepare(tmp_path, glm_plan, compile_forwards=False, kernel_cache=tmp_path, progress=None)
    assert glm_seen["config"].parameters.tiered_moe_offload.predictor_mode == "learned"
    assert glm_seen["config"].parameters.tiered_moe_offload.predictor_weights == str(tmp_path / "glm53_model.safetensors")
    assert glm_plan.parameters.tiered_moe_offload.predictor_mode == "auto"
    assert glm_plan.parameters.tiered_moe_offload.predictor_weights is None

    # Exercise deepseek41.recipe.prepare on standard MXFP4 (no TrellisMX sidecar): TP2 keeps learned.
    from ignition import planning
    import ignition.preparation.rank_group as rank_group_mod
    import hyperflare_recipes.recipes.deepseek41.trellismx as ds41_trellismx

    ds41_seen = {}
    ds41_params = replace(
        ds41_recipe.RECIPE.parameters,
        tiered_moe_offload=replace(ds41_recipe.RECIPE.parameters.tiered_moe_offload, enabled=True),
    )
    ds41_gpus = tuple(
        planning.Gpu(i, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{i:04d}", 96 << 30, 96 << 30, (12, 0))
        for i in range(2)
    )
    ds41_plan = SimpleNamespace(
        parameters=ds41_params,
        speculation=None,
        world_size=2,
        gpus=ds41_gpus,
        hub_cache=tmp_path,
        checkpoint=ds41_recipe.RECIPE.checkpoints[0],
        minimum_pages=0,
    )
    monkeypatch.setattr(
        ds41_recipe,
        "common_preparation_kwargs",
        lambda plan, **kw: {"parameters": plan.parameters, "kernel_cache": kw["kernel_cache"]},
    )
    monkeypatch.setattr(ds41_bootstrap, "PreparationConfig", _StubConfig)
    monkeypatch.setattr(
        rank_group_mod,
        "prepare_group",
        lambda snapshot, config, fn, **kw: ds41_seen.setdefault("config", config),
    )
    ds41_recipe.prepare(tmp_path, ds41_plan, compile_forwards=False, kernel_cache=tmp_path, progress=None)
    assert ds41_seen["config"].parameters.tiered_moe_offload.predictor_mode == "learned"
    assert ds41_seen["config"].parameters.tiered_moe_offload.predictor_weights == str(tmp_path / "deepseek41_model.safetensors")
    assert ds41_plan.parameters.tiered_moe_offload.predictor_mode == "auto"
    assert ds41_plan.parameters.tiered_moe_offload.predictor_weights is None

    # Exercise deepseek41.recipe.prepare with a TrellisMX sidecar: TP2 resolves auto -> none + knapsack.
    ds41_tmx_seen = {}
    tmx_tag = ds41_trellismx.TRELLISMX_PREDICTOR_MODEL_TAG
    fake_tmx = SimpleNamespace(
        manifest_sha256="tmxsha0",
        avg_bpw=3.0,
        predictor_model_tag=tmx_tag,
    )
    monkeypatch.setattr(ds41_trellismx, "resolve_trellismx_source", lambda snap, **kw: fake_tmx)
    monkeypatch.setattr(
        rank_group_mod,
        "prepare_group",
        lambda snapshot, config, fn, **kw: ds41_tmx_seen.setdefault("config", config),
    )
    ds41_recipe.prepare(tmp_path, ds41_plan, compile_forwards=False, kernel_cache=tmp_path, progress=None)
    assert ds41_tmx_seen["config"].parameters.tiered_moe_offload.predictor_mode == "none"
    assert ds41_tmx_seen["config"].parameters.tiered_moe_offload.predictor_weights == str(
        tmp_path / f"{tmx_tag}_model.safetensors"
    )


def test_kimi31_tp8_offload_parameter_contracts_and_dict_runtime_recovery(tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    import hyperflare_recipes.recipes.kimi31.recipe as kimi31_recipe
    from hyperflare_recipes.components.tiered_moe_offload import (
        OffloadedLayerScales,
        TieredMoeAttachment,
        TieredMoeRuntime,
    )

    sm120_tp8 = tuple(SimpleNamespace(capability=(12, 0)) for _ in range(8))
    ckpt = kimi31_recipe.RECIPE.checkpoints[0]
    p_def = kimi31_recipe.RECIPE.parameters
    p_off = replace(p_def, tiered_moe_offload=replace(p_def.tiered_moe_offload, enabled=True))
    ctx = ParameterContext(world_size=8, gpus=sm120_tp8, recipe=kimi31_recipe.RECIPE, checkpoint=ckpt, root=p_off)
    p_off.validate(ctx)
    assert 8 in p_off.filter_world_sizes((8, 16), ctx)
    w_tp8 = kimi31_recipe.RECIPE.weights_bytes(ckpt, 8, p_off)
    assert 10 << 30 < w_tp8 < 20 << 30

    p_bad = replace(p_off, row_shard_prefill=True)
    with pytest.raises(UsageError, match="row-shard-prefill"):
        p_bad.validate(replace(ctx, root=p_bad))

    params_dir = replace(p_off.tiered_moe_offload, extents_dir=str(tmp_path / "ext"))
    att7 = TieredMoeAttachment.configure(
        params_dir, model_tag="kimi31", num_layers=92, num_experts=896, hidden_size=7168,
        intermediate_size=384, top_k=16, kernel_cache=tmp_path,
        s_active_decode=128, s_active_prefill=128, router_score_mode="sigmoid",
        rank=7, world_size=8,
    )
    assert att7.config is not None
    assert att7.config.extents_dir == tmp_path / "ext" / "tp8_rank7"
    assert att7.config.router_score_code == 1
    assert att7.config.s_active_decode == 128

    # Verify TieredMoeRuntime.from_weights recovers runtime from dict-valued Kimi layer maps.
    sentinel_rt = SimpleNamespace(name="kimi_rt")
    dummy_scales = OffloadedLayerScales(
        a1_gscale=torch.ones(1), w1_alphas=torch.ones(1),
        a2_gscale=torch.ones(1), w2_alphas=torch.ones(1),
        num_experts=896, hidden_size=3584, intermediate_size=384, layer=0,
    )
    dummy_scales.bind_runtime(sentinel_rt)
    fake_weights = SimpleNamespace(layers=({"mlp": {}}, {"experts": dummy_scales}))
    assert TieredMoeRuntime.from_weights(fake_weights) is sentinel_rt


def test_tiered_moe_offload_deployment_scope_and_shared_resident_slabs(tmp_path):
    from dataclasses import fields
    from ignition.parameters import ParameterScope

    # Both enabled and predictor_weights are deployment-scoped so resident and offloaded
    # exports pass combine compatibility checks.
    by_name = {
        f.name: f.metadata["ignition_param_spec"]
        for f in fields(TieredMoeOffloadParameters)
        if "ignition_param_spec" in f.metadata
    }
    assert by_name["enabled"].scope is ParameterScope.DEPLOYMENT
    assert by_name["predictor_mode"].scope is ParameterScope.DEPLOYMENT
    assert by_name["predictor_weights"].scope is ParameterScope.DEPLOYMENT
    assert by_name["extents_dir"].scope is ParameterScope.NONE

    # Create two synthetic unpacked 4-tensor PreparedExperts layers matching b12x layout.
    E = 4
    def fake_layer(seed: int):
        g = torch.Generator().manual_seed(seed)
        impl = SimpleNamespace(
            nvfp4_csf=None,
            representation=None,
            plan="impl-plan",
            w1_fp4=torch.randint(0, 256, (E, 32), dtype=torch.uint8, generator=g),
            w2_fp4=torch.randint(0, 256, (E, 16), dtype=torch.uint8, generator=g),
            w1_blockscale=torch.randint(0, 256, (E, 16), dtype=torch.uint8, generator=g),
            w2_blockscale=torch.randint(0, 256, (E, 16), dtype=torch.uint8, generator=g),
            a1_gscale=torch.ones(E, dtype=torch.float32),
            w1_alphas=torch.ones(E, dtype=torch.float32),
            a2_gscale=torch.ones(E, dtype=torch.float32),
            w2_alphas=torch.ones(E, dtype=torch.float32),
        )
        return SimpleNamespace(_impl=impl, plan="outer-plan", num_experts=E, hidden_size=64, intermediate_size=32)

    layers = [fake_layer(101), fake_layer(202)]

    # 1. Pack via offload ingest_layer, then attach resident layers reusing those exact segments.
    ext_a = tmp_path / "ext_a"
    cfg_a = TieredMoeConfig(2, E, 64, 32, 2, ext_a, s_active_decode=4, s_active_prefill=4)
    offload_packer = TieredExpertExtentPacker(cfg_a)
    for idx, layer in enumerate(layers):
        offload_packer.ingest_layer(idx, layer, device=torch.device("cpu"))
    dir_off, segs_off, layout_off = offload_packer.finalize()
    assert layout_off.slab_bytes == 4096

    resident_packer = TieredExpertExtentPacker(cfg_a)
    for idx, layer in enumerate(layers):
        seg_idx, base_off = resident_packer.attach_resident_layer(idx, layer)
        assert seg_idx == 0
        assert base_off == idx * E * 4096
    specs = resident_packer.build_strided_initializers()
    assert len(specs) == 2
    assert specs[0].source_path == str(segs_off[0].resolve())
    assert specs[0].source_offset == 0
    assert specs[1].source_offset == E * 4096
    assert specs[0].record_stride == 4096
    assert specs[0].record_count == E
    assert specs[0].payload_name == "extents-tiered_moe-seg-0"
    assert [f.nbytes for f in specs[0].fields] == [32, 16, 16, 16]
    assert [f.source_offset for f in specs[0].fields] == [0, 32, 48, 64]
    assert [f.address for f in specs[0].fields] == [
        layers[0]._impl.w1_fp4.data_ptr(),
        layers[0]._impl.w2_fp4.data_ptr(),
        layers[0]._impl.w1_blockscale.data_ptr(),
        layers[0]._impl.w2_blockscale.data_ptr(),
    ]

    # 2. Packing freshly from resident layers produces byte-for-byte identical segments and directory.
    ext_b = tmp_path / "ext_b"
    cfg_b = TieredMoeConfig(2, E, 64, 32, 2, ext_b, s_active_decode=4, s_active_prefill=4)
    fresh_resident = TieredExpertExtentPacker(cfg_b)
    for idx, layer in enumerate(layers):
        fresh_resident.attach_resident_layer(idx, layer)
    dir_res, segs_res, _ = fresh_resident.finalize()
    assert dir_res.read_bytes() == dir_off.read_bytes()
    assert len(segs_res) == len(segs_off)
    assert segs_res[0].read_bytes() == segs_off[0].read_bytes()

    # 3. Spot-check rejects a modified segment file.
    tampered = bytearray(segs_off[0].read_bytes())
    tampered[0] ^= 0xFF
    segs_off[0].write_bytes(bytes(tampered))
    bad_packer = TieredExpertExtentPacker(cfg_a)
    with pytest.raises(ValueError, match="does not match resident weights"):
        bad_packer.attach_resident_layer(0, layers[0])


def test_enable_offload_single_switch_validation_and_unified_plan(tmp_path):
    from dataclasses import replace
    from hyperflare_recipes.recipes.qwen38.recipe import RECIPE

    sm120 = (SimpleNamespace(capability=(12, 0)),)
    sm103 = (SimpleNamespace(capability=(10, 3)),)
    no_mixed = SimpleNamespace(mixed_prefill=SimpleNamespace(enabled=False))
    with_mixed = SimpleNamespace(mixed_prefill=SimpleNamespace(enabled=True))

    combo = TieredMoeOffloadParameters(
        enabled=True,
        offload_only=False,
        offloaded_expert_bytes=50 << 30,
        default_predictor_model="qwen38",
    )
    offload_only = replace(combo, offload_only=True)
    ctx_export = ParameterContext(
        recipe=RECIPE, world_size=1, gpus=sm120, root=no_mixed, command="export",
    )
    ctx_serve = ParameterContext(
        recipe=RECIPE, world_size=1, gpus=sm120, root=no_mixed, command="debug-serve",
    )
    combo.validate(ctx_export)
    combo.validate(ctx_serve)
    offload_only.validate(ctx_export)
    # Combo export plans full resident weights; --offload-only and debug-serve subtract offloaded bytes.
    assert combo.adjust_weights_bytes(100 << 30, ctx_export) == (100 << 30)
    assert offload_only.adjust_weights_bytes(100 << 30, ctx_export) == (50 << 30)
    assert combo.adjust_weights_bytes(100 << 30, ctx_serve) == (50 << 30)
    assert combo.status_parts(ctx_export) == ["unified resident + tiered MoE offload (learned)"]
    assert offload_only.status_parts(ctx_export) == ["tiered MoE offload (learned)"]
    assert combo.reproduction_args(ctx_export) == ["--enable-offload"]
    assert offload_only.reproduction_args(ctx_export) == ["--enable-offload", "--offload-only"]

    # Rejects --offload-only without --enable-offload, non-export --offload-only, SM103, and --mixed-prefill.
    with pytest.raises(UsageError, match="--offload-only requires --enable-offload"):
        TieredMoeOffloadParameters(enabled=False, offload_only=True).validate(ctx_export)
    with pytest.raises(UsageError, match="ignition export only"):
        offload_only.validate(ctx_serve)
    with pytest.raises(UsageError, match="SM120/SM121"):
        combo.validate(ParameterContext(recipe=RECIPE, world_size=1, gpus=sm103, root=no_mixed, command="export"))
    with pytest.raises(UsageError, match="--mixed-prefill"):
        combo.validate(ParameterContext(recipe=RECIPE, world_size=1, gpus=sm120, root=with_mixed, command="export"))

    # --enable-offload produces ordered (resident, offload) child specs; --offload-only returns None.
    root_combo = replace(RECIPE.parameters, tiered_moe_offload=combo)
    root_only = replace(RECIPE.parameters, tiered_moe_offload=offload_only)
    assert root_only.unified_export_plan(ctx_export, kernel_cache=tmp_path / "kernels") is None
    plan = root_combo.unified_export_plan(ctx_export, kernel_cache=tmp_path / "kernels")
    assert plan is not None
    assert [label for label, _, _, _ in plan] == ["resident", "offload"]
    _res_label, res_params, res_strip, res_extra = plan[0]
    _off_label, off_params, off_strip, off_extra = plan[1]
    expected_dir = str(tmp_path / "kernels" / "tiered-moe-extents" / "qwen38-tp1")
    assert res_params.tiered_moe_offload.enabled is False
    assert res_params.tiered_moe_offload.offload_only is False
    assert res_params.tiered_moe_offload.uses_shared_extents is True
    assert res_params.tiered_moe_offload.extents_dir == expected_dir
    assert off_params.tiered_moe_offload.enabled is True
    assert off_params.tiered_moe_offload.offload_only is True
    assert off_params.tiered_moe_offload.uses_shared_extents is True
    assert off_params.tiered_moe_offload.extents_dir == expected_dir
    assert "--enable-offload" in res_strip and "--offload-predictor" in res_strip
    assert res_extra == ("--offload-extents-dir", expected_dir)
    assert "--enable-offload" in off_strip and "--offload-predictor" not in off_strip
    assert off_extra == ("--enable-offload", "--offload-only", "--offload-extents-dir", expected_dir)

    # When staging_dir is provided, auto-created shared slabs live inside staging_dir;
    # explicit --offload-extents-dir overrides staging_dir so user-managed dirs persist.
    staged = root_combo.unified_export_plan(
        ctx_export, kernel_cache=tmp_path / "kernels", staging_dir=tmp_path / "stage",
    )
    assert staged is not None
    staged_dir = str(tmp_path / "stage" / "tiered-moe-extents")
    assert staged[0][1].tiered_moe_offload.extents_dir == staged_dir
    assert staged[1][1].tiered_moe_offload.extents_dir == staged_dir

    explicit_root = replace(
        RECIPE.parameters,
        tiered_moe_offload=replace(combo, extents_dir=str(tmp_path / "user-ext")),
    )
    explicit_staged = explicit_root.unified_export_plan(
        ctx_export, kernel_cache=tmp_path / "kernels", staging_dir=tmp_path / "stage",
    )
    assert explicit_staged is not None
    assert explicit_staged[0][1].tiered_moe_offload.extents_dir == str(tmp_path / "user-ext")
    assert explicit_staged[1][1].tiered_moe_offload.extents_dir == str(tmp_path / "user-ext")


def test_offload_defaults_clamp_concurrency_and_speculation_when_omitted(tmp_path):
    from ignition.cli import parse_args, preparation
    from hyperflare_recipes.recipes import recipes, resolve

    model = resolve("deepseek-v4.1-flash")
    # 1. --offload-only with omitted flags clamps to c=4, D=5 (down from 7), cap=8, graph_budget=None.
    args_only = parse_args(["export", "deepseek-v4.1-flash", "--enable-offload", "--offload-only"], recipes=recipes())
    resolved_only = preparation.resolve_parameters(model, args_only, None)
    assert resolved_only.max_concurrency == 4
    assert resolved_only.speculation.draft_tokens == 5
    assert resolved_only.speculation.token_capacity == 8
    assert resolved_only.speculation.graph_budget is None

    # 2. Explicit flags win over offload defaults.
    args_explicit = parse_args(
        ["export", "deepseek-v4.1-flash", "--enable-offload", "--offload-only",
         "--max-concurrency", "8", "--mtp-draft-tokens", "7", "--speculative-token-capacity", "16"],
        recipes=recipes(),
    )
    resolved_explicit = preparation.resolve_parameters(model, args_explicit, None)
    assert resolved_explicit.max_concurrency == 8
    assert resolved_explicit.speculation.draft_tokens == 7
    assert resolved_explicit.speculation.token_capacity == 16

    # 3. Unified --enable-offload keeps full resident defaults (c=32, D=7, cap=128)
    #    while clamping the offload child deployment (c=4, D=5, cap=8).
    args_combo = parse_args(["export", "deepseek-v4.1-flash", "--enable-offload"], recipes=recipes())
    resolved_combo = preparation.resolve_parameters(model, args_combo, None)
    assert resolved_combo.max_concurrency == 32
    assert resolved_combo.speculation.draft_tokens == 7
    assert resolved_combo.speculation.token_capacity == 128
    ctx = ParameterContext(
        recipe=model.recipe, world_size=4, gpus=(SimpleNamespace(capability=(12, 0)),) * 4,
        root=resolved_combo, command="export",
    )
    plan = resolved_combo.unified_export_plan(ctx, kernel_cache=tmp_path / "kernels")
    assert plan is not None
    (_, res_p, _, _), (_, off_p, _, _) = plan
    assert (res_p.max_concurrency, res_p.speculation.draft_tokens, res_p.speculation.token_capacity) == (32, 7, 128)
    assert (off_p.max_concurrency, off_p.speculation.draft_tokens, off_p.speculation.token_capacity) == (4, 5, 8)

    # 4. Qwen-3.8 Flash (resident default D=5) also resolves to c=4, D=5, cap=8 under offload.
    qwen = resolve("qwen3.8-flash")
    args_qwen = parse_args(["export", "qwen3.8-flash", "--enable-offload", "--offload-only"], recipes=recipes())
    resolved_qwen = preparation.resolve_parameters(qwen, args_qwen, None)
    assert (resolved_qwen.max_concurrency, resolved_qwen.speculation.draft_tokens, resolved_qwen.speculation.token_capacity) == (4, 5, 8)


def test_unified_resident_child_expands_scales_and_separates_checkpoint_extents(tmp_path, monkeypatch):
    from dataclasses import dataclass, replace
    import hyperflare_recipes.recipes.deepseek41.recipe as ds41_recipe
    import hyperflare_recipes.recipes.glm53.bootstrap as glm53_bootstrap
    import hyperflare_recipes.recipes.glm53.frontend as glm53_frontend
    import hyperflare_recipes.recipes.glm53.recipe as glm53_recipe

    @dataclass(frozen=True)
    class _StubGlmConfig:
        parameters: object
        kernel_cache: object
        devices: tuple[int, ...] = (0,)
        hosts: object = None
        minimum_pages: int = 0
        expert_activation: str = "a16"
        expand_expert_scales: bool = False
        online_mxfp8: bool = False
        draft_snapshot: object = None
        chat_template: object = None

    monkeypatch.setattr(
        glm53_recipe,
        "common_preparation_kwargs",
        lambda plan, **kw: {"parameters": plan.parameters, "kernel_cache": kw["kernel_cache"]},
    )
    monkeypatch.setattr(glm53_frontend, "chat_template_asset", lambda *a, **kw: None)
    monkeypatch.setattr(glm53_bootstrap, "PreparationConfig", _StubGlmConfig)

    # 1. GLM-5.3 TP1/TP2 resident child with --offload-extents-dir expands CSF expert scales
    #    so attach_resident_layer receives 4-tensor PreparedExperts; plain TP1 keeps CSF.
    seen: list[_StubGlmConfig] = []
    monkeypatch.setattr(glm53_bootstrap, "prepare_rank", lambda snapshot, config, **kw: seen.append(config))
    resident_shared = replace(
        glm53_recipe.RECIPE.parameters,
        tiered_moe_offload=replace(
            glm53_recipe.RECIPE.parameters.tiered_moe_offload,
            enabled=False,
            extents_dir=str(tmp_path / "shared"),
        ),
    )
    glm_plan_shared = SimpleNamespace(
        parameters=resident_shared,
        speculation=None,
        world_size=1,
        gpus=(SimpleNamespace(capability=(12, 0)),),
        hub_cache=tmp_path,
        checkpoint=glm53_recipe.RECIPE.checkpoints[0],
        minimum_pages=0,
    )
    glm53_recipe.prepare(tmp_path, glm_plan_shared, compile_forwards=False, kernel_cache=tmp_path, progress=None)
    assert seen[-1].expand_expert_scales is True

    glm_plan_plain = SimpleNamespace(
        parameters=glm53_recipe.RECIPE.parameters,
        speculation=None,
        world_size=1,
        gpus=(SimpleNamespace(capability=(12, 0)),),
        hub_cache=tmp_path,
        checkpoint=glm53_recipe.RECIPE.checkpoints[0],
        minimum_pages=0,
    )
    glm53_recipe.prepare(tmp_path, glm_plan_plain, compile_forwards=False, kernel_cache=tmp_path, progress=None)
    assert seen[-1].expand_expert_scales is False

    # 2. DeepSeek V4.1 resident child with shared extents accounts for native (uncompressed) scales.
    ds_ckpt = ds41_recipe.RECIPE.checkpoints[0]
    ds_default = ds41_recipe.RECIPE.parameters
    ds_shared_res = replace(
        ds_default,
        tiered_moe_offload=replace(ds_default.tiered_moe_offload, enabled=False, extents_dir=str(tmp_path / "ds")),
    )
    w_csf = ds41_recipe.RECIPE.weights_bytes(ds_ckpt, 4, ds_default)
    w_shared_res = ds41_recipe.RECIPE.weights_bytes(ds_ckpt, 4, ds_shared_res)
    w_native = ds41_recipe.RECIPE.base_weights_bytes(ds_ckpt, 4, ds_shared_res.speculation)
    assert w_shared_res == w_native
    assert w_shared_res > w_csf

    # 3. Distinct checkpoints under one recipe family receive distinct default extents directories.
    glm_combo = replace(
        glm53_recipe.RECIPE.parameters,
        tiered_moe_offload=replace(glm53_recipe.RECIPE.parameters.tiered_moe_offload, enabled=True),
    )
    ctx_a = ParameterContext(
        recipe=glm53_recipe.RECIPE,
        checkpoint=glm53_recipe.RECIPE.checkpoints[0],
        world_size=2,
        gpus=(SimpleNamespace(capability=(12, 0)),) * 2,
        root=glm_combo,
        command="export",
    )
    ctx_b = replace(ctx_a, checkpoint=glm53_recipe.RECIPE.checkpoints[1])
    ctx_tp4 = replace(ctx_a, world_size=4)
    dir_a = glm_combo.unified_export_plan(ctx_a, kernel_cache=tmp_path / "kernels")[0][1].tiered_moe_offload.extents_dir
    dir_b = glm_combo.unified_export_plan(ctx_b, kernel_cache=tmp_path / "kernels")[0][1].tiered_moe_offload.extents_dir
    dir_tp4 = glm_combo.unified_export_plan(ctx_tp4, kernel_cache=tmp_path / "kernels")[0][1].tiered_moe_offload.extents_dir
    assert dir_a != dir_b
    assert dir_a != dir_tp4

    # 4. TieredMoeAttachment.configure separates default extents_dir by checkpoint_key and
    #    handles dict-valued resident layers plus safe no-op bind_routers when disabled.
    manifest_a = SimpleNamespace(shards=(SimpleNamespace(header_sha256="aaaa"),))
    manifest_b = SimpleNamespace(shards=(SimpleNamespace(header_sha256="bbbb"),))
    key_a = TieredMoeAttachment.checkpoint_key_for(manifest_a)
    key_b = TieredMoeAttachment.checkpoint_key_for(manifest_b)
    assert key_a is not None and key_b is not None and key_a != key_b

    off_p = TieredMoeOffloadParameters(enabled=True, predictor_mode="none")
    att_a = TieredMoeAttachment.configure(
        off_p, model_tag="glm53", num_layers=2, num_experts=4, hidden_size=64, intermediate_size=32, top_k=2,
        kernel_cache=tmp_path / "kernels", checkpoint_key=key_a,
    )
    att_b = TieredMoeAttachment.configure(
        off_p, model_tag="glm53", num_layers=2, num_experts=4, hidden_size=64, intermediate_size=32, top_k=2,
        kernel_cache=tmp_path / "kernels", checkpoint_key=key_b,
    )
    assert att_a.config.extents_dir != att_b.config.extents_dir

    # bind_routers with disabled attachment + active slab_packer must return None cleanly.
    res_p = TieredMoeOffloadParameters(enabled=False, extents_dir=str(tmp_path / "slab_dict"))
    att_res = TieredMoeAttachment.configure(
        res_p, model_tag="kimi3", num_layers=1, num_experts=4, hidden_size=64, intermediate_size=32, top_k=2,
        kernel_cache=tmp_path / "kernels",
    )
    assert att_res.shares_resident_slabs
    assert att_res.bind_routers((), device=torch.device("cpu"), core_storage=None) is None

    # bind_weights discovers PreparedExperts inside dict-valued layers (Kimi layout).
    from b12x.moe import fused_moe

    g = torch.Generator().manual_seed(7)
    fake_impl = SimpleNamespace(
        nvfp4_csf=None,
        representation=None,
        plan="impl-plan",
        w1_fp4=torch.randint(0, 256, (4, 32), dtype=torch.uint8, generator=g),
        w2_fp4=torch.randint(0, 256, (4, 16), dtype=torch.uint8, generator=g),
        w1_blockscale=torch.randint(0, 256, (4, 16), dtype=torch.uint8, generator=g),
        w2_blockscale=torch.randint(0, 256, (4, 16), dtype=torch.uint8, generator=g),
        a1_gscale=torch.ones(4, dtype=torch.float32),
        w1_alphas=torch.ones(4, dtype=torch.float32),
        a2_gscale=torch.ones(4, dtype=torch.float32),
        w2_alphas=torch.ones(4, dtype=torch.float32),
    )
    fake_prepared = object.__new__(fused_moe.PreparedExperts)
    object.__setattr__(fake_prepared, "plan", "outer-plan")
    object.__setattr__(fake_prepared, "_impl", fake_impl)
    dict_weights = SimpleNamespace(layers=({"mlp": {}}, {"experts": fake_prepared}))
    assert att_res.bind_weights(dict_weights, device=torch.device("cpu"), core_storage=None) is None
    specs = att_res.export_kwargs(stream=None, graph_pool=None, core_storage=None, serving_graph_names=())
    assert len(specs["strided_initializers"]) == 1

    # 5. Qwen3.8 accepts --expert-scale-compression csf with shared slab extents or offload
    #    (keeping CSF scales resident in VRAM), including with --force-moe-decode-a16.
    import hyperflare_recipes.recipes.qwen38.recipe as qwen38_recipe
    from hyperflare_recipes.parameters import ExpertScaleCompressionParameters

    qwen_csf_shared = replace(
        qwen38_recipe.RECIPE.parameters,
        expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
        tiered_moe_offload=replace(
            qwen38_recipe.RECIPE.parameters.tiered_moe_offload,
            enabled=False,
            extents_dir=str(tmp_path / "qwen-shared"),
        ),
    )
    qwen_ctx = ParameterContext(
        recipe=qwen38_recipe.RECIPE,
        checkpoint=qwen38_recipe.RECIPE.checkpoints[0],
        world_size=1,
        gpus=(SimpleNamespace(capability=(12, 0)),),
        root=qwen_csf_shared,
        command="export",
    )
    qwen_csf_shared.validate(qwen_ctx)

    qwen_csf_offload_a16 = replace(
        qwen_csf_shared,
        force_moe_decode_a16=True,
        tiered_moe_offload=replace(qwen_csf_shared.tiered_moe_offload, enabled=True),
    )
    qwen_csf_offload_a16.validate(replace(qwen_ctx, root=qwen_csf_offload_a16))


def _with_shadow_ctx_keys(
    base: dict[str, torch.Tensor],
    *,
    hidden_size: int = 32,
    d_model: int = 16,
    ctx_r: int = 16,
    ctx_mode: int = 0,
    include_h0_gate: bool = False,
    include_h0_null: bool = False,
    include_embed_ctx: bool = False,
) -> dict[str, torch.Tensor]:
    ckpt = dict(base)
    ckpt["ctx.norm_w"] = torch.ones((hidden_size,), dtype=torch.bfloat16)
    ckpt["ctx.fc1_w"] = torch.zeros((ctx_r, hidden_size), dtype=torch.bfloat16)
    ckpt["ctx.fc1_b"] = torch.zeros((ctx_r,), dtype=torch.bfloat16)
    ckpt["ctx.fc2_w"] = torch.zeros((d_model, ctx_r), dtype=torch.bfloat16)
    ckpt["ctx.fc2_b"] = torch.zeros((d_model,), dtype=torch.bfloat16)
    ckpt["ctx.meta"] = torch.tensor([float(ctx_mode)], dtype=torch.float32)
    if include_h0_gate:
        ckpt["ctx.h0_gate"] = torch.zeros((d_model,), dtype=torch.bfloat16)
    if include_h0_null:
        ckpt["ctx.h0_null"] = torch.zeros((d_model,), dtype=torch.bfloat16)
    if include_embed_ctx:
        embed_r = int(ckpt["embed_L0.fc1_w"].shape[0])
        ckpt["embed_L0.fc1_ctx_w"] = torch.zeros((embed_r, hidden_size), dtype=torch.bfloat16)
        ckpt["embed_L0.meta"] = torch.tensor([1.0, 2.0, 0.0, 2.0, 0.25], dtype=torch.float32)
    return ckpt


def _make_mock_runtime(
    cfg: TieredMoeConfig,
    tmp_path: Path,
    *,
    has_ctx: bool,
    ctx_mode: int = 0,
    has_h0_null: bool = False,
    has_embed_ctx: bool = False,
) -> TieredMoeRuntime:
    """Build a realistic CPU-only TieredMoeRuntime stub with distinct 22-tensor state and 6-tensor pred_scratch."""
    rt = object.__new__(TieredMoeRuntime)
    rt.config = cfg
    rt.k_dma = 2
    rt.k_nvme = 4
    rt.cache_dir = str(tmp_path)
    rt.state_tensors = [torch.zeros(1) for _ in range(22)]
    rt.dir_meta = rt.state_tensors[2]
    rt._state_reads = [t for idx, t in enumerate(rt.state_tensors) if idx != 2]
    rt.pred_scratch = [torch.zeros(1) for _ in range(6)]
    rt.feat_scratch = rt.pred_scratch[0]
    rt._pred_reads = rt.pred_scratch[1:]
    rt.shadow_shared_weights = [torch.zeros(1) for _ in range(44)]
    rt.shadow_ctx_weights = [torch.zeros(1) for _ in range(5)] + [None, torch.zeros(1) if has_h0_null else None]
    rt.has_ctx_predictor = has_ctx
    rt.ctx_mode = ctx_mode
    rt.has_ctx_h0_null = has_h0_null
    rt.embed_pred_weights = {0: (torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1))}
    rt.embed_pred_ctx_weights = {0: torch.zeros(1) if has_embed_ctx else None}
    rt.embed_pred_meta = {0: (1.0, 0.0, 0.0, 0, 0, 0.5 if has_embed_ctx else 0.0)}
    rt.router_weights = tuple(torch.zeros((cfg.num_experts, cfg.hidden_size), dtype=torch.bfloat16) for _ in range(cfg.num_layers))
    rt.pred_router_weights = rt.router_weights
    rt.router_biases = (None,) * cfg.num_layers
    rt.is_trellis_p8 = False
    rt.atoms_per_expert = 0
    rt.atom_bytes = 0
    rt.sfb_bytes = 0
    rt.direct_pool_nvfp4 = False
    rt.slab_bytes = 0
    rt.vram_slot_byte_off = None
    rt.ram_slot_byte_off = None
    rt.expert_rate_all = None
    rt.rate_bytes = None
    rt.num_rates = 1
    return rt


def test_validate_offload_checkpoint_shadow_ctx_all_or_nothing_and_shapes():
    v1 = _build_synthetic_shadow_recur_ckpt()
    assert len(SHADOW_SHARED_KEYS) == 44
    assert len(SHADOW_CTX_KEYS) == 5
    assert SHADOW_CTX_OPTIONAL_KEYS == ("ctx.h0_gate", "ctx.h0_null", "ctx.meta")

    assert validate_offload_checkpoint(
        v1, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
    ) == {"d_model": 16, "e_dim": 8, "d_attn": 256, "max_embed_r": 16}

    for mode in (0, 1, 2):
        v2 = _with_shadow_ctx_keys(
            v1,
            ctx_mode=mode,
            include_h0_gate=(mode == 2),
            include_h0_null=(mode == 1),
            include_embed_ctx=True,
        )
        info = validate_offload_checkpoint(
            v2, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )
        assert info == {"d_model": 16, "e_dim": 8, "d_attn": 256, "max_embed_r": 16}

    for drop_key in SHADOW_CTX_KEYS:
        partial = _with_shadow_ctx_keys(v1)
        del partial[drop_key]
        with pytest.raises(ValueError, match="partial draft-context tensors"):
            validate_offload_checkpoint(
                partial, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
            )

    only_meta = dict(v1)
    only_meta["ctx.meta"] = torch.tensor([0.0], dtype=torch.float32)
    with pytest.raises(ValueError, match="partial draft-context tensors"):
        validate_offload_checkpoint(
            only_meta, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    bad_norm = _with_shadow_ctx_keys(v1)
    bad_norm["ctx.norm_w"] = torch.ones((16,), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="ctx.norm_w"):
        validate_offload_checkpoint(
            bad_norm, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    bad_rank = _with_shadow_ctx_keys(v1, ctx_r=12)
    with pytest.raises(ValueError, match="ctx.fc1_w"):
        validate_offload_checkpoint(
            bad_rank, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    bad_fc2 = _with_shadow_ctx_keys(v1)
    bad_fc2["ctx.fc2_w"] = torch.zeros((8, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="ctx.fc2_w"):
        validate_offload_checkpoint(
            bad_fc2, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    bad_gate = _with_shadow_ctx_keys(v1, include_h0_gate=True)
    bad_gate["ctx.h0_gate"] = torch.zeros((8,), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="ctx.h0_gate"):
        validate_offload_checkpoint(
            bad_gate, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    bad_null_dtype = _with_shadow_ctx_keys(v1, include_h0_null=True)
    bad_null_dtype["ctx.h0_null"] = torch.zeros((16,), dtype=torch.int32)
    with pytest.raises(ValueError, match="ctx.h0_null.*floating-point"):
        validate_offload_checkpoint(
            bad_null_dtype, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    bad_mode = _with_shadow_ctx_keys(v1, ctx_mode=3)
    with pytest.raises(ValueError, match="ctx_mode must be 0, 1, or 2"):
        validate_offload_checkpoint(
            bad_mode, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )

    bad_embed_ctx = _with_shadow_ctx_keys(v1, include_embed_ctx=True)
    bad_embed_ctx["embed_L0.fc1_ctx_w"] = torch.zeros((16, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="embed_L0.fc1_ctx_w"):
        validate_offload_checkpoint(
            bad_embed_ctx, num_layers=5, num_experts=8, hidden_size=32, require_shadow_recur=True,
        )


def test_default_predictor_revisions_preserves_existing_model_identities():
    assert default_predictor_revision("glm53") == DEFAULT_PREDICTOR_REVISION
    assert default_predictor_revision("qwen38") == DEFAULT_PREDICTOR_REVISION
    assert default_predictor_revision("deepseek41") == DEFAULT_PREDICTOR_REVISION
    assert default_predictor_revision("deepseek41-trellismx-2.35bpw") == (
        DEFAULT_PREDICTOR_REVISIONS["deepseek41-trellismx-2.35bpw"]
    )
    assert default_predictor_revision("deepseek41-trellismx-2.35bpw") != DEFAULT_PREDICTOR_REVISION

    std_params = TieredMoeOffloadParameters(enabled=True, default_predictor_model="deepseek41")
    tmx_params = TieredMoeOffloadParameters(enabled=True, default_predictor_model="deepseek41-trellismx-2.35bpw")
    assert TieredMoeAttachment.identity_fields_for(std_params)["tiered_moe_weights"].startswith(
        f"{DEFAULT_PREDICTOR_REPOSITORY}@{DEFAULT_PREDICTOR_REVISION}:"
    )
    assert TieredMoeAttachment.identity_fields_for(tmx_params)["tiered_moe_weights"].startswith(
        f"{DEFAULT_PREDICTOR_REPOSITORY}@{DEFAULT_PREDICTOR_REVISIONS['deepseek41-trellismx-2.35bpw']}:"
    )


def test_resolve_parameters_and_configure_honor_explicit_trellismx_model_tag(tmp_path, monkeypatch):
    """Explicit non-default model_tag (TrellisMX) must never be shadowed by RECIPE default_predictor_model='deepseek41'."""
    import huggingface_hub
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
    from hyperflare_recipes.recipes.deepseek41.trellismx import TRELLISMX_PREDICTOR_MODEL_TAG

    downloads: list[dict[str, object]] = []

    def _fake_download(*, repo_id, filename, revision, cache_dir):
        downloads.append({
            "repo_id": repo_id,
            "filename": filename,
            "revision": revision,
            "cache_dir": cache_dir,
        })
        out = Path(cache_dir) / filename.replace("/", "_")
        out.write_bytes(b"")
        return str(out)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)

    base_offload = dataclasses.replace(RECIPE.parameters.tiered_moe_offload, enabled=True)
    assert base_offload.default_predictor_model == "deepseek41"

    resolved = TieredMoeAttachment.resolve_parameters(
        base_offload,
        model_tag=TRELLISMX_PREDICTOR_MODEL_TAG,
        hub_cache=tmp_path,
    )
    tmx_rev = DEFAULT_PREDICTOR_REVISIONS[TRELLISMX_PREDICTOR_MODEL_TAG]
    assert tmx_rev == "b09964561d8f5cfdf5667c5bdd09733faa5db0c6"
    assert resolved.predictor_mode == "learned"
    assert resolved.default_predictor_model == TRELLISMX_PREDICTOR_MODEL_TAG
    assert downloads == [{
        "repo_id": DEFAULT_PREDICTOR_REPOSITORY,
        "filename": f"{TRELLISMX_PREDICTOR_MODEL_TAG}/model.safetensors",
        "revision": tmx_rev,
        "cache_dir": str(tmp_path),
    }]

    # identity_fields_for with explicit model_tag also selects TrellisMX revision before weights resolution.
    id_fields = TieredMoeAttachment.identity_fields_for(base_offload, model_tag=TRELLISMX_PREDICTOR_MODEL_TAG)
    assert id_fields["tiered_moe_weights"] == (
        f"{DEFAULT_PREDICTOR_REPOSITORY}@{tmx_rev}:{TRELLISMX_PREDICTOR_MODEL_TAG}/model.safetensors"
    )

    # configure() directly on base_offload with explicit model_tag also downloads TrellisMX predictor, not deepseek41.
    downloads.clear()
    att = TieredMoeAttachment.configure(
        base_offload,
        model_tag=TRELLISMX_PREDICTOR_MODEL_TAG,
        num_layers=2,
        num_experts=8,
        hidden_size=64,
        intermediate_size=32,
        top_k=2,
        kernel_cache=tmp_path,
        hub_cache=tmp_path,
    )
    try:
        assert downloads == [{
            "repo_id": DEFAULT_PREDICTOR_REPOSITORY,
            "filename": f"{TRELLISMX_PREDICTOR_MODEL_TAG}/model.safetensors",
            "revision": tmx_rev,
            "cache_dir": str(tmp_path),
        }]
        assert att.config is not None and att.config.model_tag == TRELLISMX_PREDICTOR_MODEL_TAG
    finally:
        att.close()


def test_runtime_step_shadow_params_and_prepare_step_context(tmp_path, monkeypatch):
    import hyperflare_recipes.components.tiered_moe.runtime as rt_mod

    cfg = TieredMoeConfig(
        num_layers=5,
        num_experts=8,
        hidden_size=32,
        intermediate_size=16,
        top_k=2,
        extents_dir=tmp_path / "ext",
        predictor_mode="learned",
        predictor_weights_path=tmp_path / "dummy.safetensors",
        max_decode_tokens=16,
    )

    rt_v1 = _make_mock_runtime(cfg, tmp_path, has_ctx=False)
    assert rt_v1.uses_draft_ctx is False
    assert rt_v1.step_shadow_params(False) == (0, 0, 0, 0)
    assert rt_v1.step_shadow_params(True) == (0, 0, 0, 0)

    rt_m0 = _make_mock_runtime(cfg, tmp_path, has_ctx=True, ctx_mode=0)
    assert rt_m0.uses_draft_ctx is True
    assert rt_m0.step_shadow_params(True) == (1, 0, 0, 0)
    assert rt_m0.step_shadow_params(False) == (1, 1, 0, 0)

    rt_m1_null = _make_mock_runtime(cfg, tmp_path, has_ctx=True, ctx_mode=1, has_h0_null=True)
    assert rt_m1_null.step_shadow_params(True) == (1, 0, 1, 0)
    assert rt_m1_null.step_shadow_params(False) == (1, 1, 1, 0)

    rt_m1_nonull = _make_mock_runtime(cfg, tmp_path, has_ctx=True, ctx_mode=1, has_h0_null=False)
    assert rt_m1_nonull.step_shadow_params(True) == (1, 0, 1, 0)
    assert rt_m1_nonull.step_shadow_params(False) == (1, 1, 0, 0)

    rt_m2 = _make_mock_runtime(cfg, tmp_path, has_ctx=True, ctx_mode=2, has_embed_ctx=True)
    assert rt_m2.step_shadow_params(True) == (1, 0, 0, 1)
    assert rt_m2.step_shadow_params(False) == (1, 1, 0, 0)

    surv_calls: list[tuple] = []
    init_calls: list[tuple] = []
    embed_calls: list[tuple] = []
    monkeypatch.setattr(rt_mod, "_op_set_tok_surv", lambda *args: surv_calls.append(args))
    monkeypatch.setattr(rt_mod, "_op_shadow_init_ctx", lambda *args: init_calls.append(args))
    monkeypatch.setattr(rt_mod, "_op_embed_prefetch", lambda *args: embed_calls.append(args))

    emb = torch.zeros((4, 32), dtype=torch.bfloat16)
    ctx = torch.ones((4, 32), dtype=torch.bfloat16)
    nv = torch.tensor([4], dtype=torch.int32)

    # Mid-batch decode (8 < T <= max_decode_tokens=16) clears stale step_tok_surv without running ctx/embed.
    rt_m2.prepare_step_context(
        torch.zeros((12, 32), dtype=torch.bfloat16),
        torch.tensor([12], dtype=torch.int32),
        draft_ctx=torch.zeros((12, 32), dtype=torch.bfloat16),
    )
    assert len(surv_calls) == 1
    assert surv_calls[0][3] is None and surv_calls[0][4] is None
    assert init_calls == [] and embed_calls == []

    # True prefill (> max_decode_tokens) skips surv/init_ctx/embed_prefetch completely.
    surv_calls.clear()
    rt_m2.prepare_step_context(
        torch.zeros((20, 32), dtype=torch.bfloat16),
        torch.tensor([20], dtype=torch.int32),
    )
    assert surv_calls == [] and init_calls == [] and embed_calls == []

    # Decode/verify with draft_ctx invokes set_tok_surv, shadow_init_ctx, and embed_prefetch with ctx + gamma_ctx.
    rt_m2.prepare_step_context(emb, nv, draft_ctx=ctx)
    assert len(surv_calls) == 1
    assert len(init_calls) == 1
    assert init_calls[0][4] is ctx
    assert init_calls[0][9] == 2
    assert init_calls[0][10] == 4
    assert len(embed_calls) == 1
    assert embed_calls[0][27] is ctx
    assert embed_calls[0][28] is rt_m2.embed_pred_ctx_weights[0]
    assert embed_calls[0][29] == 0.5

    # v1 runtime never calls init_ctx and omits ctx/gamma_ctx tail even if draft_ctx is supplied.
    init_calls.clear()
    embed_calls.clear()
    rt_v1.prepare_step_context(emb, nv, draft_ctx=ctx)
    assert init_calls == []
    assert len(embed_calls) == 1
    assert len(embed_calls[0]) == 27
    assert embed_calls[0][24:27] == (0, 0, 0)

    assert hasattr(torch.ops.flare, "tiered_moe_set_tok_surv")
    assert hasattr(torch.ops.flare, "tiered_moe_shadow_init_ctx")
    assert hasattr(torch.ops.flare, "tiered_moe_wait_and_bind_p8")
    assert hasattr(torch.ops.flare, "tiered_moe_fork_predict_shadow_recur_handle")
    assert hasattr(torch.ops.flare, "tiered_moe_embed_prefetch")


@pytest.mark.parametrize("logit_offset", [0, 1])
def test_gather_packed_draft_ctx_ragged_dspark_and_dflash2(logit_offset: int):
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.parallel_draft import gather_packed_draft_ctx

    batch, block, width, hidden, cap = 2, 5, 5, 8, 8
    hh = torch.zeros((batch, block, hidden), dtype=torch.bfloat16)
    for r in range(batch):
        for c in range(block):
            hh[r, c] = float(r * 100 + c + 1)

    starts = torch.tensor([10, 20], dtype=torch.int64)
    limits = torch.tensor([3, 2], dtype=torch.int32)
    state_rows = torch.tensor([0, 1], dtype=torch.int64)
    pages = torch.zeros((batch, 2), dtype=torch.int32)
    candidates = torch.arange(batch * width, dtype=torch.int64).view(batch, width)
    live_rows = torch.tensor([2], dtype=torch.int32)

    meta = Metadata.pack(
        starts, limits, state_rows, pages, candidates, live_rows,
        token_capacity=cap, sample_count=batch * width, max_query_tokens=width,
    )
    packed = gather_packed_draft_ctx({"head_hidden": hh}, meta, batch=batch, logit_offset=logit_offset)
    assert packed is not None
    assert packed.shape == (cap, hidden)
    assert packed.dtype == torch.bfloat16

    expected = torch.zeros((cap, hidden), dtype=torch.bfloat16)
    for row_idx, (req_idx, col_idx) in enumerate(((0, 0), (0, 1), (0, 2), (1, 0), (1, 1))):
        src_col = max(0, min(block - 1, col_idx - 1 + logit_offset))
        expected[row_idx] = hh[req_idx, src_col]
    assert torch.equal(packed, expected)
    assert torch.all(meta.positions[5:] == -1)
    assert torch.all(packed[5:] == 0)

    meta_inactive = Metadata.pack(
        starts, torch.tensor([0, 2], dtype=torch.int32), state_rows, pages, candidates,
        torch.tensor([1], dtype=torch.int32),
        token_capacity=cap, sample_count=batch * width, max_query_tokens=width,
    )
    packed_inact = gather_packed_draft_ctx({"head_hidden": hh}, meta_inactive, batch=batch, logit_offset=logit_offset)
    assert packed_inact is not None
    expected_inact = torch.zeros((cap, hidden), dtype=torch.bfloat16)
    for row_idx, col_idx in enumerate((0, 1)):
        src_col = max(0, min(block - 1, col_idx - 1 + logit_offset))
        expected_inact[row_idx] = hh[1, src_col]
    assert torch.equal(packed_inact, expected_inact)

    # Malformed 2D head_hidden not divisible by batch must return None rather than raising in .view().
    bad_2d = torch.zeros((batch * block + 1, hidden), dtype=torch.bfloat16)
    assert gather_packed_draft_ctx({"head_hidden": bad_2d}, meta, batch=batch, logit_offset=logit_offset) is None


def test_parallel_draft_verify_forwards_draft_ctx_only_when_decoder_accepts(monkeypatch):
    from hyperflare_recipes.components import parallel_draft

    batch, width, block, hidden, vocab, cap = 2, 4, 4, 8, 6, 6

    def _run_verify(decoder_obj):
        rnd = object.__new__(parallel_draft.PreparedParallelDraftRound)
        rnd.batch = batch
        rnd.width = width
        rnd.target_token_capacity = cap
        rnd.vocabulary_parallel = False
        rnd.use_compact_target_logits = False
        rnd.decoder = decoder_obj
        rnd.context = None
        rnd.owner = SimpleNamespace(
            logit_offset=0,
            inputs=SimpleNamespace(
                row_slot_ids=torch.tensor([0, 1], dtype=torch.int32),
                query_lengths=torch.tensor([3, 2], dtype=torch.int32),
                request_state_rows=torch.tensor([[0], [1]], dtype=torch.int64),
                page_tables=torch.zeros((2, 2), dtype=torch.int32),
                live_rows=torch.tensor([2], dtype=torch.int32),
            ),
            requests=SimpleNamespace(capacity=2),
            pool=SimpleNamespace(last_hidden=torch.zeros((2, hidden), dtype=torch.bfloat16)),
            weights=SimpleNamespace(config=SimpleNamespace(text={"hidden_size": hidden})),
            completion=None,
        )
        target_op = SimpleNamespace(
            layout={"probabilities": ((batch, width, vocab), torch.float32), "valid": ((batch, width), torch.bool)},
            run=lambda scratch, logits, **kw: (scratch["probabilities"].fill_(1.0 / vocab), scratch["valid"].fill_(True)),
        )
        verify_op = SimpleNamespace(
            layout={},
            run=lambda scratch, *a, **kw: SimpleNamespace(valid=torch.ones((batch, width), dtype=torch.bool)),
        )
        def commit_op(logits, **kw):
            return SimpleNamespace(emitted_count=torch.ones(batch, dtype=torch.int64))
        rnd.operations = (target_op, (), verify_op, commit_op)

        hh = torch.arange(batch * block * hidden, dtype=torch.bfloat16).view(batch, block, hidden)
        proposal = parallel_draft.DraftProposalState(
            before=torch.tensor([5, 9], dtype=torch.int64),
            active=torch.tensor([True, True]),
            candidates=torch.zeros((batch, width), dtype=torch.int64),
            drafts=torch.zeros((batch, width - 1), dtype=torch.int64),
            valid=torch.ones((batch, width - 1), dtype=torch.bool),
            base_offset=torch.zeros(batch, dtype=torch.int64),
            metadata=None,
            features={"head_hidden": hh},
        )
        monkeypatch.setattr(parallel_draft, "save_hidden", lambda *a, **kw: None)
        rnd.verify(probabilities=torch.full((batch, width - 1, vocab), 1.0 / vocab), proposal=proposal)

    seen_ctx = {}

    class _CtxDecoder:
        accepts_draft_ctx = True

        def __call__(self, metadata, *, draft_ctx=None):
            seen_ctx["draft_ctx"] = draft_ctx
            seen_ctx["metadata"] = metadata
            return (
                torch.zeros((batch * width, hidden), dtype=torch.bfloat16),
                torch.zeros((batch * width, vocab), dtype=torch.float32),
                None,
                None,
            )

        def commit(self, counts, records, metadata):
            pass

    _run_verify(_CtxDecoder())
    assert seen_ctx["draft_ctx"] is not None
    assert seen_ctx["draft_ctx"].shape == (cap, hidden)
    assert torch.all(seen_ctx["draft_ctx"][5:] == 0)

    called_legacy = []

    class _LegacyDecoder:
        def __call__(self, metadata):
            called_legacy.append(metadata)
            return (
                torch.zeros((batch * width, hidden), dtype=torch.bfloat16),
                torch.zeros((batch * width, vocab), dtype=torch.float32),
                None,
                None,
            )

        def commit(self, counts, records, metadata):
            pass

    _run_verify(_LegacyDecoder())
    assert len(called_legacy) == 1


def test_dflash2_prepared_draft_call_returns_head_hidden_features():
    from hyperflare_recipes.components.dflash2 import PreparedDraft

    batch, block_size, hidden_size, vocab = 2, 4, 16, 32
    draft = object.__new__(PreparedDraft)
    draft.block_size = block_size
    draft.hidden_size = hidden_size

    hidden = torch.arange(batch * block_size * hidden_size, dtype=torch.bfloat16).view(batch * block_size, hidden_size)
    logits = torch.zeros((batch * block_size, vocab), dtype=torch.float32)
    sel_feats = torch.ones((batch, block_size, 8), dtype=torch.bfloat16)
    draft.forward = lambda metadata: (hidden, logits, sel_feats)

    result = draft(metadata=SimpleNamespace())
    assert len(result) == 3
    out_logits, out_sel, features = result
    assert out_logits is logits
    assert out_sel is sel_feats
    assert isinstance(features, dict) and "head_hidden" in features
    assert features["head_hidden"].shape == (batch, block_size, hidden_size)
    assert torch.equal(features["head_hidden"], hidden.view(batch, block_size, hidden_size))


def test_prepare_step_context_skip_embed_prefetch_preserves_shadow_init_ctx(tmp_path, monkeypatch):
    import hyperflare_recipes.components.tiered_moe.runtime as rt_mod

    cfg = TieredMoeConfig(
        num_layers=5,
        num_experts=8,
        hidden_size=32,
        intermediate_size=16,
        top_k=2,
        extents_dir=tmp_path / "ext",
        predictor_mode="learned",
        predictor_weights_path=tmp_path / "dummy.safetensors",
    )

    surv_calls: list[tuple] = []
    init_calls: list[tuple] = []
    embed_calls: list[tuple] = []
    monkeypatch.setattr(rt_mod, "_op_set_tok_surv", lambda *args: surv_calls.append(args))
    monkeypatch.setattr(rt_mod, "_op_shadow_init_ctx", lambda *args: init_calls.append(args))
    monkeypatch.setattr(rt_mod, "_op_embed_prefetch", lambda *args: embed_calls.append(args))

    emb = torch.zeros((4, 32), dtype=torch.bfloat16)
    ctx = torch.ones((4, 32), dtype=torch.bfloat16)
    nv = torch.tensor([4], dtype=torch.int32)

    rt_v2 = _make_mock_runtime(cfg, tmp_path, has_ctx=True, ctx_mode=2, has_embed_ctx=True)
    assert rt_v2.supports_early_embed_prefetch is True
    rt_v2.prepare_step_context(emb, nv, draft_ctx=ctx, skip_embed_prefetch=True)
    assert len(init_calls) == 1
    assert init_calls[0][4] is ctx
    assert init_calls[0][9] == 2
    assert init_calls[0][10] == 4
    assert embed_calls == []

    init_calls.clear()
    rt_m1 = _make_mock_runtime(cfg, tmp_path, has_ctx=True, ctx_mode=1, has_h0_null=True, has_embed_ctx=False)
    assert rt_m1.supports_early_embed_prefetch is True
    rt_m1.prepare_step_context(emb, nv, draft_ctx=None, skip_embed_prefetch=True)
    assert len(init_calls) == 1
    assert init_calls[0][4] is None
    assert init_calls[0][9] == 1
    assert embed_calls == []

    emb_w = torch.arange(10 * 32, dtype=torch.bfloat16).view(10, 32)
    tok_ids = torch.tensor([[-1, 2, 5, 99]], dtype=torch.int64)
    assert rt_v2.prefetch_early_from_tokens(tok_ids, emb_w, draft_ctx=ctx, spec_width=4) is True
    assert len(embed_calls) == 1
    assert embed_calls[0][5] is None
    assert embed_calls[0][15] == 4
    assert torch.equal(embed_calls[0][4], emb_w[torch.tensor([0, 2, 5, 9], dtype=torch.int64)])
    assert torch.equal(embed_calls[0][27], ctx)

    embed_calls.clear()
    assert rt_v2.prefetch_early_from_tokens(
        torch.zeros((3, 3), dtype=torch.int64),
        emb_w,
        draft_ctx=torch.zeros((9, 32), dtype=torch.bfloat16),
        spec_width=3,
    ) is False
    assert rt_v2.prefetch_early_from_tokens(
        tok_ids,
        emb_w,
        draft_ctx=torch.zeros((4, 16), dtype=torch.bfloat16),
        spec_width=4,
    ) is False
    rt_v1 = _make_mock_runtime(cfg, tmp_path, has_ctx=False, has_embed_ctx=False)
    assert rt_v1.supports_early_embed_prefetch is False
    assert rt_v1.prefetch_early_from_tokens(tok_ids, emb_w, draft_ctx=ctx, spec_width=4) is False
    rt_no_embed = _make_mock_runtime(cfg, tmp_path, has_ctx=True, has_embed_ctx=False)
    rt_no_embed.embed_pred_weights = {}
    assert rt_no_embed.supports_early_embed_prefetch is False
    assert rt_no_embed.prefetch_early_from_tokens(tok_ids, emb_w, draft_ctx=ctx, spec_width=4) is False
    assert embed_calls == []


def test_decoder_early_prefetch_and_skip_embed_prefetch_wiring():
    import inspect
    from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoder as DS41Decoder

    sig = inspect.signature(DS41Decoder.__call__)
    assert "skip_embed_prefetch" in sig.parameters
    assert sig.parameters["skip_embed_prefetch"].default is False

    emb_w = torch.randn((16, 32), dtype=torch.bfloat16)
    toks = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64)
    ctx = torch.randn((4, 32), dtype=torch.bfloat16)
    seen_rt: list[tuple] = []

    class _FakeRuntime:
        def __init__(self, *, v2: bool, mode: str = "learned"):
            self.uses_draft_ctx = v2
            self.supports_early_embed_prefetch = v2
            self.config = SimpleNamespace(predictor_mode=mode)

        def prefetch_early_from_tokens(self, token_ids, embedding_weight, *, draft_ctx, spec_width, draft_surv=None):
            seen_rt.append((token_ids, embedding_weight, draft_ctx, spec_width, draft_surv))
            return self.supports_early_embed_prefetch

    ds_dec = object.__new__(DS41Decoder)
    ds_dec._offload_runtime = _FakeRuntime(v2=True, mode="learned")
    ds_dec.mode = "verify"
    ds_dec.weights = SimpleNamespace(embedding=emb_w)
    assert ds_dec.accepts_draft_ctx is True
    assert ds_dec.accepts_draft_surv is True
    assert ds_dec.supports_early_embed_prefetch is True
    assert ds_dec.prefetch_early_from_draft(toks, ctx, spec_width=4) is True
    assert len(seen_rt) == 1 and seen_rt[0][1] is emb_w and seen_rt[0][3] == 4

    ds_dec._offload_runtime = _FakeRuntime(v2=True, mode="none")
    assert ds_dec.accepts_draft_surv is False

    ds_dec._offload_runtime = _FakeRuntime(v2=True, mode="learned")
    ds_dec.mode = "prefill"
    assert ds_dec.accepts_draft_surv is False
    assert ds_dec.supports_early_embed_prefetch is False
    assert ds_dec.prefetch_early_from_draft(toks, ctx, spec_width=4) is False


@pytest.mark.parametrize(
    ("logit_offset", "batch", "width", "block"),
    [
        (0, 1, 8, 7),
        (0, 2, 4, 4),
        (0, 1, 6, 4),
        (0, 2, 4, 3),
        (1, 1, 8, 8),
        (1, 2, 4, 4),
        (1, 1, 6, 4),
    ],
)
def test_align_proposal_draft_ctx_matches_gather_packed_draft_ctx(
    logit_offset: int,
    batch: int,
    width: int,
    block: int,
):
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.parallel_draft import (
        align_proposal_draft_ctx,
        gather_packed_draft_ctx,
    )

    hidden = 8
    hh = torch.zeros((batch, block, hidden), dtype=torch.bfloat16)
    for r in range(batch):
        for c in range(block):
            hh[r, c] = float(r * 100 + c + 1)

    aligned = align_proposal_draft_ctx(
        {"head_hidden": hh},
        batch=batch,
        width=width,
        logit_offset=logit_offset,
    )
    assert aligned is not None
    assert aligned.shape == (batch * width, hidden)
    assert aligned.is_contiguous()

    if logit_offset == 0:
        for r in range(batch):
            assert torch.equal(aligned[r * width + 0], hh[r, 0])
            for k in range(1, width):
                assert torch.equal(aligned[r * width + k], hh[r, min(k - 1, block - 1)])

    starts = torch.arange(batch, dtype=torch.int64) * 10 + 5
    limits = torch.full((batch,), width, dtype=torch.int32)
    state_rows = torch.arange(batch, dtype=torch.int64)
    pages = torch.zeros((batch, 2), dtype=torch.int32)
    candidates = torch.arange(batch * width, dtype=torch.int64).view(batch, width)
    live_rows = torch.tensor([batch], dtype=torch.int32)
    meta = Metadata.pack(
        starts, limits, state_rows, pages, candidates, live_rows,
        token_capacity=batch * width, sample_count=batch * width, max_query_tokens=width,
    )
    gathered = gather_packed_draft_ctx(
        {"head_hidden": hh},
        meta,
        batch=batch,
        logit_offset=logit_offset,
    )
    assert gathered is not None
    assert torch.equal(aligned, gathered)

    aligned_2d = align_proposal_draft_ctx(
        {"head_hidden": hh.reshape(batch * block, hidden)},
        batch=batch,
        width=width,
        logit_offset=logit_offset,
    )
    assert aligned_2d is not None
    assert torch.equal(aligned_2d, aligned)

    if batch >= 2:
        active = torch.tensor([True] + [False] * (batch - 1), dtype=torch.bool)
        aligned_masked = align_proposal_draft_ctx(
            {"head_hidden": hh},
            batch=batch,
            width=width,
            logit_offset=logit_offset,
            active=active,
        )
        assert aligned_masked is not None
        assert torch.equal(aligned_masked[:width], aligned[:width])
        assert torch.all(aligned_masked[width:] == 0)


def test_parallel_draft_propose_early_embed_prefetch_overlap_and_guards(tmp_path, monkeypatch):
    from hyperflare_recipes.components import parallel_draft
    import hyperflare_recipes.components.tiered_moe.runtime as rt_mod
    import hyperflare_recipes.components.sm103_inkling2_seams_kernel as seams_mod

    monkeypatch.setattr(seams_mod, "loaded_if_ready", lambda device: None)
    monkeypatch.setattr(parallel_draft, "save_hidden", lambda *a, **kw: None)

    hidden, vocab = 8, 6

    def _make_round(
        *,
        batch: int,
        width: int,
        block: int,
        decoder_obj,
        proposal_only: bool = False,
        weights_obj=None,
        include_head_hidden: bool = True,
        logit_offset: int = 0,
    ):
        rnd = object.__new__(parallel_draft.PreparedParallelDraftRound)
        rnd.batch = batch
        rnd.width = width
        rnd.generate_proposals = True
        rnd.proposal_only = proposal_only
        rnd.target_token_capacity = batch * width
        rnd.vocabulary_parallel = False
        rnd.use_compact_target_logits = False
        rnd.distribution_confidence = False
        rnd.decoder = decoder_obj
        rnd.context = None
        rnd.selector = None
        rnd.shortlisted_selector = None
        rnd.markov = None
        rnd.recurrent = None
        rnd.proposal_block = None
        rnd.validator = SimpleNamespace(
            validate=lambda: (None, None),
            begin=lambda val, present=None: SimpleNamespace(
                lengths=torch.full((batch,), width, dtype=torch.int32),
            ),
        )
        rnd.validation = lambda x: x

        hh = torch.arange(batch * block * hidden, dtype=torch.bfloat16).view(batch, block, hidden)
        draft_features = {"head_hidden": hh} if include_head_hidden else {}

        def _fake_draft(draft_meta):
            logits = torch.zeros((batch, block, vocab), dtype=torch.float32)
            return logits, None, draft_features

        rnd.draft = None if width == 1 else _fake_draft

        def _full_proposal_run(base, markov_token, drafts, probabilities, valid, seed, base_offset):
            for r in range(batch):
                for k in range(width - 1):
                    drafts[r, k] = (r + 1) * 10 + k + 1
            valid.fill_(True)
            probabilities.fill_(1.0 / vocab)

        rnd.full_proposal = None if width == 1 else SimpleNamespace(run=_full_proposal_run)

        target_op = SimpleNamespace(
            layout={"probabilities": ((batch, width, vocab), torch.float32), "valid": ((batch, width), torch.bool)},
            run=lambda scratch, logits, **kw: (scratch["probabilities"].fill_(1.0 / vocab), scratch["valid"].fill_(True)),
        )
        verify_op = SimpleNamespace(
            layout={},
            run=lambda scratch, *a, **kw: SimpleNamespace(valid=torch.ones((batch, width), dtype=torch.bool)),
        )
        def commit_op(logits, **kw):
            return SimpleNamespace(emitted_count=torch.ones(batch, dtype=torch.int64))
        rnd.operations = (target_op, (), verify_op, commit_op)

        pending = torch.arange(1, batch + 1, dtype=torch.int64)
        base_weights = (
            weights_obj
            if weights_obj is not None
            else SimpleNamespace(
                config=SimpleNamespace(
                    text={"hidden_size": hidden},
                    draft=SimpleNamespace(noise_token=0),
                ),
                shard=SimpleNamespace(world_size=1),
            )
        )
        rnd.owner = SimpleNamespace(
            logit_offset=logit_offset,
            block_size=block,
            weights=base_weights,
            inputs=SimpleNamespace(
                row_slot_ids=torch.arange(batch, dtype=torch.int32),
                row_generations=torch.zeros(batch, dtype=torch.int64),
                query_lengths=torch.full((batch,), width, dtype=torch.int32),
                request_state_rows=torch.arange(batch, dtype=torch.int64)[:, None],
                page_tables=torch.zeros((batch, 2), dtype=torch.int32),
                live_rows=torch.tensor([batch], dtype=torch.int32),
            ),
            requests=SimpleNamespace(
                capacity=max(batch, 2),
                histogram=torch.zeros(1),
                consumed_tokens=torch.full((max(batch, 2),), 5, dtype=torch.int64),
                pending_token=torch.cat((pending, torch.zeros(max(batch, 2) - batch, dtype=torch.int64))),
                generation=torch.zeros(max(batch, 2), dtype=torch.int64),
                seed=torch.zeros(max(batch, 2), dtype=torch.int64),
            ),
            generation=torch.zeros(max(batch, 2), dtype=torch.int64),
            offset=torch.zeros(max(batch, 2), dtype=torch.int64),
            pool=SimpleNamespace(last_hidden=torch.zeros((max(batch, 2), hidden), dtype=torch.bfloat16)),
            completion=None,
        )
        return rnd, hh

    early_calls: list[tuple] = []
    verify_calls: list[dict] = []

    class _V2Decoder:
        accepts_draft_ctx = True
        supports_early_embed_prefetch = True

        def prefetch_early_from_draft(self, token_ids, draft_ctx, *, spec_width):
            early_calls.append((token_ids.clone(), draft_ctx.clone(), spec_width))
            return True

        def __call__(self, metadata, *, draft_ctx=None, skip_embed_prefetch=False):
            verify_calls.append({"draft_ctx": draft_ctx, "skip_embed_prefetch": skip_embed_prefetch})
            t = int(metadata.positions.shape[0])
            return (
                torch.zeros((t, hidden), dtype=torch.bfloat16),
                torch.zeros((t, vocab), dtype=torch.float32),
                None,
                None,
            )

        def commit(self, counts, records, metadata):
            pass

    rnd_v2, hh_v2 = _make_round(batch=1, width=4, block=4, decoder_obj=_V2Decoder())
    probs = torch.zeros((1, 3, vocab), dtype=torch.float32)
    proposal = rnd_v2.propose(probabilities=probs)
    assert proposal.early_embed_prefetched is True
    assert len(early_calls) == 1
    tok_seen, ctx_seen, width_seen = early_calls[0]
    assert width_seen == 4
    assert torch.equal(tok_seen, torch.tensor([[1, 11, 12, 13]], dtype=torch.int64))
    expected_ctx = parallel_draft.align_proposal_draft_ctx({"head_hidden": hh_v2}, batch=1, width=4, logit_offset=0)
    assert torch.equal(ctx_seen, expected_ctx)

    rnd_v2.verify(probabilities=probs, proposal=proposal)
    assert len(verify_calls) == 1
    assert verify_calls[0]["draft_ctx"] is not None
    assert verify_calls[0]["skip_embed_prefetch"] is True

    # proposal_only=True packed speculative round with runtime bound to weights.
    op_surv_calls: list[tuple] = []
    op_embed_calls: list[tuple] = []
    monkeypatch.setattr(rt_mod, "_op_set_tok_surv", lambda *args: op_surv_calls.append(args))
    monkeypatch.setattr(rt_mod, "_op_embed_prefetch", lambda *args: op_embed_calls.append(args))

    cfg_packed = TieredMoeConfig(
        num_layers=2,
        num_experts=4,
        hidden_size=hidden,
        intermediate_size=8,
        top_k=2,
        extents_dir=tmp_path / "ext_packed",
        predictor_mode="learned",
        predictor_weights_path=tmp_path / "dummy.safetensors",
    )
    rt = _make_mock_runtime(cfg_packed, tmp_path, has_ctx=True, ctx_mode=2, has_embed_ctx=True)
    scales = _dummy_scales(layer=0)
    scales.bind_runtime(rt)
    emb_w = torch.arange(32 * hidden, dtype=torch.bfloat16).view(32, hidden)
    packed_weights = SimpleNamespace(
        config=SimpleNamespace(text={"hidden_size": hidden}, draft=SimpleNamespace(noise_token=0)),
        shard=SimpleNamespace(world_size=1),
        embedding=emb_w,
        layers=(SimpleNamespace(moe=SimpleNamespace(experts=scales)),),
    )

    src_round, hh_src = _make_round(
        batch=2, width=4, block=4, decoder_obj=None, proposal_only=True, weights_obj=packed_weights,
    )
    probs2 = torch.zeros((2, 3, vocab), dtype=torch.float32)
    packed_prop = src_round.propose(advance_rng=False, probabilities=probs2)
    assert packed_prop.early_embed_prefetched is True
    assert len(op_embed_calls) == 1
    assert op_embed_calls[0][5] is None
    assert op_embed_calls[0][15] == 4
    expected_packed_ctx = parallel_draft.align_proposal_draft_ctx(
        {"head_hidden": hh_src}, batch=2, width=4, logit_offset=0,
    )
    assert torch.equal(op_embed_calls[0][27], expected_packed_ctx)

    verify_calls.clear()
    tgt_round, _ = _make_round(batch=2, width=4, block=4, decoder_obj=_V2Decoder(), weights_obj=packed_weights)
    handed_off = dataclasses.replace(packed_prop, active=packed_prop.active & torch.tensor([True, True]))
    assert handed_off.early_embed_prefetched is True
    tgt_round.verify(probabilities=probs2, proposal=handed_off)
    assert len(verify_calls) == 1
    assert verify_calls[0]["skip_embed_prefetch"] is True

    early_calls.clear()
    verify_calls.clear()
    rnd_wide, _ = _make_round(batch=3, width=4, block=4, decoder_obj=_V2Decoder())
    probs_wide = torch.zeros((3, 3, vocab), dtype=torch.float32)
    prop_wide = rnd_wide.propose(probabilities=probs_wide)
    assert prop_wide.early_embed_prefetched is False
    assert early_calls == []
    rnd_wide.verify(probabilities=probs_wide, proposal=prop_wide)
    assert verify_calls[-1]["draft_ctx"] is not None
    assert verify_calls[-1]["skip_embed_prefetch"] is False


def test_align_and_gather_packed_draft_surv_ragged_batch():
    from hyperflare_recipes.components.parallel_draft import (
        align_proposal_draft_surv,
        gather_packed_draft_surv,
    )

    conf = torch.tensor([[0.9, 0.8, 0.2], [0.7, 0.1, 0.1]], dtype=torch.float32)
    ql = torch.tensor([3, 2], dtype=torch.int32)
    flat = align_proposal_draft_surv(conf, batch=2, width=4, query_lengths=ql)
    assert flat is not None and flat.shape == (8,)
    v = flat.tolist()
    assert abs(v[0] - 1.0) < 1e-5 and abs(v[1] - 0.975) < 1e-5 and abs(v[2] - 0.93) < 1e-5 and v[3] == 0.0
    assert abs(v[4] - 1.0) < 1e-5 and abs(v[5] - 0.925) < 1e-5 and v[6] == 0.0 and v[7] == 0.0

    meta = SimpleNamespace(
        requests=torch.tensor([0, 0, 0, 1, 1, 0, 0, 0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3, 5], dtype=torch.int32),
        positions=torch.tensor([10, 11, 12, 20, 21, -1, -1, -1], dtype=torch.int32),
    )
    packed = gather_packed_draft_surv(conf, meta, batch=2)
    assert packed is not None and packed.shape == (8,)
    p = packed.tolist()
    assert abs(p[0] - 1.0) < 1e-5 and abs(p[1] - 0.975) < 1e-5 and abs(p[2] - 0.93) < 1e-5
    assert abs(p[3] - 1.0) < 1e-5 and abs(p[4] - 0.925) < 1e-5
    assert p[5:] == [0.0, 0.0, 0.0]


def test_trellismx_rate_grouped_resident_strided_init_zero_duplication_roundtrip(tmp_path, monkeypatch):
    """Verify rate-grouped TrellisMX slabs support zero-duplication resident StridedInitializer + offload reuse."""
    import hyperflare_recipes.components.tiered_moe.packer as packer_mod

    # 2 layers x 6 experts, hidden=256 (16 tiles), inter=256 (16 tiles) -> n_tiles=256.
    # Tile words u32: k2=16 (49152 B/expert), p25=20 (61440 B), k3=24 (73728 B), k4=32 (98304 B) — all 4 KiB-aligned.
    L, E, H, inter = 2, 6, 256, 256
    tile_u32 = {"k2": 16, "p25": 20, "k3": 24, "k4": 32}
    rate_codes = {"k2": 0, "p25": 1, "k3": 2, "k4": 3}
    rate_set = ("k2", "p25", "k3", "k4")
    layer_rate_assignments = [
        ("k2", "k4", "p25", "k2", "k3", "k4"),
        ("k3", "k3", "k2", "k4", "k2", "p25"),
    ]
    n_tiles = (H // 16) * (inter // 16)

    def _build_fake_p8_runtime(layer_idx: int, seed: int):
        gen = torch.Generator().manual_seed(seed)
        assign = layer_rate_assignments[layer_idx]
        rates_i32 = torch.tensor([rate_codes[r] for r in assign], dtype=torch.int32)
        slots_i32 = torch.empty(E, dtype=torch.int32)
        counts: dict[str, int] = {r: 0 for r in rate_set}
        for e, r in enumerate(assign):
            slots_i32[e] = counts[r]
            counts[r] += 1

        w13_parts: list[torch.Tensor] = []
        w2_parts: list[torch.Tensor] = []
        w13_base = torch.empty((2, E), dtype=torch.int64)
        w2_base = torch.empty((E,), dtype=torch.int64)
        w13_cur = 0
        w2_cur = 0
        for r in rate_set:
            c = counts[r]
            if c == 0:
                continue
            half_u32 = n_tiles * tile_u32[r]
            g_bank = torch.randint(-2**30, 2**30, (c, half_u32), dtype=torch.int32, generator=gen)
            u_bank = torch.randint(-2**30, 2**30, (c, half_u32), dtype=torch.int32, generator=gen)
            d_bank = torch.randint(-2**30, 2**30, (c, half_u32), dtype=torch.int32, generator=gen)
            w13_parts.append(torch.cat((g_bank.reshape(-1), u_bank.reshape(-1))))
            w2_parts.append(d_bank.reshape(-1))
            for e in range(E):
                if assign[e] != r:
                    continue
                s = int(slots_i32[e].item())
                w13_base[0, e] = w13_cur + s * half_u32
                w13_base[1, e] = w13_cur + (c + s) * half_u32
                w2_base[e] = w2_cur + s * half_u32
            w13_cur += 2 * c * half_u32
            w2_cur += c * half_u32

        w13_stream = torch.cat(w13_parts).contiguous()
        w2_stream = torch.cat(w2_parts).contiguous()
        return SimpleNamespace(
            experts=E,
            hidden=H,
            intermediate=inter,
            rate_set=rate_set,
            expert_rate=rates_i32,
            w13_stream=w13_stream,
            w2_stream=w2_stream,
            w13_expert_base=w13_base,
            w2_expert_base=w2_base,
            sidecar_manifest_sha256="deadbeef" * 8,
        )

    rts = [_build_fake_p8_runtime(0, 100), _build_fake_p8_runtime(1, 200)]
    fake_prepared = [SimpleNamespace(p8_rt=rt) for rt in rts]
    monkeypatch.setattr(packer_mod, "_trellismx_p8_runtime", lambda obj: obj.p8_rt)

    ext_dir = tmp_path / "tmx_shared"
    cfg = TieredMoeConfig(L, E, H, inter, 2, ext_dir, s_active_decode=4, s_active_prefill=4)
    packer = TieredExpertExtentPacker(cfg)
    for l_idx in range(L):
        packer.attach_resident_layer(l_idx, fake_prepared[l_idx])
    dir_path, seg_paths, layout = packer.finalize()
    assert isinstance(layout, TrellisSlabLayout)
    assert len(seg_paths) == 1
    assert dir_path.stat().st_size == L * E * 24

    # 1. Simulate StridedInitializerSpecs into zeroed copies and assert 100% bit-exact stream reconstruction.
    specs = packer.build_strided_initializers()
    assert len(specs) == 8  # 2 layers x 4 active rates
    seg_bytes = seg_paths[0].read_bytes()
    recon_w13 = [torch.zeros_like(rt.w13_stream) for rt in rts]
    recon_w2 = [torch.zeros_like(rt.w2_stream) for rt in rts]

    for spec in specs:
        assert spec.payload_name == "extents-tiered_moe-seg-0"
        assert spec.source_path == str(seg_paths[0].resolve())
        for rec_idx in range(spec.record_count):
            rec_off = spec.source_offset + rec_idx * spec.record_stride
            for fld in spec.fields:
                src_slice = seg_bytes[rec_off + fld.source_offset : rec_off + fld.source_offset + fld.nbytes]
                # Map original w13/w2 pointer to our zeroed reconstruction buffer.
                matched = False
                for l_idx, rt in enumerate(rts):
                    for orig_t, dst_t in ((rt.w13_stream, recon_w13[l_idx]), (rt.w2_stream, recon_w2[l_idx])):
                        base = int(orig_t.data_ptr())
                        end = base + orig_t.numel() * orig_t.element_size()
                        dst_addr = fld.address + rec_idx * fld.destination_stride
                        if base <= dst_addr < end:
                            rel = dst_addr - base
                            dst_bytes = dst_t.view(torch.uint8).reshape(-1)
                            dst_bytes[rel : rel + fld.nbytes].copy_(
                                torch.frombuffer(bytearray(src_slice), dtype=torch.uint8)
                            )
                            matched = True
                            break
                    if matched:
                        break
                assert matched

    for l_idx, rt in enumerate(rts):
        assert torch.equal(recon_w13[l_idx], rt.w13_stream)
        assert torch.equal(recon_w2[l_idx], rt.w2_stream)

    # 2. Verify directory.bin points every (layer, expert) to exact 4 KiB-aligned [gate|up|down] slab for offload!
    dir_raw = dir_path.read_bytes()
    for l_idx, rt in enumerate(rts):
        w13_u8 = rt.w13_stream.view(torch.uint8).reshape(-1)
        w2_u8 = rt.w2_stream.view(torch.uint8).reshape(-1)
        for e in range(E):
            idx = l_idx * E + e
            seg_i, _pad, rel_off, nbytes = struct.unpack("<IIQQ", dir_raw[idx * 24 : (idx + 1) * 24])
            assert seg_i == 0
            assert rel_off % ALIGN_4K == 0
            assert nbytes % ALIGN_4K == 0
            half_b = nbytes // 3
            g_off = int(rt.w13_expert_base[0, e].item()) * 4
            u_off = int(rt.w13_expert_base[1, e].item()) * 4
            d_off = int(rt.w2_expert_base[e].item()) * 4
            expected_slab = bytes(w13_u8[g_off : g_off + half_b].numpy()) + bytes(
                w13_u8[u_off : u_off + half_b].numpy()
            ) + bytes(w2_u8[d_off : d_off + half_b].numpy())
            assert seg_bytes[rel_off : rel_off + nbytes] == expected_slab

    # 3. Second resident packer over the same directory reuses segments with 0 B duplication!
    packer2 = TieredExpertExtentPacker(cfg)
    for l_idx in range(L):
        packer2.attach_resident_layer(l_idx, fake_prepared[l_idx])
    assert packer2._reuse_existing is True
    dir_path2, seg_paths2, _ = packer2.finalize()
    assert dir_path2 == dir_path
    assert seg_paths2 == seg_paths

    # 4. Empty-SHA mismatch must NOT silently reuse extents saved with a non-empty SHA (and vice versa).
    packer_empty_sha = TieredExpertExtentPacker(cfg)
    assert packer_empty_sha._check_existing_trellis(rate_set, layout.rate_bytes, "") is False
    assert packer_empty_sha._check_existing_trellis(rate_set, layout.rate_bytes, "deadbeef" * 8) is True
    packer_empty_sha.close()


def test_prepared_tiered_routed_experts_trellis_prefill_uses_prefill_wave_cap_for_double_buffering(
    tmp_path, monkeypatch
):
    """TrellisMX P8 prefill must size waves from rt.prefill_wave_cap (64) rather than s_active (128)
    so min_bypass (128) >= 2 * wave_cap enables Cold Wave w / w+1 double-buffering."""
    import hyperflare_recipes.components.tiered_moe.experts as experts_mod
    from hyperflare_recipes.components.tiered_moe.packer import OffloadedTrellisLayer

    E = 512
    tokens = 64
    top_k = 6
    cfg = TieredMoeConfig(
        num_layers=1,
        num_experts=E,
        hidden_size=64,
        intermediate_size=32,
        top_k=top_k,
        extents_dir=tmp_path / "extents",
        predictor_mode="none",
        s_active_decode=96,
        s_active_prefill=128,
    )
    expected_wave_cap = max(1, min(E, cfg.s_active_max) // 2)
    assert expected_wave_cap == 64
    min_bypass = max(cfg.s_active_max, cfg.top_k * 8)
    assert min_bypass >= 2 * expected_wave_cap

    p8_rt = SimpleNamespace(
        w13_expert_base_upload=torch.zeros((2 * E,), dtype=torch.int64),
        w2_expert_base=torch.zeros((E,), dtype=torch.int64),
    )
    z = torch.zeros((1,), dtype=torch.uint8)
    layer_meta = OffloadedTrellisLayer(
        w13_sfb=z,
        w2_sfb=z,
        scale_component_packed=z,
        ones=torch.ones((1,), dtype=torch.float32),
        expert_rate=torch.zeros((E,), dtype=torch.int32),
        sentinel=z,
        zero_lut=z,
        zero_rotation=z,
        num_experts=E,
        hidden_size=64,
        intermediate_size=32,
        global_intermediate_size=32,
        top_k=top_k,
        swiglu_limit=7.0,
        layer=0,
    )
    layer_meta.bind_p8_runtime(p8_rt, {})

    plan_calls: list[int] = []
    wave_calls: list[tuple[int, int]] = []
    add_calls: list[int] = []

    class _StubStaged:
        plan = "stub_plan"

        def __call__(self, source, ids, weights, **kw):
            return torch.zeros_like(source)

    monkeypatch.setattr(experts_mod, "PreparedRoutedExperts", lambda *a, **kw: _StubStaged())
    monkeypatch.setattr(
        experts_mod,
        "_op_trellis_tiled_plan",
        lambda *args: plan_calls.append(int(args[21])),
    )
    monkeypatch.setattr(
        experts_mod,
        "_op_trellis_tiled_wave_prepare",
        lambda *args: wave_calls.append((int(args[25]), int(args[26]))),
    )
    monkeypatch.setattr(
        experts_mod,
        "_op_add_bf16_if_active",
        lambda out, part, flag, cache_dir: add_calls.append(1),
    )

    rt = SimpleNamespace(
        stream_handle=0,
        is_trellis_p8=True,
        layout=SimpleNamespace(atoms_per_expert=2, atom_bytes=0, sfb_aligned_bytes=0, i_atom=0, n64_repack=False),
        config=cfg,
        layer_scales=(layer_meta,),
        horizons_for_layer=lambda _layer: (-1, -1),
        router_weights=(),
        router_biases=(),
        trellis_layer_experts=(object(),),
        prefill_wave_cap=expected_wave_cap,
        dir_meta=torch.zeros((16,), dtype=torch.int64),
        _state_reads=[],
        prefill_cold_experts=torch.zeros((E,), dtype=torch.int32),
        prefill_cold_count=torch.zeros((1,), dtype=torch.int32),
        prefill_wave_slots=torch.zeros((2 * cfg.s_active_max,), dtype=torch.int32),
        prefill_wave_comp=torch.zeros((2 * cfg.s_active_max,), dtype=torch.int32),
        prefill_wave_cookies=torch.zeros((2 * cfg.s_active_max,), dtype=torch.int64),
        prefill_wave_rslots=torch.zeros((2 * cfg.s_active_max,), dtype=torch.int32),
        prefill_wave_n_cmds=torch.zeros((2 * cfg.s_active_max,), dtype=torch.uint8),
        prefill_active_flag=torch.zeros((1,), dtype=torch.int32),
        active_count=torch.zeros((1,), dtype=torch.int32),
        _active_reads=[],
        vram_slot_byte_off=torch.zeros((E,), dtype=torch.int64),
        ram_slot_byte_off=torch.zeros((E,), dtype=torch.int64),
        expert_rate_all=torch.zeros((E,), dtype=torch.int32),
        rate_bytes=torch.zeros((2,), dtype=torch.int64),
        num_rates=2,
        device_pool=torch.zeros((64,), dtype=torch.uint8),
        trellis_unpack_scratch=torch.zeros((2, 64), dtype=torch.uint8),
        cache_dir=str(tmp_path / "cache"),
    )

    src = torch.zeros((tokens, 64), dtype=torch.bfloat16)
    ids = torch.zeros((tokens, top_k), dtype=torch.int32)
    wts = torch.full((tokens, top_k), 1.0 / top_k, dtype=torch.float32)
    out = torch.zeros((tokens, 64), dtype=torch.bfloat16)
    prepared = PreparedTieredRoutedExperts(src, rt, 0, ids, wts, out, session=None, name="l0.experts")
    assert prepared.is_tiled_prefill is True
    assert prepared.s_active == 128

    prepared(src, ids, wts)

    expected_k_max = (min(E, tokens * top_k) + expected_wave_cap - 1) // expected_wave_cap
    assert plan_calls == [expected_wave_cap]
    assert wave_calls == [(w, expected_wave_cap) for w in range(expected_k_max)]
    assert len(add_calls) == expected_k_max


def test_prepared_tiered_experts_rejects_csf_layout_mismatch_and_forwards_decode_probe(tmp_path, monkeypatch):
    """Mismatched layout/layer CSF flags raise ValueError, and decode probe receives csf_inline_scales."""
    import hyperflare_recipes.components.tiered_moe.experts as experts_mod
    from hyperflare_recipes.components.tiered_moe.experts import PreparedTieredRoutedExperts
    from hyperflare_recipes.components.tiered_moe.packer import OffloadedLayerScales

    H, I, E, top_k = 256, 256, 4, 2
    b_w1 = 2 * I * (H // 2)
    b_w2 = H * (I // 2)
    slab_bytes = ((b_w1 + b_w2 + 4095) // 4096) * 4096

    def _make_rt(*, layout_csf: bool, layer_csf: bool, direct_pool_nvfp4: bool = True):
        layout = SimpleNamespace(
            slab_bytes=slab_bytes,
            b_w1=b_w1,
            b_w2=b_w2,
            b_w1s=0 if layout_csf else 2 * I * (H // 16),
            b_w2s=0 if layout_csf else H * (I // 16),
            w1_dtype=torch.uint8,
            w2_dtype=torch.uint8,
            atoms_per_expert=0,
            atom_bytes=0,
            sfb_aligned_bytes=0,
            i_atom=0,
            n64_repack=False,
            template_rep_spec=None,
            template_impl_plan=SimpleNamespace(quant_modes=("nvfp4",), activation="silu", w13_layout="w13"),
            csf_resident_scales=layout_csf,
        )
        csf_buf = torch.zeros((64,), dtype=torch.uint8) if layer_csf else None
        lay = OffloadedLayerScales(
            a1_gscale=torch.ones((E,), dtype=torch.float32),
            w1_alphas=torch.ones((E,), dtype=torch.float32),
            a2_gscale=torch.ones((E,), dtype=torch.float32),
            w2_alphas=torch.ones((E,), dtype=torch.float32),
            num_experts=E,
            hidden_size=H,
            intermediate_size=I,
            layer=0,
            w1_csf=csf_buf,
            w2_csf=csf_buf,
        )
        cfg = TieredMoeConfig(
            num_layers=1,
            num_experts=E,
            hidden_size=H,
            intermediate_size=I,
            top_k=top_k,
            extents_dir=tmp_path / "ext",
            predictor_mode="none",
            s_active_decode=8,
            s_active_prefill=8,
            max_decode_tokens=4,
        )
        return SimpleNamespace(
            stream_handle=0,
            is_trellis_p8=False,
            layout=layout,
            config=cfg,
            layer_scales=(lay,),
            horizons_for_layer=lambda _l: (-1, -1),
            router_weights=(),
            router_biases=(),
            direct_pool_nvfp4=direct_pool_nvfp4,
            ensure_staging=lambda *, min_slots=None: object(),
            staged_experts_weights=object(),
        )

    src = torch.zeros((2, H), dtype=torch.bfloat16)
    ids = torch.zeros((2, top_k), dtype=torch.int32)
    wts = torch.full((2, top_k), 0.5, dtype=torch.float32)
    out = torch.zeros((2, H), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="disagree with layout.csf_resident_scales"):
        PreparedTieredRoutedExperts(
            src, _make_rt(layout_csf=True, layer_csf=False), 0, ids, wts, out, session=None, name="l0"
        )
    with pytest.raises(ValueError, match="disagree with layout.csf_resident_scales"):
        PreparedTieredRoutedExperts(
            src, _make_rt(layout_csf=False, layer_csf=True), 0, ids, wts, out, session=None, name="l0"
        )

    probe_kwargs: list[dict] = []

    def _fake_decode_probe(**kw):
        probe_kwargs.append(kw)
        return False

    monkeypatch.setattr(experts_mod, "direct_pool_nvfp4_slab_compatible", lambda *a, **kw: True)
    monkeypatch.setattr(experts_mod.fused_moe, "nvfp4_decode_tc_direct_pool_supported", _fake_decode_probe)
    monkeypatch.setattr(
        experts_mod,
        "PreparedRoutedExperts",
        lambda *a, **kw: SimpleNamespace(plan=SimpleNamespace(), binding=None),
    )
    import b12x.moe._shared.kernels.nvfp4_decode_tc as decode_tc_mod
    import b12x._lib.quant.csf_blocks as csf_blocks_mod
    import b12x._lib.quant.nvfp4_csf as nvfp4_csf_mod

    monkeypatch.setattr(decode_tc_mod, "validate_nvfp4_decode_tc_csf_storage", lambda *a, **kw: None)
    monkeypatch.setattr(
        csf_blocks_mod,
        "BlockStorageLayout",
        lambda *a, **kw: SimpleNamespace(source_records=16),
    )
    monkeypatch.setattr(csf_blocks_mod, "CsfBlockPayload", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(
        csf_blocks_mod,
        "Nvfp4CompactBlockPlane",
        lambda *a, **kw: SimpleNamespace(geometry=(1, 1, 0, 0)),
    )
    monkeypatch.setattr(nvfp4_csf_mod, "compile_nvfp4_csf_pair", lambda *a, **kw: object())

    prepared = PreparedTieredRoutedExperts(
        src, _make_rt(layout_csf=True, layer_csf=True), 0, ids, wts, out, session=None, name="l0"
    )
    assert prepared._use_direct_pool_decode is False
    assert probe_kwargs and probe_kwargs[-1]["csf_inline_scales"] is True

    # Non-CSF paths omit csf_inline_scales entirely so locked flashinfer builds without
    # inline-CSF direct-pool support remain isolated.
    import hyperflare_recipes.components.tiered_moe.runtime as runtime_mod

    prefill_probe_kwargs: list[dict] = []
    monkeypatch.setattr(runtime_mod, "direct_pool_nvfp4_slab_compatible", lambda *a, **kw: True)
    monkeypatch.setattr(
        runtime_mod.fused_moe,
        "nvfp4_prefill_direct_pool_supported",
        lambda **kw: (prefill_probe_kwargs.append(kw), True)[1],
    )
    rt_plain = _make_rt(layout_csf=False, layer_csf=False)
    assert runtime_mod.supports_direct_pool_nvfp4(rt_plain.config, rt_plain.layout, torch.device("cpu")) is True
    assert "csf_inline_scales" not in prefill_probe_kwargs[-1]

    rt_csf = _make_rt(layout_csf=True, layer_csf=True)
    assert runtime_mod.supports_direct_pool_nvfp4(rt_csf.config, rt_csf.layout, torch.device("cpu")) is True
    assert prefill_probe_kwargs[-1]["csf_inline_scales"] is True

    probe_kwargs.clear()
    PreparedTieredRoutedExperts(
        src, rt_plain, 0, ids, wts, out, session=None, name="l0_plain"
    )
    assert probe_kwargs and "csf_inline_scales" not in probe_kwargs[-1]

    # A runtime stub omitting direct_pool_nvfp4 fails closed instead of probing direct-pool.
    probe_kwargs.clear()
    rt_no_attr = _make_rt(layout_csf=False, layer_csf=False)
    delattr(rt_no_attr, "direct_pool_nvfp4")
    p_no_attr = PreparedTieredRoutedExperts(
        src, rt_no_attr, 0, ids, wts, out, session=None, name="l0_no_attr"
    )
    assert p_no_attr._use_direct_pool_decode is False
    assert probe_kwargs == []

    # _is_layer_zero is a boolean so Dynamo/AOT staged compilation groups non-zero layers
    # without emitting a strict layer-index guard.
    from hyperflare_recipes.recipes.qwen38.staged import _moe_structural_tag

    rt_multi = _make_rt(layout_csf=False, layer_csf=False)
    rt_multi.layer_scales = (rt_multi.layer_scales[0],) * 3
    p0 = PreparedTieredRoutedExperts(src, rt_multi, 0, ids, wts, out, session=None, name="l0_tag")
    p1 = PreparedTieredRoutedExperts(src, rt_multi, 1, ids, wts, out, session=None, name="l1_tag")
    p2 = PreparedTieredRoutedExperts(src, rt_multi, 2, ids, wts, out, session=None, name="l2_tag")
    assert p0._is_layer_zero is True
    assert p1._is_layer_zero is False and p2._is_layer_zero is False
    tag = lambda p: _moe_structural_tag(
        SimpleNamespace(experts=p, concurrent_shared=None, _packed_router_gate=False),
        rt_multi,
    )
    assert tag(p0) != tag(p1)
    assert tag(p1) == tag(p2)


def test_packer_releases_cpu_scale_caches_after_load_finalize_and_close(tmp_path):
    """Packer drops per-layer and full CPU scale caches (including CSF planes) once materialized or finalized."""
    L, E, H, I = 2, 4, 64, 64
    cfg = TieredMoeConfig(
        num_layers=L,
        num_experts=E,
        hidden_size=H,
        intermediate_size=I,
        top_k=2,
        extents_dir=tmp_path / "csf_cache_release",
    )

    def _make_fake_csf_experts(seed: int):
        g = torch.Generator().manual_seed(seed)
        w1 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, generator=g)
        w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, generator=g)
        csf1 = torch.randint(0, 256, (128,), dtype=torch.uint8, generator=g)
        csf2 = torch.randint(0, 256, (96,), dtype=torch.uint8, generator=g)
        impl = SimpleNamespace(
            w1_fp4=w1,
            w2_fp4=w2,
            w1_blockscale=None,
            w2_blockscale=None,
            a1_gscale=torch.ones((E,), dtype=torch.float32),
            w1_alphas=torch.ones((E,), dtype=torch.float32),
            a2_gscale=torch.ones((E,), dtype=torch.float32),
            w2_alphas=torch.ones((E,), dtype=torch.float32),
            representation=None,
            a4_prefill_scales=False,
            nvfp4_csf=SimpleNamespace(
                first=SimpleNamespace(scales=SimpleNamespace(storage=csf1)),
                second=SimpleNamespace(scales=SimpleNamespace(storage=csf2)),
            ),
            plan=SimpleNamespace(quant_modes=("nvfp4",), activation="silu", w13_layout="w13"),
        )
        return SimpleNamespace(
            _impl=impl,
            plan=SimpleNamespace(geometry=SimpleNamespace(num_experts=E)),
            num_experts=E,
            hidden_size=H,
            intermediate_size=I,
        )

    packer1 = TieredExpertExtentPacker(cfg)
    for l in range(L):
        packer1.ingest_layer(l, _make_fake_csf_experts(l + 1), device=torch.device("cpu"))
    assert len(packer1._scales_to_save) == L
    packer1.finalize()
    assert packer1._scales_to_save == []
    assert packer1._cached_scales_cpu is None

    packer2 = TieredExpertExtentPacker(cfg)
    packer2.ingest_layer(0, _make_fake_csf_experts(1), device=torch.device("cpu"))
    assert packer2.can_reuse_cached_scales(1)
    packer2.load_cached_layer(1, device=torch.device("cpu"))
    assert packer2._cached_scales_cpu is not None
    assert packer2._cached_scales_cpu[1] is None
    assert not packer2.can_reuse_cached_scales(1)
    packer2.finalize()
    assert packer2._scales_to_save == []
    assert packer2._cached_scales_cpu is None

    packer3 = TieredExpertExtentPacker(cfg)
    packer3.ingest_layer(0, _make_fake_csf_experts(1), device=torch.device("cpu"))
    packer3.close()
    assert packer3._scales_to_save == []
    assert packer3._cached_scales_cpu is None


def test_create_prefill_dma_all_reduce_runtime_helper(monkeypatch):
    """Shared prefill DMA helper returns None under AsyncTransfer and delegates otherwise."""
    import hyperflare_recipes.components.collectives as collectives_mod

    calls: list[dict] = []
    monkeypatch.setattr(
        collectives_mod,
        "create_dma_all_reduce_runtime",
        lambda group, device, **kw: (calls.append(kw), "dma-rt")[1],
    )
    assert (
        collectives_mod.create_prefill_dma_all_reduce_runtime(
            object(),
            torch.device("cpu"),
            max_tokens=4096,
            hidden_size=2560,
            async_transfer_enabled=True,
        )
        is None
    )
    assert calls == []
    assert (
        collectives_mod.create_prefill_dma_all_reduce_runtime(
            object(),
            torch.device("cpu"),
            max_tokens=4096,
            hidden_size=2560,
            async_transfer_enabled=False,
        )
        == "dma-rt"
    )
    assert len(calls) == 1


def test_tiered_moe_direct_pool_uses_only_public_b12x_preparation_apis():
    import ast

    def _private_b12x_targets(node: ast.AST) -> list[str]:
        if isinstance(node, ast.ImportFrom) and node.module:
            targets = [node.module]
        elif isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        else:
            return []
        return [
            t
            for t in targets
            if t.startswith("b12x.moe._shared") or t.startswith("b12x._lib")
        ]

    def _parent_map(tree: ast.AST) -> dict[ast.AST, ast.AST]:
        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent
        return parents

    def _enclosing_names(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> list[str]:
        names: list[str] = []
        cur = parents.get(node)
        while cur is not None:
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.append(cur.name)
            cur = parents.get(cur)
        return names

    root = Path(__file__).resolve().parents[2] / "hyperflare_recipes" / "components" / "tiered_moe"
    for name in ("experts.py", "runtime.py"):
        src = (root / name).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=name)
        parents = _parent_map(tree)
        for node in ast.walk(tree):
            private = _private_b12x_targets(node)
            assert not private, f"{name} must not import private b12x modules: {private}"
            if isinstance(node, ast.ClassDef):
                assert node.name not in {"_DirectPoolPlan", "_DirectPoolMemoryRequirements"}
            elif isinstance(node, ast.FunctionDef) and node.name == "__getstate__":
                assert name == "runtime.py" and _enclosing_names(node, parents) == ["TieredMoeRuntime"], (
                    f"unexpected __getstate__ in {name}: {_enclosing_names(node, parents)}"
                )

    # ops.py hosts the resident/staged CSF helpers whose b12x storage/decompression
    # primitives do not yet have public fused_moe wrappers. Keep that surface
    # explicitly bounded so no other helper in ops.py introduces private b12x imports
    # or custom pickling hooks.
    ops_allowed_private_import_scopes = {
        "_op_expand_csf_scales",
        "validate_and_slice_resident_csf",
        "precompile_staged_csf_scales",
    }
    ops_tree = ast.parse((root / "ops.py").read_text(encoding="utf-8"), filename="ops.py")
    ops_parents = _parent_map(ops_tree)
    for node in ast.walk(ops_tree):
        private = _private_b12x_targets(node)
        if private:
            scopes = _enclosing_names(node, ops_parents)
            assert any(s in ops_allowed_private_import_scopes for s in scopes), (
                f"ops.py private b12x import {private} outside allowlisted CSF helpers: {scopes}"
            )
        if isinstance(node, ast.FunctionDef) and node.name == "__getstate__":
            assert _enclosing_names(node, ops_parents) == ["_RetainedProgramHandle"], (
                f"unexpected __getstate__ in ops.py: {_enclosing_names(node, ops_parents)}"
            )


def test_qwen38_offload_restores_prefill128_and_rectangular_low_concurrency_spec():
    from dataclasses import replace

    from ignition.cli import parse_args, preparation
    from ignition.registry import ResolvedModel

    from hyperflare_recipes.parameters import TieredMoeOffloadParameters
    from hyperflare_recipes.recipes import recipes
    from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE

    base = PreparationConfig(parameters=QWEN4_35B_RECIPE.parameters)
    assert base.prefill_capacities[0] == 256
    assert base.packed_verification is True

    # End-to-end CLI resolution verifies TieredMoeOffloadParameters.adjust_resolved
    # clears speculation.graph_budget to None and disables packed verification for
    # low-concurrency offload without manual parameter overrides.
    model = ResolvedModel(QWEN4_35B_RECIPE, QWEN4_35B_RECIPE.checkpoints[0], None)
    args_offload = parse_args(
        ["export", "qwen4-35b-a3b", "--enable-offload", "--offload-only"],
        recipes=recipes(),
    )
    resolved_offload = preparation.resolve_parameters(model, args_offload, None)
    assert resolved_offload.speculation.graph_budget is None
    offload_cli = PreparationConfig(parameters=resolved_offload)
    assert offload_cli.prefill_capacities[0] == 128
    assert offload_cli.packed_verification is False
    assert (1, 2, 2) in offload_cli.speculative_round_shapes
    assert (2, 3, 6) in offload_cli.speculative_round_shapes
    assert (4, 2, 8) in offload_cli.speculative_round_shapes

    # Explicit --speculative-graph-budget preserves packed verification.
    args_budget = parse_args(
        [
            "export",
            "qwen4-35b-a3b",
            "--enable-offload",
            "--offload-only",
            "--speculative-graph-budget",
            "16",
        ],
        recipes=recipes(),
    )
    resolved_budget = preparation.resolve_parameters(model, args_budget, None)
    assert resolved_budget.speculation.graph_budget == 16
    assert PreparationConfig(parameters=resolved_budget).packed_verification is True

    # High-concurrency offload keeps packed verification when max_active > 4.
    offload_c8 = PreparationConfig(
        parameters=replace(
            base.parameters,
            max_concurrency=8,
            tiered_moe_offload=TieredMoeOffloadParameters(enabled=True, offload_only=True),
            speculation=replace(base.parameters.speculation, graph_budget=None),
        )
    )
    assert offload_c8.prefill_capacities[0] == 128
    assert offload_c8.packed_verification is True


def test_direct_pool_scratch_nbytes_requires_single_uint8_spec():
    from hyperflare_recipes.components.tiered_moe.experts import _direct_pool_scratch_nbytes

    good = (SimpleNamespace(dtype=torch.uint8, nbytes=4096),)
    assert _direct_pool_scratch_nbytes(good) == 4096
    assert _direct_pool_scratch_nbytes((SimpleNamespace(dtype=torch.uint8, nbytes=0),)) == 0
    for bad in (
        (),
        (SimpleNamespace(dtype=torch.uint8, nbytes=16), SimpleNamespace(dtype=torch.uint8, nbytes=16)),
        (SimpleNamespace(dtype=torch.int32, nbytes=16),),
    ):
        with pytest.raises(ValueError, match="one prepared byte workspace"):
            _direct_pool_scratch_nbytes(bad)


def test_direct_pool_scratch_requires_finalization_before_execution():
    experts = PreparedTieredRoutedExperts.__new__(PreparedTieredRoutedExperts)
    experts.scratch = None
    experts.workspace_nbytes = None
    experts.preparation_arena = object()

    with pytest.raises(RuntimeError, match="must be finalized before execution"):
        experts._direct_pool_scratch(torch.device("cpu"))

    # Functional finalization allows a legitimately 0-byte uint8 scratch spec.
    experts.plan = SimpleNamespace(scratch_specs=lambda: (SimpleNamespace(dtype=torch.uint8, nbytes=0),))
    experts._finalize_direct_pool_functional()
    assert experts.workspace_nbytes == 0
    assert experts.scratch is None
    assert experts.preparation_arena is None
    zero_buf = experts._direct_pool_scratch(torch.device("cpu"))
    assert zero_buf.dtype == torch.uint8 and zero_buf.shape == (0,)

    # Functional finalization with non-zero bytes allocates the planned size.
    experts.plan = SimpleNamespace(scratch_specs=lambda: (SimpleNamespace(dtype=torch.uint8, nbytes=64),))
    experts._finalize_direct_pool_functional()
    sized_buf = experts._direct_pool_scratch(torch.device("cpu"))
    assert sized_buf.dtype == torch.uint8 and sized_buf.shape == (64,)

    # Bound mode returns the pre-allocated ScratchArena tensor directly.
    bound = torch.empty((64,), dtype=torch.uint8)
    experts.scratch = bound
    assert experts._direct_pool_scratch(torch.device("cpu")) is bound


def test_prepared_tiered_routed_experts_rejects_invalid_reserve_sms(tmp_path):
    cfg = TieredMoeConfig(
        num_layers=1,
        num_experts=8,
        hidden_size=64,
        intermediate_size=64,
        top_k=2,
        extents_dir=tmp_path / "ext",
        predictor_mode="none",
    )
    rt = SimpleNamespace(
        stream_handle=0,
        is_trellis_p8=False,
        layout=SimpleNamespace(slab_bytes=256, b_w1=64, b_w2=64, b_w1s=16, b_w2s=16),
        config=cfg,
        layer_scales=(_dummy_scales(layer=0),),
        horizons_for_layer=lambda _layer: (-1, -1),
        router_weights=(),
        router_biases=(),
    )
    src = torch.zeros((2, 64), dtype=torch.bfloat16)
    ids = torch.zeros((2, 2), dtype=torch.int32)
    wts = torch.full((2, 2), 0.5, dtype=torch.float32)
    out = torch.zeros((2, 64), dtype=torch.bfloat16)
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError, match="reserve_sms"):
            PreparedTieredRoutedExperts(
                src, rt, 0, ids, wts, out, session=None, name="l0.experts", reserve_sms=bad
            )


def test_overlapped_p8_decode_disables_ram_writeback_to_avoid_ring_race(monkeypatch):
    from hyperflare_recipes.components.tiered_moe import experts as experts_mod

    assert experts_mod._P8_UNPACK_ARITY == 6
    assert experts_mod._ENABLE_RAM_WRITEBACK_ARG_INDEX == 5

    recorded_wait_calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(experts_mod, "_op_demand_and_remap", lambda *args: None)
    monkeypatch.setattr(experts_mod, "_op_fork_direct_prefetch", lambda *args: None)
    monkeypatch.setattr(experts_mod, "_op_wait_and_bind_p8", lambda *args: recorded_wait_calls.append(args))

    device_pool = torch.zeros((4,), dtype=torch.uint8)
    unpack_scratch = torch.zeros((4,), dtype=torch.uint8)
    ram_slot_byte_off = torch.zeros((4,), dtype=torch.int64)

    def _make_experts(*, predictor_mode: str) -> PreparedTieredRoutedExperts:
        rt = SimpleNamespace(
            config=SimpleNamespace(
                num_experts=8,
                predictor_mode=predictor_mode,
                router_score_code=0,
                max_bg_inflight=4,
            ),
            vram_slot_byte_off=torch.zeros((4,), dtype=torch.int64),
            ram_slot_byte_off=ram_slot_byte_off,
            expert_rate_all=torch.zeros((4,), dtype=torch.int32),
            rate_bytes=torch.zeros((4,), dtype=torch.int64),
            num_rates=2,
            device_pool=device_pool,
            trellis_unpack_scratch=unpack_scratch,
            dir_meta=torch.zeros((16,), dtype=torch.int32),
            _state_reads=torch.zeros((1,), dtype=torch.int32),
            active_count=torch.zeros((1,), dtype=torch.int32),
            _active_reads=(torch.zeros((1,), dtype=torch.int32),),
            feat_scratch=torch.zeros((1,), dtype=torch.int32),
            _pred_reads=torch.zeros((1,), dtype=torch.int32),
            cache_dir=1234,
        )
        experts = PreparedTieredRoutedExperts.__new__(PreparedTieredRoutedExperts)
        experts.runtime = rt
        experts._is_trellis_p8 = True
        experts._atoms_per_expert = 2
        experts._atom_bytes = 64
        experts._sfb_bytes = 16
        experts._hidden_size = 64
        experts.is_tiled_prefill = False
        experts._use_direct_pool_decode = False
        experts._slab_bytes = 128
        experts.tokens = 2
        experts._has_tl_dma = True
        experts._layer_handle = 0
        experts.s_active = 4
        experts._w_router_dma = torch.zeros((1,))
        experts._bias_dma = torch.zeros((1,))
        experts._w_router_nvme = torch.zeros((1,))
        experts._bias_nvme = torch.zeros((1,))
        experts._tl_dma_handle = 1
        experts._m_dma = 2
        experts._tl_nvme_handle = -1
        experts._m_nvme = 0
        experts._w_eff = 1.0
        experts.stream_handle = 42
        experts._layer_w13_base_upload = torch.zeros((4,), dtype=torch.int64)
        experts._layer_w2_base = torch.zeros((4,), dtype=torch.int64)
        experts.staged = lambda src, local_ids, local_weights, **kwargs: src
        return experts

    src = torch.zeros((2, 64), dtype=torch.bfloat16)
    ids = torch.zeros((2, 2), dtype=torch.int32)
    wts = torch.full((2, 2), 0.5, dtype=torch.float32)

    # Overlapped predictor decode path must force enable_ram_writeback=0 to prevent
    # concurrent AsyncTransfer ring mutation (hdr->cmd_tail / dir_meta[9,11]) with the predictor stream.
    overlapped = _make_experts(predictor_mode="direct")
    out, pending = overlapped(src, ids, wts, defer_join=True)
    assert out is src and pending is not None
    assert len(recorded_wait_calls) == 1
    overlapped_unpack = recorded_wait_calls[0][-experts_mod._P8_UNPACK_ARITY :]
    assert overlapped_unpack[:5] == (device_pool, unpack_scratch, ram_slot_byte_off, 2, 64)
    assert overlapped_unpack[experts_mod._ENABLE_RAM_WRITEBACK_ARG_INDEX] == 0

    # Non-overlapped decode path preserves enable_ram_writeback=1 for multi-atom canonical population.
    non_overlapped = _make_experts(predictor_mode="none")
    out_sync, pending_sync = non_overlapped(src, ids, wts, defer_join=True)
    assert out_sync is src and pending_sync is None
    assert len(recorded_wait_calls) == 2
    sync_unpack = recorded_wait_calls[1][-experts_mod._P8_UNPACK_ARITY :]
    assert sync_unpack[:5] == (device_pool, unpack_scratch, ram_slot_byte_off, 2, 64)
    assert sync_unpack[experts_mod._ENABLE_RAM_WRITEBACK_ARG_INDEX] == 1


def test_direct_pool_nvfp4_non_silu_activations_and_ungated_csf_contracts(monkeypatch):
    """Direct-pool slab checks, runtime probes, CSF validation, and decode planning forward non-SiLU activations."""
    from types import SimpleNamespace
    import hyperflare_recipes.components.tiered_moe.experts as experts_mod
    import hyperflare_recipes.components.tiered_moe.ops as ops_mod
    import hyperflare_recipes.components.tiered_moe.runtime as runtime_mod

    H, inter, E, top_k = 512, 256, 8, 2

    def _make_layout(*, activation, w13_layout, csf_resident=False, w1_rows_override=None,
                     swiglu_limit=None, swiglu_clamp_after_silu=False, swiglu_alpha=None, swiglu_beta=None):
        w1_rows = (inter if activation == "relu2" else 2 * inter) if w1_rows_override is None else w1_rows_override
        b_w1 = w1_rows * (H // 2)
        b_w2 = H * (inter // 2)
        b_w1s = 0 if csf_resident else w1_rows * (H // 16)
        b_w2s = 0 if csf_resident else H * (inter // 16)
        slab_bytes = ((b_w1 + b_w2 + b_w1s + b_w2s + 255) // 256) * 256
        return SimpleNamespace(
            b_w1=b_w1,
            b_w2=b_w2,
            b_w1s=b_w1s,
            b_w2s=b_w2s,
            slab_bytes=slab_bytes,
            w1_dtype=torch.uint8,
            w2_dtype=torch.uint8,
            csf_resident_scales=csf_resident,
            template_impl_plan=SimpleNamespace(
                quant_modes=("nvfp4",),
                activation=activation,
                w13_layout=w13_layout,
                swiglu_limit=swiglu_limit,
                swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
            ),
        )

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    cuda_dev = torch.device("cuda:0")

    # Slab compatibility uses w1_rows = inter for ungated relu2 and 2 * inter for gated swigluoai_uninterleave.
    relu2_layout = _make_layout(activation="relu2", w13_layout="w13")
    relu2_wrong_rows = _make_layout(activation="relu2", w13_layout="w13", w1_rows_override=2 * inter)
    oai_layout = _make_layout(
        activation="swigluoai_uninterleave", w13_layout="w31",
        swiglu_limit=7.0, swiglu_alpha=1.702, swiglu_beta=1.0,
    )
    unknown_layout = _make_layout(activation="unknown_act", w13_layout="w13")
    assert runtime_mod.direct_pool_nvfp4_slab_compatible(
        relu2_layout, hidden=H, inter=inter, device=cuda_dev, csf_resident=False
    ) is True
    assert runtime_mod.direct_pool_nvfp4_slab_compatible(
        relu2_wrong_rows, hidden=H, inter=inter, device=cuda_dev, csf_resident=False
    ) is False
    assert runtime_mod.direct_pool_nvfp4_slab_compatible(
        oai_layout, hidden=H, inter=inter, device=cuda_dev, csf_resident=False
    ) is True
    assert runtime_mod.direct_pool_nvfp4_slab_compatible(
        unknown_layout, hidden=H, inter=inter, device=cuda_dev, csf_resident=False
    ) is False

    # supports_direct_pool_nvfp4 enables direct-pool decode for swigluoai_uninterleave and relu2
    # even though prefill direct-pool remains silu-only.
    cfg = SimpleNamespace(
        hidden_size=H, intermediate_size=inter, num_experts=E, top_k=top_k,
        s_active_decode=E, s_active_prefill=E, max_decode_tokens=8, predictor_mode="none",
    )
    assert runtime_mod.supports_direct_pool_nvfp4(cfg, oai_layout, cuda_dev) is True
    assert runtime_mod.supports_direct_pool_nvfp4(cfg, relu2_layout, cuda_dev) is True
    assert runtime_mod.supports_direct_pool_nvfp4(
        cfg, _make_layout(activation="relu2", w13_layout="w13", csf_resident=True), cuda_dev
    ) is True

    # validate_and_slice_resident_csf validates rows=inter for relu2 and rows=2*inter for swigluoai_uninterleave.
    import b12x._lib.quant.csf_blocks as csf_blocks_mod
    import b12x.moe._shared.kernels.nvfp4_decode_tc as decode_tc_mod

    validated_rows: list[tuple[str, int]] = []
    monkeypatch.setattr(
        decode_tc_mod,
        "validate_nvfp4_decode_tc_csf_storage",
        lambda _t, *, rows, columns, num_experts, device, name: validated_rows.append((name, rows)),
    )
    monkeypatch.setattr(
        csf_blocks_mod,
        "BlockStorageLayout",
        lambda rows, cols, experts, fmt, group_records=True: SimpleNamespace(source_records=16),
    )
    dummy_csf = torch.zeros((64,), dtype=torch.uint8)
    ops_mod.validate_and_slice_resident_csf(
        dummy_csf, dummy_csf, hidden=H, inter=inter, num_experts=E, device=torch.device("cpu"), activation="relu2"
    )
    assert validated_rows[:2] == [("w1_csf", inter), ("w2_csf", H)]
    validated_rows.clear()
    ops_mod.validate_and_slice_resident_csf(
        dummy_csf, dummy_csf, hidden=H, inter=inter, num_experts=E, device=torch.device("cpu"),
        activation="swigluoai_uninterleave",
    )
    assert validated_rows[:2] == [("w1_csf", 2 * inter), ("w2_csf", H)]

    # PreparedTieredRoutedExperts passes activation, swiglu_alpha, swiglu_beta into Nvfp4DecodeTcDirectPoolInvocation.
    captured_invocations: list[object] = []

    def _fake_plan_decode(invocation, *, device=None):
        captured_invocations.append(invocation)
        return SimpleNamespace(
            request=lambda **kw: SimpleNamespace(name=kw["name"]),
            scratch_specs=lambda: (),
        )

    monkeypatch.setattr(experts_mod, "direct_pool_nvfp4_slab_compatible", lambda *a, **kw: True)
    monkeypatch.setattr(experts_mod.fused_moe, "plan_nvfp4_decode_tc_direct_pool", _fake_plan_decode)
    monkeypatch.setattr(experts_mod, "declare", lambda *a, **kw: None)
    monkeypatch.setattr(experts_mod, "register_finalizer", lambda *a, **kw: None)

    for act, layout_name, alpha, beta, limit, csf_res in (
        ("swigluoai_uninterleave", "w31", 1.702, 1.0, 7.0, True),
        ("relu2", "w13", None, None, None, True),
    ):
        lay = SimpleNamespace(
            a1_gscale=torch.ones((E,), dtype=torch.float32),
            w1_alphas=torch.ones((E,), dtype=torch.float32),
            a2_gscale=torch.ones((E,), dtype=torch.float32),
            w2_alphas=torch.ones((E,), dtype=torch.float32),
            w1_csf=dummy_csf if csf_res else None,
            w2_csf=dummy_csf if csf_res else None,
        )
        rt = SimpleNamespace(
            stream_handle=0,
            is_trellis_p8=False,
            layout=_make_layout(
                activation=act, w13_layout=layout_name, csf_resident=csf_res,
                swiglu_limit=limit, swiglu_alpha=alpha, swiglu_beta=beta,
            ),
            config=cfg,
            layer_scales=(lay,),
            horizons_for_layer=lambda _l: (-1, -1),
            router_weights=(),
            router_biases=(),
            direct_pool_nvfp4=True,
            device_pool=torch.zeros((16,), dtype=torch.uint8),
            ensure_staging=lambda *, min_slots=None: object(),
            staged_experts_weights=object(),
        )
        src = torch.zeros((2, H), dtype=torch.bfloat16)
        ids = torch.zeros((2, top_k), dtype=torch.int32)
        wts = torch.full((2, top_k), 0.5, dtype=torch.float32)
        out = torch.zeros((2, H), dtype=torch.bfloat16)
        prepared = experts_mod.PreparedTieredRoutedExperts(
            src, rt, 0, ids, wts, out, session=None, name=f"dp_{act}",
        )
        assert prepared._use_direct_pool_decode is True
        inv = captured_invocations[-1]
        assert inv.activation == act
        assert inv.w13_layout == layout_name
        assert inv.swiglu_limit == limit
        assert inv.swiglu_alpha == alpha
        assert inv.swiglu_beta == beta
        assert inv.csf_inline_scales is csf_res

    # direct_pool_nvfp4_w13_layout maps w31 -> w13 when slabs were already normalized in place,
    # while leaving template_impl_plan.w13_layout intact for staged b12x validation.
    import hyperflare_recipes.components.tiered_moe.packer as packer_mod

    norm_layout = SimpleNamespace(
        template_impl_plan=SimpleNamespace(w13_layout="w31"),
        template_w13_normalized=True,
    )
    raw_layout = SimpleNamespace(
        template_impl_plan=SimpleNamespace(w13_layout="w31"),
        template_w13_normalized=False,
    )
    assert runtime_mod.direct_pool_nvfp4_w13_layout(norm_layout) == "w13"
    assert runtime_mod.direct_pool_nvfp4_w13_layout(raw_layout) == "w31"

    # direct_pool_nvfp4_probe_kwargs forwards alpha/beta to both probes and limit/clamp only to decode.
    pre_kw, dec_kw = runtime_mod.direct_pool_nvfp4_probe_kwargs(
        oai_layout.template_impl_plan, csf_resident=True
    )
    assert pre_kw == {"csf_inline_scales": True, "swiglu_alpha": 1.702, "swiglu_beta": 1.0}
    assert dec_kw == {
        "csf_inline_scales": True,
        "swiglu_alpha": 1.702,
        "swiglu_beta": 1.0,
        "swiglu_limit": 7.0,
    }

    # _scale_layout_metadata sizes CSF fallback staging buffers using activation-aware w1_rows
    # and 128x4 F8_128x4 swizzle padding (relu2 uses inter rows; gated silu TP4 inter=160 pads 320 -> 384).
    relu2_packer = packer_mod.TieredExpertExtentPacker(
        packer_mod.TieredMoeConfig(
            num_layers=1, num_experts=E, hidden_size=512, intermediate_size=256, top_k=top_k,
            extents_dir="/tmp/unused_relu2",
        )
    )
    w1s_shape, w2s_shape, w1s_dtype, w2s_dtype = relu2_packer._scale_layout_metadata(
        SimpleNamespace(plan=SimpleNamespace(activation="relu2"), w1_blockscale=None, w2_blockscale=None),
        None,
        None,
        csf_resident=True,
    )
    assert (w1s_shape, w2s_shape, w1s_dtype, w2s_dtype) == (
        (256, 32), (512, 16), torch.float8_e4m3fn, torch.float8_e4m3fn,
    )
    qwen_tp4_packer = packer_mod.TieredExpertExtentPacker(
        packer_mod.TieredMoeConfig(
            num_layers=1, num_experts=512, hidden_size=2560, intermediate_size=160, top_k=8,
            extents_dir="/tmp/unused_qwen_tp4",
        )
    )
    w1s_tp4, w2s_tp4, _, _ = qwen_tp4_packer._scale_layout_metadata(
        SimpleNamespace(plan=SimpleNamespace(activation="silu"), w1_blockscale=None, w2_blockscale=None),
        None,
        None,
        csf_resident=True,
    )
    assert (w1s_tp4, w2s_tp4) == ((384, 160), (2560, 12))

    # _op_expand_csf_scales accepts 128x4 padded exp_w1s for non-128-aligned 2*inter (e.g. inter=160 -> 384 rows)
    # and rejects mismatched gated vs ungated storage sizes.
    import b12x._lib.quant.nvfp4_csf as nvfp4_csf_mod

    recorded_planes: list[tuple[int, int]] = []
    monkeypatch.setattr(
        ops_mod,
        "_kernel_mod",
        lambda _cache_dir: SimpleNamespace(
            tiered_moe_mask_csf_active_ids=lambda *a: None,
            tiered_moe_gather_csf_scales=lambda *a: None,
        ),
    )
    monkeypatch.setattr(
        csf_blocks_mod,
        "CsfBlockPayload",
        lambda buf, *, rows, columns, num_experts, **kw: SimpleNamespace(
            rows=rows, columns=columns, num_experts=num_experts,
        ),
    )
    monkeypatch.setattr(
        csf_blocks_mod,
        "Nvfp4CompactBlockPlane",
        lambda payload: SimpleNamespace(geometry=(payload.rows, payload.columns)),
    )
    monkeypatch.setattr(
        nvfp4_csf_mod,
        "compile_nvfp4_csf_pair",
        lambda g1, g2, _is64: recorded_planes.extend((g1, g2)) or object(),
    )
    monkeypatch.setattr(nvfp4_csf_mod, "decode_nvfp4_csf_pair", lambda *a, **kw: None)

    stub_i32 = torch.zeros((4,), dtype=torch.int32)
    stub_u8 = torch.zeros((4,), dtype=torch.uint8)
    padded_tp4_w1s = torch.empty((8, 384, 160), dtype=torch.uint8)
    padded_tp4_w2s = torch.empty((8, 2560, 12), dtype=torch.uint8)
    ops_mod._op_expand_csf_scales(
        dummy_csf, dummy_csf, stub_i32[:1], stub_i32, stub_i32, stub_i32,
        stub_u8, stub_u8, padded_tp4_w1s, padded_tp4_w2s,
        8, 2560, 160, 320, 4, "/tmp",
    )
    assert recorded_planes == [(320, 160), (2560, 10)]

    # Passing a gated 2*inter buffer with ungated w1_rows=inter fails closed.
    with pytest.raises(ValueError, match="does not match padded F8_128x4"):
        ops_mod._op_expand_csf_scales(
            dummy_csf, dummy_csf, stub_i32[:1], stub_i32, stub_i32, stub_i32,
            stub_u8, stub_u8, torch.empty((8, 512, 32), dtype=torch.uint8),
            torch.empty((8, 512, 16), dtype=torch.uint8),
            8, 512, 256, 256, 4, "/tmp",
        )


def test_tiered_packer_w13_normalized_manifest_reuse_and_mixed_layer_rejection(tmp_path, monkeypatch):
    from dataclasses import dataclass
    import json

    import hyperflare_recipes.components.tiered_moe.packer as packer_mod

    @dataclass(frozen=True)
    class _FakeGeom:
        num_experts: int

    @dataclass(frozen=True)
    class _FakeImplPlan:
        num_experts: int
        activation: str = "swigluoai_uninterleave"
        w13_layout: str = "w31"

    @dataclass(frozen=True)
    class _FakeOuterPlan:
        geometry: _FakeGeom
        _impl: _FakeImplPlan

    @dataclass(frozen=True)
    class _FakeImpl:
        plan: _FakeImplPlan
        a1_gscale: torch.Tensor
        w1_fp4: torch.Tensor
        w1_blockscale: torch.Tensor | None
        w1_alphas: torch.Tensor
        a2_gscale: torch.Tensor
        w2_fp4: torch.Tensor
        w2_blockscale: torch.Tensor | None
        w2_alphas: torch.Tensor
        representation: object = None
        nvfp4_csf: object = None
        a4_prefill_scales: bool = False
        w13_normalized: bool = False

    monkeypatch.setattr(packer_mod, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(packer_mod, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    impl_plan = _FakeImplPlan(num_experts=2)
    outer_plan = _FakeOuterPlan(geometry=_FakeGeom(num_experts=2), _impl=impl_plan)

    def _make_csf_prepared(*, w13_normalized: bool, w1_fill: int, csf_fill: int):
        w1_csf_storage = torch.full((2, 32), csf_fill, dtype=torch.uint8)
        w2_csf_storage = torch.full((2, 16), csf_fill + 1, dtype=torch.uint8)
        nvfp4_csf = SimpleNamespace(
            first=SimpleNamespace(scales=SimpleNamespace(storage=w1_csf_storage)),
            second=SimpleNamespace(scales=SimpleNamespace(storage=w2_csf_storage)),
        )
        impl = _FakeImpl(
            plan=impl_plan,
            a1_gscale=torch.ones(2),
            w1_fp4=torch.full((2, 64, 32), w1_fill, dtype=torch.uint8),
            w1_blockscale=None,
            w1_alphas=torch.ones(2),
            a2_gscale=torch.ones(2),
            w2_fp4=torch.full((2, 64, 16), w1_fill + 1, dtype=torch.uint8),
            w2_blockscale=None,
            w2_alphas=torch.ones(2),
            nvfp4_csf=nvfp4_csf,
            w13_normalized=w13_normalized,
        )
        return SimpleNamespace(
            plan=outer_plan,
            _impl=impl,
            num_experts=2,
            hidden_size=64,
            intermediate_size=32,
        )

    def _cfg(extents_dir) -> TieredMoeConfig:
        return TieredMoeConfig(
            num_layers=2,
            num_experts=2,
            hidden_size=64,
            intermediate_size=32,
            top_k=1,
            extents_dir=extents_dir,
            predictor_mode="none",
            s_active_decode=2,
            s_active_prefill=2,
        )

    # 1. Mixed-layer w13_normalized must be rejected in both ingest_layer and attach_resident_layer.
    mixed_ingest = packer_mod.TieredExpertExtentPacker(_cfg(tmp_path / "mixed_ingest"))
    mixed_ingest.ingest_layer(0, _make_csf_prepared(w13_normalized=False, w1_fill=0x11, csf_fill=1), device=torch.device("cpu"))
    with pytest.raises(ValueError, match="layer 1.*w13_normalized"):
        mixed_ingest.ingest_layer(1, _make_csf_prepared(w13_normalized=True, w1_fill=0x22, csf_fill=2), device=torch.device("cpu"))
    mixed_ingest.close()

    mixed_attach = packer_mod.TieredExpertExtentPacker(_cfg(tmp_path / "mixed_attach"))
    mixed_attach.attach_resident_layer(0, _make_csf_prepared(w13_normalized=True, w1_fill=0x33, csf_fill=3))
    with pytest.raises(ValueError, match="layer 1.*w13_normalized"):
        mixed_attach.attach_resident_layer(1, _make_csf_prepared(w13_normalized=False, w1_fill=0x44, csf_fill=4))
    mixed_attach.close()

    # 2. Pack unnormalized slabs + resident CSF to disk and verify manifest + scale cache persistence.
    extents_dir = tmp_path / "extents"
    raw_packer = packer_mod.TieredExpertExtentPacker(_cfg(extents_dir))
    for layer, (wf, cf) in enumerate(((0x11, 10), (0x12, 11))):
        raw_packer.load_or_ingest(
            layer,
            lambda wf=wf, cf=cf: _make_csf_prepared(w13_normalized=False, w1_fill=wf, csf_fill=cf),
            device=torch.device("cpu"),
        )
    _, raw_segs, raw_layout = raw_packer.finalize()
    manifest_path = extents_dir / "extents_manifest.json"
    scales_path = extents_dir / "layer_scales.pt"
    assert json.loads(manifest_path.read_text())["w13_normalized"] is False
    assert torch.load(scales_path, map_location="cpu", weights_only=True)["w13_normalized"] is False
    assert raw_segs[0].read_bytes()[: raw_layout.b_w1] == bytes([0x11]) * raw_layout.b_w1

    # 3. Flipping w13_normalized False -> True into the same dir must invalidate segments and cached scales.
    norm_loads: list[int] = []
    norm_packer = packer_mod.TieredExpertExtentPacker(_cfg(extents_dir))
    norm_packer.load_or_ingest(
        0,
        lambda: norm_loads.append(0) or _make_csf_prepared(w13_normalized=True, w1_fill=0x31, csf_fill=30),
        device=torch.device("cpu"),
    )
    assert norm_packer._reuse_existing is False
    assert norm_packer.can_reuse_cached_scales(1) is False
    norm_l1 = norm_packer.load_or_ingest(
        1,
        lambda: norm_loads.append(1) or _make_csf_prepared(w13_normalized=True, w1_fill=0x32, csf_fill=31),
        device=torch.device("cpu"),
    )
    _, norm_segs, norm_layout = norm_packer.finalize()
    assert norm_loads == [0, 1]
    assert json.loads(manifest_path.read_text())["w13_normalized"] is True
    assert torch.load(scales_path, map_location="cpu", weights_only=True)["w13_normalized"] is True
    assert norm_segs[0].read_bytes()[: norm_layout.b_w1] == bytes([0x31]) * norm_layout.b_w1
    assert torch.equal(norm_l1.w1_csf, torch.full((2, 32), 31, dtype=torch.uint8))

    # 4. Subsequent w13_normalized=True run reuses both segments and cached CSF scales.
    reuse_loads: list[int] = []
    reuse_packer = packer_mod.TieredExpertExtentPacker(_cfg(extents_dir))
    reuse_packer.load_or_ingest(
        0,
        lambda: reuse_loads.append(0) or _make_csf_prepared(w13_normalized=True, w1_fill=0x31, csf_fill=30),
        device=torch.device("cpu"),
    )
    assert reuse_packer._reuse_existing is True
    assert reuse_packer.can_reuse_cached_scales(1) is True
    reuse_l1 = reuse_packer.load_or_ingest(
        1,
        lambda: reuse_loads.append(1) or _make_csf_prepared(w13_normalized=True, w1_fill=0x32, csf_fill=31),
        device=torch.device("cpu"),
    )
    reuse_packer.finalize()
    assert reuse_loads == [0]
    assert torch.equal(reuse_l1.w1_csf, norm_l1.w1_csf)

    # 5. Mismatched layer_scales.pt w13_normalized is rejected even if extents_manifest.json matches.
    stale_scales = torch.load(scales_path, map_location="cpu", weights_only=True)
    stale_scales["w13_normalized"] = False
    torch.save(stale_scales, scales_path)
    bad_scales_packer = packer_mod.TieredExpertExtentPacker(_cfg(extents_dir))
    bad_scales_packer.load_or_ingest(
        0,
        lambda: _make_csf_prepared(w13_normalized=True, w1_fill=0x31, csf_fill=30),
        device=torch.device("cpu"),
    )
    assert bad_scales_packer._reuse_existing is True
    assert bad_scales_packer.can_reuse_cached_scales(1) is False
    bad_scales_packer.close()

    # 6. Flipping True -> False via attach_resident_layer rebuilds cleanly instead of failing byte verification.
    attach_packer = packer_mod.TieredExpertExtentPacker(_cfg(extents_dir))
    attach_packer.attach_resident_layer(0, _make_csf_prepared(w13_normalized=False, w1_fill=0x51, csf_fill=50))
    assert attach_packer._reuse_existing is False
    attach_packer.attach_resident_layer(1, _make_csf_prepared(w13_normalized=False, w1_fill=0x52, csf_fill=51))
    _, rebuilt_segs, rebuilt_layout = attach_packer.finalize()
    assert json.loads(manifest_path.read_text())["w13_normalized"] is False
    assert rebuilt_segs[0].read_bytes()[: rebuilt_layout.b_w1] == bytes([0x51]) * rebuilt_layout.b_w1

    # 7. Legacy manifest + scale cache without "w13_normalized" default to False:
    #    w13_normalized=False reuses seamlessly, while w13_normalized=True rejects and rebuilds.
    legacy_meta = json.loads(manifest_path.read_text())
    legacy_meta.pop("w13_normalized", None)
    manifest_path.write_text(json.dumps(legacy_meta))
    legacy_scales = torch.load(scales_path, map_location="cpu", weights_only=True)
    legacy_scales.pop("w13_normalized", None)
    torch.save(legacy_scales, scales_path)

    legacy_false = packer_mod.TieredExpertExtentPacker(_cfg(extents_dir))
    legacy_false.load_or_ingest(
        0,
        lambda: _make_csf_prepared(w13_normalized=False, w1_fill=0x51, csf_fill=50),
        device=torch.device("cpu"),
    )
    assert legacy_false._reuse_existing is True
    assert legacy_false.can_reuse_cached_scales(1) is True
    legacy_false.close()

    legacy_true = packer_mod.TieredExpertExtentPacker(_cfg(extents_dir))
    legacy_true.load_or_ingest(
        0,
        lambda: _make_csf_prepared(w13_normalized=True, w1_fill=0x61, csf_fill=60),
        device=torch.device("cpu"),
    )
    assert legacy_true._reuse_existing is False
    assert legacy_true.can_reuse_cached_scales(1) is False
    legacy_true.close()


def test_auto_predictor_mode_resolves_to_none_with_knapsack_for_multi_gpu(tmp_path, monkeypatch):
    """Multi-GPU auto offload defaults to demand-only ('none') while preserving published knapsack placement."""
    import huggingface_hub
    from hyperflare_recipes.parameters import ParameterContext, TieredMoeOffloadParameters
    from hyperflare_recipes.recipes.deepseek41.trellismx import TRELLISMX_PREDICTOR_MODEL_TAG

    downloads: list[dict[str, object]] = []

    def _fake_download(*, repo_id, filename, revision, cache_dir):
        downloads.append({
            "repo_id": repo_id,
            "filename": filename,
            "revision": revision,
            "cache_dir": cache_dir,
        })
        out = Path(cache_dir) / filename.replace("/", "_")
        out.write_bytes(b"ok")
        return str(out)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)

    # Recipes opting into multi-GPU demand-only (e.g. deepseek41) resolve TP=1 -> learned, TP>=2 -> none.
    params = TieredMoeOffloadParameters(
        enabled=True,
        default_predictor_model=TRELLISMX_PREDICTOR_MODEL_TAG,
        default_multi_gpu_predictor="none",
    )
    assert params.resolved_predictor_mode() == "learned"
    assert params.resolved_predictor_mode(world_size=1) == "learned"
    assert params.resolved_predictor_mode(world_size=2) == "none"
    assert params.resolved_predictor_mode(world_size=4) == "none"
    assert params.status_parts(ParameterContext(world_size=1, gpus=())) == ["tiered MoE offload (learned)"]
    assert params.status_parts(ParameterContext(world_size=2, gpus=())) == ["tiered MoE offload (none)"]

    # Recipes without default_multi_gpu_predictor (e.g. glm53, qwen38) preserve learned on TP>=2.
    default_params = TieredMoeOffloadParameters(
        enabled=True, default_predictor_model=TRELLISMX_PREDICTOR_MODEL_TAG,
    )
    assert default_params.resolved_predictor_mode(world_size=1) == "learned"
    assert default_params.resolved_predictor_mode(world_size=2) == "learned"
    assert default_params.status_parts(ParameterContext(world_size=2, gpus=())) == ["tiered MoE offload (learned)"]

    # Explicit overrides always win regardless of world_size.
    explicit_learned = TieredMoeOffloadParameters(
        enabled=True,
        predictor_mode="learned",
        default_predictor_model=TRELLISMX_PREDICTOR_MODEL_TAG,
        default_multi_gpu_predictor="none",
    )
    assert explicit_learned.resolved_predictor_mode(world_size=2) == "learned"
    explicit_direct = TieredMoeOffloadParameters(
        enabled=True,
        predictor_mode="direct",
        default_predictor_model=TRELLISMX_PREDICTOR_MODEL_TAG,
        default_multi_gpu_predictor="none",
    )
    assert explicit_direct.resolved_predictor_mode(world_size=2) == "direct"

    # Multi-GPU resolve_parameters resolves mode='none' AND fetches the pinned checkpoint for knapsack placement.
    tmx_rev = DEFAULT_PREDICTOR_REVISIONS[TRELLISMX_PREDICTOR_MODEL_TAG]
    resolved_tp2 = TieredMoeAttachment.resolve_parameters(
        params,
        model_tag=TRELLISMX_PREDICTOR_MODEL_TAG,
        hub_cache=tmp_path,
        world_size=2,
    )
    assert resolved_tp2.predictor_mode == "none"
    assert resolved_tp2.predictor_weights == str(tmp_path / f"{TRELLISMX_PREDICTOR_MODEL_TAG}_model.safetensors")
    assert downloads == [{
        "repo_id": DEFAULT_PREDICTOR_REPOSITORY,
        "filename": f"{TRELLISMX_PREDICTOR_MODEL_TAG}/model.safetensors",
        "revision": tmx_rev,
        "cache_dir": str(tmp_path),
    }]

    # identity_fields_for at world_size=2 reflects mode='none' + pinned knapsack weights ID.
    id_tp2 = TieredMoeAttachment.identity_fields_for(
        params, model_tag=TRELLISMX_PREDICTOR_MODEL_TAG, world_size=2,
    )
    assert id_tp2 == {
        "tiered_moe_offload": "none",
        "tiered_moe_weights": f"{DEFAULT_PREDICTOR_REPOSITORY}@{tmx_rev}:{TRELLISMX_PREDICTOR_MODEL_TAG}/model.safetensors",
    }

    # Explicit predictor_mode='none' without weights still performs zero network access.
    downloads.clear()
    explicit_none = TieredMoeOffloadParameters(
        enabled=True, predictor_mode="none", default_predictor_model=TRELLISMX_PREDICTOR_MODEL_TAG,
    )
    resolved_none = TieredMoeAttachment.resolve_parameters(
        explicit_none,
        model_tag=TRELLISMX_PREDICTOR_MODEL_TAG,
        hub_cache=tmp_path,
        world_size=2,
    )
    assert resolved_none.predictor_mode == "none"
    assert resolved_none.predictor_weights is None
    assert downloads == []

    # Invalid default_multi_gpu_predictor fails fast at parameter construction.
    with pytest.raises(ValueError, match="default_multi_gpu_predictor"):
        TieredMoeOffloadParameters(enabled=True, default_multi_gpu_predictor="invalid")


def test_trellis_p8_demand_only_single_pass_decode_tokens_and_capped_unpack_scratch(tmp_path, monkeypatch):
    """Demand-only TrellisMX P8 runs single-pass decode up to s_active_decode // top_k and caps unpack scratch to 16."""
    import hyperflare_recipes.components.tiered_moe.experts as experts_mod
    import hyperflare_recipes.components.tiered_moe.runtime as runtime_mod
    from hyperflare_recipes.components.tiered_moe.packer import OffloadedTrellisLayer

    assert runtime_mod.TRELLIS_UNPACK_SCRATCH_SLOTS == 16

    monkeypatch.setattr(experts_mod, "PreparedRoutedExperts", lambda *a, **kw: SimpleNamespace(plan="stub_plan"))

    E, H, inter, top_k = 384, 64, 32, 6
    p8_rt = SimpleNamespace(
        w13_expert_base_upload=torch.zeros((2 * E,), dtype=torch.int64),
        w2_expert_base=torch.zeros((E,), dtype=torch.int64),
    )
    z = torch.zeros((1,), dtype=torch.uint8)
    lay = OffloadedTrellisLayer(
        w13_sfb=z, w2_sfb=z, scale_component_packed=z,
        ones=torch.ones((1,), dtype=torch.float32),
        expert_rate=torch.zeros((E,), dtype=torch.int32),
        sentinel=z, zero_lut=z, zero_rotation=z,
        num_experts=E, hidden_size=H, intermediate_size=inter,
        global_intermediate_size=inter, top_k=top_k, swiglu_limit=7.0, layer=0,
    )
    lay.bind_p8_runtime(p8_rt, {})

    def _build(predictor_mode: str, tokens: int) -> PreparedTieredRoutedExperts:
        cfg = TieredMoeConfig(
            num_layers=1,
            num_experts=E,
            hidden_size=H,
            intermediate_size=inter,
            top_k=top_k,
            extents_dir=tmp_path / "extents",
            predictor_mode=predictor_mode,
            predictor_weights_path=tmp_path / "pred.safetensors" if predictor_mode == "learned" else None,
            s_active_decode=128,
            s_active_prefill=128,
            max_decode_tokens=8,
        )
        rt = SimpleNamespace(
            stream_handle=0,
            is_trellis_p8=True,
            layout=SimpleNamespace(atoms_per_expert=3, atom_bytes=0, sfb_aligned_bytes=0, i_atom=0, n64_repack=False),
            config=cfg,
            layer_scales=(lay,),
            horizons_for_layer=lambda _l: (-1, -1),
            router_weights=(),
            router_biases=(),
            layer_pred_weights={},
            layer_pred_meta={},
            shadow_shared_weights=[],
            layer_inv_h_scale={},
            trellis_layer_experts=(object(),),
        )
        src = torch.zeros((tokens, H), dtype=torch.bfloat16)
        ids = torch.zeros((tokens, top_k), dtype=torch.int32)
        wts = torch.full((tokens, top_k), 1.0 / top_k, dtype=torch.float32)
        out = torch.zeros((tokens, H), dtype=torch.bfloat16)
        return PreparedTieredRoutedExperts(src, rt, 0, ids, wts, out, session=None, name="l0.experts")

    # Demand-only TrellisMX P8 handles up to 128 // 6 = 21 tokens in a single pass.
    assert _build("none", 16).is_tiled_prefill is False
    assert _build("none", 21).is_tiled_prefill is False
    assert _build("none", 22).is_tiled_prefill is True

    # Learned predictor preserves max_decode_tokens=8 bound because predictor scratch is MAX_T=8.
    assert _build("learned", 8).is_tiled_prefill is False
    assert _build("learned", 9).is_tiled_prefill is True


def test_qwen38_identity_handles_devices_none_with_offload_enabled(tmp_path):
    """qwen38._identity uses world_size rather than len(config.devices) when devices is None."""
    from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig as Qwen38PrepConfig, _identity
    from hyperflare_recipes.recipes.qwen38.recipe import Qwen38Parameters

    manifest = SimpleNamespace(
        headers_sha256="h0",
        metadata_sha256={"config.json": "c0"},
    )
    cfg = Qwen38PrepConfig(
        devices=None,
        parameters=Qwen38Parameters(
            tiered_moe_offload=TieredMoeOffloadParameters(enabled=True, default_predictor_model="qwen38"),
        ),
    )
    digest_tp1 = _identity(manifest, 1, config=cfg)
    digest_tp2 = _identity(manifest, 2, config=cfg)
    assert isinstance(digest_tp1, str) and len(digest_tp1) == 64
    assert digest_tp1 != digest_tp2


def test_unified_offload_isolates_resident_max_concurrency_and_supports_offload_max_concurrency(tmp_path):
    """Unified offload strips resident concurrency/speculation caps and honors --offload-max-concurrency."""
    from dataclasses import replace
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, flags_from_extra_args
    from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE

    sm120 = (SimpleNamespace(capability=(12, 0)),)
    explicit_res = frozenset({
        "--max-concurrency",
        "--speculative-token-capacity",
        "--speculative-graph-budget",
        "--enable-offload",
    })
    base_spec = replace(
        QWEN4_35B_RECIPE.parameters.speculation,
        method="dflash2",
        draft_tokens=7,
        token_capacity=128,
        graph_budget=64,
    )
    root = replace(
        QWEN4_35B_RECIPE.parameters,
        max_concurrency=64,
        speculation=base_spec,
        tiered_moe_offload=replace(
            QWEN4_35B_RECIPE.parameters.tiered_moe_offload,
            enabled=True,
            offload_only=False,
        ),
    )
    ctx_tp2 = ParameterContext(
        recipe=QWEN4_35B_RECIPE,
        root=root,
        defaults=QWEN4_35B_RECIPE.parameters,
        gpus=sm120,
        world_size=2,
        tp_sizes=(1, 2),
        explicit_flags=explicit_res,
        command="export",
    )
    entries = root.unified_export_entries(ctx_tp2, kernel_cache=tmp_path / "k")
    assert entries is not None and [e.label for e in entries] == ["resident", "offload"]
    res_entry, off_entry = entries

    # Resident retains explicit concurrency=64 and speculation caps.
    assert res_entry.parameters.max_concurrency == 64
    assert res_entry.parameters.speculation.token_capacity == 128
    assert res_entry.parameters.speculation.graph_budget == 64
    assert "--offload-max-concurrency" in res_entry.strip_flags
    assert "--max-concurrency" not in res_entry.strip_flags

    # Offload strips resident concurrency/speculation flags and clamps to default 4 / 8 / None.
    assert "--max-concurrency" in off_entry.strip_flags
    assert "--speculative-token-capacity" in off_entry.strip_flags
    assert "--speculative-graph-budget" in off_entry.strip_flags
    assert off_entry.parameters.max_concurrency == 4
    assert off_entry.parameters.speculation.token_capacity == 8
    assert off_entry.parameters.speculation.graph_budget is None
    assert "--max-concurrency" not in off_entry.extra_args

    # Per-TP --offload-max-concurrency 1:4,2:8 resolves 4 for TP1-pool and 8 for TP2-pool.
    root_sched = replace(
        root,
        tiered_moe_offload=replace(root.tiered_moe_offload, offload_max_concurrency="1:4,2:8"),
    )
    for tp, expected_off_mc in ((1, 4), (2, 8)):
        tp_ctx = replace(ctx_tp2, root=root_sched, world_size=tp, explicit_flags=explicit_res | {"--offload-max-concurrency"})
        root_sched.tiered_moe_offload.validate(tp_ctx)
        res_e, off_e = root_sched.unified_export_entries(tp_ctx, kernel_cache=tmp_path / "k")
        assert res_e.parameters.max_concurrency == 64
        assert off_e.parameters.max_concurrency == expected_off_mc
        assert off_e.parameters.tiered_moe_offload.offload_max_concurrency is None
        assert off_e.extra_args[-2:] == ("--max-concurrency", str(expected_off_mc))
        if expected_off_mc <= 4:
            assert off_e.parameters.speculation.packed_verification is False
            assert off_e.parameters.speculation.graph_budget is None
        else:
            assert off_e.parameters.speculation.packed_verification is True
            assert off_e.parameters.speculation.graph_budget == off_e.parameters.speculation.effective_graph_budget(expected_off_mc)
            assert off_e.parameters.speculation.graph_budget != 64
        # Validating resolved child parameters with derived explicit_flags succeeds cleanly.
        child_explicit = (tp_ctx.explicit_flags - frozenset(off_e.strip_flags)) | flags_from_extra_args(off_e.extra_args)
        off_e.parameters.tiered_moe_offload.validate(
            replace(tp_ctx, root=off_e.parameters, explicit_flags=child_explicit)
        )

    # Parent CLI values below offload defaults do not leak into stripped offload child plans.
    low_parent = replace(
        root,
        max_concurrency=2,
        speculation=replace(base_spec, token_capacity=6),
        tiered_moe_offload=replace(root.tiered_moe_offload, offload_max_concurrency="2:8"),
    )
    tp1_low_ctx = replace(ctx_tp2, root=low_parent, world_size=1, explicit_flags=explicit_res | {"--offload-max-concurrency"})
    res_low, off_low = low_parent.unified_export_entries(tp1_low_ctx, kernel_cache=tmp_path / "k")
    assert res_low.parameters.max_concurrency == 2
    assert off_low.parameters.max_concurrency == 4
    assert off_low.parameters.speculation.token_capacity == 8
    assert "--max-concurrency" not in off_low.extra_args

    tp2_low_ctx = replace(ctx_tp2, root=low_parent, world_size=2, explicit_flags=explicit_res | {"--offload-max-concurrency"})
    _, off_tp2 = low_parent.unified_export_entries(tp2_low_ctx, kernel_cache=tmp_path / "k")
    assert off_tp2.parameters.max_concurrency == 8
    assert off_tp2.extra_args[-2:] == ("--max-concurrency", "8")

    # End-to-end CLI resolution rejects conflicting --max-concurrency + --offload-max-concurrency on --offload-only,
    # accepts non-conflicting --offload-only --offload-max-concurrency, and rejects per-TP schedules on non-export.
    from ignition.cli import parse_args, preparation
    from hyperflare_recipes.recipes import recipes as all_recipes, resolve as resolve_model

    model = resolve_model("qwen3.8-flash")
    conflict_args = parse_args(
        ["export", "qwen3.8-flash", "--enable-offload", "--offload-only",
         "--max-concurrency", "16", "--offload-max-concurrency", "8"],
        recipes=all_recipes(),
    )
    with pytest.raises(UsageError, match="cannot accompany explicit --max-concurrency"):
        preparation.resolve_parameters(model, conflict_args, None)

    direct_offload_args = parse_args(
        ["export", "qwen3.8-flash", "--enable-offload", "--offload-only", "--offload-max-concurrency", "8"],
        recipes=all_recipes(),
    )
    direct_resolved = preparation.resolve_parameters(model, direct_offload_args, None)
    assert direct_resolved.max_concurrency == 8
    assert direct_resolved.tiered_moe_offload.offload_max_concurrency == "8"

    bench_sched_args = parse_args(
        ["bench", "qwen3.8-flash", "--enable-offload", "--offload-max-concurrency", "1:4"],
        recipes=all_recipes(),
    )
    with pytest.raises(UsageError, match="ignition export with --tp only"):
        preparation.resolve_parameters(model, bench_sched_args, None)

    offload_only_sched_args = parse_args(
        ["export", "qwen3.8-flash", "--tp", "1,2", "--enable-offload", "--offload-only",
         "--offload-max-concurrency", "1:4,2:8"],
        recipes=all_recipes(),
    )
    with pytest.raises(UsageError, match="use --max-concurrency TP:N,... with --offload-only"):
        preparation.resolve_parameters(
            model, offload_only_sched_args, None, tp_sizes=(1, 2), world_size=1, command="export",
        )

    offload_only_mc_sched_args = parse_args(
        ["export", "qwen3.8-flash", "--tp", "1,2", "--enable-offload", "--offload-only",
         "--max-concurrency", "1:4,2:8"],
        recipes=all_recipes(),
    )
    for tp, expected_mc in ((1, 4), (2, 8)):
        resolved_tp = preparation.resolve_parameters(
            model, offload_only_mc_sched_args, None, tp_sizes=(1, 2), world_size=tp, command="export",
        )
        assert resolved_tp.max_concurrency == expected_mc

    # Validation rejections.
    disabled = replace(root.tiered_moe_offload, enabled=False, offload_max_concurrency="4")
    with pytest.raises(UsageError, match="requires --enable-offload"):
        disabled.validate(ctx_tp2)
    bad_tp = replace(root.tiered_moe_offload, offload_max_concurrency="4:8")
    with pytest.raises(UsageError, match="outside --tp"):
        bad_tp.validate(ctx_tp2)
    conflict = replace(root.tiered_moe_offload, offload_only=True, offload_max_concurrency="8")
    with pytest.raises(UsageError, match="cannot accompany explicit --max-concurrency"):
        conflict.validate(ctx_tp2)

    # Explicit --image-concurrency exceeding resolved offload concurrency clamps consistently
    # in both parent planning and rewritten child argv, while --offload-only rejects mismatches.
    from ignition.cli import export_option_arities
    from ignition.cli.serve import _rewrite_export_argv
    from ignition.parameters import explicit_flags_from_args

    img_raw = [
        "export",
        "qwen3.8-flash",
        "--enable-offload",
        "--max-concurrency",
        "32",
        "--image-concurrency",
        "4",
        "--offload-max-concurrency",
        "2",
    ]
    img_args = parse_args(img_raw, recipes=all_recipes())
    img_resolved = preparation.resolve_parameters(model, img_args, None, world_size=1, command="export")
    img_ctx = ParameterContext(
        recipe=model.recipe,
        checkpoint=model.checkpoint,
        root=img_resolved,
        defaults=model.recipe.parameters,
        gpus=sm120,
        world_size=1,
        explicit_flags=explicit_flags_from_args(img_args),
        command="export",
    )
    img_res, img_off = img_resolved.unified_export_entries(img_ctx, kernel_cache=tmp_path / "k")
    assert img_res.parameters.max_concurrency == 32
    assert img_res.parameters.vision.image_concurrency == 4
    assert img_off.parameters.max_concurrency == 2
    assert img_off.parameters.vision.image_concurrency == 2
    assert "--image-concurrency" in img_off.strip_flags
    assert "--image-concurrency" in img_off.extra_args
    assert img_off.extra_args[-2:] == ("--max-concurrency", "2")
    arities = {**export_option_arities(), **getattr(img_args, "_option_arities", {})}
    img_child_argv = _rewrite_export_argv(
        img_raw,
        arities=arities,
        strip_flags=img_off.strip_flags,
        extra_args=img_off.extra_args,
        destination=tmp_path / "img-offload",
    )
    img_child_args = parse_args(img_child_argv, recipes=all_recipes())
    img_child_resolved = preparation.resolve_parameters(
        model, img_child_args, None, world_size=1, command="export",
    )
    assert img_child_resolved.max_concurrency == img_off.parameters.max_concurrency == 2
    assert img_child_resolved.vision.image_concurrency == img_off.parameters.vision.image_concurrency == 2

    # Implicit offload clamp without --offload-max-concurrency also keeps parent/child image_concurrency in sync.
    imp_img_raw = [
        "export",
        "qwen3.8-flash",
        "--enable-offload",
        "--max-concurrency",
        "32",
        "--image-concurrency",
        "8",
    ]
    imp_img_args = parse_args(imp_img_raw, recipes=all_recipes())
    imp_img_resolved = preparation.resolve_parameters(model, imp_img_args, None, world_size=1, command="export")
    imp_img_ctx = replace(img_ctx, root=imp_img_resolved, explicit_flags=explicit_flags_from_args(imp_img_args))
    imp_res, imp_off = imp_img_resolved.unified_export_entries(imp_img_ctx, kernel_cache=tmp_path / "k")
    assert imp_res.parameters.vision.image_concurrency == 8
    assert imp_off.parameters.max_concurrency == 4
    assert imp_off.parameters.vision.image_concurrency == 4
    assert "--image-concurrency" in imp_off.strip_flags
    imp_child_argv = _rewrite_export_argv(
        imp_img_raw,
        arities=arities,
        strip_flags=imp_off.strip_flags,
        extra_args=imp_off.extra_args,
        destination=tmp_path / "img-offload-implicit",
    )
    imp_child_resolved = preparation.resolve_parameters(
        model, parse_args(imp_child_argv, recipes=all_recipes()), None, world_size=1, command="export",
    )
    assert imp_child_resolved.max_concurrency == 4
    assert imp_child_resolved.vision.image_concurrency == 4

    # Per-TP --offload-max-concurrency 1:2,2:8 clamps --image-concurrency 4 only at TP1.
    tp_img_raw = [
        "export",
        "qwen3.8-flash",
        "--tp",
        "1,2",
        "--enable-offload",
        "--max-concurrency",
        "1:32,2:64",
        "--image-concurrency",
        "4",
        "--offload-max-concurrency",
        "1:2,2:8",
    ]
    tp_img_args = parse_args(tp_img_raw, recipes=all_recipes())
    tp_img_arities = {**export_option_arities(), **getattr(tp_img_args, "_option_arities", {})}
    for tp, expected_off_mc, expected_off_img in ((1, 2, 2), (2, 8, 4)):
        tp_resolved = preparation.resolve_parameters(
            model, tp_img_args, None, tp_sizes=(1, 2), world_size=tp, command="export",
        )
        tp_ctx_i = ParameterContext(
            recipe=model.recipe,
            checkpoint=model.checkpoint,
            root=tp_resolved,
            defaults=model.recipe.parameters,
            gpus=sm120 * tp,
            world_size=tp,
            tp_sizes=(1, 2),
            explicit_flags=explicit_flags_from_args(tp_img_args),
            command="export",
        )
        _, tp_off = tp_resolved.unified_export_entries(tp_ctx_i, kernel_cache=tmp_path / "k")
        assert tp_off.parameters.max_concurrency == expected_off_mc
        assert tp_off.parameters.vision.image_concurrency == expected_off_img
        if expected_off_img < 4:
            assert "--image-concurrency" in tp_off.strip_flags
        else:
            assert "--image-concurrency" not in tp_off.strip_flags
        tp_child_argv = _rewrite_export_argv(
            tp_img_raw,
            arities=tp_img_arities,
            strip_flags=tuple(set(tp_off.strip_flags) | {"--tp"}),
            extra_args=tp_off.extra_args,
            destination=tmp_path / f"img-offload-tp{tp}",
        )
        tp_child_args = parse_args(tp_child_argv, recipes=all_recipes())
        tp_child_resolved = preparation.resolve_parameters(
            model, tp_child_args, None, world_size=tp, command="export",
        )
        assert tp_child_resolved.max_concurrency == expected_off_mc
        assert tp_child_resolved.vision.image_concurrency == expected_off_img

    # Standalone --offload-only with explicit --offload-max-concurrency < --image-concurrency rejects.
    bad_offload_img_args = parse_args(
        [
            "export",
            "qwen3.8-flash",
            "--enable-offload",
            "--offload-only",
            "--offload-max-concurrency",
            "2",
            "--image-concurrency",
            "4",
        ],
        recipes=all_recipes(),
    )
    with pytest.raises(UsageError, match="--image-concurrency"):
        preparation.resolve_parameters(model, bad_offload_img_args, None, world_size=1, command="export")

    # reproduction_args() preserves --offload-max-concurrency on unified exports and omits it
    # on --offload-only and non-export commands so replay never collides with --max-concurrency.
    uni_repro_args = parse_args(
        [
            "export",
            "qwen3.8-flash",
            "--enable-offload",
            "--max-concurrency",
            "32",
            "--offload-max-concurrency",
            "8",
        ],
        recipes=all_recipes(),
    )
    uni_resolved = preparation.resolve_parameters(model, uni_repro_args, None, world_size=1, command="export")
    assert uni_resolved.to_dict()["offload_max_concurrency"] == "8"
    uni_ctx = ParameterContext(
        recipe=model.recipe,
        checkpoint=model.checkpoint,
        root=uni_resolved,
        defaults=model.recipe.parameters,
        world_size=1,
        command="export",
    )
    uni_repro = uni_resolved.reproduction_args(uni_ctx)
    assert "--offload-max-concurrency" in uni_repro
    assert uni_repro[uni_repro.index("--offload-max-concurrency") + 1] == "8"
    replay_uni = preparation.resolve_parameters(
        model, parse_args(["export", "qwen3.8-flash", *uni_repro], recipes=all_recipes()),
        None, world_size=1, command="export",
    )
    replay_res, replay_off = replay_uni.unified_export_entries(
        replace(uni_ctx, root=replay_uni, explicit_flags=frozenset({"--max-concurrency", "--enable-offload", "--offload-max-concurrency"})),
        kernel_cache=tmp_path / "k",
    )
    assert replay_res.parameters.max_concurrency == 32
    assert replay_off.parameters.max_concurrency == 8

    for direct_mc in ("8", "32"):
        off_only_args = parse_args(
            ["export", "qwen3.8-flash", "--enable-offload", "--offload-only", "--offload-max-concurrency", direct_mc],
            recipes=all_recipes(),
        )
        off_only_resolved = preparation.resolve_parameters(
            model, off_only_args, None, world_size=1, command="export",
        )
        off_only_repro = off_only_resolved.reproduction_args(
            ParameterContext(
                recipe=model.recipe,
                checkpoint=model.checkpoint,
                root=off_only_resolved,
                defaults=model.recipe.parameters,
                world_size=1,
            )
        )
        assert "--offload-max-concurrency" not in off_only_repro
        assert ["--max-concurrency", direct_mc] == off_only_repro[
            off_only_repro.index("--max-concurrency") : off_only_repro.index("--max-concurrency") + 2
        ]
        replayed_off_only = preparation.resolve_parameters(
            model,
            parse_args(["export", "qwen3.8-flash", *off_only_repro], recipes=all_recipes()),
            None,
            world_size=1,
            command="export",
        )
        assert replayed_off_only.max_concurrency == int(direct_mc)

    bench_off_args = parse_args(
        ["bench", "qwen3.8-flash", "--enable-offload", "--offload-max-concurrency", "8"],
        recipes=all_recipes(),
    )
    bench_resolved = preparation.resolve_parameters(model, bench_off_args, None, world_size=1, command="bench")
    bench_repro = bench_resolved.reproduction_args(
        ParameterContext(
            recipe=model.recipe,
            checkpoint=model.checkpoint,
            root=bench_resolved,
            defaults=model.recipe.parameters,
            world_size=1,
            command="bench",
        )
    )
    assert "--offload-max-concurrency" not in bench_repro
    replayed_bench = preparation.resolve_parameters(
        model,
        parse_args(["bench", "qwen3.8-flash", *bench_repro], recipes=all_recipes()),
        None,
        world_size=1,
        command="bench",
    )
    assert replayed_bench.max_concurrency == 8


def test_resident_csf_destination_metadata_and_direct_pool_guard(monkeypatch):
    """Resident CSF destination=1 disables direct-pool NVFP4, emits manifest metadata, and rejects invalid destinations."""
    from dataclasses import replace
    from hyperflare_recipes.components.tiered_moe.ops import (
        _op_expand_csf_scales,
        precompile_staged_csf_scales,
    )
    from hyperflare_recipes.components.tiered_moe.packer import ExpertSlabLayout
    from hyperflare_recipes.components.tiered_moe.runtime import (
        TieredMoeAttachment,
        direct_pool_nvfp4_slab_compatible,
    )

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    base_layout = ExpertSlabLayout(
        w1_shape=(1024, 1024),
        w2_shape=(2048, 256),
        w1s_shape=(1024, 128),
        w2s_shape=(2048, 32),
        w1_dtype=torch.uint8,
        w2_dtype=torch.uint8,
        w1s_dtype=torch.float8_e4m3fn,
        w2s_dtype=torch.float8_e4m3fn,
        b_w1=1024 * 1024,
        b_w2=2048 * 256,
        b_w1s=0,
        b_w2s=0,
        slab_bytes=((1024 * 1024 + 2048 * 256 + 4095) // 4096) * 4096,
        template_impl_type=object,
        template_impl_plan=SimpleNamespace(quant_modes=("nvfp4",), activation="silu", w13_layout="w13"),
        template_outer_plan=SimpleNamespace(),
        csf_resident_scales=True,
        csf_destination=0,
    )
    assert direct_pool_nvfp4_slab_compatible(
        base_layout, hidden=2048, inter=512, device=torch.device("cuda:0"), csf_resident=True
    ) is True
    assert direct_pool_nvfp4_slab_compatible(
        replace(base_layout, csf_destination=1),
        hidden=2048, inter=512, device=torch.device("cuda:0"), csf_resident=True,
    ) is False

    from hyperflare_recipes.parameters import TieredMoeOffloadParameters

    offload_params = TieredMoeOffloadParameters(enabled=True, predictor_mode="none")
    att_d0 = TieredMoeAttachment(
        offload_params,
        packer=SimpleNamespace(layout=base_layout, uses_canonical_atoms=False, trellis_layout=None),
    )
    fields_d0 = att_d0.identity_fields()
    assert fields_d0["tiered_moe_csf_resident"] == "1"
    assert "tiered_moe_csf_destination" not in fields_d0

    att_d1 = TieredMoeAttachment(
        offload_params,
        packer=SimpleNamespace(layout=replace(base_layout, csf_destination=1), uses_canonical_atoms=False, trellis_layout=None),
    )
    fields_d1 = att_d1.identity_fields()
    assert fields_d1["tiered_moe_csf_resident"] == "1"
    assert fields_d1["tiered_moe_csf_destination"] == "1"

    empty_u8 = torch.empty((1,), dtype=torch.uint8)
    empty_i32 = torch.empty((1,), dtype=torch.int32)
    with pytest.raises(ValueError, match="unsupported resident CSF destination"):
        _op_expand_csf_scales(
            empty_u8, empty_u8, empty_i32, empty_i32, empty_i32, empty_i32,
            empty_u8, empty_u8, empty_u8, empty_u8,
            1, 256, 128, 256, 1, "/tmp", 2,
        )
    with pytest.raises(ValueError, match="unsupported resident CSF destination"):
        precompile_staged_csf_scales(
            empty_u8, empty_u8, hidden=256, inter=128, num_experts=1, csf_destination=2,
        )

    from hyperflare_recipes.components.tiered_moe.packer import TieredExpertExtentPacker, TieredMoeConfig

    cfg_unaligned = TieredMoeConfig(
        num_layers=1, num_experts=4, hidden_size=2560, intermediate_size=160, top_k=2,
        extents_dir=Path("/tmp/csf-fallback-meta-unused"), predictor_mode="none",
    )
    packer = TieredExpertExtentPacker(cfg_unaligned)
    stub_impl = SimpleNamespace(plan=SimpleNamespace(activation="silu"))
    assert packer._scale_layout_metadata(stub_impl, None, None, csf_resident=True, csf_destination=0) == (
        (384, 160), (2560, 12), torch.float8_e4m3fn, torch.float8_e4m3fn,
    )
    assert packer._scale_layout_metadata(stub_impl, None, None, csf_resident=True, csf_destination=1) == (
        (160, 320), (10, 2560), torch.float8_e4m3fn, torch.float8_e4m3fn,
    )

    # Resident CSF layers with a repacked representation and missing blockscale tensors raise ValueError (not AttributeError).
    from b12x.moe import fused_moe

    dummy_t = torch.empty((4, 16), dtype=torch.uint8)
    bad_rep_impl = SimpleNamespace(
        nvfp4_csf=SimpleNamespace(
            first=SimpleNamespace(scales=SimpleNamespace(destination=1)),
            second=SimpleNamespace(scales=SimpleNamespace(destination=1)),
        ),
        representation=SimpleNamespace(
            value=SimpleNamespace(w13=dummy_t, w2=dummy_t, w13_scale=dummy_t, w2_scale=dummy_t),
        ),
        w1_fp4=dummy_t,
        w2_fp4=dummy_t,
        w1_blockscale=None,
        w2_blockscale=None,
        plan=SimpleNamespace(quant_modes=("nvfp4",), activation="silu"),
    )
    bad_prepared = object.__new__(fused_moe.PreparedExperts)
    object.__setattr__(bad_prepared, "_impl", bad_rep_impl)
    with pytest.raises(ValueError, match="repacked expert representation must alias"):
        packer.ingest_layer(0, bad_prepared, device=torch.device("cpu"))



def test_direct_pool_w4a8_slab_compatible_and_supports_fallback_cpu(monkeypatch, tmp_path) -> None:
    """Verify W4A8 direct-pool slab hardening, symbol/max_decode_tokens fallback, and ensure_staging sizing."""
    from dataclasses import replace as dc_replace
    from b12x.moe import fused_moe
    from hyperflare_recipes.components.tiered_moe.packer import ExpertSlabLayout, TieredMoeConfig, _RepresentationSpec
    from hyperflare_recipes.components.tiered_moe.experts import PreparedTieredRoutedExperts
    from hyperflare_recipes.components.tiered_moe.runtime import (
        TieredMoeRuntime,
        direct_pool_w4a8_slab_compatible,
        probe_direct_pool_w4a8_support,
    )

    hidden, inter = 768, 4096
    kt13 = hidden // 128
    nt13_ungated = -(-inter // 256)
    kt2 = -(-inter // 128)
    nt2 = hidden // 256
    b_w1 = nt13_ungated * kt13 * 16384
    b_w2 = nt2 * kt2 * 16384
    b_w1s = nt13_ungated * kt13 * 1024
    b_w2s = nt2 * kt2 * 1024
    slab_bytes = ((b_w1 + b_w2 + b_w1s + b_w2s + 4095) // 4096) * 4096

    rep_spec = _RepresentationSpec(
        rep_cls=object,
        quant_mode="w4a8_mx",
        layout=None,
        val_cls=object,
        field_names=("w13_rp", "w2_rp", "w13_sfb", "w2_sfb"),
        has_global_scales=False,
        workspace_spec=None,
        scalar_meta={},
    )
    outer_plan = SimpleNamespace(activation=SimpleNamespace(nonlinearity="clamped_relu2", relu2_clamp_scale=16.0))
    impl_plan = SimpleNamespace(activation="clamped_relu2", w13_layout="w31", relu2_clamp_scale=16.0)
    base_layout = ExpertSlabLayout(
        b_w1=b_w1,
        b_w2=b_w2,
        b_w1s=b_w1s,
        b_w2s=b_w2s,
        slab_bytes=slab_bytes,
        w1_shape=(b_w1,),
        w2_shape=(b_w2,),
        w1s_shape=(b_w1s,),
        w2s_shape=(b_w2s,),
        w1_dtype=torch.uint8,
        w2_dtype=torch.uint8,
        w1s_dtype=torch.uint8,
        w2s_dtype=torch.uint8,
        template_outer_plan=outer_plan,
        template_impl_plan=impl_plan,
        template_impl_type=object,
        template_rep_spec=rep_spec,
        template_w13_normalized=False,
        atoms_per_expert=0,
        n64_repack=False,
        weight_pack="standard",
    )

    # Positive ungated clamped_relu2 case (device=None skips CUDA probe on CPU-only test host).
    assert direct_pool_w4a8_slab_compatible(base_layout, hidden=hidden, inter=inter, device=None) is True

    # Negative: missing template_rep_spec or wrong quant_mode or wrong field_names.
    assert direct_pool_w4a8_slab_compatible(
        dc_replace(base_layout, template_rep_spec=None), hidden=hidden, inter=inter, device=None
    ) is False
    assert direct_pool_w4a8_slab_compatible(
        dc_replace(base_layout, template_rep_spec=dc_replace(rep_spec, quant_mode="nvfp4")),
        hidden=hidden, inter=inter, device=None,
    ) is False
    assert direct_pool_w4a8_slab_compatible(
        dc_replace(base_layout, template_rep_spec=dc_replace(rep_spec, field_names=("w1", "w2", "w1s", "w2s"))),
        hidden=hidden, inter=inter, device=None,
    ) is False

    # Negative: n64_repack enabled.
    assert direct_pool_w4a8_slab_compatible(
        dc_replace(base_layout, n64_repack=True), hidden=hidden, inter=inter, device=None
    ) is False

    # Negative: unaligned slab_bytes or unaligned offsets.
    assert direct_pool_w4a8_slab_compatible(
        dc_replace(base_layout, slab_bytes=slab_bytes + 8), hidden=hidden, inter=inter, device=None
    ) is False
    assert direct_pool_w4a8_slab_compatible(
        dc_replace(base_layout, b_w1=b_w1 + 8), hidden=hidden, inter=inter, device=None
    ) is False

    # Gated silu requires w13_layout == "w31" (and not normalized to "w13").
    nt13_gated = -(-(2 * inter) // 256)
    gb_w1 = nt13_gated * kt13 * 16384
    gb_w1s = nt13_gated * kt13 * 1024
    g_slab = ((gb_w1 + b_w2 + gb_w1s + b_w2s + 4095) // 4096) * 4096
    gated_w31 = dc_replace(
        base_layout,
        b_w1=gb_w1,
        b_w1s=gb_w1s,
        slab_bytes=g_slab,
        template_outer_plan=SimpleNamespace(activation=SimpleNamespace(nonlinearity="silu", relu2_clamp_scale=None)),
        template_impl_plan=SimpleNamespace(activation="silu", w13_layout="w31", relu2_clamp_scale=None),
        template_w13_normalized=False,
    )
    assert direct_pool_w4a8_slab_compatible(gated_w31, hidden=hidden, inter=inter, device=None) is True
    assert direct_pool_w4a8_slab_compatible(
        dc_replace(gated_w31, template_w13_normalized=True), hidden=hidden, inter=inter, device=None
    ) is False
    assert direct_pool_w4a8_slab_compatible(
        dc_replace(gated_w31, template_impl_plan=SimpleNamespace(activation="silu", w13_layout="w13", relu2_clamp_scale=None)),
        hidden=hidden, inter=inter, device=None,
    ) is False

    # probe_direct_pool_w4a8_support probes EVERY m in range(1, min(max_decode_tokens, 16) + 1)
    # and distinguishes any_decode_supported (for m <= 16) from all_decode_supported.
    cfg_ok = TieredMoeConfig(
        num_layers=1, num_experts=512, hidden_size=hidden, intermediate_size=inter, top_k=10,
        extents_dir=tmp_path / "ext_ok", predictor_mode="none",
        s_active_decode=160, s_active_prefill=64, max_decode_tokens=16,
    )
    cfg_over = dc_replace(cfg_ok, max_decode_tokens=20)
    assert probe_direct_pool_w4a8_support(cfg_ok, base_layout, None) == (True, True)

    # (a) max_decode_tokens > 16 still enables direct_pool_w4a8_decode for m <= 16 while
    # disabling all_decode_direct_pool_w4a8 so ensure_staging() keeps s_active_max.
    assert probe_direct_pool_w4a8_support(cfg_over, base_layout, None) == (True, False)

    # (b) Intermediate m failure (e.g. m=8 returns False while m=1 and m=16 pass) disables
    # all_decode_direct_pool_w4a8 while keeping direct_pool_w4a8_decode enabled for passing m.
    import hyperflare_recipes.components.tiered_moe.runtime as runtime_mod

    probed_ms: list[int] = []

    def _fail_m8(**kwargs):
        m = int(kwargs["m"])
        probed_ms.append(m)
        return m != 8

    with monkeypatch.context() as mp:
        mp.setattr(runtime_mod.fused_moe, "w4a8_tiny_decode_direct_pool_supported", _fail_m8)
        assert probe_direct_pool_w4a8_support(cfg_ok, base_layout, None) == (True, False)
        assert probed_ms == list(range(1, 17))

    # Fallback when fused_moe lacks w4a8_tiny_decode_direct_pool_supported.
    with monkeypatch.context() as mp:
        mp.setattr(runtime_mod, "fused_moe", SimpleNamespace())
        assert probe_direct_pool_w4a8_support(cfg_ok, base_layout, None) == (False, False)

    # Confirm ensure_staging shrinks to s_active_prefill ONLY when all_decode_direct_pool_w4a8=True,
    # max_decode_tokens<=16, and min_slots <= s_active_prefill.
    from dataclasses import dataclass as dc_dataclass

    @dc_dataclass(frozen=True)
    class _FakePlan:
        num_experts: int

    @dc_dataclass(frozen=True)
    class _FakeOuterPlan:
        geometry: _FakePlan
        _impl: _FakePlan

    def _make_probe_rt(
        cfg: TieredMoeConfig,
        *,
        direct_pool_w4a8_decode: bool,
        all_decode_direct_pool_w4a8: bool,
    ) -> TieredMoeRuntime:
        rt = object.__new__(TieredMoeRuntime)
        rt.config = cfg
        rt.device = torch.device("cpu")
        rt.direct_pool_w4a8_decode = direct_pool_w4a8_decode
        rt.all_decode_direct_pool_w4a8 = all_decode_direct_pool_w4a8
        rt.staged_experts_weights = None
        rt.stg_w1 = None
        impl_p = _FakePlan(num_experts=cfg.num_experts)
        rt.layout = dc_replace(
            base_layout,
            w1_shape=(4,), w2_shape=(4,), w1s_shape=(4,), w2s_shape=(4,),
            template_rep_spec=None,
            template_outer_plan=_FakeOuterPlan(geometry=impl_p, _impl=impl_p),
            template_impl_plan=impl_p,
            template_impl_type=lambda **kw: SimpleNamespace(**kw),
        )
        rt.is_trellis_p8 = False
        rt.csf_resident = False
        rt.layer_scales = ()
        return rt

    monkeypatch.setattr(
        "hyperflare_recipes.components.tiered_moe.runtime.persistent_empty",
        lambda shape, dtype, device: torch.zeros(shape, dtype=dtype, device=device),
    )
    monkeypatch.setattr(
        "hyperflare_recipes.components.tiered_moe.runtime.persistent_copy",
        lambda t: t.clone(),
    )
    monkeypatch.setattr(fused_moe, "PreparedExperts", lambda plan, _impl: SimpleNamespace(plan=plan, _impl=_impl))

    rt_all = _make_probe_rt(cfg_ok, direct_pool_w4a8_decode=True, all_decode_direct_pool_w4a8=True)
    rt_all.ensure_staging(min_slots=64)
    assert rt_all.stg_w1 is not None and int(rt_all.stg_w1.shape[0]) == 64
    # Re-calling ensure_staging with min_slots exceeding initialized staging raises a clear RuntimeError.
    with pytest.raises(RuntimeError, match="smaller than required min_slots=160"):
        rt_all.ensure_staging(min_slots=160)

    # Intermediate-m failure / all_decode_direct_pool_w4a8=False keeps s_active_max even when direct_pool_w4a8_decode=True.
    rt_partial = _make_probe_rt(cfg_ok, direct_pool_w4a8_decode=True, all_decode_direct_pool_w4a8=False)
    rt_partial.ensure_staging(min_slots=64)
    assert rt_partial.stg_w1 is not None and int(rt_partial.stg_w1.shape[0]) == 160

    # max_decode_tokens > 16 keeps s_active_max even when direct_pool_w4a8_decode=True.
    rt_over = _make_probe_rt(cfg_over, direct_pool_w4a8_decode=True, all_decode_direct_pool_w4a8=False)
    rt_over.ensure_staging(min_slots=64)
    assert rt_over.stg_w1 is not None and int(rt_over.stg_w1.shape[0]) == 160

    # (c) Staged decode fallback requesting min_slots=160 before prefill sizes staging to s_active_max
    # even when all_decode_direct_pool_w4a8=True, and subsequent prefill min_slots=64 reuses it cleanly.
    rt_fallback = _make_probe_rt(cfg_ok, direct_pool_w4a8_decode=True, all_decode_direct_pool_w4a8=True)
    rt_fallback.ensure_staging(min_slots=160)
    assert rt_fallback.stg_w1 is not None and int(rt_fallback.stg_w1.shape[0]) == 160
    rt_fallback.ensure_staging(min_slots=64)

    # Verify PreparedTieredRoutedExperts staged decode fallback passes min_slots=self.s_active to ensure_staging().
    import hyperflare_recipes.components.tiered_moe.experts as experts_mod

    ensure_calls: list[int | None] = []
    rt_exp = _make_probe_rt(cfg_ok, direct_pool_w4a8_decode=True, all_decode_direct_pool_w4a8=True)
    rt_exp.direct_pool_nvfp4 = False
    rt_exp.layer_scales = (
        SimpleNamespace(
            layer=0,
            a1_gscale=torch.ones(1),
            w1_alphas=torch.ones(1),
            a2_gscale=torch.ones(1),
            w2_alphas=torch.ones(1),
            csf_resident_scales=False,
            csf_w1s=None,
            csf_w2s=None,
        ),
    )
    rt_exp.horizons_for_layer = lambda _l: (-1, -1)
    rt_exp.router_weights = ()
    rt_exp.router_biases = ()
    rt_exp.stream_handle = 0
    orig_ensure = rt_exp.ensure_staging

    def _spy_ensure_staging(*, min_slots: int | None = None):
        ensure_calls.append(min_slots)
        return orig_ensure(min_slots=min_slots)

    rt_exp.ensure_staging = _spy_ensure_staging
    with monkeypatch.context() as mp:
        mp.setattr(
            experts_mod,
            "PreparedRoutedExperts",
            lambda *args, **kwargs: SimpleNamespace(plan=SimpleNamespace()),
        )
        # source.dtype == float16 fails the direct-pool W4A8 bf16 check and enters staged decode fallback.
        src_f16 = torch.zeros((4, hidden), dtype=torch.float16)
        ids_i32 = torch.zeros((4, 10), dtype=torch.int32)
        wts_f32 = torch.full((4, 10), 0.1, dtype=torch.float32)
        out_f16 = torch.zeros((4, hidden), dtype=torch.float16)
        prep = PreparedTieredRoutedExperts(
            src_f16, rt_exp, 0, ids_i32, wts_f32, out_f16, session=None, name="staged_fallback",
        )
        assert prep._use_direct_pool_w4a8_decode is False
        assert ensure_calls == [160]
        assert rt_exp.stg_w1 is not None and int(rt_exp.stg_w1.shape[0]) == 160

    # Verify embed_prefetch skips single-token small-slab lookahead for direct_pool_w4a8_decode (S2 parity).
    rt_pred = object.__new__(TieredMoeRuntime)
    rt_pred.config = dc_replace(cfg_ok, predictor_mode="learned", predictor_weights_path=tmp_path / "pred.safetensors")
    rt_pred.embed_pred_weights = {0: object()}
    rt_pred.direct_pool_nvfp4 = False
    rt_pred.direct_pool_w4a8_decode = True
    rt_pred.slab_bytes = 4 << 20
    # Would crash accessing missing attrs if it did not return early.
    rt_pred.embed_prefetch(torch.zeros((1, hidden)), None)


def test_iter_layer_children_gates_mtp_for_glm53_safety_cpu() -> None:
    """_iter_layer_children must exclude weights.mtp by default so glm53 resident slab-sharing never sees MTP."""
    from b12x.moe import fused_moe
    from hyperflare_recipes.components.tiered_moe.runtime import (
        TieredMoeAttachment,
        _iter_layer_children,
    )

    backbone_exp = object.__new__(fused_moe.PreparedExperts)
    mtp_exp = object.__new__(fused_moe.PreparedExperts)
    weights = SimpleNamespace(
        layers=(SimpleNamespace(mlp=SimpleNamespace(experts=backbone_exp)),),
        mtp=SimpleNamespace(ffn=SimpleNamespace(experts=mtp_exp)),
    )
    children_default = list(_iter_layer_children(weights))
    assert any(getattr(c, "experts", None) is backbone_exp for c in children_default)
    assert not any(getattr(c, "experts", None) is mtp_exp for c in children_default)

    children_with_mtp = list(_iter_layer_children(weights, include_mtp=True))
    assert any(getattr(c, "experts", None) is backbone_exp for c in children_with_mtp)
    assert any(getattr(c, "experts", None) is mtp_exp for c in children_with_mtp)

    # Resident slab-sharing bind_weights with include_mtp=False sees only the 1 backbone layer (matching glm53).
    attached: list[tuple[int, object]] = []
    fake_slab_packer = SimpleNamespace(
        lcm_shards=None,
        attach_resident_layer=lambda idx, exp: attached.append((idx, exp)),
        finalize=lambda: None,
    )
    att = TieredMoeAttachment(
        params=SimpleNamespace(enabled=False),
        config=SimpleNamespace(num_layers=1, include_mtp=False),
        slab_packer=fake_slab_packer,
    )
    att.bind_weights(weights, device=torch.device("cpu"), core_storage=None)
    assert attached == [(0, backbone_exp)]

    # With include_mtp=True (Mistral 5 Cold MTP), both backbone and MTP layers are discovered.
    attached_mtp: list[tuple[int, object]] = []
    fake_slab_packer_mtp = SimpleNamespace(
        lcm_shards=None,
        attach_resident_layer=lambda idx, exp: attached_mtp.append((idx, exp)),
        finalize=lambda: None,
    )
    att_mtp = TieredMoeAttachment(
        params=SimpleNamespace(enabled=False),
        config=SimpleNamespace(num_layers=2, include_mtp=True),
        slab_packer=fake_slab_packer_mtp,
    )
    att_mtp.bind_weights(weights, device=torch.device("cpu"), core_storage=None)
    assert attached_mtp == [(0, backbone_exp), (1, mtp_exp)]


def test_direct_pool_w4a8_propagates_outer_plan_swiglu_limit_cpu(monkeypatch) -> None:
    """PreparedTieredRoutedExperts must propagate outer_plan.activation.swiglu_limit to b12x direct-pool W4A8."""
    import hyperflare_recipes.components.tiered_moe.experts as experts_mod

    seen_supported = []
    seen_inv = []

    class _FakePlan:
        handle = 7

        def request(self, **_kw):
            return SimpleNamespace()

        def scratch_specs(self):
            return (SimpleNamespace(dtype=torch.uint8, nbytes=64),)

    monkeypatch.setattr(
        experts_mod.fused_moe,
        "w4a8_tiny_decode_direct_pool_supported",
        lambda **kw: (seen_supported.append(kw), True)[1],
    )
    monkeypatch.setattr(
        experts_mod.fused_moe,
        "plan_w4a8_tiny_decode_direct_pool",
        lambda inv, **_kw: (seen_inv.append(inv), _FakePlan())[1],
    )
    monkeypatch.setattr(experts_mod, "declare", lambda *_a, **_kw: None)
    monkeypatch.setattr(experts_mod, "register_finalizer", lambda *_a, **_kw: None)

    outer_plan = SimpleNamespace(
        activation=SimpleNamespace(nonlinearity="silu", swiglu_limit=10.0, relu2_clamp_scale=None),
    )
    layout = SimpleNamespace(
        template_outer_plan=outer_plan,
        template_impl_plan=SimpleNamespace(
            activation="silu",
            swiglu_limit=None,
            relu2_clamp_scale=None,
            w13_layout="w31",
        ),
        template_rep_spec=SimpleNamespace(
            quant_mode="w4a8_mx",
            field_names=("w13_rp", "w2_rp", "w13_sfb", "w2_sfb"),
        ),
        slab_bytes=208896,
        b_w1=131072,
        b_w2=65536,
        b_w1s=8192,
        b_w2s=4096,
        atoms_per_expert=0,
        atom_bytes=0,
        sfb_aligned_bytes=0,
        n64_repack=False,
        weight_pack="standard",
        csf_resident_scales=False,
        i_atom=0,
    )
    cfg = SimpleNamespace(
        num_layers=2,
        num_experts=16,
        hidden_size=512,
        intermediate_size=256,
        top_k=4,
        max_decode_tokens=4,
        s_active_decode=16,
        s_active_prefill=16,
        s_active_max=16,
        predictor_mode="none",
        router_score_code=0,
        max_bg_inflight=0,
    )
    layer_scale = SimpleNamespace(
        layer=0,
        a1_gscale=torch.ones(1),
        w1_alphas=torch.ones(1),
        a2_gscale=torch.ones(1),
        w2_alphas=torch.ones(1),
        csf_resident_scales=False,
        w1_csf=None,
        w2_csf=None,
    )
    rt = SimpleNamespace(
        config=cfg,
        layout=layout,
        stream_handle=0,
        layer_scales=(layer_scale,),
        horizons_for_layer=lambda _l: (-1, -1),
        router_weights=(),
        router_biases=(),
        direct_pool_nvfp4=False,
        direct_pool_w4a8_decode=True,
        all_decode_direct_pool_w4a8=True,
        device_pool=torch.empty((16 * 208896,), dtype=torch.uint8),
        staged_experts_weights=None,
        ensure_staging=lambda **_kw: (_ for _ in ()).throw(AssertionError("ensure_staging must not be called")),
    )
    x = torch.zeros((4, 512), dtype=torch.bfloat16)
    ids = torch.zeros((4, 4), dtype=torch.int32)
    wts = torch.ones((4, 4), dtype=torch.float32)
    out = torch.zeros((4, 512), dtype=torch.bfloat16)
    op = experts_mod.PreparedTieredRoutedExperts(
        x, rt, 0, ids, wts, out, session=None, name="dp_swiglu", workspace=None,
    )
    assert op._use_direct_pool_w4a8_decode is True
    assert seen_supported and seen_supported[-1]["swiglu_limit"] == 10.0
    assert seen_inv and seen_inv[-1].swiglu_limit == 10.0
