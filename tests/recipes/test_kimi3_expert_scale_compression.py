# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for Kimi K3 and K3.1 native vs CSF expert scale compression."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from ignition import planning
from ignition.cli import parse_args, preparation
from ignition.parameters import ParameterContext
from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.parameters import ExpertScaleCompressionParameters
from hyperflare_recipes.recipes.kimi3.bootstrap import (
    PreparationConfig,
    _effective_scale_compression,
    target_tuning_identity,
)
from hyperflare_recipes.recipes.kimi3.recipe import RECIPE as KIMI3
from hyperflare_recipes.recipes.kimi3.weights import KimiWeightLoader, ModelWeights
from hyperflare_recipes.recipes.kimi31.recipe import RECIPE as KIMI31

CSF_SCALE_SAVING_BYTES = 69_833_904_628
GIB = 1 << 30


def _gpus(count: int, *, gib: int = 256):
    return tuple(
        planning.Gpu(i, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{i:04d}", gib * GIB, (gib - 1) * GIB, (12, 0))
        for i in range(count)
    )


@pytest.mark.parametrize("recipe", [KIMI3, KIMI31], ids=["kimi3", "kimi31"])
def test_kimi_default_expert_scale_compression_reports_csf_and_repro_args(recipe):
    assert recipe.parameters.expert_scale_compression.encoding == "csf"
    checkpoint = recipe.checkpoints[0]
    ctx_csf = ParameterContext(
        recipe=recipe, checkpoint=checkpoint, root=recipe.parameters, defaults=recipe.parameters, world_size=16,
    )
    assert recipe.parameters.expert_scale_compression.reproduction_args(ctx_csf) == [
        "--expert-scale-compression", "csf",
    ]
    native_group = ExpertScaleCompressionParameters(encoding=None)
    native_params = replace(recipe.parameters, expert_scale_compression=native_group)
    ctx_native = ParameterContext(
        recipe=recipe, checkpoint=checkpoint, root=native_params, defaults=recipe.parameters, world_size=16,
    )
    assert native_group.reproduction_args(ctx_native) == ["--expert-scale-compression", "native"]


@pytest.mark.parametrize(
    "recipe,checkpoint",
    [(r, c) for r in (KIMI3, KIMI31) for c in r.checkpoints],
    ids=lambda x: x.alias if hasattr(x, "alias") else x.name,
)
@pytest.mark.parametrize("drafting", [False, True], ids=["plain", "draft"])
def test_kimi_native_vs_csf_resident_weight_budgets_across_all_checkpoints(recipe, checkpoint, drafting):
    speculation = recipe.parameters.speculation if drafting else None
    csf_params = replace(recipe.parameters, max_concurrency=4, speculation=speculation)
    native_params = replace(
        csf_params, expert_scale_compression=ExpertScaleCompressionParameters(encoding=None),
    )
    assert checkpoint.device_bytes - checkpoint.scale_compressed_device_bytes["csf"] == CSF_SCALE_SAVING_BYTES

    gpus = _gpus(16)
    csf_plan = planning.plan(recipe, checkpoint, gpus, selected=tuple(range(16)), parameters=csf_params)
    native_plan = planning.plan(recipe, checkpoint, gpus, selected=tuple(range(16)), parameters=native_params)

    assert csf_plan.parameters.expert_scale_compression.encoding == "csf"
    assert native_plan.parameters.expert_scale_compression.encoding is None
    assert native_plan.weights_bytes > csf_plan.weights_bytes
    native_total = checkpoint.device_bytes + checkpoint.expansion_bytes
    csf_total = checkpoint.scale_compressed_device_bytes["csf"] + checkpoint.expansion_bytes
    expected_delta = -(-native_total // 16) - -(-csf_total // 16)
    # Ceiling division over 16 ranks keeps the per-rank delta within 1 byte of exact savings // 16.
    assert abs((native_plan.weights_bytes - csf_plan.weights_bytes) - expected_delta) <= 1
    assert native_plan.pages < csf_plan.pages


def test_kimi31_offload_and_shared_slabs_start_from_native_bytes_without_double_subtraction(tmp_path):
    checkpoint = KIMI31.checkpoints[0]
    base_params = replace(KIMI31.parameters, max_concurrency=4, speculation=None)
    csf_weights = KIMI31.weights_bytes(checkpoint, 16, base_params)
    native_weights = KIMI31.weights_bytes(
        checkpoint, 16, replace(base_params, expert_scale_compression=ExpertScaleCompressionParameters(encoding=None)),
    )
    assert native_weights > csf_weights

    # Shared resident slabs bypass CSF scale compression, so weights_bytes must match native bytes.
    shared_params = replace(
        base_params,
        tiered_moe_offload=replace(base_params.tiered_moe_offload, enabled=False, extents_dir=str(tmp_path / "ext")),
    )
    assert KIMI31.weights_bytes(checkpoint, 16, shared_params) == native_weights

    # Offloaded deployments subtract native offloaded_expert_bytes from native base_weights_bytes,
    # matching the same non-expert residual whether expert_scale_compression is csf or native.
    offload_csf = replace(
        base_params,
        tiered_moe_offload=replace(base_params.tiered_moe_offload, enabled=True, predictor_mode="none"),
    )
    offload_native = replace(
        offload_csf, expert_scale_compression=ExpertScaleCompressionParameters(encoding=None),
    )
    w_offload_csf = KIMI31.weights_bytes(checkpoint, 8, offload_csf)
    w_offload_native = KIMI31.weights_bytes(checkpoint, 8, offload_native)
    assert w_offload_csf == w_offload_native
    indexer_bytes = 357_052_416
    expected_residual = (
        KIMI31.base_weights_bytes(checkpoint, 8, None)
        - base_params.tiered_moe_offload.offloaded_expert_bytes // 8
        + (7 * indexer_bytes) // 8
    )
    assert w_offload_csf == expected_residual

    # Verify absolute TP16 and TP8 K3.1 resident budgets charge exactly one replicated indexer copy per rank.
    tp16_csf_with_draft = KIMI31.weights_bytes(checkpoint, 16, KIMI31.parameters)
    assert tp16_csf_with_draft == -(-(1_491_026_420_236 + 16 * indexer_bytes + 8_558_149_632) // 16)
    tp8_csf_with_draft = KIMI31.weights_bytes(checkpoint, 8, KIMI31.parameters)
    assert tp8_csf_with_draft == -(-(1_491_026_420_236 + 8 * indexer_bytes + 8_558_149_632) // 8)
    tp8_native_with_draft = KIMI31.weights_bytes(
        checkpoint, 8, replace(KIMI31.parameters, expert_scale_compression=ExpertScaleCompressionParameters(encoding=None)),
    )
    assert tp8_native_with_draft == -(-(1_560_860_324_864 + 8 * indexer_bytes + 8_558_149_632) // 8)

    # Verify effective reporting & tuning identity preservation for EXL3, offload, and shared-slab exports.
    assert _effective_scale_compression("csf", is_exl3=False, offload_enabled=False, shares_resident_slabs=False) == ("csf", "csf")
    assert _effective_scale_compression(None, is_exl3=False, offload_enabled=False, shares_resident_slabs=False) == (None, None)
    assert _effective_scale_compression(None, is_exl3=True, offload_enabled=False, shares_resident_slabs=False) == (None, "csf")
    assert _effective_scale_compression("csf", is_exl3=False, offload_enabled=True, shares_resident_slabs=False) == (None, "csf")
    assert _effective_scale_compression("csf", is_exl3=False, offload_enabled=False, shares_resident_slabs=True) == (None, "csf")


def test_kimi_cli_help_includes_csf_savings_estimate():
    from hyperflare_recipes.parameters import _compression_help_extra

    notes = {}
    for recipe in (KIMI3, KIMI31):
        for checkpoint in recipe.checkpoints:
            ctx = ParameterContext(recipe=recipe, checkpoint=checkpoint, root=recipe.parameters)
            note = _compression_help_extra(recipe.parameters.expert_scale_compression, ctx)
            assert note is not None and "less resident weight storage" in note
            notes[checkpoint.alias] = note
    # Pre-compressed CSF checkpoints include expansion_bytes in the native denominator, so
    # kimi-k3-mxfp4-csf, kimi-k3-dspark, and stock kimi-k3 all report the same 4% (~4.45%) estimate.
    assert "estimated 4% less resident weight storage" in notes["kimi-k3"]
    assert notes["kimi-k3-mxfp4-csf"] == notes["kimi-k3"]
    assert notes["kimi-k3-dspark"] == notes["kimi-k3"]


def test_kimi_preparation_config_and_tuning_identity_respect_scale_compression():
    default_cfg = PreparationConfig()
    assert default_cfg.expert_scale_compression == "csf"

    native_cfg = PreparationConfig(
        parameters=replace(default_cfg.parameters, expert_scale_compression=ExpertScaleCompressionParameters(encoding=None)),
    )
    assert native_cfg.expert_scale_compression is None

    with pytest.raises(ValueError, match="None or 'csf'"):
        PreparationConfig(
            parameters=replace(
                default_cfg.parameters, expert_scale_compression=ExpertScaleCompressionParameters(encoding="bogus"),
            ),
        )

    fake_cfg = SimpleNamespace(text={"hidden_size": 7168}, vision={})
    id_default = target_tuning_identity(fake_cfg, "hdr", 16)
    id_csf = target_tuning_identity(fake_cfg, "hdr", 16, expert_scale_compression="csf")
    id_native = target_tuning_identity(fake_cfg, "hdr", 16, expert_scale_compression=None)
    assert id_default == id_csf
    assert id_native != id_csf


def test_kimi_weight_loader_rejects_invalid_compression():
    with pytest.raises(ValueError, match="None or 'csf'"):
        KimiWeightLoader(SimpleNamespace(), torch.device("cpu"), shard=None, expert_scale_compression="bogus")


@pytest.mark.parametrize("ckpt_format", ["mxfp4", "mxfp4_csf"])
@pytest.mark.parametrize("compression", ["csf", None], ids=["csf", "native"])
def test_kimi_weight_loader_wires_scale_compression_and_scratch(ckpt_format, compression):
    loader = object.__new__(KimiWeightLoader)
    loader.device = torch.device("cpu")
    loader.offload_packer = None
    loader.share_expert_slabs = False
    loader.replicate_routers = False
    loader.online_mxfp8 = False
    loader.online_mxfp8_scope = "all"
    loader.expert_scale_compression = compression
    loader.scale_scratch = None
    loader.shard = SimpleNamespace(
        rank=0, world_size=2,
        partition=lambda size, alignment=1: (0, size // 2),
    )
    loader.config = SimpleNamespace(
        text={
            "hidden_size": 256,
            "routed_expert_hidden_size": 256,
            "moe_intermediate_size": 128,
            "num_shared_experts": 1,
            "num_experts": 4,
            "first_k_dense_replace": 0,
        },
        projection_format=lambda name: ckpt_format,
    )
    loader._shared_reads = lambda: None
    loader.linear = lambda name, **kwargs: f"linear:{name}"
    loader.load_tensor = lambda name, **kwargs: f"tensor:{name}"
    loader.score = lambda norm, proj: f"score:{norm}"
    loader.load_attention = lambda index: f"attn:{index}"
    loader.mlp = lambda prefix, intermediate, **kwargs: f"mlp:{prefix}"

    fp4_calls = []
    csf_calls = []

    def fake_load_fp4(prefixes, **kwargs):
        fp4_calls.append((prefixes, kwargs))
        return "fp4-experts"

    def fake_load_csf(prefixes, **kwargs):
        csf_calls.append((prefixes, kwargs))
        return "csf-experts"

    loader.load_fp4_experts = fake_load_fp4
    loader.load_mxfp4_csf_experts = fake_load_csf

    res = loader.load_layer(0)
    if ckpt_format == "mxfp4":
        assert res["experts"] == "fp4-experts"
        assert len(fp4_calls) == 1 and not csf_calls
        _, kwargs = fp4_calls[0]
        assert kwargs["scale_compression"] == compression
        if compression == "csf":
            assert loader.scale_scratch is not None and kwargs["scale_scratch"] is loader.scale_scratch
        else:
            assert loader.scale_scratch is None and kwargs["scale_scratch"] is None
    else:
        assert res["experts"] == "csf-experts"
        assert len(csf_calls) == 1 and not fp4_calls
        _, kwargs = csf_calls[0]
        if compression == "csf":
            assert loader.scale_scratch is not None and kwargs["scale_scratch"] is loader.scale_scratch
        else:
            assert loader.scale_scratch is None and kwargs["scale_scratch"] is None


@pytest.mark.parametrize(
    ("use_scratch", "activation_mode", "force_no_scale_reuse", "expect_persistent_scales"),
    [
        (True, "a8", False, False),
        (False, "a8", False, True),
        (False, "a16", False, True),
        (False, "a8", True, False),
    ],
    ids=["csf-a8", "native-expand-a8-persistent", "native-expand-a16-persistent", "native-expand-nonreused-temp"],
)
def test_load_mxfp4_csf_experts_supports_native_load_time_expansion(
    monkeypatch, use_scratch, activation_mode, force_no_scale_reuse, expect_persistent_scales,
):
    import inspect
    import b12x.quantization as b12x_quant
    from b12x.moe import fused_moe as moe
    import hyperflare_recipes.components.weights as weights_mod

    # Verify real b12x signatures against the arguments used by load_mxfp4_csf_experts.
    expand_sig = inspect.signature(b12x_quant.expand_source_scales)
    assert "swizzled" in expand_sig.parameters
    assert expand_sig.parameters["swizzled"].kind is inspect.Parameter.KEYWORD_ONLY
    from b12x.moe.fused_moe import api as moe_api
    prep_sig = inspect.signature(moe_api._canonical_prepare_weights)
    assert {"plan", "weights", "allocate"} <= set(prep_sig.parameters)

    # Use Kimi-like 128-aligned shapes (intermediate_size=128 -> real _mxfp4_source_reuse returns
    # (True, True) for a8 and (True, False) for a16 packed!) and run the REAL moe.plan_weights!
    hidden_size, intermediate_size, num_experts = 256, 128, 2
    prefixes = ("e.0", "e.1")
    # Planes-only CSF checkpoint sources: deliberately omit bare `*.weight_scale` keys so the
    # real `_record_fp4_expert_owner_provenance` proves it never raises KeyError on native expansion.
    sources = {}
    for p in prefixes:
        sources[f"{p}.w1.weight_packed"] = torch.zeros((intermediate_size, hidden_size // 2), dtype=torch.uint8)
        sources[f"{p}.w3.weight_packed"] = torch.zeros((intermediate_size, hidden_size // 2), dtype=torch.uint8)
        sources[f"{p}.w2.weight_packed"] = torch.zeros((hidden_size, intermediate_size // 2), dtype=torch.uint8)
        for proj in ("w1", "w3", "w2"):
            sources[f"{p}.{proj}.weight_scale.mxfp4_csf_fixed"] = torch.zeros((1,), dtype=torch.uint8)
            sources[f"{p}.{proj}.weight_scale.mxfp4_csf_exceptions"] = torch.zeros((1,), dtype=torch.uint8)

    loader = object.__new__(DirectWeightLoader)
    loader.device = torch.device("cpu")
    loader._sources = sources
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._require_open = lambda: None
    loader._copy = lambda dst, src: dst.copy_(src)
    queued = []
    loader._queue_csf_sources = lambda names, **kwargs: queued.append((names, kwargs)) or SimpleNamespace(
        tag=len(queued), shape_info=kwargs,
    )

    validated = []
    expanded = []
    prepared_calls = []
    persistent_alloc_shapes = []

    real_persistent_empty = weights_mod.persistent_empty

    def tracked_persistent_empty(shape, **kwargs):
        persistent_alloc_shapes.append(tuple(shape))
        return real_persistent_empty(shape, **kwargs)

    monkeypatch.setattr(weights_mod, "persistent_empty", tracked_persistent_empty)
    if force_no_scale_reuse:
        monkeypatch.setattr(weights_mod, "_mxfp4_source_reuse", lambda *a, **k: (True, False))
    monkeypatch.setattr(b12x_quant, "validate_csf_source", lambda src: validated.append(src))
    def fake_expand(src, out, *, swizzled):
        out.fill_(0x3A if src.tag == 1 else 0xC5)
        expanded.append((src.tag, tuple(out.shape), out.dtype, swizzled))

    monkeypatch.setattr(b12x_quant, "expand_source_scales", fake_expand)
    monkeypatch.setattr(moe, "is_w13_normalized", lambda _w13, _s13: False)

    def fake_prepare_weights(*, plan, weights, allocate=None, w4a8_weight_pack=None):
        assert plan.scale_compression is None
        if activation_mode == "a8" and weights_mod.supports_w4a8_canonical_presplit():
            assert w4a8_weight_pack == "canonical_presplit"
        else:
            assert w4a8_weight_pack is None
        prepared_calls.append((type(weights).__name__, weights, plan))
        s13 = getattr(weights, "w13_block_scales", None)
        s2 = getattr(weights, "w2_block_scales", None)
        impl = SimpleNamespace(
            plan=plan, w1_fp4=weights.w13, w2_fp4=weights.w2, w1_blockscale=s13, w2_blockscale=s2,
        )
        return SimpleNamespace(plan=plan, weights=weights, _impl=impl)

    monkeypatch.setattr(moe, "prepare_weights", fake_prepare_weights)

    scratch = None
    if use_scratch:
        scratch = (
            torch.empty((num_experts, hidden_size // 32, 2 * intermediate_size), dtype=torch.uint8),
            torch.empty((num_experts, intermediate_size // 32, hidden_size), dtype=torch.uint8),
        )

    # Exercises the REAL `moe.plan_weights`, REAL `_mxfp4_source_reuse`, and REAL
    # `_record_fp4_expert_owner_provenance` on planes-only CSF sources!
    prepared = loader.load_mxfp4_csf_experts(
        prefixes,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        projection_names=("w1", "w3", "w2"),
        weight_name="weight_packed",
        activation="silu",
        activation_mode=activation_mode,
        scale_scratch=scratch,
    )

    assert len(prepared_calls) == 1
    assert prepared._impl.w1_fp4 is not None and prepared._impl.w2_fp4 is not None
    w13_scale_shape = (num_experts, 2 * intermediate_size, hidden_size // 32)
    w2_scale_shape = (num_experts, hidden_size, intermediate_size // 32)
    if use_scratch:
        assert not validated and not expanded
        assert prepared_calls[0][0] == "Mxfp4CsfWeights"
        assert w13_scale_shape not in persistent_alloc_shapes
        assert w2_scale_shape not in persistent_alloc_shapes
    else:
        assert len(validated) == 2
        assert expanded == [
            (1, w13_scale_shape, torch.uint8, False),
            (2, w2_scale_shape, torch.uint8, False),
        ]
        assert prepared_calls[0][0] == "PackedWeights"
        weights_arg = prepared_calls[0][1]
        assert isinstance(weights_arg, moe.PackedWeights)
        assert bool((weights_arg.w13_block_scales == 0x3A).all())
        assert bool((weights_arg.w2_block_scales == 0xC5).all())
        from b12x.moe.fused_moe._impl import _require_unit_weight_alphas

        assert weights_arg.w13_block_scales.shape == w13_scale_shape
        assert weights_arg.w2_block_scales.shape == w2_scale_shape
        assert weights_arg.w13_global_scales is not None
        assert weights_arg.w2_global_scales is not None
        assert weights_arg.w13_global_scales.shape == (2,)
        assert weights_arg.w2_global_scales.shape == (2,)
        assert weights_arg.w13_global_scales.dtype == torch.float32
        assert weights_arg.w2_global_scales.dtype == torch.float32
        _require_unit_weight_alphas(
            weights_arg.w13_global_scales, weights_arg.w2_global_scales, context="test",
        )
        assert (2,) in persistent_alloc_shapes
        if expect_persistent_scales:
            assert w13_scale_shape in persistent_alloc_shapes
            assert w2_scale_shape in persistent_alloc_shapes
        else:
            assert w13_scale_shape not in persistent_alloc_shapes
            assert w2_scale_shape not in persistent_alloc_shapes


def test_kimi_model_weights_load_forwards_expert_scale_compression(monkeypatch):
    import hyperflare_recipes.recipes.kimi3.weights as kw_mod

    seen = []

    class FakeLoader:
        def __init__(self, manifest, device, **kwargs):
            seen.append(kwargs["expert_scale_compression"])
            self.config = SimpleNamespace(hidden=128, vocabulary=128, layers=(), text={"num_hidden_layers": 0})
            self.scale_scratch = None

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def linear(self, name, **kwargs):
            return None

        def load_tensor(self, name, **kwargs):
            return None

        def score(self, *names):
            return None

    monkeypatch.setattr(kw_mod, "KimiWeightLoader", FakeLoader)
    monkeypatch.setattr(kw_mod, "allocated_tensor_bytes", lambda _dev: 0)
    shard = SimpleNamespace(rank=0, world_size=1, partition=lambda size, alignment=1: (0, size))

    ModelWeights.load(SimpleNamespace(), torch.device("cpu"), shard=shard, vision=False, expert_scale_compression=None)
    ModelWeights.load(SimpleNamespace(), torch.device("cpu"), shard=shard, vision=False)
    assert seen == [None, "csf"]


def test_kimi_cli_resolve_parameters_honors_native_and_csf():
    from ignition.registry import resolve

    model = resolve("kimi-k3.1-pro", recipes=(KIMI31,))
    default_args = parse_args(["export", "kimi-k3.1-pro", "--gpus", "0-15"], recipes=(KIMI31,))
    native_args = parse_args(
        ["export", "kimi-k3.1-pro", "--gpus", "0-15", "--expert-scale-compression", "native"],
        recipes=(KIMI31,),
    )
    csf_args = parse_args(
        ["export", "kimi-k3.1-pro", "--gpus", "0-15", "--expert-scale-compression", "csf"],
        recipes=(KIMI31,),
    )
    assert preparation.resolve_parameters(model, default_args).expert_scale_compression.encoding == "csf"
    assert preparation.resolve_parameters(model, native_args).expert_scale_compression.encoding is None
    assert preparation.resolve_parameters(model, csf_args).expert_scale_compression.encoding == "csf"


def test_kimi_slab_and_offload_plans_serialize_native_scales_consistently(tmp_path):
    from ignition import planning
    from ignition.errors import UsageError
    from ignition.parameters import ParameterScope
    from ignition.registry import resolve

    model = resolve("kimi-k3.1-pro", recipes=(KIMI31,))
    gpus16 = tuple(
        planning.Gpu(i, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{i:04d}", 96 << 30, 95 << 30, (12, 0))
        for i in range(16)
    )
    gpus8 = gpus16[:8]
    extents_dir = str(tmp_path / "shared-extents")

    def assert_native_serialized(plan):
        ctx = plan.parameter_context
        assert plan.to_dict()["expert_scale_compression"] is None
        manifest = {k: (s, v) for k, s, v in plan.parameters.manifest_parameters(ctx)}
        # Native scale encoding omits expert_scale_compression from the target-weight manifest
        # (omit_none=True), matching an explicit --expert-scale-compression native resident plan.
        assert "expert_scale_compression" not in manifest
        repro = plan.parameters.reproduction_args(ctx)
        assert "--expert-scale-compression" in repro
        idx = repro.index("--expert-scale-compression")
        assert repro[idx + 1] == "native"
        assert "expert scales native" in plan.parameters.status_parts(ctx)

    # Contrast: stock resident default CSF plan emits TARGET_WEIGHT "csf" in manifest & repro args.
    csf_plan = planning.fit(KIMI31, model.checkpoint, gpus16, parameters=KIMI31.parameters, reserve_bytes=0)
    csf_manifest = {k: (s, v) for k, s, v in csf_plan.parameters.manifest_parameters(csf_plan.parameter_context)}
    assert csf_manifest["expert_scale_compression"] == (ParameterScope.TARGET_WEIGHT, "csf")
    assert csf_plan.to_dict()["expert_scale_compression"] == "csf"

    # 1. CLI --offload-extents-dir resolves to native on parameters, plan dict, manifest, and repro args.
    ext_args = parse_args(
        ["export", "kimi-k3.1-pro", "--gpus", "0-15", "--offload-extents-dir", extents_dir],
        recipes=(KIMI31,),
    )
    ext_params = preparation.resolve_parameters(model, ext_args)
    assert ext_params.expert_scale_compression.encoding is None
    ext_plan = planning.fit(KIMI31, model.checkpoint, gpus16, parameters=ext_params, reserve_bytes=0)
    assert_native_serialized(ext_plan)

    # 2. CLI --enable-offload (parent + unified export resident and offload child variants) all record native.
    off_args = parse_args(
        ["export", "kimi-k3.1-pro", "--gpus", "0-7", "--enable-offload", "--offload-predictor", "none"],
        recipes=(KIMI31,),
    )
    off_params = preparation.resolve_parameters(model, off_args)
    assert off_params.expert_scale_compression.encoding is None
    unified_ctx = ParameterContext(
        recipe=KIMI31,
        checkpoint=model.checkpoint,
        root=off_params,
        defaults=KIMI31.parameters,
        world_size=8,
        gpus=gpus8,
        command="export",
    )
    variants = off_params.unified_export_plan(unified_ctx, kernel_cache=tmp_path / "kernels")
    assert variants is not None
    assert [label for label, _, _, _ in variants] == ["resident", "offload"]
    for label, child_params, _strip, _extra in variants:
        assert child_params.expert_scale_compression.encoding is None
        child_gpus = gpus16 if label == "resident" else gpus8
        child_plan = planning.fit(KIMI31, model.checkpoint, child_gpus, parameters=child_params, reserve_bytes=0)
        assert_native_serialized(child_plan)

    # 3. Direct Python planning (without CLI resolve) on shared slabs and unified variants also agrees.
    direct_shared = replace(
        KIMI31.parameters,
        tiered_moe_offload=replace(KIMI31.parameters.tiered_moe_offload, enabled=False, extents_dir=extents_dir),
    )
    direct_plan = planning.fit(KIMI31, model.checkpoint, gpus16, parameters=direct_shared, reserve_bytes=0)
    assert direct_plan.parameters.expert_scale_compression.effective_encoding(direct_plan.parameter_context) is None
    assert_native_serialized(direct_plan)

    direct_offload = replace(
        KIMI31.parameters,
        tiered_moe_offload=replace(KIMI31.parameters.tiered_moe_offload, enabled=True, predictor_mode="none"),
    )
    direct_variants = direct_offload.unified_export_plan(
        replace(unified_ctx, root=direct_offload), kernel_cache=tmp_path / "kernels",
    )
    assert direct_variants is not None
    for _label, child_params, _strip, _extra in direct_variants:
        assert child_params.expert_scale_compression.encoding is None

    # 4. Explicit --expert-scale-compression csf with offload/shared slabs is rejected cleanly,
    # while explicit --expert-scale-compression native (e.g. replaying reproduction_args) succeeds.
    explicit_csf_args = parse_args(
        ["export", "kimi-k3.1-pro", "--gpus", "0-15", "--offload-extents-dir", extents_dir,
         "--expert-scale-compression", "csf"],
        recipes=(KIMI31,),
    )
    with pytest.raises(UsageError, match="--expert-scale-compression cannot accompany tiered MoE offload"):
        preparation.resolve_parameters(model, explicit_csf_args)

    replay_native_args = parse_args(
        ["export", "kimi-k3.1-pro", "--gpus", "0-15", "--offload-extents-dir", extents_dir,
         "--expert-scale-compression", "native"],
        recipes=(KIMI31,),
    )
    assert preparation.resolve_parameters(model, replay_native_args).expert_scale_compression.encoding is None


def test_explicit_native_and_csf_resolution_on_non_csf_checkpoint():
    from ignition.errors import UsageError
    from ignition.registry import resolve

    alias = KIMI31.checkpoints[0].alias
    base_model = resolve(alias, recipes=(KIMI31,))
    no_csf_model = replace(base_model, checkpoint=replace(base_model.checkpoint, scale_compressed_device_bytes={}))

    # 1. Omitted flag falls back to None.
    omitted_args = parse_args(["export", alias, "--gpus", "0-7"], recipes=(KIMI31,))
    assert preparation.resolve_parameters(no_csf_model, omitted_args).expert_scale_compression.encoding is None

    # 2. Explicit --expert-scale-compression native resolves to None (never rejected as csf).
    native_args = parse_args(
        ["export", alias, "--gpus", "0-7", "--expert-scale-compression", "native"],
        recipes=(KIMI31,),
    )
    assert preparation.resolve_parameters(no_csf_model, native_args).expert_scale_compression.encoding is None

    # 3. Explicit --expert-scale-compression csf still fails validation with UsageError.
    csf_args = parse_args(
        ["export", alias, "--gpus", "0-7", "--expert-scale-compression", "csf"],
        recipes=(KIMI31,),
    )
    with pytest.raises(UsageError, match="--expert-scale-compression csf"):
        preparation.resolve_parameters(no_csf_model, csf_args)

