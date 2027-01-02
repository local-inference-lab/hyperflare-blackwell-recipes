# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.recipes.qwen38.checkpoint import inspect_qwen38_checkpoint
from hyperflare_recipes.recipes.qwen38.checkpoint_schema import TEXT_PREFIX
from hyperflare_recipes.recipes.qwen38.weights import (
    QwenWeightLoader,
    _expert_ids,
    _expert_scale_vectors,
    allocate_expert_scale_scratch,
    expert_memory_plan,
)
from hyperflare_recipes.reference.qwen38_quant import CheckpointTensors


@pytest.fixture(scope="module")
def manifest():
    default = Path("/data/checkpoint-releases/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD")
    snapshot = Path(os.environ.get("FLARE_QWEN38_SNAPSHOT", default))
    if not snapshot.exists():
        pytest.skip("exact Qwen checkpoint snapshot is unavailable")
    return inspect_qwen38_checkpoint(snapshot)


def _scalars():
    values = {}
    for expert, base in ((3, 1.0), (5, 2.0)):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            prefix = f"{TEXT_PREFIX}.layers.0.mlp.experts.{expert}.{projection}"
            values[f"{prefix}.weight_scale_2"] = torch.tensor(base * .01)
            values[f"{prefix}.input_scale"] = torch.tensor(base * .125)
    return values


def test_expert_scale_vectors_preserve_order_and_per_expert_values():
    values = _expert_scale_vectors(_scalars(), 0, (5, 3))
    torch.testing.assert_close(values[0], torch.tensor([.02, .01]), rtol=0, atol=0)
    torch.testing.assert_close(values[1], torch.tensor([.02, .01]), rtol=0, atol=0)
    assert values[2].tolist() == [4, 8]
    assert values[3].tolist() == [4, 8]


@pytest.mark.parametrize("suffix", ["weight_scale_2", "input_scale"])
def test_fused_experts_reject_differing_gate_up_scales(suffix):
    sources = _scalars()
    sources[f"{TEXT_PREFIX}.layers.0.mlp.experts.3.gate_proj.{suffix}"] *= 2
    with pytest.raises(ValueError, match="gate/up.*differ"):
        _expert_scale_vectors(sources, 0, (3, 5))


@pytest.mark.parametrize("invalid", [0, -1, float("inf"), float("nan")])
def test_expert_scales_reject_invalid_values(invalid):
    sources = _scalars()
    sources[f"{TEXT_PREFIX}.layers.0.mlp.experts.5.down_proj.input_scale"] = torch.tensor(float(invalid))
    with pytest.raises(ValueError, match="finite and positive"):
        _expert_scale_vectors(sources, 0, (3, 5))


def test_expert_scales_reject_reciprocal_overflow():
    sources = _scalars()
    sources[f"{TEXT_PREFIX}.layers.0.mlp.experts.5.down_proj.input_scale"] = torch.tensor(1e-40)
    with pytest.raises(ValueError, match="reciprocal scales must remain finite"):
        _expert_scale_vectors(sources, 0, (3, 5))


@pytest.mark.parametrize("layer, ids", [(48, None), (True, None), (0, []), (0, [0, 0]), (0, [512]), (0, [False])])
def test_invalid_expert_selection(layer, ids):
    with pytest.raises(ValueError):
        _expert_ids(layer, ids)


def test_loader_construction_and_memory_plan_are_cpu_only(manifest):
    loader = QwenWeightLoader(manifest, "cuda:2")
    with pytest.raises(RuntimeError, match="open QwenWeightLoader"):
        loader.load_tensor(f"{TEXT_PREFIX}.embed_tokens.weight")
    plan = expert_memory_plan(manifest, 0)
    assert plan.expert_ids == tuple(range(512))
    assert plan.packed_bytes == 1_258_291_200
    assert plan.scalar_bytes == 12_288
    assert plan.scale_scratch_bytes == 157_286_400
    assert 75 << 20 < plan.csf_bytes < 90 << 20
    with pytest.raises(ValueError, match="CUDA"):
        allocate_expert_scale_scratch("cpu")


def test_actual_layer_scales(manifest):
    sources = {}
    with CheckpointTensors(manifest, byte_budget=2 << 20) as reader:
        for expert in range(512):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                prefix = f"{TEXT_PREFIX}.layers.0.mlp.experts.{expert}.{projection}"
                for suffix in ("weight_scale_2", "input_scale"):
                    name = f"{prefix}.{suffix}"
                    sources[name] = reader.read(name)
        scale_vectors = _expert_scale_vectors(sources, 0, tuple(range(512)))
        assert scale_vectors[0].unique().numel() > 1
        assert scale_vectors[3].unique().numel() > 1
        assert scale_vectors[2].shape == (512,)


def test_calibrated_experts_reject_missing_activation_scale():
    sources = _scalars()
    del sources[f"{TEXT_PREFIX}.layers.0.mlp.experts.5.down_proj.input_scale"]
    with pytest.raises(ValueError, match="input_scale is required for calibrated NVFP4 activations"):
        _expert_scale_vectors(sources, 0, (3, 5))


def test_qwen38_kv_scales_batch_load_tensors_and_reject_invalid_values():
    """k_scale/v_scale load through one load_tensors call and reject non-finite or non-positive values."""
    from types import SimpleNamespace
    import torch
    from ignition.preparation.checkpoint import CheckpointError

    class _StubAttentionLoader(QwenWeightLoader):
        def __init__(self, sources):
            self._sources = sources
            self.load_tensors_calls = []
            self.online_mxfp8 = False
            self.geometry = SimpleNamespace(
                head_dim=256,
                num_key_value_heads=2,
                qsa_q_proj_width=4096,
                qsa_o_proj_width=2048,
            )
            self.shard = SimpleNamespace(
                partition=lambda n: (0, n),
                replicated_partition=lambda n: (0, n),
            )

        def load_linear_group(self, *args, **kwargs):
            return "group"

        def load_linear(self, *args, **kwargs):
            return "linear"

        def load_tensors(self, names, *, extents=None, temporary=False):
            del extents, temporary
            self.load_tensors_calls.append(tuple(names))
            return tuple(self._sources[n] for n in names)

    prefix = f"{TEXT_PREFIX}.layers.3.self_attn"
    k_name = f"{prefix}.k_proj.k_scale"
    v_name = f"{prefix}.v_proj.v_scale"
    base_sources = {
        k_name: torch.tensor(0.25, dtype=torch.float32),
        v_name: torch.tensor(0.5, dtype=torch.float32),
    }
    loader = _StubAttentionLoader(base_sources)

    out = loader.load_qsa_projections(prefix)
    assert loader.load_tensors_calls == [(k_name, v_name)]
    assert torch.equal(out["k_scale"], torch.tensor([0.25], dtype=torch.float32))
    assert torch.equal(out["v_scale"], torch.tensor([0.5], dtype=torch.float32))

    for bad_name, bad_val in ((k_name, 0.0), (k_name, float("nan")), (v_name, -1.0), (v_name, float("inf"))):
        bad_sources = dict(base_sources)
        bad_sources[bad_name] = torch.tensor(bad_val, dtype=torch.float32)
        bad_loader = _StubAttentionLoader(bad_sources)
        with pytest.raises(CheckpointError, match=bad_name.replace(".", r"\.")):
            bad_loader.load_qsa_projections(prefix)


def _tiny_w4a16_geometry():
    from dataclasses import replace
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY

    return replace(
        QWEN38_GEOMETRY,
        num_hidden_layers=4,
        num_experts=2,
        strict_frontend_hashes=False,
    )


def _w4a16_manifest_tensors(geometry, *, include_expert_input_scales: bool = False, scale_shape=(1,)):
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.qwen38 import checkpoint_schema as qwen38

    quant = qwen38.expected_quantization(geometry)
    for layer in range(geometry.num_hidden_layers):
        quant[f"{TEXT_PREFIX}.layers.{layer}.mlp.experts"] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    tensors = {
        name: SimpleNamespace(
            dtype=dtype[0] if isinstance(dtype, tuple) else dtype,
            shape=tuple(1 if d is None else d for d in shape),
        )
        for name, dtype, shape in qwen38.expected_tensors(quant, geometry)
    }
    if include_expert_input_scales:
        for layer in range(geometry.num_hidden_layers):
            for expert in range(geometry.num_experts):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    name = f"{TEXT_PREFIX}.layers.{layer}.mlp.experts.{expert}.{proj}.input_scale"
                    tensors[name] = SimpleNamespace(dtype="F32", shape=scale_shape)
    return quant, tensors


@pytest.mark.parametrize("scale_shape", [(), (1,)])
def test_validate_tensors_accepts_w4a16_nvfp4_expert_input_scales(scale_shape):
    from hyperflare_recipes.recipes.qwen38.checkpoint import _validate_tensors

    geometry = _tiny_w4a16_geometry()
    quant, tensors = _w4a16_manifest_tensors(geometry, include_expert_input_scales=True, scale_shape=scale_shape)
    _validate_tensors(tensors, quant, geometry)


def test_validate_tensors_rejects_malformed_partial_or_non_target_w4a16_input_scales():
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.qwen38.checkpoint import CheckpointError, _validate_tensors

    geometry = _tiny_w4a16_geometry()
    quant, base_tensors = _w4a16_manifest_tensors(geometry, include_expert_input_scales=False)

    # Wrong dtype on expert input_scale
    bad_dtype = dict(base_tensors)
    bad_dtype[f"{TEXT_PREFIX}.layers.0.mlp.experts.0.gate_proj.input_scale"] = SimpleNamespace(dtype="BF16", shape=(1,))
    with pytest.raises(CheckpointError, match="F32 activation scale"):
        _validate_tensors(bad_dtype, quant, geometry)

    # Wrong shape on expert input_scale
    bad_shape = dict(base_tensors)
    bad_shape[f"{TEXT_PREFIX}.layers.0.mlp.experts.0.gate_proj.input_scale"] = SimpleNamespace(dtype="F32", shape=(2,))
    with pytest.raises(CheckpointError, match="F32 activation scale"):
        _validate_tensors(bad_shape, quant, geometry)

    # Partial calibrated expert input_scale set in a layer fails closed
    _, full_tensors = _w4a16_manifest_tensors(geometry, include_expert_input_scales=True)
    partial_tensors = dict(full_tensors)
    del partial_tensors[f"{TEXT_PREFIX}.layers.0.mlp.experts.1.down_proj.input_scale"]
    with pytest.raises(CheckpointError, match="partial expert input_scale set"):
        _validate_tensors(partial_tensors, quant, geometry)

    # Leading-zero and out-of-range expert indices are rejected as unmapped
    for bad_idx in ("00", "2"):
        bad_id = dict(base_tensors)
        bad_id[f"{TEXT_PREFIX}.layers.0.mlp.experts.{bad_idx}.gate_proj.input_scale"] = SimpleNamespace(dtype="F32", shape=(1,))
        with pytest.raises(CheckpointError, match="unmapped tensor"):
            _validate_tensors(bad_id, quant, geometry)

    # Non-expert W4A16_NVFP4 vision projection cannot carry stray input_scale
    bad_non_exp = dict(base_tensors)
    bad_non_exp["model.visual.blocks.0.mlp.linear_fc1.input_scale"] = SimpleNamespace(dtype="F32", shape=(1,))
    with pytest.raises(CheckpointError, match="unmapped tensor"):
        _validate_tensors(bad_non_exp, quant, geometry)

    # Orphaned .input_scale under excluded_quantization_alias or unconsumed MTP W4A16 experts must fail closed
    for forbidden_root in (geometry.excluded_quantization_alias, "mtp.layers.0.mlp.experts"):
        bad_single = dict(base_tensors)
        bad_single[f"{forbidden_root}.0.gate_proj.input_scale"] = SimpleNamespace(dtype="F32", shape=(1,))
        with pytest.raises(CheckpointError, match="unmapped tensor"):
            _validate_tensors(bad_single, quant, geometry)
        bad_full = dict(base_tensors)
        for expert in range(geometry.num_experts):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                bad_full[f"{forbidden_root}.{expert}.{proj}.input_scale"] = SimpleNamespace(dtype="F32", shape=(1,))
        with pytest.raises(CheckpointError, match="unmapped tensor"):
            _validate_tensors(bad_full, quant, geometry)


def test_load_linear_group_nvfp4_row_alignment_modelopt_and_compressed_tensors(monkeypatch):
    from types import SimpleNamespace
    import b12x.gemm.blockscaled as blockscaled_mod
    import b12x.quantization as quant_mod
    from hyperflare_recipes.components.weights import DirectWeightLoader

    # 1. Production load_linear -> load_linear_group forwards row_alignment on ModelOpt NVFP4.
    loader = object.__new__(QwenWeightLoader)
    loader._session = SimpleNamespace(flush=lambda: None)
    loader.device = torch.device("cpu")
    loader.quantization = {"visual.blocks.0.mlp.linear_fc1": {"quant_algo": "W4A16_NVFP4", "group_size": 16}}
    loader._sources = {
        "visual.blocks.0.mlp.linear_fc1.weight": torch.zeros((10, 64), dtype=torch.uint8),
        "visual.blocks.0.mlp.linear_fc1.weight_scale": torch.zeros((10, 8), dtype=torch.float8_e4m3fn),
        "visual.blocks.0.mlp.linear_fc1.weight_scale_2": torch.tensor(1.0, dtype=torch.float32),
    }

    seen = {}

    def fake_super(self, prefixes, *, row_ranges, columns=None, temporary=False, row_alignment=1):
        seen["prefixes"] = prefixes
        seen["row_alignment"] = row_alignment
        return "ok"

    monkeypatch.setattr(DirectWeightLoader, "_load_nvfp4_group", fake_super)
    assert loader.load_linear("visual.blocks.0.mlp.linear_fc1") == "ok"
    assert seen == {"prefixes": ("visual.blocks.0.mlp.linear_fc1",), "row_alignment": 1}
    assert loader.load_linear_group(("visual.blocks.0.mlp.linear_fc1",), row_ranges=((0, 10),), row_alignment=64) == "ok"
    assert seen == {"prefixes": ("visual.blocks.0.mlp.linear_fc1",), "row_alignment": 64}

    monkeypatch.undo()
    for bad_align in (0, -16, True, 1.5):
        with pytest.raises(ValueError, match="row_alignment"):
            loader._load_nvfp4_group(
                ("visual.blocks.0.mlp.linear_fc1",), row_ranges=((0, 10),), row_alignment=bad_align
            )

    # 2. Compressed-tensors NVFP4 load_linear_group pads total_rows to row_alignment with zero-filled tail.
    ct_prefix = "visual.blocks.0.mlp.linear_fc1"
    ct_loader = object.__new__(QwenWeightLoader)
    ct_loader._session = SimpleNamespace(flush=lambda: None)
    ct_loader.device = torch.device("cpu")
    ct_loader._copy = lambda dst, src: dst.copy_(src)
    ct_loader.quantization = {
        ct_prefix: {"quant_algo": "W4A16_NVFP4", "group_size": 16, "storage": "compressed_tensors"}
    }
    raw_w = torch.full((10, 64), 7, dtype=torch.uint8)
    raw_s = torch.ones((10, 8), dtype=torch.float8_e4m3fn)
    ct_loader._sources = {
        f"{ct_prefix}.weight_packed": raw_w,
        f"{ct_prefix}.weight_scale": raw_s,
        f"{ct_prefix}.weight_global_scale": torch.tensor(2.0, dtype=torch.float32),
    }
    packed = {}

    def fake_swizzle(scales, *, allocate=None):
        packed["scales"] = scales.clone()
        return scales

    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _PackedWeight:
        values: torch.Tensor
        scales: torch.Tensor
        in_features: int = 0

    def fake_pack(values, scales, **kwargs):
        packed["values"] = values.clone()
        return _PackedWeight(values=values, scales=scales)

    monkeypatch.setattr(quant_mod, "swizzle_block_scale", fake_swizzle)
    monkeypatch.setattr(blockscaled_mod, "pack_weight", fake_pack)
    monkeypatch.setattr("ignition.preparation.provenance.record_sources", lambda *a, **kw: None)
    result = ct_loader.load_linear_group((ct_prefix,), row_ranges=((0, 10),), temporary=True, row_alignment=16)
    assert result.in_features == 128
    assert packed["values"].shape == (16, 64)
    assert packed["scales"].shape == (16, 8)
    assert torch.equal(packed["values"][:10], raw_w)
    assert torch.all(packed["values"][10:] == 0)
    assert torch.all(packed["scales"][10:].float() == 0)


def test_load_experts_keeps_calibrated_w4a16_decode_a16_and_scopes_a4_to_prefill(monkeypatch):
    from types import SimpleNamespace
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38.moe import QwenMoeWeights, SharedExpertWeights
    from hyperflare_recipes.recipes.qwen38.mtp_weights import MTPWeightLoader

    prefix = f"{TEXT_PREFIX}.layers.0.mlp.experts"
    mtp_prefix = "mtp.layers.0.mlp.experts"
    geometry = SimpleNamespace(
        num_hidden_layers=2,
        num_experts=4,
        hidden_size=256,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
    )

    def make_loader(cls, *, target_prefix, sources, force_moe_decode_a16=False, moe_prefill_activation=None, storage=None):
        loader = object.__new__(cls)
        loader._sources = sources
        loader._session = object()
        loader.device = torch.device("cpu")
        loader.geometry = geometry
        loader.shard = TensorParallelShard(0, 1)
        loader.expert_scale_compression = None
        loader.force_moe_decode_a16 = force_moe_decode_a16
        loader.moe_prefill_activation = moe_prefill_activation
        entry = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
        if storage is not None:
            entry["storage"] = storage
        loader.quantization = {target_prefix: entry}
        captured = {}

        def fake_load_fp4_experts(*args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            return "experts"

        loader.load_fp4_experts = fake_load_fp4_experts
        return loader, captured

    def make_sources(target_prefix, *, include_input_scales: bool, compressed: bool = False, scale_shape=()):
        sources = {}
        for expert in (0, 1):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                if compressed:
                    sources[f"{target_prefix}.{expert}.{proj}.weight_global_scale"] = torch.tensor(10.0).reshape(scale_shape)
                else:
                    sources[f"{target_prefix}.{expert}.{proj}.weight_scale_2"] = torch.tensor(0.01).reshape(scale_shape)
                if include_input_scales:
                    sources[f"{target_prefix}.{expert}.{proj}.input_scale"] = torch.tensor(0.25).reshape(scale_shape)
        return sources

    full_sources = make_sources(prefix, include_input_scales=True)
    uncal_sources = make_sources(prefix, include_input_scales=False)

    # Default loading keeps calibrated ModelOpt W4A16_NVFP4 routed experts on a16 across both () and (1,) shapes.
    for scale_shape in ((), (1,)):
        shaped_sources = make_sources(prefix, include_input_scales=True, scale_shape=scale_shape)
        loader, captured = make_loader(QwenWeightLoader, target_prefix=prefix, sources=shaped_sources)
        assert loader.load_experts(0, expert_ids=(0, 1)) == "experts"
        assert captured["kwargs"]["activation_mode"] == "a16"
        assert "a4_prefill" not in captured["kwargs"]
        assert captured["kwargs"]["scale_vectors"] is None

    # Explicit prefill opt-in keeps decode on a16 while enabling calibrated a4_prefill across both () and (1,) shapes.
    for scale_shape in ((), (1,)):
        shaped_sources = make_sources(prefix, include_input_scales=True, scale_shape=scale_shape)
        for prefill_mode in (None, "a4", "a4-2term"):
            loader, captured = make_loader(
                QwenWeightLoader,
                target_prefix=prefix,
                sources=shaped_sources,
                force_moe_decode_a16=True,
                moe_prefill_activation=prefill_mode,
            )
            assert loader.load_experts(0, expert_ids=(0, 1)) == "experts"
            assert captured["kwargs"]["activation_mode"] == "a16"
            assert captured["kwargs"]["a4_prefill"] is True
            assert [v.tolist() for v in captured["kwargs"]["scale_vectors"]] == [
                [pytest.approx(0.01), pytest.approx(0.01)],
                [pytest.approx(0.01), pytest.approx(0.01)],
                [pytest.approx(4.0), pytest.approx(4.0)],
                [pytest.approx(4.0), pytest.approx(4.0)],
            ]

    # QwenMoeWeights.load mirrors default a16 vs explicit a4_prefill/a4-2term wiring.
    monkeypatch.setattr(SharedExpertWeights, "load", classmethod(lambda cls, loader, layer, gate=None: "shared"))
    for force_a16, prefill_mode, expect_a4, expect_terms in (
        (False, None, False, None),
        (True, None, True, None),
        (True, "a4-2term", True, 2),
        (True, "a16", False, None),
    ):
        all_sources = {}
        for expert in range(geometry.num_experts):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                all_sources[f"{prefix}.{expert}.{proj}.weight_scale_2"] = torch.tensor(0.01)
                all_sources[f"{prefix}.{expert}.{proj}.input_scale"] = torch.tensor(0.25)
        loader, captured = make_loader(
            QwenWeightLoader,
            target_prefix=prefix,
            sources=all_sources,
            force_moe_decode_a16=force_a16,
            moe_prefill_activation=prefill_mode,
        )
        loader.load_tensor = lambda name, temporary=False: f"tensor:{name}"
        moe_weights = QwenMoeWeights.load(loader, 0)
        assert moe_weights.experts_a4_prefill is expect_a4
        assert moe_weights.experts_a4_prefill_terms == expect_terms
        assert captured["kwargs"]["activation_mode"] == "a16"
        assert captured["kwargs"].get("a4_prefill", False) is expect_a4

    # force_moe_decode_a16 with moe_prefill_activation="a16" omits a4_prefill and scale_vectors.
    loader, captured = make_loader(
        QwenWeightLoader, target_prefix=prefix, sources=full_sources,
        force_moe_decode_a16=True, moe_prefill_activation="a16",
    )
    assert loader.load_experts(0, expert_ids=(0, 1)) == "experts"
    assert captured["kwargs"]["activation_mode"] == "a16"
    assert "a4_prefill" not in captured["kwargs"]
    assert captured["kwargs"]["scale_vectors"] is None

    # Uncalibrated W4A16_NVFP4 stays a16 and rejects force_moe_decode_a16=True.
    loader, captured = make_loader(QwenWeightLoader, target_prefix=prefix, sources=uncal_sources)
    assert loader.load_experts(0, expert_ids=(0, 1)) == "experts"
    assert captured["kwargs"]["activation_mode"] == "a16"
    assert captured["kwargs"]["scale_vectors"] is None
    loader, _ = make_loader(QwenWeightLoader, target_prefix=prefix, sources=uncal_sources, force_moe_decode_a16=True)
    with pytest.raises(ValueError, match="calibrated W4A4 NVFP4"):
        loader.load_experts(0, expert_ids=(0, 1))

    # Partial input_scales fail closed under both default and force_moe_decode_a16 loading.
    partial_sources = dict(full_sources)
    del partial_sources[f"{prefix}.1.down_proj.input_scale"]
    for force_a16 in (False, True):
        loader, _ = make_loader(
            QwenWeightLoader, target_prefix=prefix, sources=partial_sources, force_moe_decode_a16=force_a16
        )
        with pytest.raises(ValueError, match="partial calibrated expert input_scale"):
            loader.load_experts(0, expert_ids=(0, 1))

    # Compressed-tensors storage stays a16 by default and rejects force_moe_decode_a16=True.
    ct_sources = make_sources(prefix, include_input_scales=True, compressed=True)
    loader, captured = make_loader(
        QwenWeightLoader, target_prefix=prefix, sources=ct_sources, storage="compressed_tensors"
    )
    assert loader.load_experts(0, expert_ids=(0, 1)) == "experts"
    assert captured["kwargs"]["activation_mode"] == "a16"
    assert captured["kwargs"]["scale_vectors"] is None
    loader, _ = make_loader(
        QwenWeightLoader,
        target_prefix=prefix,
        sources=ct_sources,
        storage="compressed_tensors",
        force_moe_decode_a16=True,
    )
    with pytest.raises(ValueError, match="calibrated W4A4 NVFP4"):
        loader.load_experts(0, expert_ids=(0, 1))

    # MTPWeightLoader keeps W4A16_NVFP4 MTP experts on a16 even when .input_scale tensors are present.
    for scale_shape in ((), (1,)):
        mtp_full = make_sources(mtp_prefix, include_input_scales=True, scale_shape=scale_shape)
        mtp_loader, mtp_cap = make_loader(MTPWeightLoader, target_prefix=mtp_prefix, sources=mtp_full)
        assert mtp_loader.load_experts(expert_ids=(0, 1)) == "experts"
        assert mtp_cap["kwargs"]["activation_mode"] == "a16"
        assert mtp_cap["kwargs"]["scale_vectors"] is None
