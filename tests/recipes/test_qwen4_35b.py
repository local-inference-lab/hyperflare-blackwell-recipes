# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Qwen4-35B-A3B Spark checkpoints, mixed MXFP8/NVFP4 MoE, and calibrated MTP KV scales."""

from __future__ import annotations

import json
import os
import struct
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from ignition.preparation.checkpoint import CheckpointError

from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.qwen38.checkpoint import _validate_tensors
from hyperflare_recipes.recipes.qwen38.checkpoint_schema import (
    PLE_PREFIX,
    expected_tensors,
)
from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE

CUDA = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires explicit CUDA_VISIBLE_DEVICES and FLARE_RUN_CUDA_TESTS=1",
)


def _lil_qwen4_quantization() -> dict:
    return {
        **{
            f"model.language_model.layers.{layer}.mlp.experts": {
                "quant_algo": "NVFP4",
                "group_size": 16,
            }
            for layer in range(QWEN4_35B_GEOMETRY.num_hidden_layers)
        },
        f"{PLE_PREFIX}.ngram_embedding": {"quant_algo": "FP8"},
    }


def test_qwen4_35b_recipe_sampling_defaults_and_ranges() -> None:
    defaults = QWEN4_35B_RECIPE.sampling_defaults
    assert defaults.temperature == 1.0
    assert defaults.top_p == 0.95
    assert defaults.top_k == 20
    assert defaults.presence_penalty == 0.0
    pp_range = defaults.ranges["presence_penalty"]
    assert (pp_range.min, pp_range.max) == (0.0, 1.5)
    by_alias = {ckpt.alias: ckpt for ckpt in QWEN4_35B_RECIPE.checkpoints}
    assert set(by_alias) == {"qwen4-35b-a3b", "qwen4-35b-a3b-mxfp8", "qwen4-35b-a3b-hybrid"}
    assert by_alias["qwen4-35b-a3b"].repository == "local-inference-lab/Qwen4-35B-A3B-NVFP4"
    assert by_alias["qwen4-35b-a3b"].revision == "42496ec4a707b56858943534cf3cd5b5aab93f15"
    assert by_alias["qwen4-35b-a3b"].fp8_ple is True
    assert by_alias["qwen4-35b-a3b-mxfp8"].repository == "eidonix/Qwen4-35B-A3B-MXFP8"
    assert by_alias["qwen4-35b-a3b-mxfp8"].revision == "f1feaf4809b74ff9cb0e1db87f6946a115f4b3d5"
    assert by_alias["qwen4-35b-a3b-mxfp8"].fp8_ple is True
    assert by_alias["qwen4-35b-a3b-hybrid"].repository == "eidonix/Qwen4-35B-A3B-NVFP4-MXFP8-Hybrid"
    assert by_alias["qwen4-35b-a3b-hybrid"].revision == "4590c68c1b492faeb5385458e517aa9746225192"
    assert by_alias["qwen4-35b-a3b-hybrid"].fp8_ple is False
    assert "dflash2" in QWEN4_35B_RECIPE.speculative_methods


def test_expected_tensors_for_mixed_mxfp8_nvfp4_qwen4_layout() -> None:
    quant = _lil_qwen4_quantization()
    quant["model.language_model.layers.1.mlp.experts"] = {"quant_algo": "MXFP8", "group_size": 32}
    quant["model.language_model.layers.7.self_attn.q_proj"] = {"quant_algo": "MXFP8", "group_size": 32}
    quant[f"{PLE_PREFIX}.ngram_embedding"] = {"quant_algo": "NVFP4", "group_size": 16}
    tensors = {name: (dtype, shape) for name, dtype, shape in expected_tensors(quant, QWEN4_35B_GEOMETRY)}
    assert tensors["model.language_model.layers.1.mlp.experts.0.gate_proj.weight"] == ("F8_E4M3", (512, 2048))
    assert tensors["model.language_model.layers.1.mlp.experts.0.gate_proj.weight_scale"] == ("U8", (512, 64))
    assert tensors["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"] == ("U8", (512, 1024))
    assert tensors["model.language_model.layers.7.self_attn.q_proj.weight"] == ("F8_E4M3", (8192, 2048))
    assert tensors["model.language_model.layers.7.self_attn.q_proj.weight_scale"] == ("U8", (8192, 64))
    assert tensors["model.language_model.layers.3.self_attn.q_proj.weight"] == ("BF16", (8192, 2048))
    assert tensors[f"{PLE_PREFIX}.ngram_embedding.shard_0.weight"] == ("U8", (1_250_028, 64))
    assert tensors[f"{PLE_PREFIX}.ngram_embedding.shard_0.weight_scale"] == ("F8_E4M3", (1_250_028, 8))
    assert tensors[f"{PLE_PREFIX}.ngram_embedding.weight_scale_2"] == ("F32", (1,))


def test_linear_format_allows_calibrated_kv_scales_on_bf16_projections() -> None:
    loader = DirectWeightLoader.__new__(DirectWeightLoader)
    loader.quantization = {}
    loader._sources = {
        "model.language_model.layers.3.self_attn.k_proj.weight": SimpleNamespace(dtype=torch.bfloat16, ndim=2),
        "model.language_model.layers.3.self_attn.k_proj.k_scale": SimpleNamespace(dtype=torch.float32, ndim=0),
        "model.language_model.layers.3.self_attn.v_proj.weight": SimpleNamespace(dtype=torch.bfloat16, ndim=2),
        "model.language_model.layers.3.self_attn.v_proj.v_scale": SimpleNamespace(dtype=torch.float32, ndim=0),
    }
    assert loader.linear_format("model.language_model.layers.3.self_attn.k_proj") == "bfloat16"
    assert loader.linear_format("model.language_model.layers.3.self_attn.v_proj") == "bfloat16"
    # Unrelated projections and mismatched scale suffixes must still be rejected.
    loader._sources["model.language_model.layers.3.self_attn.o_proj.weight"] = SimpleNamespace(
        dtype=torch.bfloat16, ndim=2
    )
    loader._sources["model.language_model.layers.3.self_attn.o_proj.k_scale"] = SimpleNamespace(
        dtype=torch.float32, ndim=0
    )
    with pytest.raises(ValueError, match="missing quantized_layers declaration"):
        loader.linear_format("model.language_model.layers.3.self_attn.o_proj")
    loader._sources["model.language_model.layers.3.self_attn.k_proj.v_scale"] = SimpleNamespace(
        dtype=torch.float32, ndim=0
    )
    with pytest.raises(ValueError, match="missing quantized_layers declaration"):
        loader.linear_format("model.language_model.layers.3.self_attn.k_proj")


def test_validate_tensors_accepts_paired_mtp_kv_scales_and_rejects_unpaired() -> None:
    quant = _lil_qwen4_quantization()
    base = {
        name: SimpleNamespace(dtype=dtype[0] if isinstance(dtype, tuple) else dtype, shape=shape)
        for name, dtype, shape in expected_tensors(quant, QWEN4_35B_GEOMETRY)
    }
    k_name = "mtp.layers.0.self_attn.k_proj.k_scale"
    v_name = "mtp.layers.0.self_attn.v_proj.v_scale"

    paired = {
        **base,
        k_name: SimpleNamespace(dtype="F32", shape=(1,)),
        v_name: SimpleNamespace(dtype="F32", shape=()),
    }
    _validate_tensors(paired, quant, QWEN4_35B_GEOMETRY)

    unpaired = {**base, k_name: SimpleNamespace(dtype="F32", shape=(1,))}
    with pytest.raises(CheckpointError, match="unpaired KV cache scale"):
        _validate_tensors(unpaired, quant, QWEN4_35B_GEOMETRY)


def test_mtp_weight_loader_loads_and_validates_kv_scales(monkeypatch: pytest.MonkeyPatch) -> None:
    """MTPWeightLoader shares paired k_scale/v_scale loading with QwenWeightLoader."""
    from ignition.preparation import persistent

    from hyperflare_recipes.recipes.qwen38.mtp_weights import MTPWeightLoader

    monkeypatch.setattr(persistent, "persistent_copy", lambda tensor: tensor.clone())
    k_path = "mtp.layers.0.self_attn.k_proj.k_scale"
    v_path = "mtp.layers.0.self_attn.v_proj.v_scale"
    tensors = {
        k_path: torch.tensor([0.25], dtype=torch.float32),
        v_path: torch.tensor([0.5], dtype=torch.float32),
    }
    loader = object.__new__(MTPWeightLoader)
    loader._sources = dict.fromkeys(tensors)
    loader.load_tensor = lambda path, *, temporary=False: tensors[path]
    loader.load_tensors = lambda names, *, extents=None, temporary=False: tuple(
        loader.load_tensor(name, temporary=temporary) for name in names
    )

    scales = loader.load_qsa_kv_scales("mtp.layers.0.self_attn")
    assert set(scales) == {"k_scale", "v_scale"}
    assert scales["k_scale"].shape == (1,) and float(scales["k_scale"].item()) == 0.25
    assert scales["v_scale"].shape == (1,) and float(scales["v_scale"].item()) == 0.5

    # Absent scales return an empty dict.
    loader._sources = {}
    assert loader.load_qsa_kv_scales("mtp.layers.0.self_attn") == {}

    # Unpaired scales are rejected.
    loader._sources = {k_path: object()}
    with pytest.raises(CheckpointError, match="must be paired"):
        loader.load_qsa_kv_scales("mtp.layers.0.self_attn")

    # Non-positive scales are rejected.
    loader._sources = {k_path: object(), v_path: object()}
    loader.load_tensor = lambda _path, *, temporary=False: torch.tensor([0.0], dtype=torch.float32)
    with pytest.raises(CheckpointError, match="finite and positive"):
        loader.load_qsa_kv_scales("mtp.layers.0.self_attn")


def test_hybrid_mxfp8_nvfp4_load_experts_with_force_moe_decode_a16() -> None:
    """Hybrid checkpoints route MXFP8 layers to MXFP8 A8 even under force_moe_decode_a16."""
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38.weights import QwenWeightLoader

    calls = []
    loader = object.__new__(QwenWeightLoader)
    loader.geometry = QWEN4_35B_GEOMETRY
    loader.shard = TensorParallelShard(0, 1)
    loader.force_moe_decode_a16 = True
    loader.moe_prefill_activation = None
    loader.expert_scale_compression = None
    loader._require_open = lambda: None
    loader._sources = {
        f"model.language_model.layers.16.mlp.experts.{e}.{proj}.{suffix}": torch.tensor(1.0, dtype=torch.float32)
        for e in (0, 1)
        for proj in ("gate_proj", "up_proj", "down_proj")
        for suffix in ("weight_scale_2", "input_scale")
    }
    loader.quantization = {
        "model.language_model.layers.0.mlp.experts": {
            "quant_algo": "MXFP8",
            "group_size": 32,
        },
        "model.language_model.layers.16.mlp.experts": {
            "quant_algo": "NVFP4",
            "group_size": 16,
        },
    }
    loader.load_mxfp8_experts = lambda prefixes, **kw: calls.append(("mxfp8", len(prefixes), kw)) or "mxfp8_res"
    loader.load_fp4_experts = lambda prefixes, **kw: calls.append(("fp4", len(prefixes), kw)) or "fp4_res"

    assert loader.load_experts(0, expert_ids=(0, 1)) == "mxfp8_res"
    assert loader.load_experts(16, expert_ids=(0, 1)) == "fp4_res"
    assert calls[0][0] == "mxfp8" and calls[0][1] == 2 and calls[0][2]["intermediate_range"] == (0, 512)
    assert calls[1][0] == "fp4" and calls[1][2]["format"] == "nvfp4" and calls[1][2]["activation_mode"] == "a16"
    assert calls[1][2]["a4_prefill"] is True


def test_qwen_moe_weights_load_gates_experts_a4_prefill_by_layer_format(monkeypatch: pytest.MonkeyPatch) -> None:
    """QwenMoeWeights.load reads a4_prefill from prepared experts and falls back to layer format."""
    from hyperflare_recipes.recipes.qwen38 import moe as qwen_moe

    monkeypatch.setattr(qwen_moe.SharedExpertWeights, "load", classmethod(lambda cls, _l, _layer, *, gate=None: "shared"))

    # Path 1: PreparedExperts exposes plan.activation.a4_prefill directly (no duplicate expert_format lookup).
    prepared_by_layer = {
        0: SimpleNamespace(plan=SimpleNamespace(activation=SimpleNamespace(a4_prefill=False))),
        16: SimpleNamespace(plan=SimpleNamespace(activation=SimpleNamespace(a4_prefill=True))),
    }
    loader_with_plan = SimpleNamespace(
        force_moe_decode_a16=True,
        device=torch.device("cpu"),
        shard=SimpleNamespace(world_size=1),
        quantization={},
        load_tensor=lambda _name, *, temporary=False: torch.zeros(1),
        load_experts=lambda layer, scale_scratch=None: prepared_by_layer[layer],
    )
    assert qwen_moe.QwenMoeWeights.load(loader_with_plan, 0).experts_a4_prefill is False
    assert qwen_moe.QwenMoeWeights.load(loader_with_plan, 16).experts_a4_prefill is True

    # Path 2: Fallback (e.g. offloaded scales without .plan) checks quantization metadata.
    loader_fallback = SimpleNamespace(
        force_moe_decode_a16=True,
        device=torch.device("cpu"),
        shard=SimpleNamespace(world_size=1),
        quantization={
            "model.language_model.layers.0.mlp.experts": {"quant_algo": "MXFP8", "group_size": 32},
            "model.language_model.layers.16.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
        },
        load_tensor=lambda _name, *, temporary=False: torch.zeros(1),
        load_experts=lambda _layer, scale_scratch=None: "offloaded_scales",
    )
    assert qwen_moe.QwenMoeWeights.load(loader_fallback, 0).experts_a4_prefill is False
    assert qwen_moe.QwenMoeWeights.load(loader_fallback, 16).experts_a4_prefill is True

    # Calibrated ModelOpt W4A16_NVFP4 also enables experts_a4_prefill via layer_uses_a4_prefill fallback.
    loader_calibrated_w4a16 = SimpleNamespace(
        force_moe_decode_a16=True,
        geometry=QWEN4_35B_GEOMETRY,
        device=torch.device("cpu"),
        shard=SimpleNamespace(world_size=1),
        quantization={
            "model.language_model.layers.0.mlp.experts": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
            "model.language_model.layers.1.mlp.experts": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
        },
        _sources={
            f"model.language_model.layers.0.mlp.experts.{e}.{proj}.input_scale": object()
            for e in range(QWEN4_35B_GEOMETRY.num_experts)
            for proj in ("gate_proj", "up_proj", "down_proj")
        },
        load_tensor=lambda _name, *, temporary=False: torch.zeros(1),
        load_experts=lambda _layer, scale_scratch=None: "offloaded_scales",
    )
    assert qwen_moe.QwenMoeWeights.load(loader_calibrated_w4a16, 0).experts_a4_prefill is True
    assert qwen_moe.QwenMoeWeights.load(loader_calibrated_w4a16, 1).experts_a4_prefill is False

    # On SM120 TP2, MXFP8 layers (layer > 0, experts_a4_prefill=False) must not load shared_replicated,
    # whereas NVFP4 A16 layers (experts_a4_prefill=True) do.
    replicated_calls = []
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    monkeypatch.setattr(qwen_moe.SharedExpertWeights, "load", classmethod(lambda cls, _l, _layer, *, gate=None: SimpleNamespace(gate="g")))
    monkeypatch.setattr(
        qwen_moe.SharedExpertWeights,
        "load_replicated",
        classmethod(lambda cls, _l, layer, *, gate=None: replicated_calls.append(layer) or "rep"),
    )
    prepared_sm120 = {
        4: SimpleNamespace(plan=SimpleNamespace(activation=SimpleNamespace(a4_prefill=False))),
        16: SimpleNamespace(plan=SimpleNamespace(activation=SimpleNamespace(a4_prefill=True))),
    }
    loader_sm120_tp2 = SimpleNamespace(
        force_moe_decode_a16=True,
        device=torch.device("cuda", 0),
        shard=SimpleNamespace(world_size=2),
        quantization={},
        load_tensor=lambda _name, *, temporary=False: torch.zeros(1),
        load_experts=lambda layer, scale_scratch=None: prepared_sm120[layer],
    )
    assert qwen_moe.QwenMoeWeights.load(loader_sm120_tp2, 4).shared_replicated is None
    assert qwen_moe.QwenMoeWeights.load(loader_sm120_tp2, 16).shared_replicated == "rep"
    assert replicated_calls == [16]


def test_load_experts_rejects_expert_scale_compression_on_mxfp8_layer() -> None:
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38.weights import QwenWeightLoader

    loader = object.__new__(QwenWeightLoader)
    loader._require_open = lambda: None
    loader.geometry = QWEN4_35B_GEOMETRY
    loader.shard = TensorParallelShard(0, 1)
    loader.force_moe_decode_a16 = False
    loader.expert_scale_compression = "csf"
    loader.quantization = {
        "model.language_model.layers.0.mlp.experts": {"quant_algo": "MXFP8", "group_size": 32},
    }
    with pytest.raises(ValueError, match="NVFP4 routed experts"):
        loader.load_experts(0, expert_ids=(0,))


def test_model_weights_load_force_moe_decode_a16_rejects_all_mxfp8_and_accepts_hybrid(monkeypatch) -> None:
    from hyperflare_recipes.recipes.qwen38 import decoder as qwen_decoder

    class _StopAfterCheck(RuntimeError):
        pass

    def _run_load(
        quantization: dict[str, dict[str, object]],
        *,
        force_a16: bool = True,
        tiered_packer=None,
        tensors: dict[str, object] | None = None,
    ) -> None:
        class _FakeLoader:
            def __init__(self, *_a, **_kw):
                self.quantization = quantization
                self.geometry = QWEN4_35B_GEOMETRY

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def load_tensors(self, *_a, **_kw):
                raise _StopAfterCheck("reached tensor loading")

        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 1))
        monkeypatch.setattr(qwen_decoder, "device_memory_info", lambda _d: (128 << 30, 128 << 30))
        monkeypatch.setattr(qwen_decoder, "allocated_tensor_bytes", lambda _d: 0)
        monkeypatch.setattr(qwen_decoder, "create_model_tree", lambda _m: SimpleNamespace())
        monkeypatch.setattr(qwen_decoder, "QwenWeightLoader", _FakeLoader)
        manifest = SimpleNamespace(tensors=tensors or {}, geometry=QWEN4_35B_GEOMETRY)
        qwen_decoder.ModelWeights.load(
            manifest, torch.device("cuda", 0), force_moe_decode_a16=force_a16, tiered_packer=tiered_packer,
        )

    all_mxfp8 = {
        f"model.language_model.layers.{i}.mlp.experts": {"quant_algo": "MXFP8", "group_size": 32}
        for i in range(QWEN4_35B_GEOMETRY.num_hidden_layers)
    }
    with pytest.raises(ValueError, match="NVFP4 routed-expert layer"):
        _run_load(all_mxfp8)

    all_w4a16 = {
        f"model.language_model.layers.{i}.mlp.experts": {"quant_algo": "W4A16_NVFP4", "group_size": 16}
        for i in range(QWEN4_35B_GEOMETRY.num_hidden_layers)
    }
    with pytest.raises(ValueError, match="calibrated W4A4 NVFP4 or calibrated W4A16_NVFP4 routed-expert layer"):
        _run_load(all_w4a16)

    calibrated_w4a16_tensors = {
        f"model.language_model.layers.0.mlp.experts.{e}.{proj}.input_scale": object()
        for e in range(QWEN4_35B_GEOMETRY.num_experts)
        for proj in ("gate_proj", "up_proj", "down_proj")
    }
    with pytest.raises(_StopAfterCheck):
        _run_load(all_w4a16, tensors=calibrated_w4a16_tensors)

    hybrid = dict(all_mxfp8)
    hybrid["model.language_model.layers.0.mlp.experts"] = {"quant_algo": "NVFP4", "group_size": 16}
    with pytest.raises(_StopAfterCheck):
        _run_load(hybrid)

    # Tiered MoE offload requires uniform (format, mode) across decoder layers, rejecting both
    # MXFP8/NVFP4 mixes, W4A4/W4A16 NVFP4 mixes, and plain/CSF NVFP4 mixes before tensor loading.
    with pytest.raises(ValueError, match="uniform routed-expert quantization"):
        _run_load(hybrid, force_a16=False, tiered_packer=object())
    mixed_a4_a16 = dict(all_w4a16)
    mixed_a4_a16["model.language_model.layers.0.mlp.experts"] = {"quant_algo": "NVFP4", "group_size": 16}
    with pytest.raises(ValueError, match="uniform routed-expert quantization"):
        _run_load(mixed_a4_a16, force_a16=False, tiered_packer=object())
    mixed_plain_csf = {
        f"model.language_model.layers.{i}.mlp.experts": {
            "quant_algo": "NVFP4",
            "group_size": 16,
            **({"weight_scale_encoding": "csf"} if i == 0 else {}),
        }
        for i in range(QWEN4_35B_GEOMETRY.num_hidden_layers)
    }
    with pytest.raises(ValueError, match="uniform routed-expert quantization"):
        _run_load(mixed_plain_csf, force_a16=False, tiered_packer=object())
    with pytest.raises(_StopAfterCheck):
        _run_load(all_mxfp8, force_a16=False, tiered_packer=object())
    with pytest.raises(_StopAfterCheck):
        _run_load(all_w4a16, force_a16=False, tiered_packer=object())

    # Unsupported MXFP8 MTP experts must also fail early at schema inspection and config validation time.
    from hyperflare_recipes.recipes.qwen38.checkpoint import CheckpointError, _validate_config_and_quantization
    from hyperflare_recipes.recipes.qwen38.checkpoint_schema import ROPE_GEOMETRY, _mlp, expected_quantization

    with pytest.raises(ValueError, match="unsupported expert format 'mxfp8'"):
        list(
            _mlp(
                "mtp.layers.0.mlp",
                geometry=QWEN4_35B_GEOMETRY,
                mtp=True,
                quantization={"mtp.layers.0.mlp.experts": {"quant_algo": "MXFP8", "group_size": 32}},
            )
        )

    with pytest.raises(ValueError, match="unsupported expert format 'nvfp4_csf'"):
        list(
            _mlp(
                "mtp.layers.0.mlp",
                geometry=QWEN4_35B_GEOMETRY,
                mtp=True,
                quantization={
                    "mtp.layers.0.mlp.experts": {
                        "quant_algo": "NVFP4",
                        "group_size": 16,
                        "weight_scale_encoding": "csf_32x2_v1",
                    }
                },
            )
        )

    quantized = dict(expected_quantization(QWEN4_35B_GEOMETRY))
    quantized["mtp.layers.0.mlp.experts"] = {"quant_algo": "MXFP8", "group_size": 32}
    bad_mtp_cfg = {
        "model_type": QWEN4_35B_GEOMETRY.model_type,
        "architectures": [QWEN4_35B_GEOMETRY.architecture],
        "text_config": {
            **QWEN4_35B_GEOMETRY.text_geometry,
            "max_position_embeddings": QWEN4_35B_GEOMETRY.max_position_embeddings,
            "layer_types": [
                "full_attention" if i % 4 == 3 else "linear_attention"
                for i in range(QWEN4_35B_GEOMETRY.num_hidden_layers)
            ],
            "rope_parameters": {"rope_type": "default", **ROPE_GEOMETRY},
        },
        "vision_config": dict(QWEN4_35B_GEOMETRY.vision_geometry),
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": quantized,
        },
    }
    with pytest.raises(CheckpointError, match="ordinary NVFP4"):
        _validate_config_and_quantization(bad_mtp_cfg)


def test_qwen4_hybrid_checkpoint_rejects_tiered_moe_offload_at_validation(tmp_path) -> None:
    import json
    from dataclasses import replace

    from hyperflare_recipes.parameters import TieredMoeOffloadParameters
    from hyperflare_recipes.recipes.qwen38.checkpoint_schema import ROPE_GEOMETRY
    from hyperflare_recipes.recipes.qwen38.recipe import inspect_replacement
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext

    hybrid_ckpt = next(c for c in QWEN4_35B_RECIPE.checkpoints if c.alias == "qwen4-35b-a3b-hybrid")
    assert hybrid_ckpt.mixed_routed_expert_formats is True
    for alias in ("qwen4-35b-a3b", "qwen4-35b-a3b-mxfp8"):
        uniform_ckpt = next(c for c in QWEN4_35B_RECIPE.checkpoints if c.alias == alias)
        assert uniform_ckpt.mixed_routed_expert_formats is False

    # inspect_replacement must also detect mixed NVFP4/W4A16_NVFP4 and plain/CSF NVFP4 replacements.
    base_ckpt = next(c for c in QWEN4_35B_RECIPE.checkpoints if c.alias == "qwen4-35b-a3b")
    for label, qlayers in (
        (
            "mixed_a4_a16",
            {
                f"model.language_model.layers.{i}.mlp.experts": {
                    "quant_algo": "NVFP4" if i == 0 else "W4A16_NVFP4",
                    "group_size": 16,
                }
                for i in range(QWEN4_35B_GEOMETRY.num_hidden_layers)
            },
        ),
        (
            "mixed_plain_csf",
            {
                f"model.language_model.layers.{i}.mlp.experts": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                    **({"weight_scale_encoding": "csf"} if i == 0 else {}),
                }
                for i in range(QWEN4_35B_GEOMETRY.num_hidden_layers)
            },
        ),
    ):
        ckpt_dir = tmp_path / label
        ckpt_dir.mkdir()
        (ckpt_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": QWEN4_35B_GEOMETRY.model_type,
                    "architectures": [QWEN4_35B_GEOMETRY.architecture],
                    "text_config": {
                        **QWEN4_35B_GEOMETRY.text_geometry,
                        "rope_parameters": {"rope_type": "default", **ROPE_GEOMETRY},
                    },
                    "quantization_config": {"quantized_layers": qlayers},
                }
            )
        )
        rep = replace(
            base_ckpt,
            alias=label,
            repository=str(ckpt_dir),
            revision="local",
        )
        inspected = inspect_replacement(ckpt_dir, rep)
        assert inspected is not None
        assert inspected.mixed_routed_expert_formats is True

    gpu = SimpleNamespace(capability=(12, 1), total_bytes=120 << 30, free_bytes=100 << 30)
    for offload_params in (
        TieredMoeOffloadParameters(enabled=True, offloaded_expert_bytes=18_119_393_280),
        TieredMoeOffloadParameters(enabled=True, offload_only=True, offloaded_expert_bytes=18_119_393_280),
        TieredMoeOffloadParameters(extents_dir="/tmp/extents", offloaded_expert_bytes=18_119_393_280),
    ):
        params = replace(QWEN4_35B_RECIPE.parameters, tiered_moe_offload=offload_params)
        ctx = ParameterContext(
            recipe=QWEN4_35B_RECIPE,
            checkpoint=hybrid_ckpt,
            root=params,
            defaults=QWEN4_35B_RECIPE.parameters,
            gpus=(gpu,),
            world_size=1,
        )
        with pytest.raises(UsageError, match="uniform routed-expert quantization"):
            params.validate(ctx)


def test_inspect_replacement_budgets_pre_encoded_csf_qwen4_35b(tmp_path) -> None:
    from dataclasses import replace

    from hyperflare_recipes.recipes.qwen38.checkpoint_schema import PLE_PREFIX, ROPE_GEOMETRY
    from hyperflare_recipes.recipes.qwen38.recipe import (
        RECIPE,
        _csf_estimated_scale_saving,
        inspect_replacement,
    )

    base_q4 = QWEN4_35B_RECIPE.checkpoints[0]
    assert base_q4.expansion_bytes == 0
    expected_saving = _csf_estimated_scale_saving(QWEN4_35B_GEOMETRY)
    assert expected_saving > 0

    for label, ple_fp8, stored_bytes, expected_ple_bytes in (
        ("csf_nvfp4_ple", False, 35_000_000_000, QWEN4_35B_GEOMETRY.ple_table_bytes),
        ("csf_fp8_ple", True, 44_500_000_000, QWEN4_35B_GEOMETRY.ple_fp8_bytes),
    ):
        qlayers = {
            f"model.language_model.layers.{layer}.mlp.experts": {
                "quant_algo": "NVFP4",
                "group_size": 16,
                "weight_scale_encoding": "csf",
            }
            for layer in range(QWEN4_35B_GEOMETRY.num_hidden_layers)
        }
        if ple_fp8:
            qlayers[f"{PLE_PREFIX}.ngram_embedding"] = {"quant_algo": "FP8"}
        ckpt_dir = tmp_path / label
        ckpt_dir.mkdir()
        (ckpt_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": QWEN4_35B_GEOMETRY.model_type,
                    "architectures": [QWEN4_35B_GEOMETRY.architecture],
                    "text_config": {
                        **QWEN4_35B_GEOMETRY.text_geometry,
                        "rope_parameters": {"rope_type": "default", **ROPE_GEOMETRY},
                    },
                    "quantization_config": {"quantized_layers": qlayers},
                }
            )
        )
        rep = replace(
            base_q4,
            alias=label,
            repository=str(ckpt_dir),
            revision="local",
            stored_bytes=stored_bytes,
            device_bytes=round(base_q4.device_bytes * (stored_bytes / base_q4.stored_bytes)),
        )
        inspected = inspect_replacement(ckpt_dir, rep)
        assert inspected is not None
        assert inspected.fp8_ple is ple_fp8
        expected_device = stored_bytes - expected_ple_bytes
        assert inspected.device_bytes == expected_device
        assert inspected.expansion_bytes == expected_saving
        assert inspected.scale_compressed_device_bytes == {"csf": expected_device - expected_saving}
        router_pad = QWEN4_35B_GEOMETRY.num_hidden_layers * 15 * QWEN4_35B_GEOMETRY.hidden_size * 2
        csf_params = replace(
            QWEN4_35B_RECIPE.parameters,
            expert_scale_compression=replace(
                QWEN4_35B_RECIPE.parameters.expert_scale_compression,
                encoding="csf",
            ),
        )
        embedding_bytes = QWEN4_35B_GEOMETRY.vocab_size * QWEN4_35B_GEOMETRY.hidden_size * 2
        for world_size in (1, 2, 4):
            replicated_embedding = (
                embedding_bytes - embedding_bytes // world_size if world_size > 1 else 0
            )
            native_bytes = QWEN4_35B_RECIPE.weights_bytes(inspected, world_size)
            csf_bytes = QWEN4_35B_RECIPE.weights_bytes(inspected, world_size, csf_params)
            assert (
                native_bytes
                == -(-(expected_device + expected_saving) // world_size)
                + replicated_embedding
                + router_pad
            )
            assert (
                csf_bytes
                == -(-expected_device // world_size) + replicated_embedding + router_pad
            )
            assert csf_bytes < native_bytes

    # Preserves Qwen3.8's exact measured expansion_bytes when a CSF replacement is inspected.
    q38_base = RECIPE.checkpoints[0]
    q38_dir = tmp_path / "q38_csf"
    q38_dir.mkdir()
    from hyperflare_recipes.recipes.qwen38.checkpoint_schema import QWEN38_GEOMETRY

    q38_qlayers = {
        f"model.language_model.layers.{layer}.mlp.experts": {
            "quant_algo": "NVFP4",
            "group_size": 16,
            "weight_scale_encoding": "csf",
        }
        for layer in range(QWEN38_GEOMETRY.num_hidden_layers)
    }
    (q38_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": QWEN38_GEOMETRY.model_type,
                "architectures": [QWEN38_GEOMETRY.architecture],
                "text_config": {
                    **QWEN38_GEOMETRY.text_geometry,
                    "rope_parameters": {"rope_type": "default", **ROPE_GEOMETRY},
                },
                "quantization_config": {"quantized_layers": q38_qlayers},
            }
        )
    )
    q38_inspected = inspect_replacement(q38_dir, q38_base)
    assert q38_inspected is None
    assert q38_base.expansion_bytes == 3_393_142_636

    # FP8-PLE replacements must still return a Qwen38Checkpoint with fp8_ple=True when byte counts match.
    from dataclasses import fields
    from ignition.declaration import Checkpoint

    fp8_same_bytes_dir = tmp_path / "fp8_ple_same_bytes"
    fp8_same_bytes_dir.mkdir()
    fp8_qlayers = {
        **_lil_qwen4_quantization(),
        "mtp.layers.0.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
    }
    (fp8_same_bytes_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": QWEN4_35B_GEOMETRY.model_type,
                "architectures": [QWEN4_35B_GEOMETRY.architecture],
                "text_config": {
                    **QWEN4_35B_GEOMETRY.text_geometry,
                    "rope_parameters": {"rope_type": "default", **ROPE_GEOMETRY},
                },
                "quantization_config": {"quantized_layers": fp8_qlayers},
            }
        )
    )
    plain_rep = replace(
        Checkpoint(**{f.name: getattr(base_q4, f.name) for f in fields(Checkpoint)}),
        alias="fp8_ple_same_bytes",
        repository=str(fp8_same_bytes_dir),
        revision="local",
    )
    fp8_inspected = inspect_replacement(fp8_same_bytes_dir, plain_rep)
    assert fp8_inspected is not None
    assert fp8_inspected.fp8_ple is True


def test_load_bf16_experts_as_nvfp4_rejects_half_fused_sources() -> None:
    loader = object.__new__(DirectWeightLoader)
    loader._require_open = lambda: None
    loader._sources = {
        "mtp.layers.0.mlp.experts.gate_up_proj": torch.zeros((4, 512, 256), dtype=torch.bfloat16),
    }
    with pytest.raises(ValueError, match="both gate_up_proj and down_proj"):
        loader.load_bf16_experts_as_nvfp4(
            "mtp.layers.0.mlp.experts",
            num_experts=4,
            hidden_size=256,
            intermediate_size=256,
        )


@CUDA
def test_load_bf16_experts_as_nvfp4_fused_3d_gate_up_parity(tmp_path) -> None:
    from safetensors.torch import save_file

    device = torch.device("cuda:0")
    torch.manual_seed(0)
    num_experts, intermediate, hidden = 4, 256, 256
    gate = torch.randn((num_experts, intermediate, hidden), dtype=torch.bfloat16) * 0.25
    up = torch.randn((num_experts, intermediate, hidden), dtype=torch.bfloat16) * 0.25
    down = torch.randn((num_experts, hidden, intermediate), dtype=torch.bfloat16) * 0.25
    # Transformers Qwen4ExpTextExperts packs gate in [:I] and up in [I:].
    gate_up = torch.cat((gate, up), dim=1).contiguous()

    shard_name = "mtp.safetensors"
    shard_path = tmp_path / shard_name
    save_file(
        {
            "mtp.layers.0.mlp.experts.gate_up_proj": gate_up,
            "mtp.layers.0.mlp.experts.down_proj": down,
        },
        str(shard_path),
    )

    raw = shard_path.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len])
    data_start = 8 + header_len
    records = {
        name: SimpleNamespace(
            shard=shard_name,
            dtype=meta["dtype"],
            shape=tuple(meta["shape"]),
            offset=data_start + meta["data_offsets"][0],
            nbytes=meta["data_offsets"][1] - meta["data_offsets"][0],
        )
        for name, meta in header.items()
        if name != "__metadata__"
    }
    manifest = SimpleNamespace(snapshot=tmp_path, tensors=records, shards=(shard_name,), index_path=None)

    with DirectWeightLoader(manifest, device) as loader:
        packed = loader.load_bf16_experts_as_nvfp4(
            "mtp.layers.0.mlp.experts",
            num_experts=num_experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
        )
    assert packed.num_experts == num_experts
    assert packed.hidden_size == hidden
    assert packed.intermediate_size == intermediate
    assert packed.w1_fp4.nbytes == num_experts * 2 * intermediate * (hidden // 2)
    assert packed.w2_fp4.nbytes == num_experts * hidden * (intermediate // 2)

    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.recipes.qwen38.tuning import preparation_session

    x = torch.randn((4, hidden), dtype=torch.bfloat16, device=device)
    topk_ids = torch.tensor([[0], [1], [2], [3]], dtype=torch.int32, device=device)
    topk_weights = torch.ones((4, 1), dtype=torch.float32, device=device)
    out = torch.empty_like(x)
    with preparation_session(device=device, checkpoint="test-qwen4-35b-mtp") as session:
        routed = PreparedRoutedExperts(
            x, packed, topk_ids, topk_weights, out, session=session, name="test.mtp_experts"
        )
        session.tune()
    routed()
    torch.cuda.synchronize(device)

    # Compare each token's output against canonical BF16 F.silu(gate(x)) * up(x) @ down.T.
    for e in range(num_experts):
        xe = x[e : e + 1]
        ref = F.linear(F.silu(F.linear(xe, gate[e].to(device))) * F.linear(xe, up[e].to(device)), down[e].to(device))
        swapped = F.linear(
            F.silu(F.linear(xe, up[e].to(device))) * F.linear(xe, gate[e].to(device)), down[e].to(device)
        )
        cos = F.cosine_similarity(out[e : e + 1].float().flatten(), ref.float().flatten(), dim=0).item()
        cos_swapped = F.cosine_similarity(out[e : e + 1].float().flatten(), swapped.float().flatten(), dim=0).item()
        assert cos > 0.97, f"expert {e} cosine {cos:.4f} too low (gate/up swap or scale error)"
        assert cos > cos_swapped + 0.15, f"expert {e} cosine {cos:.4f} not clearly above swapped {cos_swapped:.4f}"
