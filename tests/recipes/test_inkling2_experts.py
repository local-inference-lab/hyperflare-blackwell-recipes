# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inkling2 static expert calibration and tensor-parallel loading geometry."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.inkling2 import decoder as inkling_decoder
from hyperflare_recipes.recipes.inkling2.decoder import expert_activation_mode
from hyperflare_recipes.recipes.inkling2.experts import (
    DEFAULT_PREFILL_A16_MAX_TOKENS,
    SM121_PREFILL_A16_MAX_TOKENS,
    _expert_scale_vectors,
    default_prefill_a16_max_tokens,
    load_experts,
)


def _sources(prefixes):
    sources = {}
    for prefix in prefixes:
        for projection in ("up_proj", "gate_proj", "down_proj"):
            sources[f"{prefix}.{projection}.weight"] = torch.empty((1, 1), dtype=torch.uint8)
            sources[f"{prefix}.{projection}.weight_scale"] = torch.empty((1, 1), dtype=torch.float8_e4m3fn)
            sources[f"{prefix}.{projection}.weight_scale_2"] = torch.tensor(.25)
            sources[f"{prefix}.{projection}.input_scale"] = torch.tensor(.5)
    return sources


@pytest.mark.parametrize("rank", range(4))
def test_expert_loading_declares_shared_a4_a16_owner_and_exact_tp_partition(rank):
    prefixes = tuple(f"model.language_model.layers.47.mlp.experts.{expert}" for expert in range(384))
    loader = SimpleNamespace(_sources=_sources(prefixes), load_fp4_experts=lambda names, **options: (names, options))
    names, options = load_experts(loader, 47, shard=TensorParallelShard(rank, 4))
    assert names == prefixes
    assert options["intermediate_range"] == (rank * 576, (rank + 1) * 576)
    assert options["hidden_size"] == 4608 and options["intermediate_size"] == 2304
    assert options["activation_mode"] == "a4" and options["activation"] == "situ"
    assert options["a16_max_tokens"] == 64
    assert [vector.tolist() for vector in options["scale_vectors"]] == [[.25] * 384] * 2 + [[2.] * 384] * 2


@pytest.mark.parametrize("invalid", ("gate_weight", "gate_input", "shared_input", "zero", "nan", "dtype", "overflow"))
def test_expert_calibration_rejects_incompatible_static_scales(invalid):
    prefixes = ("expert0", "expert1")
    sources = _sources(prefixes)
    if invalid == "gate_weight":
        sources["expert0.gate_proj.weight_scale_2"] = torch.tensor(.125)
    elif invalid == "gate_input":
        sources["expert0.gate_proj.input_scale"] = torch.tensor(.25)
    elif invalid == "shared_input":
        for projection in ("gate_proj", "up_proj"):
            sources[f"expert1.{projection}.input_scale"] = torch.tensor(.25)
    elif invalid == "dtype":
        sources["expert0.down_proj.input_scale"] = torch.tensor(.5, dtype=torch.bfloat16)
    else:
        sources["expert0.down_proj.input_scale"] = torch.tensor({"zero": 0., "nan": float("nan"), "overflow": 1.e-40}[invalid])
    with pytest.raises(ValueError):
        _expert_scale_vectors(sources, prefixes)


@pytest.mark.parametrize("rank", range(4))
def test_expert_loading_autodetects_mxfp8_layers_from_checkpoint_dtypes(rank):
    prefixes = tuple(f"model.language_model.layers.40.mlp.experts.{expert}" for expert in range(384))
    sources = {
        f"{prefix}.{projection}.weight": torch.empty((1, 1), dtype=torch.float8_e4m3fn)
        for prefix in prefixes for projection in ("up_proj", "gate_proj", "down_proj")
    }
    sources.update({
        f"{prefix}.{projection}.weight_scale": torch.empty((1, 1), dtype=torch.uint8)
        for prefix in prefixes for projection in ("up_proj", "gate_proj", "down_proj")
    })
    loader = SimpleNamespace(
        _sources=sources,
        load_mxfp8_experts=lambda names, **options: ("mxfp8", names, options),
        load_fp4_experts=lambda names, **options: ("nvfp4", names, options),
    )
    kind, names, options = load_experts(loader, 40, shard=TensorParallelShard(rank, 4))
    assert kind == "mxfp8"
    assert names == prefixes
    assert options == dict(
        hidden_size=4608,
        intermediate_size=2304,
        intermediate_range=(rank * 576, (rank + 1) * 576),
        activation="situ",
    )


@pytest.mark.parametrize(
    "bad_case",
    (
        "empty",
        "mixed_dtype",
        "unsupported_dtype",
        "missing_projection",
        "bad_nvfp4_scale_dtype",
        "bad_mxfp8_scale_dtype",
    ),
)
def test_expert_format_detection_rejects_inconsistent_layers(bad_case):
    prefixes = tuple(f"model.language_model.layers.40.mlp.experts.{expert}" for expert in range(384))
    if bad_case == "empty":
        sources = {}
    elif bad_case == "bad_nvfp4_scale_dtype":
        sources = _sources(prefixes)
        sources[f"{prefixes[0]}.up_proj.weight_scale"] = torch.empty((1, 1), dtype=torch.uint8)
    else:
        sources = {
            f"{prefix}.{projection}.weight": torch.empty((1, 1), dtype=torch.float8_e4m3fn)
            for prefix in prefixes for projection in ("up_proj", "gate_proj", "down_proj")
        }
        if bad_case == "mixed_dtype":
            sources[f"{prefixes[-1]}.down_proj.weight"] = torch.empty((1, 1), dtype=torch.uint8)
        elif bad_case == "unsupported_dtype":
            sources[f"{prefixes[0]}.up_proj.weight"] = torch.empty((1, 1), dtype=torch.bfloat16)
        elif bad_case == "missing_projection":
            del sources[f"{prefixes[-1]}.down_proj.weight"]
        elif bad_case == "bad_mxfp8_scale_dtype":
            sources[f"{prefixes[0]}.up_proj.weight_scale"] = torch.empty((1, 1), dtype=torch.float8_e4m3fn)
    loader = SimpleNamespace(_sources=sources)
    with pytest.raises(ValueError):
        load_experts(loader, 40, shard=TensorParallelShard(0, 4))


def test_csf_scale_scratch_is_deferred_on_mxfp8_layers_and_rejected_on_pure_mxfp8(tmp_path):
    import json
    from pathlib import Path
    from hyperflare_recipes.recipes.inkling2.weights import InklingWeightLoader

    # Hybrid layer check: MXFP8 layer must not access loader.scale_scratch; NVFP4 layer lazily accesses it.
    scratch_accesses = []

    class _HybridStubLoader:
        def __init__(self, sources):
            self._sources = sources

        @property
        def scale_scratch(self):
            scratch_accesses.append("allocated")
            return ("s13", "s2")

        def load_mxfp8_experts(self, names, **options):
            return ("mxfp8", options)

        def load_fp4_experts(self, names, **options):
            return ("nvfp4", options)

    p_mx = tuple(f"model.language_model.layers.40.mlp.experts.{e}" for e in range(4))
    mx_sources = {
        f"{p}.{proj}.weight": torch.empty((1, 1), dtype=torch.float8_e4m3fn)
        for p in p_mx for proj in ("up_proj", "gate_proj", "down_proj")
    }
    kind, _ = load_experts(
        _HybridStubLoader(mx_sources), 40, shard=TensorParallelShard(0, 4),
        scale_compression="csf", num_experts=4,
    )
    assert kind == "mxfp8"
    assert scratch_accesses == []

    p_fp4 = tuple(f"model.language_model.layers.0.mlp.experts.{e}" for e in range(4))
    kind, opts = load_experts(
        _HybridStubLoader(_sources(p_fp4)), 0, shard=TensorParallelShard(0, 4),
        scale_compression="csf", num_experts=4,
    )
    assert kind == "nvfp4"
    assert scratch_accesses == ["allocated"]
    assert opts["scale_scratch"] == ("s13", "s2")

    # Pure-MXFP8 checkpoint must fail closed when --expert-scale-compression csf is requested.
    small = json.loads((Path(__file__).parent / "fixtures/inkling2_small_nvfp4_config.json").read_text())
    small["quantization_config"] = {"quant_algo": "MXFP8"}
    (tmp_path / "config.json").write_text(json.dumps(small))
    manifest = SimpleNamespace(
        snapshot=tmp_path,
        tensors={"model.language_model.layers.0.mlp.experts.0.up_proj.weight": SimpleNamespace()},
    )
    with pytest.raises(ValueError, match="at least one NVFP4 routed expert layer"):
        InklingWeightLoader(
            manifest, torch.device("cpu"), shard=TensorParallelShard(0, 4),
            vision=False, expert_scale_compression="csf",
        )


def test_model_weights_load_rejects_mxfp8_only_prefix_with_csf_without_allocating_scratch(monkeypatch, tmp_path):
    import json
    from pathlib import Path
    import hyperflare_recipes.recipes.inkling2.weights as weights_mod

    small = json.loads((Path(__file__).parent / "fixtures/inkling2_small_nvfp4_config.json").read_text())
    small["quantization_config"] = {"quant_algo": "MIXED_PRECISION"}
    (tmp_path / "config.json").write_text(json.dumps(small))
    manifest = SimpleNamespace(
        snapshot=tmp_path,
        tensors={
            # Layer 0 is MXFP8, while layer 1 in the full checkpoint is NVFP4 so __init__ passes.
            "model.language_model.layers.0.mlp.experts.0.up_proj.weight": SimpleNamespace(),
            "model.language_model.layers.1.mlp.experts.0.up_proj.weight_scale_2": SimpleNamespace(),
        },
    )

    scratch_property_accessed = []
    observed_loader = []

    class _FakePrefixLoader(weights_mod.InklingWeightLoader):
        def __init__(self, manifest, device, *, shard, progress=None, vision=True,
                     attention_codec=None, expert_scale_compression=None):
            self.config = weights_mod.ModelConfig.from_dict(small)
            self.device = device
            self.shard = shard
            self.attention_codec = attention_codec
            self.expert_scale_compression = expert_scale_compression
            self._sources = {
                "model.language_model.embed_tokens.weight": torch.zeros((4, self.config.text.hidden), dtype=torch.bfloat16),
                "lm_head.weight": torch.zeros((4, self.config.text.hidden), dtype=torch.bfloat16),
            }
            self._session = SimpleNamespace(flush=lambda: None)
            observed_loader.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def _copy(self, dst, src):
            pass

        def load_layer(self, index):
            # Loading an MXFP8-only prefix (layer 0) does not touch self.scale_scratch.
            return SimpleNamespace(index=index)

        @property
        def scale_scratch(self):
            scratch_property_accessed.append(True)
            raise AssertionError("ModelWeights.load must inspect allocated_scale_scratch without triggering scale_scratch")

    monkeypatch.setattr(weights_mod, "InklingWeightLoader", _FakePrefixLoader)
    monkeypatch.setattr(weights_mod.torch.cuda, "memory_allocated", lambda _device: 0)
    monkeypatch.setattr(weights_mod, "persistent_zeros", lambda shape, dtype, device: torch.zeros((1, 1), dtype=dtype))

    with pytest.raises(ValueError, match="at least one NVFP4 routed expert layer"):
        weights_mod.ModelWeights.load(
            manifest, torch.device("cpu"), shard=TensorParallelShard(0, 4),
            vision=False, drafting=False, layers=1, expert_scale_compression="csf",
        )
    assert scratch_property_accessed == []
    assert len(observed_loader) == 1
    assert observed_loader[0].allocated_scale_scratch == ()


def test_default_prefill_a16_max_tokens_gating(monkeypatch):
    assert DEFAULT_PREFILL_A16_MAX_TOKENS == 64
    assert SM121_PREFILL_A16_MAX_TOKENS == 2048
    assert default_prefill_a16_max_tokens(None) == 64
    assert default_prefill_a16_max_tokens(torch.device("cpu")) == 64

    for capability, expected in (
        ((12, 1), 2048),
        ((12, 0), 64),
        ((10, 3), 64),
        ((10, 0), 64),
    ):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev, cap=capability: cap)
        assert default_prefill_a16_max_tokens(torch.device("cuda:0")) == expected


def test_load_experts_resolves_a16_max_tokens_from_loader_device(monkeypatch):
    prefixes = tuple(f"model.language_model.layers.0.mlp.experts.{expert}" for expert in range(384))
    sources = _sources(prefixes)

    for capability, expected in (((12, 1), 2048), ((12, 0), 64)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev, cap=capability: cap)
        loader = SimpleNamespace(
            device=torch.device("cuda:0"),
            _sources=sources,
            load_fp4_experts=lambda names, **options: options,
        )
        options = load_experts(loader, 0, shard=TensorParallelShard(0, 4))
        assert options["a16_max_tokens"] == expected

    loader_cpu = SimpleNamespace(
        device=torch.device("cpu"),
        _sources=sources,
        load_fp4_experts=lambda names, **options: options,
    )
    assert load_experts(loader_cpu, 0, shard=TensorParallelShard(0, 4), a16_max_tokens=1024)["a16_max_tokens"] == 1024
    with pytest.raises(ValueError, match="non-negative integer"):
        load_experts(loader_cpu, 0, shard=TensorParallelShard(0, 4), a16_max_tokens=-1)
    with pytest.raises(ValueError, match="non-negative integer"):
        load_experts(loader_cpu, 0, shard=TensorParallelShard(0, 4), a16_max_tokens=True)


@pytest.mark.parametrize(
    "mode,tokens,cutoff,expected",
    [
        ("decode", 1, 64, "a16"),
        ("decode", 128, 64, "a16"),
        ("verify", 128, 64, "a16"),
        ("verify", 256, 2048, "a16"),
        ("prefill", 64, 64, "a16"),
        ("prefill", 128, 64, "a4"),
        ("prefill", 256, 2048, "a16"),
        ("prefill", 2048, 2048, "a16"),
        ("prefill", 2049, 2048, "a4"),
        ("prefill", 3072, 2048, "a4"),
        ("prefill", 8192, 2048, "a4"),
    ],
)
def test_expert_activation_mode_cutoffs(mode, tokens, cutoff, expected):
    assert expert_activation_mode(mode=mode, tokens=tokens, prefill_a16_max_tokens=cutoff) == expected


def test_expert_activation_mode_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="tokens"):
        expert_activation_mode(mode="prefill", tokens=-1, prefill_a16_max_tokens=64)
    with pytest.raises(ValueError, match="tokens"):
        expert_activation_mode(mode="prefill", tokens=True, prefill_a16_max_tokens=64)
    with pytest.raises(ValueError, match="prefill_a16_max_tokens"):
        expert_activation_mode(mode="prefill", tokens=64, prefill_a16_max_tokens=-1)
    with pytest.raises(ValueError, match="prefill_a16_max_tokens"):
        expert_activation_mode(mode="prefill", tokens=64, prefill_a16_max_tokens=False)


@pytest.mark.parametrize(
    "a16_max_tokens,mode,tokens,expected",
    [
        (2048, "prefill", 2048, "a16"),
        (2048, "prefill", 3072, "a4"),
        (2048, "verify", 128, "a16"),
        (64, "prefill", 256, "a4"),
        (64, "verify", 128, "a16"),
        (None, "prefill", 4096, "a4"),
    ],
)
def test_prepared_layer_build_experts_reads_weight_plan_cutoff(
    monkeypatch, a16_max_tokens, mode, tokens, expected
):
    captured = {}

    class FakeExperts:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(inkling_decoder, "PreparedRoutedExperts", FakeExperts)
    layer = object.__new__(inkling_decoder.PreparedLayer)
    source = torch.zeros(tokens, 16, dtype=torch.bfloat16)
    routes = SimpleNamespace(ids=torch.zeros(tokens, 2, dtype=torch.int32), weights=torch.ones(tokens, 2))
    experts = (
        SimpleNamespace()
        if a16_max_tokens is None
        else SimpleNamespace(plan=SimpleNamespace(activation=SimpleNamespace(a16_max_tokens=a16_max_tokens)))
    )
    weights = SimpleNamespace(experts=experts)

    layer._build_experts(
        source,
        weights,
        routes,
        tokens=tokens,
        mode=mode,
        session=SimpleNamespace(),
        workspace=None,
        name="layer0",
        example=lambda role, shape: torch.zeros(shape, dtype=torch.bfloat16),
    )
    assert captured["activation_mode"] == expected
