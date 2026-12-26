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
    return {
        f"{prefix}.{projection}.{suffix}": torch.tensor(value)
        for prefix in prefixes for projection in ("up_proj", "gate_proj", "down_proj")
        for suffix, value in (("weight_scale_2", .25), ("input_scale", .5))
    }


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
