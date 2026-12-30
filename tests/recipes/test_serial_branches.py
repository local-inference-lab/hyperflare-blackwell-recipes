# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recipes compose each concurrent branch on the main stream when stream overlap is disabled."""

from types import SimpleNamespace

import pytest
import torch

from ignition.preparation.scratch import ScratchArena


class Operator:
    """A prepared operator stand-in that records its launch and returns its output."""

    def __init__(self, launches, name, output=None):
        self.launches, self.name, self.output = launches, name, output
        self.plan = SimpleNamespace(name=name)

    def __call__(self, *operands, **kwargs):
        self.launches.append(self.name)
        return self.output


def operator(launches, name, output=None):
    return lambda *args, **kwargs: Operator(launches, name, output)


class SharedExpertOverlap:
    """Records construction and fork/join placement in place of ConcurrentSharedExpert."""

    def __init__(self, launches, constructed, mlp, *, parallel_plans, **options):
        self.launches, self.mlp = launches, mlp
        constructed.append(tuple(plan.name for plan in parallel_plans))

    def start(self, source, *, anchors=()):
        self.launches.append("fork")
        return SimpleNamespace(source=source, gate=None)

    def finish(self, pending, routed):
        self.launches.append("join")
        return self.mlp.output


@pytest.mark.parametrize("overlap", [True, False])
def test_glm_shared_expert_overlaps_routing_or_follows_routed_experts(monkeypatch, overlap):
    from hyperflare_recipes.recipes.glm53 import moe

    launches, constructed, rows = [], [], 4
    routed = torch.full((rows, 4096), 2, dtype=torch.bfloat16)
    shared = torch.full((rows, 4096), 3, dtype=torch.bfloat16)
    monkeypatch.setattr(moe, "UnquantizedProjection", operator(launches, "router"))
    monkeypatch.setattr(moe, "PreparedRouter", operator(launches, "route", SimpleNamespace(ids=None, weights=None)))
    monkeypatch.setattr(moe, "PreparedMLP", operator(launches, "shared", shared))
    monkeypatch.setattr(moe, "PreparedRoutedExperts", operator(launches, "experts", routed))
    monkeypatch.setattr(moe, "ConcurrentSharedExpert",
                        lambda mlp, **options: SharedExpertOverlap(launches, constructed, mlp, **options))
    gate = SimpleNamespace(num_group=1, topk_group=1, top_k=8, num_experts=288, norm_topk_prob=True,
                           routed_scaling_factor=2.5)
    weights = SimpleNamespace(router=torch.zeros((288, 4096), dtype=torch.bfloat16), correction=torch.zeros(288),
                              shared=None, experts_a4_prefill=False, trellismx_release=None,
                              experts=SimpleNamespace(num_experts=288, hidden_size=4096, intermediate_size=1024))
    source = torch.zeros((rows, 4096), dtype=torch.bfloat16)
    prepared = moe.PreparedGlmMoe(SimpleNamespace(gate=gate, config=SimpleNamespace(swiglu_limit=None)), source,
                                  weights, moe.MoeScratch.allocate(rows, 2, "cpu"), session=None, name="moe",
                                  workspace=ScratchArena("cpu", overlap=overlap))
    output = prepared(source)
    if overlap:
        assert constructed == [("route", "experts")]
        assert launches == ["router", "fork", "route", "experts", "join"]
    else:
        assert constructed == [] and prepared.concurrent_shared is None
        assert launches == ["router", "route", "experts", "shared"]
    assert torch.equal(output, routed + shared)


@pytest.mark.parametrize("overlap", [True, False])
def test_qwen_shared_expert_overlaps_routing_or_precedes_it_on_the_main_stream(monkeypatch, overlap):
    from hyperflare_recipes.recipes.qwen38 import moe

    launches, constructed, rows = [], [], 2
    routed = torch.full((rows, 2560), 2, dtype=torch.bfloat16)

    class SharedExpert:
        def __init__(self, source, weights, **options):
            self.gate_projection = Operator(launches, "gate")
            self.output = None

        def project_runtime(self, source):
            launches.append("shared")
            return None, None

        def finish_runtime(self, projected, gate, routed=None):
            launches.append("gated sum")
            return routed

    monkeypatch.setattr(moe, "UnquantizedProjection", operator(launches, "router"))
    monkeypatch.setattr(moe, "PreparedRouter", operator(launches, "route", SimpleNamespace(ids=None, weights=None)))
    monkeypatch.setattr(moe, "PreparedSharedExpert", SharedExpert)
    monkeypatch.setattr(moe, "PreparedRoutedExperts", operator(launches, "experts", routed))
    monkeypatch.setattr(moe, "register_finalizer", lambda session, callback, *, workspace: None)
    monkeypatch.setattr(moe, "ConcurrentSharedExpert",
                        lambda mlp, **options: SharedExpertOverlap(launches, constructed, mlp, **options))
    weights = SimpleNamespace(router=torch.zeros((512, 2560), dtype=torch.bfloat16), shared=None,
                              experts=SimpleNamespace(num_experts=512, hidden_size=2560, intermediate_size=512))
    arena = ScratchArena("cpu", overlap=overlap)
    source = torch.zeros((rows, 2560), dtype=torch.bfloat16)
    prepared = moe.PreparedQwenMoe(source, weights, session=None, name="moe", workspace=arena,
                                   projection_workspace=arena)
    output = prepared(source)
    if overlap:
        assert constructed == [("router", "route", "experts")]
        assert launches == ["fork", "router", "route", "experts", "join", "gated sum"]
    else:
        assert constructed == [] and prepared.concurrent_shared is None
        assert launches == ["shared", "router", "route", "experts", "gated sum"]
    assert torch.equal(output, routed)


@pytest.mark.parametrize("overlap", [True, False])
def test_glm_kda_gate_chain_overlaps_input_projections_or_follows_them(monkeypatch, overlap):
    from hyperflare_recipes.recipes.glm53 import kda

    launches = []
    heads = 16
    scratch = kda.KDAScratch.allocate(2, heads, "cpu")

    class Projection(Operator):
        def __init__(self, name, source, output, *, exact=True):
            super().__init__(launches, name, output)
            self.source = source
            self.exact = exact

        def __call__(self, source):
            if self.exact:
                assert source is self.source, self.name
            else:
                assert source.shape == self.source.shape and source.dtype == self.source.dtype, self.name
            return super().__call__(source)

    class GateOverlap:
        def start(self, source, *, anchors=()):
            launches.append("fork")
            return SimpleNamespace(source=source)

        def finish(self, pending, dependency):
            assert dependency is scratch.raw_g
            launches.append("join")
            return scratch.z

    source = torch.zeros((2, 4096), dtype=torch.bfloat16)
    layer = object.__new__(kda.PreparedGlmKDA)
    layer.scratch, layer.tokens, layer.mode = scratch, 2, "decode"
    layer.heads, layer.width = heads, heads * 128
    layer._split_input_proj = False
    layer._split_decode_input_proj = False
    layer.recording = False
    layer.decode_side = None
    layer.verification = layer.records = None
    layer.weights = {
        "conv1d.weight": torch.zeros((3 * layer.width, 4), dtype=torch.bfloat16),
        "A_log": torch.zeros(heads, dtype=torch.float32),
        "dt_bias": torch.zeros(layer.width, dtype=torch.float32),
    }
    layer.module = SimpleNamespace(
        o_norm=SimpleNamespace(weight=torch.ones(128, dtype=torch.float32)),
        layer_norm_epsilon=1e-6,
    )
    layer.state = SimpleNamespace(
        convolution=torch.zeros((2, 3 * layer.width, 3), dtype=torch.bfloat16),
        recurrent=torch.zeros((2, heads, 128, 128), dtype=torch.float32),
    )
    layer.conv_plan = SimpleNamespace(scratch_specs=lambda: (SimpleNamespace(nbytes=16),))
    layer.recurrent_plan = SimpleNamespace(handle=0)
    layer.projections = {
        "input_proj": Projection("input_proj", source, scratch.projected_input),
        "f_b_proj": Projection("f_b_proj", scratch.forget_input, scratch.raw_g, exact=False),
        "g_a_proj": Projection("g_a_proj", source, scratch.gate_input),
        "g_b_proj": Projection("g_b_proj", scratch.gate_input, scratch.z),
        "o_proj": Projection("o_proj", scratch.gated, scratch.output, exact=False),
    }
    layer.gate_overlap = GateOverlap() if overlap else None
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        convolution_slots=torch.tensor([0, 1], dtype=torch.int32),
        fresh=torch.zeros(2, dtype=torch.bool),
        accepted_tokens=torch.ones(2, dtype=torch.int32),
        state_indices=torch.tensor([0, 1], dtype=torch.int32),
        num_seqs=torch.tensor([2], dtype=torch.int32),
        num_tokens=torch.tensor([2], dtype=torch.int32),
    )
    monkeypatch.setattr(kda, "run_short_conv", lambda plan, **kwargs: launches.append("conv"))
    monkeypatch.setattr(kda, "kda_decode_out", lambda *args, **kwargs: launches.append("recurrence"))
    assert layer(source, metadata) is scratch.output
    gate = ["fork"] if overlap else []
    joined = ["join"] if overlap else ["g_a_proj", "g_b_proj"]
    # The main stream's order is unchanged; the output-gate chain runs where the main stream would join it.
    assert launches == [*gate, "input_proj", "f_b_proj", *joined, "conv", "recurrence", "o_proj"]
