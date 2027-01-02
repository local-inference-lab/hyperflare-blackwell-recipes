# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PreparedHy41LatentMoE wiring: router_plan handoff and opt-in shared-expert overlap.

The default construction must keep the serial graph (no overlap owner); the
``overlap=True`` path forks the shared MLP onto the arena's auxiliary stream via
``ConcurrentSharedExpert`` while router + routed experts run on the main stream.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import expert_overlap, linear, mlp, moe
from hyperflare_recipes.recipes.hy41 import decoder_layer as L


class _Component:
    def __init__(self, *, plan=None, outputs=None):
        self.plan = plan
        self.outputs = outputs
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.outputs is not None:
            return self.outputs
        return args[0] if args else None


def _weights(hidden=32, latent=8, experts=4, intermediate=16):
    gen = torch.Generator().manual_seed(7)

    def bf(*shape):
        return (torch.randn(shape, generator=gen) * 0.05).to(torch.bfloat16)

    return L.Hy41MoEWeights(
        router_weight=bf(experts, hidden),
        correction_bias=torch.zeros(experts, dtype=torch.float32),
        pre_expert=bf(latent, hidden),
        post_expert=bf(hidden, latent),
        shared=(bf(intermediate, hidden), bf(intermediate, hidden), bf(hidden, intermediate)),
        combine_output_norm=torch.ones(hidden, dtype=torch.bfloat16),
        experts={e: (bf(intermediate, latent), bf(intermediate, latent), bf(latent, intermediate))
                 for e in range(experts)},
        top_k=2,
        routed_scaling_factor=3.998,
        swiglu_limit=10.0,
    )


def _apply_monkeypatches(monkeypatch, *, router_plan, experts_capture, overlap_capture,
                         experts_plan=None, overlap_cls=None):
    def prepare_projection(source, weight, output, **kwargs):
        return _Component()

    def make_router(logits, scratch, **kwargs):
        owner = _Component(plan=router_plan)
        return owner

    def make_experts(source, experts, ids, weights, output, **kwargs):
        experts_capture.append(kwargs)
        return _Component(plan=experts_plan)

    def make_mlp(source, weights, gate_up, intermediate, output, **kwargs):
        owner = _Component(outputs=output)
        owner.activation = "swiglu"
        owner.swiglu_limit = kwargs.get("swiglu_limit", float("inf"))
        owner.round_silu = kwargs.get("round_silu", True)
        return owner

    class OverlapCapture:
        def __init__(self, shared, **kwargs):
            overlap_capture.append((shared, kwargs))
            self.shared = shared
            self.kwargs = kwargs
            self.started = []
            self.finished = []

        def start(self, source, anchors=()):
            self.started.append((source, anchors))
            return object()

        def finish(self, pending, routed, **kwargs):
            self.finished.append((pending, routed))
            return self.shared.outputs

    monkeypatch.setattr(linear, "prepare_projection", prepare_projection)
    monkeypatch.setattr(moe, "PreparedRouter", make_router)
    monkeypatch.setattr(moe, "PreparedRoutedExperts", make_experts)
    monkeypatch.setattr(mlp, "PreparedMLP", make_mlp)
    monkeypatch.setattr(expert_overlap, "ConcurrentSharedExpert",
                        OverlapCapture if overlap_cls is None else overlap_cls)


def _study(monkeypatch, *, tokens, overlap, arena_overlap=True, router_plan=None,
           overlap_cls=None):
    from ignition.preparation.scratch import ScratchArena

    experts_calls, overlap_calls = [], []
    if router_plan is None:
        router_plan = object()
    experts_plan = object()
    _apply_monkeypatches(monkeypatch, router_plan=router_plan,
                         experts_capture=experts_calls, overlap_capture=overlap_calls,
                         experts_plan=experts_plan, overlap_cls=overlap_cls)
    arena = ScratchArena(torch.device("cpu"), overlap=arena_overlap)
    source = torch.zeros((tokens, 32), dtype=torch.bfloat16)
    module = L.PreparedHy41LatentMoE(
        _weights(), source, experts_weights=object(), session=None, name="moe",
        workspace=arena, examples=None, top_k=2, overlap=overlap)
    return module, router_plan, experts_calls, overlap_calls, source


def test_routed_experts_receive_router_plan(monkeypatch):
    module, router_plan, experts_calls, overlap_calls, _ = _study(monkeypatch, tokens=4, overlap=False)
    assert len(experts_calls) == 1
    assert experts_calls[0]["router_plan"] is router_plan
    assert experts_calls[0]["router_plan"] is module.router.plan
    assert module.concurrent_shared is None
    assert not overlap_calls


def test_default_graph_stays_serial(monkeypatch):
    module, _, _, overlap_calls, source = _study(monkeypatch, tokens=1, overlap=False)
    assert module.concurrent_shared is None
    assert not overlap_calls
    out = module(source)
    assert out.shape == (1, 32)
    assert module.router_projection.calls == 1
    assert module.router.calls == 1


def test_opt_in_overlap_forks_shared_expert_and_forks_plans(monkeypatch):
    module, router_plan, _, overlap_calls, source = _study(monkeypatch, tokens=1, overlap=True)
    assert len(overlap_calls) == 1
    shared, kwargs = overlap_calls[0]
    assert shared is module.shared
    assert kwargs["defer_launch"] is True
    assert kwargs["workspace"].overlap
    plans = kwargs["parallel_plans"]
    assert router_plan in plans
    assert module.experts.plan in plans
    assert module.concurrent_shared is not None
    assert module.shared_expert_schedule != "serial"
    module(source)
    owner = module.concurrent_shared
    assert len(owner.started) == 1 and len(owner.finished) == 1


def test_opt_in_overlap_skips_for_tokens_above_budget(monkeypatch):
    module, _, _, overlap_calls, _ = _study(monkeypatch, tokens=257, overlap=True)
    assert not overlap_calls
    assert module.concurrent_shared is None
    assert module.shared_expert_schedule == "serial"


def test_opt_in_overlap_requires_overlap_enabled_arena(monkeypatch):
    with pytest.raises(ValueError, match="overlap-enabled ScratchArena"):
        _study(monkeypatch, tokens=1, overlap=True, arena_overlap=False)


class _PinnedEagerOverlap:
    """Mirror the pinned ConcurrentSharedExpert eager (non-functional) contract.

    With ``outputs is not None`` its ``start()`` launches inline and returns
    ``None``, and ``finish(source, routed)`` takes the input tensor as its
    first argument (the pinned ``_join_shared_expert`` dereferences
    ``source.device``).
    """

    def __init__(self, shared, **kwargs):
        self.shared = shared
        self.kwargs = kwargs
        self.started = []
        self.finished = []

    def start(self, source, anchors=()):
        self.started.append((source, anchors))
        return None

    def finish(self, source, routed):
        assert source is not None and source.device is not None
        self.finished.append((source, routed))
        return self.shared.outputs


def test_pinned_eager_overlap_with_null_pending_matches_serial(monkeypatch):
    serial, _, _, _, _ = _study(monkeypatch, tokens=4, overlap=False)
    source = (torch.randn(4, 32, generator=torch.Generator().manual_seed(11)) * 0.05).to(torch.bfloat16)
    expected = serial(source).clone()
    monkeypatch.undo()

    eager, _, _, _, _ = _study(monkeypatch, tokens=4, overlap=True,
                               overlap_cls=_PinnedEagerOverlap)
    owner = eager.concurrent_shared
    assert isinstance(owner, _PinnedEagerOverlap)
    out = eager(source)
    assert torch.equal(out, expected)
    assert len(owner.started) == 1 and len(owner.finished) == 1
    assert owner.finished[0][0] is source


def test_prepared_dense_mlp_reuses_prefused_gate_up_without_repacking(monkeypatch):
    """PreparedHy41DenseMLP consumes the loader-fused gate_up (no per-graph pack_weight).

    Regression: every target-decoder graph re-packed gate/up into a fresh
    persistent fused weight (~478 MiB/graph in MXFP8).
    """
    from hyperflare_recipes.components import mlp as mlp_mod
    from hyperflare_recipes.components import rms_norm as rms_mod

    captured = {}

    class _MLP:
        def __init__(self, source, weights, gate_up, inter, out, **kwargs):
            captured["gate_up"] = weights.gate_up
            captured["kwargs"] = kwargs

        def __call__(self, source):
            return source

    monkeypatch.setattr(mlp_mod, "PreparedMLP", _MLP)
    monkeypatch.setattr(rms_mod, "PreparedTorchRMSNorm",
                        lambda *a, **k: SimpleNamespace(__call__=lambda self, x: x))

    hidden, intermediate = 4, 8
    fused = torch.zeros(2 * intermediate, hidden, dtype=torch.bfloat16)
    weights = L.Hy41DenseMLPWeights(
        gate=None, up=None, down=torch.zeros(hidden, intermediate, dtype=torch.bfloat16),
        post_fc2_norm=torch.ones(hidden, dtype=torch.bfloat16), gate_up=fused)
    L.PreparedHy41DenseMLP(weights, torch.zeros(2, hidden, dtype=torch.bfloat16),
                           session=None, name="d", workspace=None, examples=None)
    assert captured["gate_up"] is fused
    assert captured["kwargs"]["swiglu_limit"] == float("inf")
    assert captured["kwargs"]["round_silu"] is False


def test_prepared_latent_moe_shared_expert_reuses_prefused_gate_up(monkeypatch):
    """PreparedHy41LatentMoE consumes the loader-fused shared_gate_up (no per-graph repack)."""
    from ignition.preparation.scratch import ScratchArena

    from hyperflare_recipes.components import rms_norm as rms_mod

    captured = {}

    class _MLP:
        def __init__(self, source, weights, gate_up, inter, out, **kwargs):
            captured["gate_up"] = weights.gate_up

        def __call__(self, source):
            return source

    monkeypatch.setattr(rms_mod, "PreparedTorchRMSNorm",
                        lambda *a, **k: SimpleNamespace(__call__=lambda self, x: x))
    raw = _weights()  # shared=(gate, up, down) raw tensors
    fused = torch.zeros(2 * int(raw.shared[0].shape[0]), int(raw.shared[0].shape[1]),
                        dtype=torch.bfloat16)
    weights = L.Hy41MoEWeights(
        router_weight=raw.router_weight, correction_bias=raw.correction_bias,
        pre_expert=raw.pre_expert, post_expert=raw.post_expert,
        shared=(None, None, raw.shared[2]), shared_gate_up=fused,
        combine_output_norm=raw.combine_output_norm, experts=raw.experts,
        top_k=raw.top_k, routed_scaling_factor=raw.routed_scaling_factor,
        swiglu_limit=raw.swiglu_limit)
    _apply_monkeypatches(monkeypatch, router_plan=object(), experts_capture=[],
                         overlap_capture=[])
    monkeypatch.setattr(mlp, "PreparedMLP", _MLP)
    L.PreparedHy41LatentMoE(
        weights, torch.zeros(2, 32, dtype=torch.bfloat16), experts_weights=object(),
        session=None, name="moe", workspace=ScratchArena(torch.device("cpu")),
        examples=None, top_k=2, overlap=False)
    assert captured["gate_up"] is fused


def test_router_scratch_roles_are_per_layer_and_declared():
    """Two MoE layers must not share a declaration role for the router scratch.

    A constant role would alias every layer's selected_logits/ids/weights onto one
    tensor (the same class of bug as a shared ``indexer.selected`` buffer).
    """
    from hyperflare_recipes.recipes.hy41.decoder_layer import _Hy41DeclarationBuffers

    examples: dict = {}

    class _L:
        def __init__(self, name):
            self._name = name

        def build(self):
            return _Hy41DeclarationBuffers(examples, f"{self._name}.routes", torch.device("cpu"))

    from hyperflare_recipes.components.moe import RouterScratch

    a = RouterScratch.allocate(4, torch.device("cpu"), experts=4, top_k=2,
                               buffers=_L("hy41.layer1").build())
    b = RouterScratch.allocate(4, torch.device("cpu"), experts=4, top_k=2,
                               buffers=_L("hy41.layer2").build())
    assert a.ids.data_ptr() != b.ids.data_ptr()
    assert a.selected_logits.data_ptr() != b.selected_logits.data_ptr()
    assert a.weights.data_ptr() != b.weights.data_ptr()
    assert len({id(t) for t in (a.selected_logits, a.ids, a.weights)}) == 3
