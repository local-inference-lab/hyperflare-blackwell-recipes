# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decoder composition selects expert overlap from physical rows and execution mode."""

import pickle
from contextlib import contextmanager
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import expert_overlap as overlap
from hyperflare_recipes.components import side_streams
from hyperflare_recipes.recipes.deepseek41 import decoder
from tests.components.test_shared_expert_schedule_tuning import (
    _FakePlan,
    _install_fake_race_harness,
)


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 8, 33, 48, 64, 96, 128, 129])
@pytest.mark.parametrize("mode", ["decode", "verify", "draft", "prefill"])
@pytest.mark.parametrize("overlap", [False, True])
def test_layer_overlap_uses_physical_capacity_and_enabled_workspace(monkeypatch, rows, mode, overlap):
    scratch = decoder.Scratch.allocate(rows, 1, 4, "meta")
    calls = []

    class Component:
        plan = object()

        def functional(self, **kwargs):
            return self

    def component(*args, **kwargs):
        return Component()

    def concurrent(shared, **kwargs):
        calls.append((shared, kwargs))
        return Component()

    for name in ("PreparedMHC", "PreparedAttention", "PreparedAllReduce", "UnquantizedProjection",
                 "PreparedRouter", "PreparedRoutedExperts", "PreparedMLP", "PreparedMHCPost"):
        monkeypatch.setattr(decoder, name, component)
    monkeypatch.setattr(decoder, "_mhc_weights", lambda *args: None)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder, "ConcurrentSharedExpert", concurrent)
    text = dict(rms_norm_eps=1e-6, hc_eps=1e-6, hc_sinkhorn_iters=20,
                scoring_func="sigmoid", norm_topk_prob=True, routed_scaling_factor=1., swiglu_limit=10.)
    weights = SimpleNamespace(engram=None, attention=None, experts=SimpleNamespace(
        vision_correction=None, router=None, correction=None, experts=None, shared=None))
    workspace = SimpleNamespace(overlap=overlap)
    session = object()
    layer = decoder.PreparedLayer(3, weights, None, scratch,
        SimpleNamespace(token_ids=torch.empty(rows, device="meta")),
        SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=4), mode=mode, runtime=None, coordinator=None,
        session=session, name="layer", workspace=workspace, carry=False, defer_post=True)
    expected = overlap and mode in ("decode", "verify", "draft") and rows <= 128
    assert (layer.concurrent_shared is not None) == expected
    if expected:
        shared, options = calls.pop()
        assert shared is layer.shared
        assert options == dict(parallel_plans=(layer.router.plan,
            layer.experts.plan), session=session, workspace=workspace,
            defer_launch=(rows <= 4) or (rows > 64))
    assert not calls


def test_layer_consumes_standalone_router_results_with_runtime_image_mask():
    layer = object.__new__(decoder.PreparedLayer)
    layer.engram = layer.concurrent_shared = None
    layer.has_image_mask = True
    residual = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    metadata = SimpleNamespace(token_ids=torch.tensor([7, 129280, 9]))
    selection = (torch.zeros(3, 1, dtype=torch.int32), None, None)
    layer.attention_hc = lambda source, **kwargs: (source, source, source, source)
    layer.attention = lambda source, m, selected, **kwargs: (source * 2, source, selected)
    layer.attention_reduce = lambda source: source
    layer.ffn_hc = lambda source, *args, **kwargs: (source, source, source, source)
    layer.router_projection = lambda source: source + 1
    observed = []
    def route(logits, *, image_mask):
        observed.append((logits.clone(), image_mask.clone()))
        return SimpleNamespace(ids=torch.tensor([[0], [1], [0]]), weights=logits[:, :1],
                               selected_logits=logits[:, :1])
    layer.router = route
    def experts(source, ids, weights, **kwargs):
        assert torch.equal(ids, torch.tensor([[0], [1], [0]]))
        assert torch.equal(weights, source[:, :1] + 1)
        return source * weights
    layer.experts = experts
    layer.shared = lambda source: source + 3
    layer.mlp_reduce = lambda source: source
    layer.post = lambda source, *args: source
    incoming, _, records, actual_selection = layer((residual,), torch.zeros(3, 4),
                                                  metadata, None, selection)
    normalized = residual * 2
    assert torch.equal(incoming[0], normalized * (normalized[:, :1] + 1) + normalized + 3)
    assert torch.equal(observed[0][0], normalized + 1)
    assert torch.equal(observed[0][1], torch.tensor([False, True, False]))
    assert records is residual
    assert actual_selection is selection


@pytest.mark.parametrize("mode", ["decode", "verify", "draft", "prefill"])
@pytest.mark.parametrize("has_live_counts", [False, True])
@pytest.mark.parametrize("pipelined_ffn", [False, True])
def test_layer_wires_live_counts_to_router(monkeypatch, mode, has_live_counts, pipelined_ffn):
    if pipelined_ffn and mode != "prefill":
        return
    scratch = decoder.Scratch.allocate(8, 1, 4, "meta")
    router_init = []

    class Component:
        plan = object()
        up_projection = SimpleNamespace(plan=object())
        activation_plan = object()
        down_projection = SimpleNamespace(plan=object())

        def functional(self, **kwargs):
            return self

    def fake_router(*args, **kwargs):
        router_init.append(kwargs)
        return Component()

    for name in ("PreparedMHC", "PreparedAttention", "PreparedAllReduce", "ConcurrentAllReduce",
                 "UnquantizedProjection", "PreparedRoutedExperts", "PreparedMLP", "PreparedMHCPost"):
        monkeypatch.setattr(decoder, name, lambda *args, **kwargs: Component())
    monkeypatch.setattr(decoder, "PreparedRouter", fake_router)
    monkeypatch.setattr(decoder, "_mhc_weights", lambda *args: None)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    text = dict(rms_norm_eps=1e-6, hc_eps=1e-6, hc_sinkhorn_iters=20,
                scoring_func="sigmoid", norm_topk_prob=True, routed_scaling_factor=1., swiglu_limit=10.)
    weights = SimpleNamespace(engram=None, attention=None, experts=SimpleNamespace(
        vision_correction=None, router=None, correction=None, experts=None, shared=None))
    live_counts = torch.empty(2, dtype=torch.int32, device="meta")
    metadata = SimpleNamespace(token_ids=torch.empty(8, device="meta"))
    if has_live_counts:
        metadata.live_counts = live_counts
    layer = decoder.PreparedLayer(3, weights, None, scratch, metadata,
        SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=4), mode=mode, runtime=None, coordinator=None,
        session=object(), name="layer", workspace=SimpleNamespace(overlap=False), carry=False,
        defer_post=True, pipelined_ffn=pipelined_ffn)
    assert layer.has_valid_tokens == has_live_counts
    assert len(router_init) == 1
    actual_valid = router_init[0]["num_valid_tokens"]
    if has_live_counts:
        assert actual_valid.shape == (1,) and actual_valid.dtype == torch.int32
    else:
        assert actual_valid is None


def test_layer_passes_live_counts_at_runtime_when_enabled():
    layer = object.__new__(decoder.PreparedLayer)
    layer.engram = layer.concurrent_shared = None
    layer.has_image_mask = False
    layer.has_valid_tokens = True
    residual = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    live_counts = torch.tensor([2, 1], dtype=torch.int32)
    metadata = SimpleNamespace(token_ids=torch.tensor([7, 8, 0]), live_counts=live_counts)
    selection = (torch.zeros(3, 1, dtype=torch.int32), None, None)
    layer.attention_hc = lambda source, **kwargs: (source, source, source, source)
    layer.attention = lambda source, m, selected, **kwargs: (source, source, selected)
    layer.attention_reduce = lambda source: source
    layer.ffn_hc = lambda source, *args, **kwargs: (source, source, source, source)
    layer.router_projection = lambda source: source
    observed = []

    def route(logits, *, image_mask=None, num_valid_tokens=None):
        observed.append((image_mask, num_valid_tokens))
        return SimpleNamespace(ids=torch.tensor([[0], [1], [-1]]), weights=logits[:, :1],
                               selected_logits=logits[:, :1])

    layer.router = route
    layer.experts = lambda source, ids, weights, **kwargs: source
    layer.shared = lambda source: source
    layer.mlp_reduce = lambda source: source
    layer.post = lambda source, *args: source
    layer((residual,), torch.zeros(3, 4), metadata, None, selection)
    assert len(observed) == 1
    assert observed[0][0] is None
    assert torch.equal(observed[0][1], torch.tensor([2], dtype=torch.int32))


@pytest.mark.parametrize("rows", [1, 8, 16, 32, 64, 128, 129])
@pytest.mark.parametrize("mode", ["decode", "verify", "draft", "prefill"])
def test_layer_split_mhc_activation_tracks_b12x_support(monkeypatch, rows, mode):
    from b12x.norm import mhc
    from b12x.norm.mhc import _split_lagged

    scratch = decoder.Scratch.allocate(rows, 1, 4, "meta")
    split_calls = []

    class Component:
        plan = object()

        def functional(self, **kwargs):
            return self

    def component(*args, **kwargs):
        return Component()

    def split_mhc(*args, **kwargs):
        split_calls.append((args, kwargs))
        return Component()

    class FakeArena(decoder.ScratchArena):
        def __init__(self):
            self.overlap = True

    for name in ("PreparedMHC", "PreparedAttention", "PreparedAllReduce", "UnquantizedProjection",
                 "PreparedRouter", "PreparedRoutedExperts", "PreparedMLP", "PreparedMHCPost",
                 "ConcurrentSharedExpert"):
        monkeypatch.setattr(decoder, name, component)
    monkeypatch.setattr(decoder, "SplitLaggedMHC", split_mhc)
    monkeypatch.setattr(decoder, "_mhc_weights", lambda *args: None)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        mhc,
        "supports_split_lagged",
        lambda device, max_tokens, hidden, dtype: 1 <= int(max_tokens) <= _split_lagged.SPLIT_LAGGED_MAX_TOKENS,
    )
    text = dict(rms_norm_eps=1e-6, hc_eps=1e-6, hc_sinkhorn_iters=20,
                scoring_func="sigmoid", norm_topk_prob=True, routed_scaling_factor=1., swiglu_limit=10.)
    residual_weights = {
        "attn_norm.weight": torch.empty(5120, dtype=torch.bfloat16, device="meta"),
        "ffn_norm.weight": torch.empty(5120, dtype=torch.bfloat16, device="meta"),
    }
    weights = SimpleNamespace(
        engram=None,
        attention=None,
        residual=residual_weights,
        experts=SimpleNamespace(
            vision_correction=None, router=None, correction=None, experts=None, shared=None
        ),
    )
    layer = decoder.PreparedLayer(
        3, weights, None, scratch,
        SimpleNamespace(token_ids=torch.empty(rows, device="meta")),
        SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=4), mode=mode, runtime=object(), coordinator=None,
        session=object(), name="layer", workspace=FakeArena(), carry=False, defer_post=True,
    )
    expected = mode in ("decode", "verify", "draft") and rows <= _split_lagged.SPLIT_LAGGED_MAX_TOKENS
    assert layer.split_mhc is expected
    assert len(split_calls) == (2 if expected else 0)

def test_pipelined_ffn_layer_clamps_valid_tokens_per_microbatch():
    layer = object.__new__(decoder.PreparedLayer)
    layer.engram = layer.concurrent_shared = layer.boundary = layer.post = None
    layer.pipelined_ffn = True
    layer.pipelined_attn = None
    layer.pipelined_attn_hc = False
    layer.defer_mlp_b = False
    layer.half_tokens = 4
    layer.has_image_mask = True
    layer.has_valid_tokens = True

    layer.attention_hc = lambda source, **kwargs: (source, source, source, source)
    layer.attention = lambda source, m, selected, **kwargs: (source, None, selected)
    layer.att_reduce_0 = lambda source, **kwargs: source
    layer.cr_att_1 = SimpleNamespace(start=lambda x, **kw: x, finish=lambda p, d: p)
    layer.cr_mlp_0 = SimpleNamespace(start=lambda x, **kw: x, finish=lambda p, d: p)
    layer.cr_mlp_1 = SimpleNamespace(start=lambda x, **kw: x, finish=lambda p, d: p)
    layer.ffn_hc = lambda source, *args, **kwargs: (source, source, source, source)
    layer.router_projection = lambda source: source
    observed = []

    def route(logits, *, image_mask, num_valid_tokens=None):
        observed.append((
            image_mask.tolist(),
            None if num_valid_tokens is None else num_valid_tokens.tolist(),
            None if num_valid_tokens is None else num_valid_tokens.dtype,
        ))
        rows = logits.shape[0]
        return SimpleNamespace(
            ids=torch.zeros((rows, 1), dtype=torch.int32),
            weights=torch.ones((rows, 1), dtype=torch.float32),
            selected_logits=logits[:, :1],
        )

    layer.router = route
    layer.experts = lambda source, ids, weights, **kwargs: source
    layer.shared = lambda source: torch.zeros_like(source)

    residual = torch.ones((8, 2), dtype=torch.float32)
    tokens = torch.tensor([1, 129280, 2, 3, 129281, 4, 5, 6])
    selection = (torch.zeros((8, 1), dtype=torch.int32), None, None)

    for live, expected_a, expected_b in ((-1, 0, 0), (0, 0, 0), (3, 3, 0), (4, 4, 0), (6, 4, 2), (8, 4, 4), (10, 4, 4)):
        observed.clear()
        meta = SimpleNamespace(token_ids=tokens, live_counts=torch.tensor([live, int(live > 0)], dtype=torch.int32))
        layer((residual,), torch.zeros((8, 4)), meta, None, selection)
        assert observed == [
            ([False, True, False, False], [expected_a], torch.int32),
            ([True, False, False, False], [expected_b], torch.int32),
        ]

    observed.clear()
    layer.has_valid_tokens = False
    meta_without_counts = SimpleNamespace(token_ids=tokens)
    layer((residual,), torch.zeros((8, 4)), meta_without_counts, None, selection)
    assert observed == [
        ([False, True, False, False], None, None),
        ([True, False, False, False], None, None),
    ]


def test_split_mhc_layer_passes_num_valid_tokens_before_prequant_experts():
    layer = object.__new__(decoder.PreparedLayer)
    layer.engram = layer.concurrent_shared = layer.boundary = layer.post = None
    layer.pipelined_ffn = False
    layer.pipelined_attn = None
    layer.pipelined_attn_hc = False
    layer.split_mhc = True
    layer.has_valid_tokens = True
    layer.has_image_mask = False

    pending = SimpleNamespace(pre_out=torch.zeros((4, 4)))
    layer.attention_hc = SimpleNamespace(
        post_y_norm=lambda *args, **kwargs: (args[0], args[0], None, None),
        start_sinkhorn=lambda *args, anchors=(): pending,
        finish_sinkhorn=lambda p, dep: (dep, dep, p.pre_out),
    )
    layer.attention = lambda source, m, selected, **kwargs: (source, None, selected)
    layer.attention_reduce = lambda source, **kwargs: source
    prequant_v = torch.ones((4, 4), dtype=torch.uint8)
    prequant_s = torch.ones((4, 1), dtype=torch.uint8)
    layer.ffn_hc = SimpleNamespace(
        post_y_norm=lambda *args, **kwargs: (args[0], args[0], prequant_v, prequant_s),
        start_sinkhorn=lambda *args, anchors=(): pending,
        finish_sinkhorn=lambda p, dep: (dep, dep, p.pre_out),
    )
    layer.router_projection = lambda source: source
    seen = []

    def route(logits, *, image_mask, num_valid_tokens):
        seen.append(("route", image_mask, num_valid_tokens.tolist()))
        return SimpleNamespace(ids=torch.zeros((4, 1), dtype=torch.int32),
                               weights=torch.ones((4, 1), dtype=torch.float32),
                               selected_logits=logits[:, :1])

    def experts(source, ids, weights, **kwargs):
        seen.append(("experts", kwargs["prequant_a_values"] is prequant_v, kwargs["prequant_a_scales"] is prequant_s))
        return source

    layer.router = route
    layer.experts = experts
    layer.shared = lambda source: torch.zeros_like(source)
    layer.mlp_reduce = lambda source, **kwargs: source

    meta = SimpleNamespace(token_ids=torch.zeros(4, dtype=torch.int64),
                           live_counts=torch.tensor([3, 1], dtype=torch.int32))
    layer((torch.ones((4, 4)),), torch.zeros((4, 4)), meta, None, (torch.zeros((4, 1), dtype=torch.int32), None, None))
    assert seen == [("route", None, [3]), ("experts", True, True)]


def test_roce_split_mhc_max_tokens_checks_wide_grid_ctas_parameter(monkeypatch):
    from b12x.norm import mhc

    def uncapped(ordinal, hidden, rms_eps, hc_eps, sinkhorn_iters, *, max_tokens=None, m8_grid_ctas=None):
        return None

    def capped(
        ordinal, hidden, rms_eps, hc_eps, sinkhorn_iters, *,
        max_tokens=None, m8_grid_ctas=None, wide_grid_ctas=None,
    ):
        return None

    assert decoder._roce_split_mhc_max_tokens(uncapped) == 48
    assert decoder._roce_split_mhc_max_tokens(capped) == max(128, int(mhc.SPLIT_LAGGED_MAX_TOKENS))
    assert decoder._roce_split_mhc_max_tokens(object()) == 48
    monkeypatch.setattr(mhc, "SPLIT_LAGGED_MAX_TOKENS", 256)
    assert decoder._roce_split_mhc_max_tokens(capped) == 256


@pytest.mark.parametrize("rows", [1, 16, 32, 48, 49, 64, 128, 129, 256, 257])
@pytest.mark.parametrize("is_roce", [False, True])
@pytest.mark.parametrize("has_wide_grid_ctas", [False, True])
def test_layer_split_mhc_roce_token_cap_tracks_wide_grid_ctas(monkeypatch, rows, is_roce, has_wide_grid_ctas):
    from b12x.norm import mhc
    from hyperflare_recipes.components import collectives

    scratch = decoder.Scratch.allocate(rows, 1, 4, "meta")

    class Component:
        plan = object()

        def functional(self, **kwargs):
            return self

    class FakeArena(decoder.ScratchArena):
        def __init__(self):
            self.overlap = True

    for name in ("PreparedMHC", "PreparedAttention", "PreparedAllReduce", "UnquantizedProjection",
                 "PreparedRouter", "PreparedRoutedExperts", "PreparedMLP", "PreparedMHCPost",
                 "ConcurrentSharedExpert", "SplitLaggedMHC"):
        monkeypatch.setattr(decoder, name, lambda *args, **kwargs: Component())
    monkeypatch.setattr(decoder, "_mhc_weights", lambda *args: None)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(collectives, "_roce", lambda rt: is_roce)
    monkeypatch.setattr(mhc, "SPLIT_LAGGED_MAX_TOKENS", 256)
    monkeypatch.setattr(
        mhc,
        "supports_split_lagged",
        lambda device, max_tokens, hidden, dtype: 1 <= int(max_tokens) <= mhc.SPLIT_LAGGED_MAX_TOKENS,
    )

    def uncapped_compile(ordinal, hidden, rms_eps, hc_eps, sinkhorn_iters, *, max_tokens=None, m8_grid_ctas=None):
        return None

    def capped_compile(
        ordinal, hidden, rms_eps, hc_eps, sinkhorn_iters, *,
        max_tokens=None, m8_grid_ctas=None, wide_grid_ctas=None,
    ):
        return None

    monkeypatch.setattr(
        mhc,
        "compile_readonly_fn_sinkhorn",
        capped_compile if has_wide_grid_ctas else uncapped_compile,
    )

    text = dict(rms_norm_eps=1e-6, hc_eps=1e-6, hc_sinkhorn_iters=20,
                scoring_func="sigmoid", norm_topk_prob=True, routed_scaling_factor=1., swiglu_limit=10.)
    residual_weights = {
        "attn_norm.weight": torch.empty(5120, dtype=torch.bfloat16, device="meta"),
        "ffn_norm.weight": torch.empty(5120, dtype=torch.bfloat16, device="meta"),
    }
    weights = SimpleNamespace(
        engram=None,
        attention=None,
        residual=residual_weights,
        experts=SimpleNamespace(
            vision_correction=None, router=None, correction=None, experts=None, shared=None
        ),
    )
    layer = decoder.PreparedLayer(
        3, weights, None, scratch,
        SimpleNamespace(token_ids=torch.empty(rows, device="meta")),
        SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=4), mode="decode", runtime=object(), coordinator=None,
        session=object(), name="layer", workspace=FakeArena(), carry=False, defer_post=True,
    )
    roce_cap = max(128, int(mhc.SPLIT_LAGGED_MAX_TOKENS)) if has_wide_grid_ctas else 48
    expected = (
        rows <= min(roce_cap, mhc.SPLIT_LAGGED_MAX_TOKENS)
        if is_roce
        else rows <= mhc.SPLIT_LAGGED_MAX_TOKENS
    )
    assert layer.split_mhc is expected


@pytest.mark.parametrize("defer_mlp_reduce", [False, True])
def test_split_mhc_layer_fuses_shared_residual_only_without_deferred_reduce(defer_mlp_reduce):
    layer = object.__new__(decoder.PreparedLayer)
    layer.engram = layer.concurrent_shared = layer.boundary = layer.post = None
    layer.pipelined_ffn = False
    layer.pipelined_attn = None
    layer.pipelined_attn_hc = False
    layer.split_mhc = True
    layer.has_valid_tokens = False
    layer.has_image_mask = False
    layer.defer_mlp_reduce = defer_mlp_reduce

    pending = SimpleNamespace(pre_out=torch.zeros((4, 4)))
    layer.attention_hc = SimpleNamespace(
        post_y_norm=lambda *args, **kwargs: (args[0], args[0], None, None),
        start_sinkhorn=lambda *args, anchors=(): pending,
        finish_sinkhorn=lambda p, dep: (dep, dep, p.pre_out),
    )
    layer.attention = lambda source, m, selected, **kwargs: (source, None, selected)
    layer.attention_reduce = lambda source, **kwargs: source
    if defer_mlp_reduce:
        layer.ffn_fused_mhc = lambda attended, res, post, comb, *, pre_mix, dependencies=(): (
            res, attended, None, None,
        )
    else:
        layer.ffn_fused_mhc = None
    sinkhorn_triggers = []
    layer.ffn_hc = SimpleNamespace(
        post_y_norm=lambda *args, **kwargs: (args[0], args[0], None, None),
        start_sinkhorn=lambda *args, anchors=(): sinkhorn_triggers.append(args) or pending,
        finish_sinkhorn=lambda p, dep: (dep, dep, p.pre_out),
    )
    layer.router_projection = lambda source: source
    layer.router = lambda logits, **kwargs: SimpleNamespace(
        ids=torch.zeros((4, 1), dtype=torch.int32),
        weights=torch.ones((4, 1), dtype=torch.float32),
        selected_logits=logits[:, :1],
    )
    layer.experts = lambda source, ids, weights, **kwargs: source * 2
    shared_calls = []

    class FakeShared:
        supports_residual = True

        def __call__(self, source, *, residual=None):
            shared_calls.append(residual is not None)
            base = source * 3
            return base if residual is None else base + residual

    layer.shared = FakeShared()
    reduce_calls = []
    layer.mlp_reduce = lambda source, **kwargs: reduce_calls.append(source.clone()) or source

    meta = SimpleNamespace(token_ids=torch.zeros(4, dtype=torch.int64))
    x = torch.ones((4, 4))
    incoming, _, _, _ = layer((x,), torch.zeros((4, 4)), meta, None, (torch.zeros((4, 1), dtype=torch.int32), None, None))
    if defer_mlp_reduce:
        assert shared_calls == [False]
        assert reduce_calls == []
        assert len(incoming) == 5
        assert torch.equal(incoming[0], x * 2) and torch.equal(incoming[1], x * 3)
    else:
        assert shared_calls == [True]
        assert len(reduce_calls) == 1
        assert torch.equal(reduce_calls[0], x * 5)
        assert len(sinkhorn_triggers[-1]) == 2


def test_split_lagged_mhc_emit_mxfp8_parameter_and_finalize(monkeypatch):
    from b12x import preparation as b12x_prep
    from b12x.moe import fused_moe
    from b12x.norm import mhc

    from hyperflare_recipes.components import mhc_overlap

    monkeypatch.setattr(mhc, "supports_split_lagged", lambda *a: True)
    monkeypatch.setattr(mhc, "split_lagged_partials_shape", lambda t, h: (t, h // 32, 32))
    monkeypatch.setattr(mhc, "compile_cluster_post_y_norm", lambda *a, **kw: ("post_y", kw["emit_mxfp8"]))
    monkeypatch.setattr(mhc, "compile_readonly_fn_sinkhorn", lambda *a, **kw: "fn_sink")
    monkeypatch.setattr(b12x_prep, "load_programs", lambda *a: None)
    monkeypatch.setattr(fused_moe, "supports_prequant_mxfp8", lambda plan, tokens: False)
    monkeypatch.setattr(mhc_overlap, "register_finalizer", lambda *a, **kw: None)

    class FakeArena(decoder.ScratchArena):
        def __init__(self):
            self.overlap = True

        @property
        def auxiliary_stream(self):
            return SimpleNamespace(cuda_stream=1234)

    weights = mhc_overlap.MHCWeights(
        fn=torch.empty((24, 4 * 5120), dtype=torch.float32),
        scale=torch.empty((3,), dtype=torch.float32),
        base=torch.empty((24,), dtype=torch.float32),
        norm=torch.empty((5120,), dtype=torch.bfloat16),
    )
    residual = torch.empty((64, 4, 5120), dtype=torch.bfloat16)
    sl = mhc_overlap.SplitLaggedMHC(
        (residual,), weights,
        session=object(), workspace=FakeArena(),
        rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=20, norm_eps=1e-6,
        emit_mxfp8=True,
    )
    assert sl.emit_mxfp8 is True
    sl._finalize()
    assert sl.emit_mxfp8 is True

    calls = []
    monkeypatch.setattr(
        mhc_overlap,
        "_mhc_cluster_post_y_norm_mxfp8",
        lambda *args: calls.append(args),
    )
    out, y, a_values, a_scales = sl.post_y_norm(residual, pre_mix=torch.empty((64, 4), dtype=torch.float32))
    assert len(calls) == 1
    assert out.shape == (64, 4, 5120) and out.dtype == torch.bfloat16
    assert y.shape == (64, 5120) and y.dtype == torch.bfloat16
    assert a_values.shape == (64, 5120) and a_values.dtype == torch.uint8
    assert a_scales.shape == (64, 160) and a_scales.dtype == torch.uint8


def test_split_mhc_layer_forwards_prequant_qkv_encoded_bases(monkeypatch):
    from hyperflare_recipes.components import mhc_overlap
    from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention

    # 1. Verify PreparedLayer forwards attention_hc pre-quantized MXFP8 into self.attention.
    layer = object.__new__(decoder.PreparedLayer)
    layer.engram = layer.concurrent_shared = layer.boundary = layer.post = None
    layer.pipelined_ffn = False
    layer.pipelined_attn = None
    layer.pipelined_attn_hc = False
    layer.split_mhc = True
    layer.has_valid_tokens = False
    layer.has_image_mask = False
    layer.defer_mlp_reduce = False
    layer.attn_fused_mhc = None
    layer.ffn_fused_mhc = None

    tokens, hidden = 115, 5120
    prequant_v = torch.randint(0, 255, (tokens, hidden), dtype=torch.uint8)
    prequant_s = torch.randint(100, 140, (tokens, hidden // 32), dtype=torch.uint8)
    pending = SimpleNamespace(pre_out=torch.zeros((tokens, 4)))
    layer.attention_hc = SimpleNamespace(
        post_y_norm=lambda *args, **kwargs: (args[0], torch.zeros((tokens, hidden), dtype=torch.bfloat16), prequant_v, prequant_s),
        start_sinkhorn=lambda *args, anchors=(): pending,
        finish_sinkhorn=lambda p, dep: (dep, dep, p.pre_out),
    )
    seen_attn = []

    def fake_attention(source, m, selected, *, indices=None, window_cache=None, qkv_encoded_bases=None):
        seen_attn.append(qkv_encoded_bases)
        return source, None, selected

    layer.attention = fake_attention
    layer.attention_reduce = lambda source, **kwargs: source
    layer.ffn_hc = SimpleNamespace(
        post_y_norm=lambda *args, **kwargs: (args[0], args[0], None, None),
        start_sinkhorn=lambda *args, anchors=(): pending,
        finish_sinkhorn=lambda p, dep: (dep, dep, p.pre_out),
    )
    layer.router_projection = lambda source: source
    layer.router = lambda logits, **kwargs: SimpleNamespace(
        ids=torch.zeros((tokens, 1), dtype=torch.int32),
        weights=torch.ones((tokens, 1), dtype=torch.float32),
        selected_logits=logits[:, :1],
    )
    layer.experts = lambda source, ids, weights, **kwargs: source

    class FakeShared:
        supports_residual = True

        def __call__(self, source, residual=None):
            return source

    layer.shared = FakeShared()
    layer.mlp_reduce = lambda source, **kwargs: source

    meta = SimpleNamespace(token_ids=torch.zeros(tokens, dtype=torch.int64))
    layer((torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16),),
          torch.zeros((tokens, 4), dtype=torch.float32), meta, None,
          (torch.zeros((tokens, 1), dtype=torch.int32), None, None))
    assert len(seen_attn) == 1
    qkv_bases = seen_attn[0]
    assert qkv_bases is not None and len(qkv_bases) == 3
    assert qkv_bases[0].dtype == torch.float8_e4m3fn and qkv_bases[0].shape == (tokens, hidden)
    assert torch.equal(qkv_bases[0].view(torch.uint8), prequant_v)
    assert qkv_bases[1].dtype == torch.uint8 and qkv_bases[1].shape == (1, tokens, hidden // 32)
    assert torch.equal(qkv_bases[1].view(tokens, hidden // 32), prequant_s)
    assert torch.equal(qkv_bases[2], mhc_overlap.pack_mxfp8_scale_mma(prequant_s, hidden))

    # 2. Verify _split_mhc_qkv_encoded admission boundaries across token counts and native_dense_activations.
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization import mxfp8

    from hyperflare_recipes.components import sm103_projection

    class FakeDeviceTensor:
        def __init__(self, shape):
            self.shape = shape
            self.device = SimpleNamespace(type="cuda", index=0)

    monkeypatch.setattr(sm103_projection, "is_sm103", lambda dev: False)
    monkeypatch.setattr(mxfp8, "MXFP8Rows", type("FakeMXFP8Rows", (), {}))
    monkeypatch.setattr(mxfp8, "dense_rows_storage_shapes", lambda m, k: ((m, k), (1, m, k // 32), (1, 1, k // 128, 32, 4, 4)))
    monkeypatch.setattr(mxfp8, "dense_rows_from_bases", lambda v, sr, sm: ("encoded", v, sr, sm))
    monkeypatch.setattr(decoder, "declaration_tensor", lambda ex, name, shape, dtype, dev: (name, shape, dtype))

    fake_qkv = MXFP8LinearWeight(
        weight=mxfp8.MXFP8Rows(),
        in_features=5120,
        padded_in_features=5120,
        out_features=1792,
    )
    fake_qb = MXFP8LinearWeight(
        weight=mxfp8.MXFP8Rows(),
        in_features=1280,
        padded_in_features=1280,
        out_features=8192,
    )
    attn_weights = SimpleNamespace(attention={"qkv_a": fake_qkv, "q_b": fake_qb})
    src = FakeDeviceTensor((16, 5120))

    assert decoder._split_mhc_qkv_encoded(attn_weights, src, 16, SimpleNamespace(native_dense_activations=False), None) is None
    assert decoder._split_mhc_qkv_encoded(attn_weights, src, 16, SimpleNamespace(native_dense_activations=True), None)[0] == "encoded"
    assert decoder._split_mhc_qkv_encoded(attn_weights, src, 115, SimpleNamespace(native_dense_activations=False), None)[0] == "encoded"

    # 3. Verify PreparedAttention accepts qkv_encoded_bases in _run and rejects decode+pipelined_mode.
    with pytest.raises(ValueError, match="preencoded qkv_a requires full pipelined attention"):
        ds_attention.PreparedAttention(
            0, {}, None, None, None, None, None, mode="decode", world=4,
            session=None, name="attn", workspace=None, pipelined_mode="mla_wo",
            qkv_encoded=object(),
        )

    class FakePreencodedQkv(ds_attention.QuantizedProjection):
        quantizer_plan = None
        encoded_layout = (((4, 16), torch.float8_e4m3fn),)

        def __init__(self):
            pass

        def __call__(self, source, *, encoded_bases=None):
            if encoded_bases is None:
                raise ValueError("functional preencoded projection requires encoded_bases")
            seen_bases.append(encoded_bases)
            raise StopIteration("reached qkv")

    seen_bases = []
    attn = ds_attention.PreparedAttention.__new__(ds_attention.PreparedAttention)
    attn.owns_window_metadata = False
    attn.shard_rows = None
    attn.mode = "decode"
    attn.window = None
    attn.ratio = 0
    attn.dfly_indexed = False
    attn.projections = {"qkv_a": FakePreencodedQkv()}
    meta_min = SimpleNamespace(starts=torch.zeros(1), state_rows=torch.zeros(1, dtype=torch.int64))
    idx_min = SimpleNamespace(window_indices=None, window_lengths=None, angles={(False, 0): None})

    with pytest.raises(ValueError, match="functional preencoded projection requires encoded_bases"):
        attn(torch.zeros((4, 16), dtype=torch.bfloat16), meta_min, (None, None, None), indices=idx_min)
    supplied = (torch.zeros((4, 16), dtype=torch.float8_e4m3fn),)
    with pytest.raises(StopIteration, match="reached qkv"):
        attn(torch.zeros((4, 16), dtype=torch.bfloat16), meta_min, (None, None, None),
             indices=idx_min, qkv_encoded_bases=supplied)
    assert seen_bases == [supplied]


@pytest.mark.parametrize("split_mhc", [False, True])
def test_layer_runs_router_projection_before_starting_shared_expert(split_mhc):
    layer = object.__new__(decoder.PreparedLayer)
    layer.engram = layer.boundary = layer.post = None
    layer.pipelined_ffn = False
    layer.pipelined_attn = None
    layer.pipelined_attn_hc = False
    layer.split_mhc = split_mhc
    layer.has_valid_tokens = False
    layer.has_image_mask = False
    layer.ffn_fused_mhc = None
    layer.defer_mlp_reduce = False

    pending_hc = SimpleNamespace(pre_out=torch.zeros((4, 4)))
    if split_mhc:
        layer.attention_hc = SimpleNamespace(
            post_y_norm=lambda *args, **kwargs: (args[0], args[0], None, None),
            start_sinkhorn=lambda *args, anchors=(): pending_hc,
            finish_sinkhorn=lambda p, dep: (dep, dep, p.pre_out),
        )
        layer.ffn_hc = SimpleNamespace(
            post_y_norm=lambda *args, **kwargs: (args[0], args[0], None, None),
            start_sinkhorn=lambda *args, anchors=(): pending_hc,
            finish_sinkhorn=lambda p, dep: (dep, dep, p.pre_out),
        )
    else:
        layer.attention_hc = lambda source, **kwargs: (source, source, source, source)
        layer.ffn_hc = lambda source, *args, **kwargs: (source, source, source, source)
    layer.attention = lambda source, m, selected, **kwargs: (source, None, selected)
    layer.attention_reduce = lambda source, **kwargs: source
    layer.mlp_reduce = lambda source, **kwargs: source

    events = []
    logits_holder = []

    def router_proj(source):
        logits = source + 1
        logits_holder.append(logits)
        events.append("router_projection")
        return logits

    def start_shared(source, *, anchors=()):
        events.append(("start_shared", len(anchors), anchors[0] is logits_holder[0] if anchors else False))
        return source + 2

    def finish_shared(pending, routed):
        events.append("finish_shared")
        return pending

    def route(logits, **kwargs):
        events.append("router_topk")
        return SimpleNamespace(
            ids=torch.zeros((4, 1), dtype=torch.int32),
            weights=torch.ones((4, 1), dtype=torch.float32),
            selected_logits=logits[:, :1],
        )

    def experts(source, ids, weights, **kwargs):
        events.append("experts")
        return source * 2

    layer.router_projection = router_proj
    layer.concurrent_shared = SimpleNamespace(start=start_shared, finish=finish_shared)
    layer.router = route
    layer.experts = experts
    layer.shared = None

    meta = SimpleNamespace(token_ids=torch.zeros(4, dtype=torch.int64))
    layer((torch.ones((4, 4)),), torch.zeros((4, 4)), meta, None, (torch.zeros((4, 1), dtype=torch.int32), None, None))
    assert events == [
        "router_projection",
        ("start_shared", 1, True),
        "router_topk",
        "experts",
        "finish_shared",
    ]


@pytest.mark.parametrize("split_mhc", [False, True])
def test_layer_passes_prequant_mxfp8_flag_matching_split_mhc(monkeypatch, split_mhc):
    from b12x.norm import mhc

    expert_kwargs = []

    class CaptureExperts:
        def __init__(self, *args, **kwargs):
            expert_kwargs.append(kwargs)
            self.plan = SimpleNamespace()
            self.reduces_into_shared = False

        def functional(self, *args, **kwargs):
            return self

    class Stub:
        def __init__(self, *args, **kwargs):
            self.plan = SimpleNamespace()

        def functional(self, *args, **kwargs):
            return self

    class FakeArena(decoder.ScratchArena):
        def __init__(self):
            self.overlap = True

    monkeypatch.setattr(decoder, "PreparedAttention", Stub)
    monkeypatch.setattr(decoder, "PreparedMHC", Stub)
    monkeypatch.setattr(decoder, "SplitLaggedMHC", Stub)
    monkeypatch.setattr(decoder, "PreparedAllReduce", Stub)
    monkeypatch.setattr(decoder, "UnquantizedProjection", Stub)
    monkeypatch.setattr(decoder, "PreparedRouter", Stub)
    monkeypatch.setattr(decoder, "PreparedMLP", Stub)
    monkeypatch.setattr(decoder, "PreparedMHCPost", Stub)
    monkeypatch.setattr(decoder, "ConcurrentSharedExpert", Stub)
    monkeypatch.setattr(decoder, "PreparedRoutedExperts", CaptureExperts)
    monkeypatch.setattr(decoder, "_mhc_weights", lambda *args: SimpleNamespace())
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(mhc, "supports_split_lagged", lambda *args, **kwargs: split_mhc)
    monkeypatch.setattr(decoder.PreparedFusedMhcAllReducePostYNorm, "fits", staticmethod(lambda *a, **kw: False))

    text = dict(rms_norm_eps=1e-6, hc_eps=1e-6, hc_sinkhorn_iters=20,
                scoring_func="sqrtsoftplus", norm_topk_prob=True,
                routed_scaling_factor=2.5, swiglu_limit=10.0)
    weights = SimpleNamespace(
        engram=None, attention=None,
        residual={"attn_norm.weight": torch.ones(5120, dtype=torch.bfloat16, device="meta"),
                  "ffn_norm.weight": torch.ones(5120, dtype=torch.bfloat16, device="meta")},
        experts=SimpleNamespace(router=None, correction=None, vision_correction=None, experts=None, shared=None),
    )
    scratch = decoder.Scratch.allocate(4, 1, 4, "meta")
    metadata = SimpleNamespace(live_counts=torch.tensor([4, 1], dtype=torch.int32))
    layer = decoder.PreparedLayer(
        3, weights, None, scratch, metadata, SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=4), mode="decode", runtime=object(),
        coordinator=None, session=SimpleNamespace(), name="layer3", workspace=FakeArena(),
        carry=False, defer_post=False,
    )
    assert layer.split_mhc is split_mhc
    assert len(expert_kwargs) == 1
    assert expert_kwargs[0]["prequant_mxfp8"] is split_mhc


class _ScheduleOp:
    plan = None
    ready = False
    emit_mxfp8 = False

    def __init__(self, *args, **kwargs):
        self.events = kwargs["session"].events

    def functional(self, **kwargs):
        self.ready = True
        return self


class _Projection(_ScheduleOp):
    def __call__(self, x):
        self.events.append("logits")
        return x.float() + 1


class _Router(_ScheduleOp):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dynamic = {k for k in ("image_mask", "num_valid_tokens") if kwargs[k] is not None}

    def __call__(self, logits, **kwargs):
        self.events.append("route")
        assert {k for k, value in kwargs.items() if value is not None} == self.dynamic
        ids = torch.zeros_like(logits[:, :1], dtype=torch.int32)
        if "image_mask" in self.dynamic:
            ids[:, 0] = kwargs["image_mask"]
        if "num_valid_tokens" in self.dynamic:
            ids[torch.arange(len(ids)) >= kwargs["num_valid_tokens"]] = -1
        return SimpleNamespace(ids=ids, weights=ids + 1, selected_logits=logits[:, :1])


class _Routed(_ScheduleOp):
    def __call__(self, source, ids, weights, *, router_logits, selected_logits, image_mask):
        self.events.append("experts")
        assert torch.equal(router_logits, source.float() + 1)
        assert torch.equal(selected_logits, router_logits[:, :1])
        if image_mask is not None:
            assert torch.equal(ids[:, 0].clamp_min(0).bool(), image_mask & (ids[:, 0] >= 0))
        return source * weights


class _Shared(_ScheduleOp):
    supports_residual = True

    def __call__(self, source, *, residual=None):
        assert self.ready
        self.events.append("residual" if residual is not None else "shared")
        out = source + 3
        return out if residual is None else residual + out


class _Overlap(overlap.ConcurrentSharedExpert):
    def __init__(self, shared, *, defer_launch, split_down=False, **kwargs):
        self.shared = shared
        self.defer_launch = defer_launch
        if split_down:
            self.set_schedule("split_down_pre_route")

    def functional(self, *, session):
        self.events = session.events
        return self

    def start(self, source, *, anchors, launch_order=None):
        order = self.launch_order if launch_order is None else launch_order
        self.events.append(("fork", order, len(anchors)))
        assert torch.equal(anchors[0], source.float() + 1)
        if len(anchors) == 2:
            assert anchors[1].dtype == torch.int32
        return source

    def finish(self, pending, routed, *, launch_order=None):
        order = self.launch_order if launch_order is None else launch_order
        self.events.append(("join", order))
        return self.shared(pending)


def _isolate_moe(monkeypatch):
    """Pass the supplied rows through the non-MoE sublayers without changing their layout."""
    class PassThrough:
        plan = None

        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, x, *args, **kwargs):
            return (x, x, x, x) if "pre_out" in kwargs else x

    class Attention(PassThrough):
        def __call__(self, x, metadata, selection, **kwargs):
            return x, None, selection

    monkeypatch.setattr(decoder, "PreparedAttention", Attention)
    monkeypatch.setattr(decoder, "PreparedMHC", PassThrough)
    monkeypatch.setattr(decoder, "PreparedAllReduce", PassThrough)
    monkeypatch.setattr(decoder, "_mhc_weights", lambda *args: None)


@pytest.fixture
def schedule_layer(monkeypatch):
    _isolate_moe(monkeypatch)
    monkeypatch.setattr(decoder, "UnquantizedProjection", _Projection)
    monkeypatch.setattr(decoder, "PreparedRouter", _Router)
    monkeypatch.setattr(decoder, "PreparedRoutedExperts", _Routed)
    monkeypatch.setattr(decoder, "PreparedMLP", _Shared)
    monkeypatch.setattr(decoder, "ConcurrentSharedExpert", _Overlap)
    monkeypatch.setattr(decoder, "register_finalizer", lambda session, callback: session.finalizers.append(callback))
    monkeypatch.setattr(side_streams, "side_stream", lambda device, name, **kw: name)

    def build(session, *, mode="decode", rows=4, hidden=8, split=False, prefill_overlap=True, vision=False,
              valid=False, reserve_sms=0, offload=None, world=4, steering=None, runtime=None, carry=False):
        scratch = decoder.Scratch.allocate(rows, 1, world, "meta")
        # CUDA declaration geometry selects the stream policy. The trial tensors stay on CPU.
        output = SimpleNamespace(shape=(rows, 5120), dtype=torch.bfloat16, device=torch.device("cuda:0"))
        scratch = replace(
            scratch, attention=replace(scratch.attention, output=output),
            ffn_hc=replace(scratch.ffn_hc, normalized=torch.empty((rows, hidden), dtype=torch.bfloat16)),
        )
        policy = decoder._default_policy(None, world_size=world, tokens=rows)
        policy = replace(
            policy, decode=replace(policy.decode, roce_l2_prefetch=split),
            prefill=replace(policy.prefill, prefill_shared_overlap=prefill_overlap),
        )
        text = {
            "rms_norm_eps": 1e-6, "hc_eps": 1e-6, "hc_sinkhorn_iters": 20, "scoring_func": "sqrtsoftplus",
            "norm_topk_prob": True, "routed_scaling_factor": 2.5, "swiglu_limit": 10.,
        }
        norm = torch.empty(5120, dtype=torch.bfloat16, device="meta")
        weights = SimpleNamespace(
            engram=None, attention=None, residual={"attn_norm.weight": norm, "ffn_norm.weight": norm},
            experts=SimpleNamespace(
                vision_correction=torch.zeros(384) if vision else None, correction=None, shared=None,
                router=torch.empty(384, hidden, device="meta"), hot_map=torch.arange(384) if offload == "map" else None,
                experts=SimpleNamespace(_is_offloaded_layer_scales=offload == "scales"),
            ),
        )
        metadata = SimpleNamespace(token_ids=torch.zeros(rows, dtype=torch.int64),
                                   live_counts=torch.tensor([rows], dtype=torch.int32) if valid else None)
        return decoder.PreparedLayer(
            3, weights, None, scratch, metadata, SimpleNamespace(config=SimpleNamespace(text=text)), None,
            shard=SimpleNamespace(world_size=world), mode=mode, runtime=runtime, coordinator=None,
            session=session, name="layer", workspace=decoder.ScratchArena("cpu", overlap=True),
            carry=carry, defer_post=True, policy=policy, reserve_sms=reserve_sms, steering=steering,
        )

    return build


def _session(*, effort="default"):
    class Session:
        autotune = True
        autotune_effort = effort

    session = Session()
    session.events = []
    session.finalizers = []
    return session


@pytest.mark.parametrize("mode", ["decode", "verify", "draft"])
@pytest.mark.parametrize("rows, split, capability, world, expected", [
    (4, False, (12, 0), 4, "overlap_deferred"),
    (5, False, (12, 0), 4, "overlap_immediate"),
    (64, False, (12, 0), 4, "overlap_immediate"),
    (65, False, (12, 0), 4, "overlap_deferred"),
    (128, False, (12, 0), 4, "overlap_deferred"),
    (129, True, (12, 0), 4, "serial"),
    (4, True, (12, 0), 4, "split_down_post_route"),
    (16, True, (12, 1), 4, "split_down_pre_route"),
    (16, True, (12, 1), 3, "split_down_post_route"),
    (17, True, (12, 1), 4, "overlap_immediate"),
])
def test_schedule_off_preserves_decode_policy(monkeypatch, schedule_layer, mode, rows, split, capability, world, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    session = _session(effort="off")
    layer = schedule_layer(session, mode=mode, rows=rows, split=split, world=world)
    assert layer.shared_expert_schedule == expected
    assert layer._split_shared_after_route == (expected == "split_down_post_route")
    assert getattr(layer.concurrent_shared, "launch_order", None) == overlap.schedule_launch_order(expected)
    assert not overlap.has_shared_expert_schedule_targets(session)
    assert layer._schedule_handle is None
    layer.release_examples()
    assert (layer.shared is None) == (expected != "serial")


@pytest.mark.parametrize("rows, enabled, expected", [
    (4, True, "overlap_immediate"), (128, True, "overlap_immediate"),
    (129, True, "serial"), (4, False, "serial"),
])
def test_schedule_off_preserves_prefill_policy(schedule_layer, rows, enabled, expected):
    session = _session(effort="off")
    layer = schedule_layer(session, mode="prefill", rows=rows, split=True, prefill_overlap=enabled)
    assert layer.shared_expert_schedule == expected
    assert not layer._split_shared_after_route
    assert layer._schedule_handle is None
    assert getattr(layer.concurrent_shared, "launch_order", None) == overlap.schedule_launch_order(expected)


def test_row_sharded_dma_prefill_reports_immediate_overlap(monkeypatch):
    from tests.recipes.test_deepseek41_moe_sm_reservation import _setup_prepared_layer_sm_reservation_harness
    from tests.recipes.test_deepseek41_persistent_decode import _FakeCudaTensor

    rows = 1024
    _, weights, text, scratch, metadata = _setup_prepared_layer_sm_reservation_harness(
        monkeypatch, rows=rows, world_size=4, is_roce_fn=lambda runtime: False,
    )
    monkeypatch.setattr(decoder, "ConcurrentSharedExpert", _Overlap)
    monkeypatch.setattr(side_streams, "side_stream", lambda device, name: name)
    attention = replace(scratch.attention, output=_FakeCudaTensor(scratch.attention.output))
    policy = decoder._default_policy(None, world_size=4, tokens=rows, row_shard_prefill=True)
    session = _session()
    layer = decoder.PreparedLayer(
        3, weights, None, replace(scratch, attention=attention), metadata, SimpleNamespace(config=SimpleNamespace(text=text)),
        None, shard=SimpleNamespace(world_size=4, rank=0), mode="prefill", runtime=None, coordinator=None,
        session=session, name="layer", workspace=decoder.ScratchArena("cpu", overlap=True), carry=False, defer_post=True,
        row_shard_dma=True, pipelined_ffn=True, pipelined_attn="full",
        policy=replace(policy, prefill=replace(policy.prefill, prefill_shared_overlap=True)),
    )
    assert layer.shared_expert_schedule == layer.concurrent_shared.schedule == "overlap_immediate"
    assert not overlap.has_shared_expert_schedule_targets(session)


@pytest.mark.parametrize("offload", ["scales", "tiered", "map", "prequantized"])
def test_nonlocal_or_encoded_experts_keep_default_schedule(monkeypatch, schedule_layer, offload):
    monkeypatch.setattr(_Routed, "_is_tiered_routed_experts", offload == "tiered", raising=False)
    monkeypatch.setattr(_Routed, "prequantized_input", offload == "prequantized", raising=False)
    session = _session()
    layer = schedule_layer(session, offload=offload)
    assert not overlap.has_shared_expert_schedule_targets(session)
    assert layer.shared_expert_schedule == "overlap_deferred"
    assert layer.concurrent_shared.launch_order == 1


def test_schedule_tuning_coalesces_matching_layers_only(monkeypatch, schedule_layer):
    session = _session()
    layers = [schedule_layer(session, **options) for options in (
        {}, {}, {"split": True}, {"mode": "verify"}, {"mode": "draft"}, {"mode": "prefill"},
        {"mode": "prefill", "vision": True}, {"valid": True}, {"reserve_sms": 3}, {"steering": object()}, {},
    )]
    assert overlap.has_shared_expert_schedule_targets(session)
    # A materialized scale expansion plan separates otherwise identical layers.
    layers[-1].experts.scale_plan = _FakePlan("scales")
    for finalize in session.finalizers:
        finalize()
    events = _install_fake_race_harness(monkeypatch, winner="serial")
    report = overlap.tune_shared_expert_schedules(session)
    assert [item["targets"] for item in report] == [2] + [1] * 9
    assert [len(candidates) for candidates, _ in events["race_calls"]] == [3, 5] + [3] * 8
    assert len(events["capture_calls"]) == 1
    assert not overlap.has_shared_expert_schedule_targets(session)
    assert all(layer.concurrent_shared is None and layer.shared.ready for layer in layers)


@pytest.mark.parametrize("schedule, order, after_route", [
    ("serial", None, False), ("overlap_immediate", 0, False), ("overlap_deferred", 1, False),
    ("split_down_pre_route", 2, False), ("split_down_post_route", 2, True),
])
def test_trial_and_bound_layer_use_same_fork_and_epilogue(schedule_layer, schedule, order, after_route):
    session = _session()
    layer = schedule_layer(session, split=True, valid=True)
    shared, owner = layer.shared, layer.concurrent_shared
    metadata = layer.metadata
    metadata.live_counts.fill_(3)
    layer.release_examples()
    assert layer.shared is shared and shared.ready
    assert layer._schedule_handle is not None
    trial = layer._build_schedule_trial()
    forward = trial.build_candidate_forward(schedule)
    assert isinstance(forward.moe, decoder._DeepSeekMoEScheduleRunner)
    assert isinstance(forward, overlap._MoEScheduleForward)
    assert isinstance(pickle.loads(pickle.dumps(forward.moe)), decoder._DeepSeekMoEScheduleRunner)
    # The attention and mHC objects are local classes and cannot cross a compiler process boundary.
    restored = pickle.loads(pickle.dumps(forward))
    restored.source_buf.fill_(2)
    restored.live_counts.copy_(metadata.live_counts)
    restored()
    expected = torch.full_like(restored.output_buf, 7)
    expected[-1].fill_(5)
    assert torch.equal(restored.output_buf, expected)
    if order is None:
        sequence = ["logits", "route", "experts", "residual"]
    else:
        fork = ("fork", order, 2 if after_route else 1)
        routing = ["route", fork] if after_route else [fork, "route"]
        sequence = ["logits", *routing, "experts", ("join", order), "shared"]
    assert restored.moe.router.events == sequence
    assert owner.launch_order == 2
    layer.apply_shared_expert_schedule(schedule)
    assert layer._schedule_handle is None
    assert layer.shared_expert_schedule == schedule
    assert layer._split_shared_after_route is after_route
    if order is None:
        assert layer.shared is shared and layer.concurrent_shared is layer._overlap_owner is None
    else:
        assert layer.shared is None and layer.concurrent_shared is owner and owner.launch_order == order
    layer.release_examples()
    incoming, *_ = layer((restored.source_buf,), torch.zeros(4, 4), metadata, None, (None, None, None))
    assert session.events == sequence
    assert torch.equal(incoming[0], expected)


@pytest.mark.parametrize("fused", [False, True], ids=["post-y", "allreduce-post-y"])
@pytest.mark.parametrize("encoded", [False, True], ids=["bf16", "mxfp8"])
def test_split_mhc_trial_matches_bound_expert_dispatch(monkeypatch, schedule_layer, fused, encoded):
    # _expert_owner skips the constructor that registers these operators with torch.ops.
    from b12x.moe.fused_moe import prepared_moe_out, prepared_moe_prequant_out  # noqa: F401
    from b12x.norm import mhc
    from torch.utils._python_dispatch import TorchDispatchMode

    from hyperflare_recipes.fixtures.fused_moe import quantize_mxfp8_fixture
    from tests.components.test_moe_functional import _expert_owner

    class MHC(_ScheduleOp):
        @staticmethod
        def fits(*args, **kwargs):
            return fused

        def __init__(self, *args, session, experts=None, **kwargs):
            if experts is not None:
                session.finalizers.append(lambda: setattr(self, "emit_mxfp8", encoded))

        def post_y_norm(self, x, *args, **kwargs):
            values, scales = quantize_mxfp8_fixture(x) if self.emit_mxfp8 else (None, None)
            return x, x, values, scales

        __call__ = post_y_norm

        def start_sinkhorn(self, residual, *args, **kwargs):
            return SimpleNamespace(pre_out=residual)

        def finish_sinkhorn(self, pending, dep):
            return dep, dep, pending.pre_out

    monkeypatch.setattr(mhc, "supports_split_lagged", lambda *args: True)
    monkeypatch.setattr(decoder, "SplitLaggedMHC", MHC)
    monkeypatch.setattr(decoder, "PreparedFusedMhcAllReducePostYNorm", MHC)
    session = _session()
    layer = schedule_layer(session, runtime=object(), hidden=64)
    metadata = layer.metadata
    layer.experts = _expert_owner()
    layer.experts.output_layout = ((4, 64), (64, 1), torch.bfloat16)
    for finalize in session.finalizers:
        finalize()
    assert layer._schedule_handle.key.to_geometry()["routed_signature"]["prequant_mxfp8"] is encoded
    trial = layer._build_schedule_trial()
    assert trial.resident_bytes == sum(t.nbytes for t in trial.owners)
    forward = trial.build_candidate_forward("overlap_immediate")
    layer.apply_shared_expert_schedule("overlap_immediate")
    plain = torch.ops.b12x.prepared_moe_out.default
    prequant = torch.ops.b12x.prepared_moe_prequant_out.default
    seen = []

    class ObserveExperts(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func not in (plain, prequant):
                return func(*args, **(kwargs or {}))
            seen.append(func)
            if func == prequant:
                torch.testing.assert_close(args[1:3], quantize_mxfp8_fixture(args[0]), rtol=0, atol=0)
            output = args[5] if func == prequant else args[3]
            output.copy_(args[0])

    for produce in (*trial.produce_inputs, *trial.holdout_producers):
        produce()
        seen.clear()
        with ObserveExperts():
            forward()
            incoming, *_ = layer((forward.source_buf,), torch.zeros(4, 4), metadata, None, (None, None, None))
        assert seen == [prequant if encoded else plain] * 2
        assert torch.equal(trial.output_tensor, incoming[0])
    restored = pickle.loads(pickle.dumps(forward))
    with ObserveExperts():
        restored()
    assert torch.equal(restored.output_buf, trial.output_tensor)


def test_compiled_stage_identity_distinguishes_all_launch_schedules(schedule_layer):
    from hyperflare_recipes.recipes.deepseek41.staged import _layer_structural_signature

    keys = set()
    for schedule in overlap.ALL_SHARED_EXPERT_SCHEDULES:
        layer = schedule_layer(_session(), split=True)
        layer.release_examples()
        layer.apply_shared_expert_schedule(schedule)
        keys.add(_layer_structural_signature(layer, in_mode="single", out_mode="single"))
    assert len(keys) == 5


@pytest.mark.parametrize("vision", [True, False])
@pytest.mark.parametrize("valid", [True, False])
def test_prefill_trial_owns_dynamic_routes_and_preserves_pair_output(schedule_layer, vision, valid):
    session = _session()
    layer = schedule_layer(session, mode="prefill", vision=vision, valid=valid, steering=object())
    layer.release_examples()
    assert layer.image_mask is layer.metadata is layer.scratch is None
    trial = layer._build_schedule_trial()
    assert trial.signature_kind == "prefill"
    assert trial.resident_bytes == sum(t.nbytes for t in trial.owners)
    forward = trial.build_candidate_forward("serial")
    mask = forward.run_kwargs["image_mask"]
    assert (mask is not None) == vision
    assert (forward.live_counts is not None) == valid
    if vision:
        assert mask.shape == (4,) and mask.dtype == torch.bool
        assert any(t is mask for t in trial.owners)
        trial.holdout_producers[0]()
        assert mask.any() and not mask.all()
        trial.produce_inputs[0]()
        assert not mask.any()
        trial.holdout_producers[0]()
    if valid:
        forward.live_counts.fill_(3)
    forward.source_buf.fill_(2)
    forward()
    expected = torch.full_like(forward.source_buf, 2)
    if vision:
        expected[mask] = 4
    if valid:
        expected[-1].zero_()
    assert torch.equal(forward.output_buf[0], expected)
    assert torch.equal(forward.output_buf[1], forward.source_buf + 3)
    assert session.events == ["logits", "route", "experts", "shared"]
    routed, shared = forward.moe._run_schedule(
        forward.source_buf, schedule="overlap_immediate", combine_output=False,
        image_mask=mask, num_valid_tokens=forward.live_counts,
    )
    assert torch.equal(shared, forward.output_buf[1])
    assert torch.equal(routed, forward.output_buf[0])


@pytest.mark.parametrize("holdout", [False, True], ids=["benchmark", "image-holdout"])
def test_tuner_rejects_swapped_branches_with_equal_sum(monkeypatch, schedule_layer, holdout):
    session = _session()
    layer = schedule_layer(session, mode="prefill", vision=True, steering=object())
    for finalize in session.finalizers:
        finalize()
    race = _install_fake_race_harness(monkeypatch, winner="overlap_immediate")
    run = decoder._DeepSeekMoEScheduleRunner._run_schedule

    def swap_branches(self, source, *, schedule, **kwargs):
        routed, shared = run(self, source, schedule=schedule, **kwargs)
        if schedule == "overlap_immediate" and bool(kwargs["image_mask"].any()) == holdout:
            return shared, routed
        return routed, shared

    monkeypatch.setattr(decoder._DeepSeekMoEScheduleRunner, "_run_schedule", swap_branches)
    with pytest.raises(AssertionError, match="Tensor-likes are not close"):
        overlap.tune_shared_expert_schedules(session)
    assert ("overlap_immediate" in race["validated_schedules"]) is holdout
    assert layer._schedule_handle is not None


def test_schedule_trials_reject_unknown_or_unavailable_overlap(schedule_layer):
    layer = schedule_layer(_session())
    trial = layer._build_schedule_trial()
    forward = trial.build_candidate_forward("serial")
    runner = replace(forward.moe, overlap_owner=None)
    with pytest.raises(ValueError, match="without an overlap owner"):
        runner._run_schedule(forward.source_buf, schedule="overlap_deferred")
    with pytest.raises(ValueError, match="unknown shared-expert schedule"):
        runner._run_schedule(forward.source_buf, schedule="unknown")


def test_linked_mhc_reductions_do_not_race_serial_residual_fusion(monkeypatch, schedule_layer):
    from b12x.norm import mhc

    class FusedMHC(_ScheduleOp):
        @staticmethod
        def fits(*args, **kwargs):
            return True

        def __init__(self, *args, runtime, **kwargs):
            super().__init__(*args, **kwargs)
            self.runtime = runtime

    monkeypatch.setattr(mhc, "supports_split_lagged", lambda *args: True)
    monkeypatch.setattr(decoder, "SplitLaggedMHC", _ScheduleOp)
    monkeypatch.setattr(decoder, "PreparedFusedMhcAllReducePostYNorm", FusedMHC)
    session = _session()
    runtime = object()
    layers = [schedule_layer(session, runtime=runtime, carry=carry) for carry in (False, True)]
    decoder._link_fused_mhc_layers(layers)
    for finalize in session.finalizers:
        finalize()
    assert layers[0].defer_mlp_reduce and not layers[1].defer_mlp_reduce
    for layer in layers:
        trial = layer._build_schedule_trial()
        trial.produce_inputs[0]()
        trial.build_candidate_forward("serial")()
        assert session.events[-1] == ("shared" if layer.defer_mlp_reduce else "residual")
    _install_fake_race_harness(monkeypatch, winner="overlap_immediate")
    report = overlap.tune_shared_expert_schedules(session)
    assert [r["geometry"]["routed_signature"]["combine_output"] for r in report] == [False, True]


@pytest.mark.parametrize("reference", [True, False], ids=["reference", "rank"])
@pytest.mark.parametrize("compiled, registered", [(True, True), (False, True), (True, False)])
def test_bootstrap_races_after_kernel_binding_before_scratch_release(
    monkeypatch, tmp_path, schedule_layer, reference, compiled, registered,
):
    """Run both catalog builders up to scratch retirement with one CPU MoE target."""
    from hyperflare_recipes.components import model, tiered_moe_offload
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as boot
    from hyperflare_recipes.recipes.deepseek41 import (
        reference_cache,
        reference_engram,
        reference_model,
    )

    class Released(Exception):
        pass

    events = []
    scopes = []
    tuning = {}
    session = _session()
    layer = schedule_layer(session) if registered else None
    coordinator = None if reference else SimpleNamespace(spans_hosts=False, ranks=(0,), barrier=lambda *a: None)
    config = boot.PreparationConfig(
        parameters=replace(boot._default_parameters(), speculation=None, compiled_forwards=compiled),
        policy=decoder._default_policy(None, world_size=4, tokens=128), kernel_cache=tmp_path,
    )

    @contextmanager
    def scope(name):
        scopes.append(name)
        try:
            yield
        finally:
            assert scopes.pop() == name

    def tune(**kwargs):
        events.append(("kernels", tuple(scopes)))
        for finalize in session.finalizers:
            finalize()
        return tuning

    def release():
        events.append(("release", tuple(scopes)))
        raise Released

    race = _install_fake_race_harness(monkeypatch, winner="serial")
    capture = overlap.capture_forwards

    def capture_trials(*args, **kwargs):
        events.append(("trials", tuple(scopes)))
        assert layer.scratch is None and layer.shared.ready
        return capture(*args, **kwargs)

    monkeypatch.setattr(overlap, "capture_forwards", capture_trials)
    session.__enter__ = lambda: session
    session.register_benchmark_resource = lambda *args, **kw: None
    session.register_scratch = lambda arena: None
    session.tune = tune
    session.release_example_owners = lambda: events.append(("owners", tuple(scopes)))
    monkeypatch.setattr(boot, "RecordedPreparationSession", lambda **kw: session)
    monkeypatch.setattr(boot, "ScratchArena", lambda *a, **kw: SimpleNamespace(release_preparation=release))
    monkeypatch.setattr(boot, "_tuning_growth_scope", lambda *a, **kw: scope("growth"))
    monkeypatch.setattr(boot, "_compile_worker_scope", lambda *a, **kw: scope("workers"))
    monkeypatch.setattr(boot, "serving_modes", lambda *args: ())
    monkeypatch.setattr(boot, "virtual_device_memory", lambda *a, **kw: 128 << 30)
    monkeypatch.setattr(boot, "release_unused", lambda: None)
    monkeypatch.setattr(boot, "reset_failed_preparation_graphs", lambda *a, **kw: None)

    class CpuDevice:
        cuda = SimpleNamespace(set_device=lambda dev: None, Stream=lambda **kw: object(),
                               memory_allocated=lambda dev: 0, empty_cache=lambda: None,
                               get_device_properties=lambda dev: SimpleNamespace(is_integrated=False))

        def device(self, *args):
            return torch.device("cpu")

        def __getattr__(self, name):
            return getattr(torch, name)

    monkeypatch.setattr(boot, "torch", CpuDevice())
    storage = SimpleNamespace(transient=lambda: scope("transient"), graph_pool=SimpleNamespace(id=1),
                              peer_storage=None, host_allocate=None)
    pool = SimpleNamespace(clear_for_preparation=lambda: None, backing=None, memory_capacity=None,
                           reserved_region=lambda name: None)
    layout = SimpleNamespace(row_bytes=1024, snapshot_capacity=lambda size: 4)

    @dataclass
    class Buffers:
        readiness_runtime: object = None
        share_token_map: bool = False
        prefetch_mailboxes = None
        grammar_mask = None
        timings = None
        geometry = SimpleNamespace(layer_ids=())

        def buffers(self):
            return {}

    for cls in (boot.DeviceRequestState, boot.BatchInputs, boot.AdmissionBuffers, boot.StateCommands,
                boot.CompletionOutputs):
        monkeypatch.setattr(cls, "allocate", staticmethod(lambda *a, **kw: Buffers()))

    if reference:
        monkeypatch.setattr(reference_model, "_restore_reference_process_globals", lambda count: None)
        monkeypatch.setattr(reference_cache.ReferenceCacheLayout, "from_config", staticmethod(
            lambda *a, **kw: SimpleNamespace(continuation=layout, pages=(("kv", (4096,)),))
        ))
        monkeypatch.setattr(reference_cache.ReferenceCacheStorage, "allocate", staticmethod(lambda *a, **kw: pool))
        monkeypatch.setattr(reference_engram.ReferenceEngramHistory, "from_config", staticmethod(lambda *a: None))
        ref_model = SimpleNamespace(
            experts=SimpleNamespace(mover=None), delivery=Buffers(), cfg=SimpleNamespace(vocab_size=129280),
            draft=None, yoco_keep_tokens=None, bind_low_latency_fp8_projections=lambda **kw: None,
            bind_sm103_decode_optimizations=lambda **kw: (), bind_prefill_staging=lambda *a, **kw: None,
        )
        with pytest.raises(Released):
            boot._assemble_reference_prepared_model(
                ref_model, config=config, metadata_path=tmp_path, snapshot_name="test", identity="test",
                session=session, core_storage=storage, sequence=None, frame=None, weights_bytes=0,
                tier_bytes=0, has_vision=False,
            )
    else:
        (tmp_path / "config.json").write_text("{}")
        manifest = SimpleNamespace(snapshot=tmp_path, metadata_path=tmp_path, shards=(), shard_paths=())
        weights = SimpleNamespace(config=SimpleNamespace(decoder_start=None, is_exl3=False), vision=None)
        tiered = SimpleNamespace(enabled=False, packer=None, shares_resident_slabs=False, identity_fields=dict,
                                 bind_weights=lambda *a, **kw: None, register_buffers=lambda b: None, close=lambda: None)
        monkeypatch.setattr(boot, "inspect_indexed_checkpoint", lambda path: manifest)
        monkeypatch.setattr(model, "validate_max_position_embeddings", lambda *a, **kw: None)
        monkeypatch.setattr(tiered_moe_offload.TieredMoeAttachment, "configure", staticmethod(lambda *a, **kw: tiered))
        monkeypatch.setattr(boot.ModelWeights, "load", staticmethod(lambda *a, **kw: weights))
        monkeypatch.setattr(boot, "persistent_zeros", lambda n, dtype, device: torch.zeros(n, dtype=dtype))
        monkeypatch.setattr(boot.Tables, "prepare", staticmethod(lambda *a, **kw: Buffers()))
        monkeypatch.setattr(boot, "continuation_layout", lambda *a, **kw: layout)
        monkeypatch.setattr(boot, "page_bytes", lambda cfg: 4096)
        monkeypatch.setattr(boot.ContinuationPool, "allocate", staticmethod(lambda *a, **kw: pool))
        monkeypatch.setattr(boot, "attach_recipe_grammar_delivery", lambda *a, **kw: None)
        monkeypatch.setattr(boot, "CollectivePreparation", lambda group: coordinator)
        monkeypatch.setattr(boot, "_collective_runtimes", lambda *a, **kw: (None,) * 5)
        monkeypatch.setattr(boot, "_kv_gather_runtime", lambda *a, **kw: None)
        monkeypatch.setattr(boot, "_context_gather_runtime", lambda *a, **kw: None)
        monkeypatch.setattr(boot.Scratch, "allocate", staticmethod(lambda *a, **kw: None))
        monkeypatch.setattr(boot.PromptScoring, "allocate", staticmethod(lambda *a, **kw: None))
        with pytest.raises(Released):
            boot._prepare_rank_impl(tmp_path, config, rank=0, group=object(), core_storage=storage, _dcp_cleanup=[])

    growth = () if reference else ("growth",)
    expected = [("kernels", (*growth, "transient"))]
    if registered and compiled:
        expected.append(("trials", ("transient",) if reference else ("growth", "workers", "transient")))
        assert tuning["shared_expert_schedules"][0]["implementation"] == "serial"
        assert layer.concurrent_shared is None and layer._overlap_owner is None
        assert layer._schedule_handle is None and layer.shared.ready
        _, kwargs = race["capture_calls"][0]
        assert kwargs["coordinator"] is coordinator and kwargs["cache_root"] == tmp_path
    else:
        assert "shared_expert_schedules" not in tuning
        assert not race["capture_calls"]
        if registered:
            assert not overlap.has_shared_expert_schedule_targets(session)
            assert layer.shared is None and layer._schedule_handle is None
            assert layer.concurrent_shared is layer._overlap_owner
    if not reference:
        expected.append(("owners", growth))
    assert events == [*expected, ("release", growth)]


def test_post_init_defer_ffn_sinkhorn_refreshes_schedule_key(monkeypatch, schedule_layer):
    session = _session()
    layer = schedule_layer(session)
    layer.defer_ffn_sinkhorn = True
    for finalize in session.finalizers:
        finalize()
    _install_fake_race_harness(monkeypatch, winner="overlap_immediate")
    report = overlap.tune_shared_expert_schedules(session)
    assert len(report) == 1
    assert report[0]["geometry"]["routed_signature"]["combine_output"] is False
    assert layer.shared is None and layer._schedule_handle is None
