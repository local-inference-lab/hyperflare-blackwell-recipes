# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Decoder composition selects expert overlap from physical rows and execution mode."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.deepseek41 import decoder


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 8, 16, 17, 33, 48, 64, 96, 128, 129])
@pytest.mark.parametrize("mode", ["decode", "verify", "draft", "prefill"])
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("world,defer_shared", [(4, False), (1, False), (1, True)])
def test_layer_overlap_uses_physical_capacity_and_enabled_workspace(
    monkeypatch, rows, mode, overlap, world, defer_shared
):
    scratch = decoder.Scratch.allocate(rows, 1, world, "meta")
    calls = []

    class Component:
        plan = object()
        defer_shared_launch = defer_shared and rows <= 16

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
        shard=SimpleNamespace(world_size=world), mode=mode, runtime=None, coordinator=None,
        session=session, name="layer", workspace=workspace, carry=False, defer_post=True)
    expected = overlap and mode in ("decode", "verify", "draft") and rows <= 128
    assert (layer.concurrent_shared is not None) == expected
    if expected:
        shared, options = calls.pop()
        assert shared is layer.shared
        assert options == dict(parallel_plans=(layer.router.plan,
            layer.experts.plan), session=session, workspace=workspace,
            defer_launch=(rows <= 4) or (rows > 64) or (defer_shared and rows <= 16 and mode != "draft"))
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
@pytest.mark.parametrize("single", [False, True])
def test_layer_split_mhc_activation_tracks_b12x_support(monkeypatch, rows, mode, single):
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
    world = 1 if single else 4
    policy = None
    if single:
        policy = decoder.DeepSeek41TP3Policy.resolve(
            world_size=1, tiered_offload=True, trellismx=True, offload_split_mhc=True,
        )
    layer = decoder.PreparedLayer(
        3, weights, None, scratch,
        SimpleNamespace(token_ids=torch.empty(rows, device="meta")),
        SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=world), mode=mode, runtime=None if single else object(),
        coordinator=None, policy=policy,
        session=object(), name="layer", workspace=FakeArena(), carry=False, defer_post=True,
    )
    expected = mode in ("decode", "verify", "draft") and rows <= _split_lagged.SPLIT_LAGGED_MAX_TOKENS
    if single:
        expected = expected and mode != "draft" and rows <= 16
        if expected:
            assert split_calls[1][1]["experts"] is None
    assert layer.overlap_mhc_sublayer is (single and expected)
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


@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("fused,defer_mlp_reduce", [(False, False), (True, False), (True, True)])
def test_split_mhc_layer_fuses_shared_residual_only_without_deferred_reduce(early, fused, defer_mlp_reduce):
    layer = object.__new__(decoder.PreparedLayer)
    layer.engram = layer.concurrent_shared = layer.boundary = layer.post = None
    layer.pipelined_ffn = False
    layer.pipelined_attn = None
    layer.pipelined_attn_hc = False
    layer.split_mhc = True
    layer.has_valid_tokens = False
    layer.has_image_mask = False
    layer.defer_mlp_reduce = defer_mlp_reduce

    pending = SimpleNamespace(pre_out=torch.zeros((4, 4)), comb_out=torch.zeros((4, 4, 4)))
    layer.attention_hc = SimpleNamespace(
        post_y_norm=lambda *args, **kwargs: (args[0], args[0], None, None),
        stream_handle=1, start_sinkhorn=lambda *args, anchors=(): pending,
        finish_sinkhorn=lambda p, dep: (dep, dep, p.pre_out),
    )
    layer.attention = lambda source, m, selected, **kwargs: (source, None, selected)
    layer.attention_reduce = lambda source, **kwargs: source
    if fused:
        layer.ffn_fused_mhc = lambda attended, res, post, comb, *, pre_mix, dependencies=(): (
            res, attended, None, None,
        )
    else:
        layer.ffn_fused_mhc = None
    sinkhorn_triggers = []
    layer.ffn_hc = SimpleNamespace(
        post_y_norm=lambda *args, **kwargs: (args[0], args[0], None, None),
        stream_handle=2, start_sinkhorn=lambda *args, anchors=(): sinkhorn_triggers.append(args) or pending,
        finish_sinkhorn=lambda p, dep: (dep, dep, p.pre_out),
    )
    layer.router_projection = lambda source: source
    layer.router = lambda logits, **kwargs: SimpleNamespace(
        ids=torch.zeros((4, 1), dtype=torch.int32),
        weights=torch.ones((4, 1), dtype=torch.float32),
        selected_logits=logits[:, :1],
    )
    forecasts = []

    def experts(source, ids, weights, **kwargs):
        if early:
            assert kwargs["early_forecast"]()[0] is pending.pre_out
            forecasts.append("demand")
        return source * 2

    layer.experts = experts
    if early:
        layer.early_router = True
        layer.router_norm = layer.next_router_norm = torch.ones(4)
        experts.forecast_residents = lambda *args, **kwargs: forecasts.append("residents") or pending.pre_out
        experts.runtime = SimpleNamespace(
            feat_scratch=torch.zeros(1), join_pending_predict=lambda *a, **kw: forecasts.append("join"),
        )
        experts.mix_router = lambda *args, **kwargs: forecasts.append("next") or pending.pre_out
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

    meta = SimpleNamespace(token_ids=torch.zeros(4, dtype=torch.int64), live_counts=torch.tensor([3]))
    x = torch.ones((4, 4))
    incoming, _, _, _ = layer((x,), torch.zeros((4, 4)), meta, None, (torch.zeros((4, 1), dtype=torch.int32), None, None))
    assert forecasts == (["residents", "join", "next", "demand"] if early else [])
    assert len(sinkhorn_triggers) == 1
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
