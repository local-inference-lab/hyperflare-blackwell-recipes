# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

import os
from types import SimpleNamespace

import pytest
import torch
from b12x.moe import fused_moe

from hyperflare_recipes.components import collectives, moe
from hyperflare_recipes.components.collectives import _roce_reserve_sms
from hyperflare_recipes.recipes.deepseek41 import decoder


def _setup_prepared_layer_sm_reservation_harness(
    monkeypatch, *, rows: int, world_size: int, is_roce_fn,
):
    """Stub PreparedLayer subcomponents and capture fused_moe.plan_execution capacities."""
    capacities = []

    class Component:
        plan = None
        single = True
        up_projection = SimpleNamespace(plan=None)
        down_projection = SimpleNamespace(plan=None)
        activation_plan = None

        def __init__(self, *args, **kwargs):
            pass

        def plans(self):
            return ()

        def functional(self, **kwargs):
            return self

    class ExecutionPlan:
        def request(self, **kwargs):
            return SimpleNamespace(name=kwargs["name"])

    def plan_execution(*, capacity, **kwargs):
        capacities.append(capacity)
        return ExecutionPlan()

    for name in (
        "PreparedMHC", "PreparedAttention", "PreparedGatherShards", "PreparedReduceScatter",
        "PreparedAllReduce", "ConcurrentAllReduce", "ConcurrentGatherShards", "ConcurrentReduceScatter",
        "UnquantizedProjection", "PreparedRouter", "PreparedMLP", "ConcurrentSharedExpert",
    ):
        monkeypatch.setattr(decoder, name, Component)
    monkeypatch.setattr(collectives, "_roce", is_roce_fn)
    monkeypatch.setattr(decoder, "_mhc_weights", lambda *args: None)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(moe, "declare", lambda *args: None)
    monkeypatch.setattr(moe, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(fused_moe, "materialize_scale_templates", lambda experts: None)
    monkeypatch.setattr(fused_moe, "plan_execution", plan_execution)

    routed_experts = SimpleNamespace(
        w1_fp4=None, w2_fp4=None, w1_blockscale=None, w2_blockscale=None,
        w1_alphas=None, w2_alphas=None, a1_gscale=None, a2_gscale=None,
        representation=None, nvfp4_csf=None,
        plan=SimpleNamespace(activation=SimpleNamespace(outer_scale="token")),
        num_experts=384, has_csf_blocks=False,
    )
    weights = SimpleNamespace(engram=None, attention=None, experts=SimpleNamespace(
        vision_correction=None, router=None, correction=None, experts=routed_experts, shared=None,
    ))
    text = dict(rms_norm_eps=1e-6, hc_eps=1e-6, hc_sinkhorn_iters=20,
                scoring_func="sqrtsoftplus", norm_topk_prob=True, routed_scaling_factor=2.5, swiglu_limit=10.)
    scratch = decoder.Scratch.allocate(rows, 1, world_size, "meta")
    metadata = SimpleNamespace(
        token_ids=torch.empty(rows, dtype=torch.int64, device="meta"),
        live_counts=torch.empty(2, dtype=torch.int32, device="meta"),
    )
    return capacities, weights, text, scratch, metadata


@pytest.mark.parametrize(
    (
        "mode", "pipelined_ffn", "row_shard_dma", "row_shard_roce",
        "is_roce", "overlap", "runtime", "expected_reserve",
    ),
    [
        pytest.param("prefill", True, True, False, False, False, None, 2, id="row-sharded-dma-prefill"),
        pytest.param("prefill", True, True, False, True, False, object(), 4, id="row-sharded-roce-prefill"),
        pytest.param("prefill", True, False, False, False, False, None, 2, id="pipelined-prefill"),
        pytest.param(
            "prefill", True, False, False, True, False, SimpleNamespace(pipe_blocks=4), 4,
            id="pipelined-prefill-roce-pipe4",
        ),
        pytest.param(
            "prefill", True, False, False, True, False, SimpleNamespace(pipe_blocks=8), 8,
            id="pipelined-prefill-roce-pipe8",
        ),
        pytest.param(
            "prefill", False, False, True, True, True, SimpleNamespace(pipe_blocks=4), 4,
            id="row-sharded-roce-prefill-overlap",
        ),
        pytest.param(
            "prefill", False, False, True, True, True, SimpleNamespace(pipe_blocks=8), 8,
            id="row-sharded-roce-prefill-overlap-pipe8",
        ),
        pytest.param(
            "prefill", False, False, True, True, True, SimpleNamespace(_pipe_blocks=8), 8,
            id="row-sharded-roce-prefill-overlap-private-pipe8",
        ),
        pytest.param(
            "prefill", False, False, True, True, True, None, 4,
            id="row-sharded-roce-prefill-overlap-default",
        ),
        pytest.param(
            "prefill", False, False, True, True, False, SimpleNamespace(pipe_blocks=4), 0,
            id="row-sharded-roce-prefill-no-overlap",
        ),
        pytest.param("prefill", False, False, False, False, False, None, 0, id="ordinary-prefill"),
        pytest.param("decode", False, False, False, False, False, None, 0, id="decode"),
        pytest.param("verify", False, False, False, False, False, None, 0, id="verify"),
        pytest.param("draft", False, False, False, False, False, None, 0, id="draft"),
    ],
)
def test_layer_declares_moe_sm_reservation(
    monkeypatch, mode, pipelined_ffn, row_shard_dma, row_shard_roce,
    is_roce, overlap, runtime, expected_reserve,
):
    rows = 1024 if (pipelined_ffn or row_shard_roce) else 8
    capacities, weights, text, scratch, metadata = _setup_prepared_layer_sm_reservation_harness(
        monkeypatch, rows=rows, world_size=4, is_roce_fn=lambda rt: rt is not None and is_roce,
    )
    if row_shard_dma:
        shard_size = rows // 8
        shard_rows = (
            torch.empty(shard_size, dtype=torch.int64, device="meta"),
            torch.empty(shard_size, dtype=torch.int64, device="meta"),
            torch.empty(1, dtype=torch.int32, device="meta"),
            torch.empty(1, dtype=torch.int32, device="meta"),
        )
    elif row_shard_roce:
        shard_size = rows // 4
        shard_rows = (
            torch.empty(shard_size, dtype=torch.int64, device="meta"),
            torch.empty(1, dtype=torch.int32, device="meta"),
        )
    else:
        shard_rows = None
    decoder.PreparedLayer(
        3, weights, None, scratch, metadata, SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=4), mode=mode, runtime=runtime, coordinator=None, session=object(),
        name="layer", workspace=SimpleNamespace(overlap=overlap), carry=False, defer_post=True,
        pipelined_ffn=pipelined_ffn, pipelined_attn="full" if row_shard_dma else None,
        row_shard_dma=row_shard_dma, row_shard_roce=row_shard_roce, shard_rows=shard_rows,
    )

    assert [(capacity.max_tokens, capacity.reserve_sms) for capacity in capacities] == [
        (rows // 2 if pipelined_ffn else rows, expected_reserve),
    ]


@pytest.mark.parametrize(
    ("runtime", "expected"),
    [
        (None, 4),
        (SimpleNamespace(), 4),
        (SimpleNamespace(pipe_blocks=None), 4),
        (SimpleNamespace(_pipe_blocks=None), 4),
        (SimpleNamespace(pipe_blocks=4), 4),
        (SimpleNamespace(pipe_blocks=8), 8),
        (SimpleNamespace(_pipe_blocks=8), 8),
    ],
)
def test_roce_reserve_sms_valid(runtime, expected):
    assert _roce_reserve_sms(runtime) == expected


@pytest.mark.parametrize(
    "runtime",
    [
        SimpleNamespace(pipe_blocks=0),
        SimpleNamespace(pipe_blocks=-4),
        SimpleNamespace(pipe_blocks=False),
        SimpleNamespace(pipe_blocks=True),
        SimpleNamespace(pipe_blocks="4"),
        SimpleNamespace(pipe_blocks=4.0),
        SimpleNamespace(_pipe_blocks=0),
        SimpleNamespace(_pipe_blocks=False),
    ],
)
def test_roce_reserve_sms_rejects_invalid_pipe_blocks(runtime):
    with pytest.raises(ValueError, match="pipe_blocks"):
        _roce_reserve_sms(runtime)


def test_row_shard_roce_non_overlapping_layer_keeps_zero_reserve_sms_with_active_arena_parallel(
    monkeypatch,
):
    from ignition.preparation.scratch import ScratchArena

    rows = 1024
    capacities, weights, text, scratch, metadata = _setup_prepared_layer_sm_reservation_harness(
        monkeypatch, rows=rows, world_size=4, is_roce_fn=lambda rt: True,
    )
    shard_rows = (
        torch.empty(rows // 4, dtype=torch.int64, device="meta"),
        torch.empty(1, dtype=torch.int32, device="meta"),
    )
    runtime = SimpleNamespace(pipe_blocks=4)

    # Prior layer registered a parallel overlap on the shared arena (e.g., router vs ffn_vals).
    arena = ScratchArena("cpu")
    arena.register_parallel(SimpleNamespace(name="prev_gather"), SimpleNamespace(name="prev_router"), reserve_sms=4)
    assert arena.reserve_sms_floor == 4

    layer_non_overlap = decoder.PreparedLayer(
        20, weights, None, scratch, metadata, SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=4), mode="prefill", runtime=runtime, coordinator=None,
        session=object(), name="layer20", workspace=arena, carry=False, defer_post=True,
        row_shard_roce=True, shard_rows=shard_rows, ffn_overlaps_roce=False,
    )
    assert capacities[-1].reserve_sms == 0
    # Registering a concurrent collective against this layer's experts still fails closed.
    with pytest.raises(ValueError, match="requires at least 4 reserved SMs"):
        arena.register_parallel(SimpleNamespace(name="engram_gather"), layer_non_overlap.experts.plan, reserve_sms=4)

    layer_overlap = decoder.PreparedLayer(
        13, weights, None, scratch, metadata, SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=4), mode="prefill", runtime=runtime, coordinator=None,
        session=object(), name="layer13", workspace=arena, carry=False, defer_post=True,
        row_shard_roce=True, shard_rows=shard_rows, ffn_overlaps_roce=True,
    )
    assert capacities[-1].reserve_sms == 4
    arena.register_parallel(SimpleNamespace(name="engram_gather"), layer_overlap.experts.plan, reserve_sms=4)

    # An explicit arena-wide min_reserve_sms floor still dominates exact_reserve_sms=True.
    arena_floor = ScratchArena("cpu", min_reserve_sms=6)
    decoder.PreparedLayer(
        21, weights, None, scratch, metadata, SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=4), mode="prefill", runtime=runtime, coordinator=None,
        session=object(), name="layer21", workspace=arena_floor, carry=False, defer_post=True,
        row_shard_roce=True, shard_rows=shard_rows, ffn_overlaps_roce=False,
    )
    assert capacities[-1].reserve_sms == 6


@pytest.mark.parametrize("mode", ["decode", "verify", "draft"])
def test_decode_layer_keeps_zero_reserve_sms_with_active_arena_parallel(monkeypatch, mode):
    """Non-pipelined decode/verify/draft layers must not inherit unrelated arena overlap SM reservations."""
    from ignition.preparation.scratch import ScratchArena

    rows = 8
    capacities, weights, text, scratch, metadata = _setup_prepared_layer_sm_reservation_harness(
        monkeypatch, rows=rows, world_size=2, is_roce_fn=lambda rt: True,
    )

    # An unrelated attention gather registered reserve_sms=4 on the shared decode arena.
    arena = ScratchArena("cpu", overlap=True)
    arena.register_parallel(SimpleNamespace(name="gates_gather"), SimpleNamespace(name="project_values"), reserve_sms=4)
    assert arena.reserve_sms_floor == 4

    for requested in (None, 0):
        layer = decoder.PreparedLayer(
            0, weights, None, scratch, metadata, SimpleNamespace(config=SimpleNamespace(text=text)), None,
            shard=SimpleNamespace(world_size=2), mode=mode, runtime=None, coordinator=None,
            session=object(), name=f"layer0_{mode}_{requested}", workspace=arena, carry=False, defer_post=True,
            reserve_sms=requested,
        )
        assert capacities[-1].reserve_sms == 0
        # Non-collective concurrent shared expert overlap (reserve_sms=0) remains allowed.
        arena.register_parallel(layer.experts.plan, SimpleNamespace(name="shared_proj"))
        # Registering a collective overlap requiring reserved SMs against decode experts still fails closed.
        with pytest.raises(ValueError, match="requires at least 4 reserved SMs"):
            arena.register_parallel(SimpleNamespace(name="roce_collective"), layer.experts.plan, reserve_sms=4)

    # Explicit caller reserve_sms is still honored when provided.
    decoder.PreparedLayer(
        1, weights, None, scratch, metadata, SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=2), mode=mode, runtime=None, coordinator=None,
        session=object(), name=f"layer1_{mode}_explicit", workspace=arena, carry=False, defer_post=True,
        reserve_sms=2,
    )
    assert capacities[-1].reserve_sms == 2

    # Explicit arena-wide min_reserve_sms still dominates exact_reserve_sms=True.
    arena_floor = ScratchArena("cpu", overlap=True, min_reserve_sms=6)
    decoder.PreparedLayer(
        2, weights, None, scratch, metadata, SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=2), mode=mode, runtime=None, coordinator=None,
        session=object(), name=f"layer2_{mode}_floor", workspace=arena_floor, carry=False, defer_post=True,
    )
    assert capacities[-1].reserve_sms == 6

    # Scoped ScratchArena reservations do not leak unrelated parallel edges into
    # non-pipelined prefill when reserve_sms=None/0, while explicit reserve_sms=4
    # (passed by PreparedDecoder for packed Engram block-0 prefetch) is honored and
    # registering an unreserved prefill expert plan in a parallel edge still fails closed.
    prefill_layer = decoder.PreparedLayer(
        3, weights, None, scratch, metadata, SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=2), mode="prefill", runtime=None, coordinator=None,
        session=object(), name="layer3_prefill_scoped", workspace=arena, carry=False, defer_post=True,
    )
    assert capacities[-1].reserve_sms == 0
    with pytest.raises(ValueError, match="requires at least 4 reserved SMs"):
        arena.register_parallel(SimpleNamespace(name="engram_blk0"), prefill_layer.experts.plan, reserve_sms=4)

    prefill_overlapped = decoder.PreparedLayer(
        4, weights, None, scratch, metadata, SimpleNamespace(config=SimpleNamespace(text=text)), None,
        shard=SimpleNamespace(world_size=2), mode="prefill", runtime=None, coordinator=None,
        session=object(), name="layer4_prefill_explicit", workspace=arena, carry=False, defer_post=True,
        reserve_sms=4,
    )
    assert capacities[-1].reserve_sms == 4
    arena.register_parallel(SimpleNamespace(name="engram_blk0"), prefill_overlapped.experts.plan, reserve_sms=4)


@pytest.mark.parametrize(
    ("mode", "is_roce", "engram_rt", "prev_experts_reserve", "expect_registered", "expected_reserve"),
    [
        pytest.param("prefill", False, SimpleNamespace(), 2, True, 2, id="prefill-dma-passes-reserve-2"),
        pytest.param("prefill", True, SimpleNamespace(pipe_blocks=4), 4, True, 4, id="prefill-roce-passes-reserve-4"),
        pytest.param("prefill", False, SimpleNamespace(), 0, True, 2, id="prefill-fails-closed-on-zero-reserve"),
        pytest.param("decode", False, SimpleNamespace(), 0, False, 0, id="decode-skips-packed-engram-blk0"),
        pytest.param("verify", False, SimpleNamespace(), 0, False, 0, id="verify-skips-packed-engram-blk0"),
    ],
)
def test_packed_engram_blk0_prefetch_requires_prefill_and_passes_reserve_sms(
    monkeypatch, mode, is_roce, engram_rt, prev_experts_reserve, expect_registered, expected_reserve,
):
    """packed_engram_blk0_prefetches only registers in mode=='prefill' and forwards collective reserve_sms."""
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy, PrefillSchedulePolicy
    from ignition.preparation.scratch import ScratchArena

    rows = 16
    arena = ScratchArena("cpu", overlap=True)
    registered_calls: list[tuple[object, object, int]] = []
    real_register_parallel = arena.register_parallel

    def _spy_register_parallel(a, b, *, reserve_sms=0):
        registered_calls.append((a, b, reserve_sms))
        return real_register_parallel(a, b, reserve_sms=reserve_sms)

    monkeypatch.setattr(arena, "register_parallel", _spy_register_parallel)
    monkeypatch.setattr(collectives, "_roce", lambda rt: rt is not None and is_roce)
    monkeypatch.setattr(decoder, "PreparedTableRequests", lambda *a, **kw: SimpleNamespace(supports_split_publish=False))
    monkeypatch.setattr(decoder, "PreparedEmbedding", lambda *a, **kw: SimpleNamespace(functional=lambda **fkw: SimpleNamespace()))
    monkeypatch.setattr(decoder, "Rotary", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(decoder, "AttentionIndices", lambda *a, **kw: SimpleNamespace(functional=lambda: None))
    monkeypatch.setattr(
        decoder,
        "PreparedRingCommit",
        lambda *a, **kw: SimpleNamespace(staging=torch.empty((2, 1, 1), dtype=torch.uint8), functional=lambda: None),
    )
    monkeypatch.setattr(decoder.PreparedDecoder, "_prepare_head", lambda self, **kw: None)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(decoder, "configure_engram_side", lambda *a, **kw: None)
    monkeypatch.setattr(decoder, "_link_fused_mhc_layers", lambda *a, **kw: None)
    monkeypatch.setattr(decoder, "mma_pad_layouts", lambda *a, **kw: ())
    monkeypatch.setattr(decoder, "persistent_mma_pads", lambda *a, **kw: ())

    experts_plan = SimpleNamespace(name="layer0.experts")
    shared_up_plan = SimpleNamespace(name="layer0.shared.up")
    shared_down_plan = SimpleNamespace(name="layer0.shared.down")
    router_plan = SimpleNamespace(name="layer0.router")
    router_q_plan = SimpleNamespace(name="layer0.router.q")
    engram_blk0_plan = SimpleNamespace(name="layer1.engram.blk0_gather")
    layer1_engram = SimpleNamespace(
        has_packed_stream_block_projection=True,
        cr_proj_block_packed=object(),
        proj_block_packed_gather=SimpleNamespace(plan=engram_blk0_plan, runtime=engram_rt),
        reduce=None,
        chunked=False,
    )

    def _fake_prepared_layer(index, *args, **kwargs):
        if index == 0:
            arena.register_cooperative_plan(experts_plan, reserve_sms=prev_experts_reserve)
            return SimpleNamespace(
                row_shard_dma=False,
                pipelined_ffn=False,
                pipelined_attn=None,
                boundary=None,
                engram=None,
                attention=SimpleNamespace(plans=lambda: ()),
                experts=SimpleNamespace(plan=experts_plan),
                shared=SimpleNamespace(plans=lambda: (shared_up_plan, shared_down_plan)),
                router_projection=SimpleNamespace(plan=router_plan, quantizer_plan=router_q_plan),
            )
        return SimpleNamespace(
            row_shard_dma=False,
            pipelined_ffn=False,
            pipelined_attn=None,
            boundary=None,
            engram=layer1_engram,
            attention=SimpleNamespace(plans=lambda: ()),
            experts=SimpleNamespace(plan=SimpleNamespace(name="layer1.experts")),
            shared=None,
            router_projection=None,
        )

    monkeypatch.setattr(decoder, "PreparedLayer", _fake_prepared_layer)

    weights = SimpleNamespace(
        config=SimpleNamespace(
            decoder_start=None,
            sources=(),
            draft=None,
            text=dict(compress_ratios=[0, 0], vocab_size=128, rms_norm_eps=1e-6),
        ),
        shard=SimpleNamespace(world_size=2),
        layers=(
            SimpleNamespace(engram=None, attention={}, experts=None),
            SimpleNamespace(engram=SimpleNamespace(), attention={}, experts=None),
        ),
        draft=None,
        embedding=torch.empty((128, 5120), dtype=torch.bfloat16, device="meta"),
        norm=torch.empty((5120,), dtype=torch.bfloat16, device="meta"),
        head=torch.empty((64, 5120), dtype=torch.bfloat16, device="meta"),
        replicated_attention=None,
    )
    scratch = decoder.Scratch.allocate(rows, 64, 2, "meta")
    metadata = SimpleNamespace(
        starts=torch.tensor([0, 8], dtype=torch.int32),
        positions=torch.arange(rows, dtype=torch.int32),
        token_ids=torch.zeros(rows, dtype=torch.int64),
        state_rows=torch.zeros(2, dtype=torch.int32),
        live_counts=torch.tensor([rows, rows], dtype=torch.int32),
        max_query_tokens=8,
    )
    pool = SimpleNamespace(
        reserved_backing=torch.empty(0, dtype=torch.uint8),
        layout=SimpleNamespace(region=lambda name: SimpleNamespace(offset=0)),
    )
    policy = DeepSeek41TP3Policy(world_size=2, prefill_chunk_size=rows, row_shard_prefill=False, row_shard_attention=False, prefill=PrefillSchedulePolicy(packed_stream_engram_wg=True))

    def _build():
        return decoder.PreparedDecoder(
            weights,
            None,
            scratch,
            metadata,
            pool,
            mode=mode,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=object(),
            name="dec",
            workspace=arena,
            policy=policy,
        )

    if expect_registered and prev_experts_reserve < expected_reserve:
        with pytest.raises(ValueError, match=f"requires at least {expected_reserve} reserved SMs"):
            _build()
        return

    dec = _build()
    if expect_registered:
        assert dec.packed_engram_blk0_prefetches == {0: (1, layer1_engram)}
        assert arena.reserve_sms_floor == expected_reserve
        assert registered_calls == [
            (engram_blk0_plan, experts_plan, expected_reserve),
            (engram_blk0_plan, shared_up_plan, expected_reserve),
            (engram_blk0_plan, shared_down_plan, expected_reserve),
            (engram_blk0_plan, router_plan, expected_reserve),
            (engram_blk0_plan, router_q_plan, expected_reserve),
        ]
    else:
        assert dec.packed_engram_blk0_prefetches == {}
        assert arena.reserve_sms_floor == 0
        assert registered_calls == []


@pytest.mark.parametrize("use_engram_gather_runtime", [False, True], ids=["layer-dma", "engram-gather-dma"])
def test_packed_engram_blk0_predecessor_reserves_sms_on_fresh_arena(monkeypatch, use_engram_gather_runtime):
    """Standalone packed-prefill PreparedDecoder explicitly reserves SMs on Layer 0 before Layer 1 Engram."""
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy, PrefillSchedulePolicy
    from ignition.preparation.scratch import ScratchArena

    rows = 16
    arena = ScratchArena("cpu", overlap=True)
    assert arena.reserve_sms_floor == 0

    dma_rt = SimpleNamespace(kind="dma")
    non_dma_rt = SimpleNamespace(kind="non_dma")
    layer_rt = non_dma_rt if use_engram_gather_runtime else dma_rt
    gather_rt = dma_rt if use_engram_gather_runtime else None

    monkeypatch.setattr(decoder, "_is_dma_runtime", lambda rt: rt is dma_rt)
    monkeypatch.setattr(collectives, "_roce", lambda rt: False)
    monkeypatch.setattr(collectives, "_sm_p2p_all_gather", lambda rt: False)
    monkeypatch.setattr(decoder, "PreparedTableRequests", lambda *a, **kw: SimpleNamespace(supports_split_publish=False))
    monkeypatch.setattr(decoder, "PreparedEmbedding", lambda *a, **kw: SimpleNamespace(functional=lambda **fkw: SimpleNamespace()))
    monkeypatch.setattr(decoder, "Rotary", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(decoder, "AttentionIndices", lambda *a, **kw: SimpleNamespace(functional=lambda: None))
    monkeypatch.setattr(
        decoder,
        "PreparedRingCommit",
        lambda *a, **kw: SimpleNamespace(staging=torch.empty((3, 1, 1), dtype=torch.uint8), functional=lambda: None),
    )
    monkeypatch.setattr(decoder.PreparedDecoder, "_prepare_head", lambda self, **kw: None)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(decoder, "configure_engram_side", lambda *a, **kw: None)
    monkeypatch.setattr(decoder, "_link_fused_mhc_layers", lambda *a, **kw: None)
    monkeypatch.setattr(decoder, "mma_pad_layouts", lambda *a, **kw: ())
    monkeypatch.setattr(decoder, "persistent_mma_pads", lambda *a, **kw: ())

    experts0_plan = SimpleNamespace(name="layer0.experts")
    shared0_plan = SimpleNamespace(name="layer0.shared")
    router0_plan = SimpleNamespace(name="layer0.router")
    engram_blk0_plan = SimpleNamespace(name="layer1.engram.blk0_gather")
    layer1_engram = SimpleNamespace(
        has_packed_stream_block_projection=True,
        cr_proj_block_packed=object(),
        proj_block_packed_gather=SimpleNamespace(plan=engram_blk0_plan, runtime=dma_rt),
        reduce=None,
        chunked=False,
    )
    received_reserve_sms: dict[int, int] = {}

    def _fake_prepared_layer(index, *args, **kwargs):
        reserve = kwargs["reserve_sms"]
        received_reserve_sms[index] = reserve
        exp_plan = experts0_plan if index == 0 else SimpleNamespace(name=f"layer{index}.experts")
        arena.register_cooperative_plan(exp_plan, reserve_sms=reserve)
        return SimpleNamespace(
            row_shard_dma=False,
            pipelined_ffn=False,
            pipelined_attn=None,
            boundary=None,
            engram=layer1_engram if index == 1 else None,
            attention=SimpleNamespace(plans=lambda: ()),
            experts=SimpleNamespace(plan=exp_plan),
            shared=SimpleNamespace(plans=lambda: (shared0_plan,)) if index == 0 else None,
            router_projection=SimpleNamespace(plan=router0_plan, quantizer_plan=None) if index == 0 else None,
        )

    monkeypatch.setattr(decoder, "PreparedLayer", _fake_prepared_layer)

    weights = SimpleNamespace(
        config=SimpleNamespace(
            decoder_start=None,
            sources=(),
            draft=None,
            text=dict(compress_ratios=[0, 0, 0], vocab_size=128, rms_norm_eps=1e-6),
        ),
        shard=SimpleNamespace(world_size=3),
        layers=(
            SimpleNamespace(engram=None, attention={}, experts=None),
            SimpleNamespace(engram=SimpleNamespace(), attention={}, experts=None),
            SimpleNamespace(engram=None, attention={}, experts=None),
        ),
        draft=None,
        embedding=torch.empty((128, 5120), dtype=torch.bfloat16, device="meta"),
        norm=torch.empty((5120,), dtype=torch.bfloat16, device="meta"),
        head=torch.empty((64, 5120), dtype=torch.bfloat16, device="meta"),
        replicated_attention=None,
    )
    scratch = decoder.Scratch.allocate(rows, 64, 2, "meta")
    metadata = SimpleNamespace(
        starts=torch.tensor([0, 8], dtype=torch.int32),
        positions=torch.arange(rows, dtype=torch.int32),
        token_ids=torch.zeros(rows, dtype=torch.int64),
        state_rows=torch.zeros(2, dtype=torch.int32),
        live_counts=torch.tensor([rows, rows], dtype=torch.int32),
        max_query_tokens=8,
    )
    pool = SimpleNamespace(
        reserved_backing=torch.empty(0, dtype=torch.uint8),
        layout=SimpleNamespace(region=lambda name: SimpleNamespace(offset=0)),
    )
    policy = DeepSeek41TP3Policy(
        world_size=3,
        prefill_chunk_size=rows,
        row_shard_prefill=False,
        row_shard_attention=False,
        prefill=PrefillSchedulePolicy(packed_stream_engram_wg=True),
    )

    dec = decoder.PreparedDecoder(
        weights,
        None,
        scratch,
        metadata,
        pool,
        mode="prefill",
        runtime=layer_rt,
        engram_gather_runtime=gather_rt,
        vocabulary_runtime=None,
        coordinator=None,
        session=object(),
        name="dec_packed_fresh",
        workspace=arena,
        policy=policy,
    )
    assert received_reserve_sms == {0: 2, 1: 0, 2: 0}
    assert dec.packed_engram_blk0_prefetches == {0: (1, layer1_engram)}
    assert arena.reserve_sms_floor == 2

    # Decode mode must stay at reserve_sms=0 on every layer even with the same DMA runtimes.
    decode_arena = ScratchArena("cpu", overlap=True)
    received_reserve_sms.clear()
    arena_ref = arena
    arena = decode_arena
    dec_decode = decoder.PreparedDecoder(
        weights,
        None,
        scratch,
        metadata,
        pool,
        mode="decode",
        runtime=layer_rt,
        engram_gather_runtime=gather_rt,
        vocabulary_runtime=None,
        coordinator=None,
        session=object(),
        name="dec_decode_fresh",
        workspace=decode_arena,
        policy=policy,
    )
    assert received_reserve_sms == {0: 0, 1: 0, 2: 0}
    assert dec_decode.packed_engram_blk0_prefetches == {}
    assert decode_arena.reserve_sms_floor == 0
    assert arena_ref is not decode_arena


def test_row_shard_roce_engram_overlap_targets_selects_only_overlapping_layers(monkeypatch):
    monkeypatch.setattr(decoder, "_is_dma_runtime", lambda rt: False)
    monkeypatch.setattr(decoder, "row_shard_surfaces", lambda rt: True)

    layers = [
        SimpleNamespace(engram={"projection_full": object()} if i in (1, 14) else None)
        for i in range(40)
    ]
    # pipe_bytes = 16 MiB, world = 2 -> row_bytes = 12288, max_rows = 1365.
    rt_16m = SimpleNamespace(pipe_bytes=16 * 1024 * 1024)
    # 4096 tokens -> 4 chunks: layer 1 has only 1 candidate ([0], 4 > 2*1 -> not overlapped);
    # layer 14 has 12 candidates ([2..13]) -> last 4 layers [10, 11, 12, 13].
    targets_4k = decoder._row_shard_roce_engram_overlap_targets(
        layers, decoder_start=40, encoder_tokens=4096, world=2,
        can_overlap=True, layer_runtime_fn=lambda _: rt_16m,
    )
    assert targets_4k == {10, 11, 12, 13}

    # 1024 tokens -> 1 chunk: layer 1 overlaps [0], layer 14 overlaps [13].
    targets_1k = decoder._row_shard_roce_engram_overlap_targets(
        layers, decoder_start=40, encoder_tokens=1024, world=2,
        can_overlap=True, layer_runtime_fn=lambda _: rt_16m,
    )
    assert targets_1k == {0, 13}

    # <512 tokens disables Engram all-gather overlap completely.
    assert decoder._row_shard_roce_engram_overlap_targets(
        layers, decoder_start=40, encoder_tokens=256, world=2,
        can_overlap=True, layer_runtime_fn=lambda _: rt_16m,
    ) == set()

    # Stub runtime without pipe_bytes falls back conservatively to all candidate pre-engram layers.
    targets_stub = decoder._row_shard_roce_engram_overlap_targets(
        layers, decoder_start=40, encoder_tokens=4096, world=2,
        can_overlap=True, layer_runtime_fn=lambda _: SimpleNamespace(),
    )
    assert targets_stub == ({0} | set(range(2, 14)))


def test_resolve_moe_reserve_sms_edge_cases():
    from ignition.preparation.scratch import ScratchArena

    # allow_none=False rejects None (SM103 / tiered_moe contract); allow_none=True coerces None -> 0.
    arena = ScratchArena("cpu")
    with pytest.raises(ValueError, match="non-negative integer"):
        moe.resolve_moe_reserve_sms(arena, None)
    assert moe.resolve_moe_reserve_sms(arena, None, allow_none=True) == 0

    # overlap=False returns caller reserve_sms without inheriting min_reserve_sms.
    no_overlap = ScratchArena("cpu", overlap=False, min_reserve_sms=6)
    assert moe.resolve_moe_reserve_sms(no_overlap, 0, exact_reserve_sms=False) == 0
    assert moe.resolve_moe_reserve_sms(no_overlap, 6, exact_reserve_sms=False) == 6
    assert moe.resolve_moe_reserve_sms(no_overlap, 0, exact_reserve_sms=True) == 0
    assert moe.resolve_moe_reserve_sms(no_overlap, 6, exact_reserve_sms=True) == 6

    # Unrelated parallel edges on an overlap arena do not leak into serial MoE calls,
    # while per-plan edges apply when plan is supplied and exact_reserve_sms=False.
    scoped = ScratchArena("cpu", overlap=True)
    gather_plan = SimpleNamespace(name="attn_gather")
    attn_plan = SimpleNamespace(name="attn_proj")
    serial_moe_plan = SimpleNamespace(name="serial_decode_moe")
    scoped.register_parallel(gather_plan, attn_plan, reserve_sms=4)
    assert scoped.reserve_sms_floor == 4
    assert moe.resolve_moe_reserve_sms(scoped, 0) == 0
    assert moe.resolve_moe_reserve_sms(scoped, 0, plan=serial_moe_plan) == 0
    assert moe.resolve_moe_reserve_sms(scoped, 0, plan=gather_plan) == 4
    assert moe.resolve_moe_reserve_sms(scoped, 0, plan=gather_plan, exact_reserve_sms=True) == 0
    scoped.register_cooperative_plan(serial_moe_plan, reserve_sms=0)
    with pytest.raises(ValueError, match="requires at least 4 reserved SMs"):
        scoped.register_parallel(SimpleNamespace(name="roce_gather"), serial_moe_plan, reserve_sms=4)

    # Explicit arena-wide min_reserve_sms still dominates both default and exact calls.
    floored = ScratchArena("cpu", overlap=True, min_reserve_sms=6)
    assert moe.resolve_moe_reserve_sms(floored, 0) == 6
    assert moe.resolve_moe_reserve_sms(floored, 8) == 8
    assert moe.resolve_moe_reserve_sms(floored, 0, exact_reserve_sms=True) == 6

    # Dual-probe prefers public min_reserve_sms before private _min_reserve_sms.
    class PublicFloorArena(ScratchArena):
        @property
        def min_reserve_sms(self):
            return 8

    pub_arena = PublicFloorArena("cpu", min_reserve_sms=2)
    assert moe.resolve_moe_reserve_sms(pub_arena, 0) == 8
    assert moe.resolve_moe_reserve_sms(pub_arena, 0, exact_reserve_sms=True) == 8

    # Missing both attributes fails closed with AttributeError rather than silently dropping floor.
    broken = ScratchArena.__new__(ScratchArena)
    broken.overlap = True
    with pytest.raises(AttributeError, match="min_reserve_sms"):
        moe.resolve_moe_reserve_sms(broken, 0)
    with pytest.raises(AttributeError, match="min_reserve_sms"):
        moe.resolve_moe_reserve_sms(broken, 0, exact_reserve_sms=True)


def test_prepared_decoder_row_shard_roce_engram_overlap_parity(monkeypatch):
    """Real PreparedDecoder wiring matches predicted overlap targets and fails before mutating workspace on mismatch."""
    from dataclasses import dataclass
    from hyperflare_recipes.components import collectives as recipe_collectives
    from hyperflare_recipes.components.paged_batch import Metadata
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.components.parallel import TensorParallelShard

    class _FakeRoceRuntime:
        def __init__(self, world_size: int = 2, pipe_bytes: int = 44 << 20):
            self.world_size = world_size
            self.pipe_bytes = pipe_bytes
            self.max_size = 1 << 20

        def should_reduce_scatter(self, tensor):
            return tensor.numel() * tensor.element_size() <= self.pipe_bytes and tensor.shape[0] % self.world_size == 0

        def should_gather_shards(self, tensor):
            return tensor.numel() * tensor.element_size() * self.world_size <= self.pipe_bytes

        def should_allreduce(self, tensor):
            return True

    def _run_prepared_decoder(*, engram_chunks_override=None, target_log=None):
        monkeypatch.setattr(recipe_collectives, "_roce", lambda rt: isinstance(rt, _FakeRoceRuntime))
        monkeypatch.setattr(
            recipe_collectives,
            "row_shard_surfaces",
            lambda rt: isinstance(rt, _FakeRoceRuntime),
        )
        monkeypatch.setattr(decoder, "row_shard_surfaces", lambda rt: isinstance(rt, _FakeRoceRuntime))
        monkeypatch.setattr(decoder, "_is_dma_runtime", lambda rt: False)
        monkeypatch.setattr(decoder, "_min_roce_overlap_tokens", lambda dev: 8192)

        recorded_reserve = {}
        recorded_flags = {}
        concurrent_targets = target_log if target_log is not None else []

        class FakeTableRequests:
            def __init__(self, *args, **kwargs):
                pass

            def functional(self, *args, **kwargs):
                return self

        class FakeEmbedding:
            def __init__(self, *args, **kwargs):
                pass

            def functional(self, *args, **kwargs):
                return self

        class FakeIndices:
            def __init__(self, *args, **kwargs):
                self.angles = {}

            def functional(self):
                return self

        class FakeLayer:
            def __init__(self, index, layer_weights, *args, workspace=None, row_shard_roce=False, ffn_overlaps_roce=None, **kwargs):
                self.index = index
                self.has_image_mask = False
                self.pipelined_ffn = kwargs["pipelined_ffn"]
                self.row_shard_dma = kwargs["row_shard_dma"]
                self.row_shard_roce = row_shard_roce
                self.row_shard_attn = kwargs["row_shard_attn"]
                self.replicated_attention = kwargs.get("replicated_attention")
                self.shard_rows = kwargs["shard_rows"]
                self.boundary = kwargs["boundary"]
                self.attention = SimpleNamespace(selectors=[object()], plans=lambda: ())
                self.post = None if kwargs["defer_post"] else object()
                self.cr_mlp_1 = None
                self.attention_hc = SimpleNamespace(plan=None)
                self.ffn_compute_plans = (SimpleNamespace(name=f"layer{index}.experts", target_layer=index),)
                overlaps = bool(workspace.overlap) if ffn_overlaps_roce is None else bool(ffn_overlaps_roce)
                recorded_flags[index] = overlaps
                reserve = 4 if (workspace.overlap and overlaps) else 0
                resolved = moe.resolve_moe_reserve_sms(workspace, reserve, exact_reserve_sms=not overlaps)
                workspace.register_cooperative_plan(self.ffn_compute_plans[0], reserve_sms=resolved)
                recorded_reserve[index] = resolved
                self.engram = None
                if layer_weights.engram is not None and row_shard_roce:
                    n_chunks = 2 if engram_chunks_override is None else engram_chunks_override(index)
                    parts = [
                        SimpleNamespace(
                            plan=SimpleNamespace(name=f"layer{index}.engram.part{k}"),
                            output=None,
                            runtime=_FakeRoceRuntime(),
                            functional=lambda **kw: None,
                        )
                        for k in range(n_chunks)
                    ]
                    step = 4096 // n_chunks
                    bounds = [(k * step, (k + 1) * step) for k in range(n_chunks)]
                    self.engram = SimpleNamespace(
                        use_all_gather=True,
                        gather_parts=parts,
                        gather_bounds=bounds,
                        row_shard=True,
                        use_all_to_all=False,
                        finalize_reductions=lambda *a, **kw: None,
                    )

        class FakeBoundary:
            def __init__(self, *args, **kwargs):
                pass

        def fake_make_concurrent(cls, part, *, workspace, session, parallel_plans, copy_input=False):
            for plan in parallel_plans:
                concurrent_targets.append(getattr(plan, "target_layer", None))
                workspace.register_parallel(part.plan, plan, reserve_sms=4)
            return SimpleNamespace(reduce=part, functional=lambda **kw: SimpleNamespace(reduce=part))

        monkeypatch.setattr(decoder, "PreparedTableRequests", FakeTableRequests)
        monkeypatch.setattr(decoder, "PreparedEmbedding", FakeEmbedding)
        monkeypatch.setattr(decoder, "Rotary", lambda *a, **kw: None)
        monkeypatch.setattr(decoder, "AttentionIndices", FakeIndices)
        monkeypatch.setattr(decoder, "PreparedLayer", FakeLayer)
        monkeypatch.setattr(decoder, "PreparedDecoderBoundary", FakeBoundary)
        monkeypatch.setattr(decoder, "register_finalizer", lambda *a, **kw: None)
        monkeypatch.setattr(decoder, "_make_concurrent", fake_make_concurrent)
        monkeypatch.setattr(
            decoder.PreparedDecoder,
            "_prepare_head",
            lambda self, *a, **kw: setattr(self, "head", lambda h, **k: torch.zeros((1, 16))),
        )

        @dataclass(frozen=True)
        class FakeLayerWeights:
            engram: object
            attention: dict

        layers = tuple(
            FakeLayerWeights(
                engram={"projection_full": object(), "projection": object()} if i in (1, 14) else None,
                attention={"compressor": object()} if i in (2, 8, 14, 20) else {},
            )
            for i in range(40)
        )
        weights = SimpleNamespace(
            config=SimpleNamespace(
                decoder_start=20,
                sources=(SimpleNamespace(layer=2), SimpleNamespace(layer=8), SimpleNamespace(layer=14), SimpleNamespace(layer=20)),
                text={"compress_ratios": [0, 0, *([2] * 18), *([1] * 20)], "rms_norm_eps": 1e-6},
                draft=SimpleNamespace(target_layers=(37, 38, 39)),
            ),
            draft=None,
            layers=layers,
            replicated_attention=None,
            shard=TensorParallelShard(0, 2),
            embedding=torch.zeros((16, 5120), dtype=torch.bfloat16),
            norm=torch.ones(5120, dtype=torch.bfloat16),
            head=torch.zeros((16, 5120), dtype=torch.bfloat16),
        )
        tokens = 4096
        scratch = SimpleNamespace(
            embedding=torch.zeros((tokens, 5120), dtype=torch.bfloat16),
            residual=torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16),
            attention=SimpleNamespace(
                output=torch.zeros((tokens, 5120), dtype=torch.bfloat16),
                window_values=torch.zeros((tokens, 512), dtype=torch.bfloat16),
            ),
            attention_output=torch.zeros((tokens, 5120), dtype=torch.bfloat16),
            attention_hc=SimpleNamespace(normalized=torch.zeros((tokens, 5120), dtype=torch.bfloat16)),
            hidden=torch.zeros((1, 5120), dtype=torch.bfloat16),
            local_logits=torch.zeros((1, 16), dtype=torch.float32),
            logits=torch.zeros((1, 16), dtype=torch.float32),
        )
        metadata = Metadata.allocate(tokens, 1, 34, "cpu")
        metadata.lengths.fill_(tokens)
        metadata.live_counts.copy_(torch.tensor([tokens, 1], dtype=torch.int32))
        arena = ScratchArena("cpu", overlap=True)
        rt = _FakeRoceRuntime(world_size=2, pipe_bytes=44 << 20)
        dec = decoder.PreparedDecoder(
            weights, None, scratch, metadata, None,
            mode="prefill", runtime=rt, vocabulary_runtime=None, coordinator=None,
            session=None, name="roce_parity_4096", workspace=arena,
            encoder_only=True, row_shard_prefill=True, row_shard_attention=False,
        )
        return dec, recorded_flags, recorded_reserve, concurrent_targets

    # Happy path: real PreparedDecoder places overlaps on layers {0, 12, 13} and reserves 0 SMs on all other encoder layers.
    dec, flags, reserves, targets = _run_prepared_decoder()
    assert dec.row_shard_roce is True
    assert set(dec.ffn_engram_overlaps) == {0, 12, 13}
    assert set(targets) == {0, 12, 13}
    for i in range(20):
        expected = i in {0, 12, 13}
        assert flags[i] is expected
        assert reserves[i] == (4 if expected else 0)

    # Guard path: if Engram layer 14 unexpectedly emits 3 chunks (targeting unpredicted layer 11 alongside 12 and 13),
    # PreparedDecoder raises RuntimeError BEFORE _make_concurrent mutates workspace/session for any chunk of layer 14.
    guard_targets = []
    def _run_guard():
        nonlocal guard_targets
        calls = []
        guard_targets = calls
        _run_prepared_decoder(engram_chunks_override=lambda idx: 3 if idx == 14 else 2, target_log=calls)
    with pytest.raises(RuntimeError, match="row_shard_roce Engram overlap placed on unpredicted layer 11"):
        _run_guard()
    assert guard_targets == [0, 0]


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA",
)
@torch.no_grad()
def test_exact_reserve_sms_zero_cuda_graph_replay():
    """PreparedRoutedExperts(exact_reserve_sms=True) captures and replays on CUDA without inheriting arena reserve_sms."""
    from b12x.moe import fused_moe as fm
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    E, H, I, K, M = 16, 512, 256, 2, 128
    torch.manual_seed(11)

    from b12x.moe._shared.kernels.reference import moe_reference_w4a8_mx

    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device)
    s13 = torch.full((E, 2 * I, H // 32), 124, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    s2 = torch.full((E, H, I // 32), 124, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    gs = torch.ones(E, dtype=torch.float32, device=device)
    w13_ref, w2_ref = w13.clone(), w2.clone()
    s13_ref, s2_ref = s13.clone(), s2.clone()

    plan = fm.plan_weights(
        source=fm.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=fm.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16),
        geometry=fm.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I),
    )
    experts = fm.prepare_weights(
        plan=plan,
        weights=fm.PackedWeights(
            w13=w13, w2=w2, w13_block_scales=s13, w2_block_scales=s2,
            w13_global_scales=gs, w2_global_scales=gs,
        ),
    )

    x = torch.randn((M, H), dtype=torch.bfloat16, device=device) * 0.25
    ids = torch.randint(0, E, (M, K), dtype=torch.int32, device=device)
    probs = torch.softmax(torch.randn((M, K), dtype=torch.float32, device=device), dim=-1)

    def _stub_plan(name: str):
        return SimpleNamespace(name=name, memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0))

    def _capture(reserve_sms: int, exact_reserve_sms: bool):
        arena = ScratchArena(device, overlap=True)
        arena.register_parallel(_stub_plan("prev_gather"), _stub_plan("prev_router"), reserve_sms=4)
        out = torch.empty((M, H), dtype=torch.bfloat16, device=device)
        session = RecordedPreparationSession(
            device=device,
            checkpoint="ds41-reserve-sms-cuda",
            workload_schema="unit-sm-reserve",
            numerical_policy="default",
            compile_workers=1,
        )
        session.__enter__()
        session.register_scratch(arena)
        op = moe.PreparedRoutedExperts(
            x, experts, ids, probs, out,
            session=session, name="experts", workspace=arena,
            reserve_sms=reserve_sms, exact_reserve_sms=exact_reserve_sms,
        )
        assert op.reserve_sms == reserve_sms
        session.tune(show_progress=False)
        arena.release_preparation()
        op()
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            op()
        torch.cuda.synchronize(device)
        return session, arena, graph, out

    s_base, a_base, g_base, out_base = _capture(4, False)
    s_exact, a_exact, g_exact, out_exact = _capture(0, True)
    try:
        for _ in range(3):
            x.normal_(0, 0.25)
            ids.random_(0, E)
            probs.copy_(torch.softmax(torch.randn((M, K), dtype=torch.float32, device=device), dim=-1))
            a_base.tensor.fill_(255)
            a_exact.tensor.fill_(255)
            alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            g_base.replay()
            g_exact.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before
            ref = moe_reference_w4a8_mx(
                x, w13_ref, s13_ref.view(torch.uint8), None, gs, w2_ref, s2_ref.view(torch.uint8), None, gs,
                ids, probs, E, H, I, activation="silu",
            )
            ref_rms = ref.square().mean().sqrt().item()
            assert ref_rms > 0.0
            base_err = (out_base.float() - ref).square().mean().sqrt().item() / ref_rms
            exact_err = (out_exact.float() - ref).square().mean().sqrt().item() / ref_rms
            assert base_err < 0.02, f"baseline vs reference drift: rel_rms={base_err}"
            assert exact_err < 0.02, f"exact_reserve_sms vs reference drift: rel_rms={exact_err}"
            # Both graphs use BF16 atomic reduction (1 ULP = 2^-7 = 0.0078125).
            pair_rms = (out_exact.float() - out_base.float()).square().mean().sqrt().item() / out_base.float().square().mean().sqrt().item()
            assert pair_rms < (1.0 / 128.0), f"CUDA graph replay parity drift: pair_rms={pair_rms}"
    finally:
        s_exact.__exit__(None, None, None)
        s_base.__exit__(None, None, None)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA",
)
@torch.no_grad()
def test_exact_reserve_sms_zero_cuda_graph_replay_with_concurrent_shared():
    """PreparedRoutedExperts(exact_reserve_sms=True) replays cleanly alongside ConcurrentSharedExpert on ds41-decode-shared."""
    from b12x.moe import fused_moe as fm
    from b12x.moe._shared.kernels.reference import moe_reference_w4a8_mx
    from hyperflare_recipes.components import side_streams
    from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
    from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
    from hyperflare_recipes.components.weights import MLPWeights
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    E, H, inter, K, M, S_I = 16, 512, 256, 2, 16, 256
    torch.manual_seed(29)

    w13 = torch.randint(0, 256, (E, 2 * inter, H // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (E, H, inter // 2), dtype=torch.uint8, device=device)
    s13 = torch.full((E, 2 * inter, H // 32), 124, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    s2 = torch.full((E, H, inter // 32), 124, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    gs = torch.ones(E, dtype=torch.float32, device=device)
    w13_ref, w2_ref = w13.clone(), w2.clone()
    s13_ref, s2_ref = s13.clone(), s2.clone()

    plan = fm.plan_weights(
        source=fm.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=fm.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16),
        geometry=fm.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=inter),
    )
    experts = fm.prepare_weights(
        plan=plan,
        weights=fm.PackedWeights(
            w13=w13, w2=w2, w13_block_scales=s13, w2_block_scales=s2,
            w13_global_scales=gs, w2_global_scales=gs,
        ),
    )

    sh_gate_up = (torch.randn((2 * S_I, H), dtype=torch.bfloat16, device=device) * (0.5 / (H ** 0.5))).contiguous()
    sh_down = (torch.randn((H, S_I), dtype=torch.bfloat16, device=device) * (0.5 / (S_I ** 0.5))).contiguous()
    sh_weights = MLPWeights(gate_up=sh_gate_up, down=sh_down)

    x = torch.randn((M, H), dtype=torch.bfloat16, device=device) * 0.25
    ids = torch.randint(0, E, (M, K), dtype=torch.int32, device=device)
    probs = torch.softmax(torch.randn((M, K), dtype=torch.float32, device=device), dim=-1)

    def _stub_plan(name: str):
        return SimpleNamespace(name=name, memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0))

    decode_shared_stream = side_streams.side_stream(device, "ds41-decode-shared", low_priority=True)

    def _capture(reserve_sms: int, exact_reserve_sms: bool):
        arena = ScratchArena(device, overlap=True)
        arena.register_parallel(_stub_plan("prev_gather"), _stub_plan("prev_router"), reserve_sms=4)
        out_routed = torch.empty((M, H), dtype=torch.bfloat16, device=device)
        sh_scratch = MLPScratch.allocate(M, H, S_I, device)
        session = RecordedPreparationSession(
            device=device,
            checkpoint="ds41-reserve-sms-concurrent-shared-cuda",
            workload_schema="unit-sm-reserve-concurrent-shared",
            numerical_policy="default",
            compile_workers=1,
        )
        session.__enter__()
        session.register_scratch(arena)
        op = moe.PreparedRoutedExperts(
            x, experts, ids, probs, out_routed,
            session=session, name="experts", workspace=arena,
            reserve_sms=reserve_sms, exact_reserve_sms=exact_reserve_sms,
        )
        assert op.reserve_sms == reserve_sms
        shared_mlp = PreparedMLP(
            x, sh_weights, sh_scratch.gate_up, sh_scratch.intermediate, sh_scratch.output,
            session=session, name="shared", workspace=arena,
            swiglu_limit=10.0, round_silu=False, activation_mode="auto",
        )
        concurrent_shared = ConcurrentSharedExpert(
            shared_mlp,
            parallel_plans=(op.plan,),
            session=session,
            workspace=arena,
            defer_launch=False,
            split_down=True,
            stream=decode_shared_stream,
        )
        session.tune(show_progress=False)
        arena.release_preparation()

        def _step():
            concurrent_shared.start(x)
            routed = op()
            shared = concurrent_shared.finish(x, routed)
            return routed, shared

        _step()
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_routed, g_shared = _step()
        torch.cuda.synchronize(device)
        return session, arena, graph, g_routed, g_shared, (op, shared_mlp, concurrent_shared, sh_scratch)

    s_base, a_base, g_base, routed_base, shared_base, _keep_base = _capture(4, False)
    s_exact, a_exact, g_exact, routed_exact, shared_exact, _keep_exact = _capture(0, True)
    try:
        for _ in range(3):
            x.normal_(0, 0.25)
            ids.random_(0, E)
            probs.copy_(torch.softmax(torch.randn((M, K), dtype=torch.float32, device=device), dim=-1))
            a_base.tensor.fill_(255)
            a_exact.tensor.fill_(255)
            routed_base.fill_(float("nan"))
            shared_base.fill_(float("nan"))
            routed_exact.fill_(float("nan"))
            shared_exact.fill_(float("nan"))
            alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            g_base.replay()
            g_exact.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before

            ref_routed = moe_reference_w4a8_mx(
                x, w13_ref, s13_ref.view(torch.uint8), None, gs, w2_ref, s2_ref.view(torch.uint8), None, gs,
                ids, probs, E, H, inter, activation="silu",
            )
            ref_rms = ref_routed.square().mean().sqrt().item()
            assert ref_rms > 0.0
            assert (routed_base.float() - ref_routed).square().mean().sqrt().item() / ref_rms < 0.02
            assert (routed_exact.float() - ref_routed).square().mean().sqrt().item() / ref_rms < 0.02
            pair_routed_rms = (
                (routed_exact.float() - routed_base.float()).square().mean().sqrt().item()
                / routed_base.float().square().mean().sqrt().item()
            )
            assert pair_routed_rms < (1.0 / 128.0), f"routed parity drift: {pair_routed_rms}"

            gu_ref = x.float() @ sh_gate_up.float().t()
            gate_ref, up_ref = gu_ref.chunk(2, dim=-1)
            mid_ref = (torch.nn.functional.silu(gate_ref) * up_ref).clamp(-10.0, 10.0)
            ref_shared = mid_ref @ sh_down.float().t()
            sh_rms = ref_shared.square().mean().sqrt().item()
            assert sh_rms > 0.0
            assert (shared_base.float() - ref_shared).square().mean().sqrt().item() / sh_rms < 0.02
            assert (shared_exact.float() - ref_shared).square().mean().sqrt().item() / sh_rms < 0.02
            assert torch.equal(shared_exact.view(torch.uint16), shared_base.view(torch.uint16))
    finally:
        s_exact.__exit__(None, None, None)
        s_base.__exit__(None, None, None)
