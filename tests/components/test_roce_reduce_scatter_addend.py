# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for fused RoCE reduce-scatter addend dispatch, priming reuse, and fallback."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import collectives
from hyperflare_recipes.components.collectives import (
    AsyncOrderedCollective,
    PreparedReduceScatter,
    StreamEventSlot,
    dma_reduce_addend_enqueue,
    ordered_reduce_scatter_addend,
)
from hyperflare_recipes.recipes.glm53.decoder import PreparedGlmLayer


class _Session:
    pass


def _roce_runtime(*, world=2, supports_addend=True, pipe_bytes=1 << 26):
    calls = []
    addend_ptrs = []

    if supports_addend:
        def reduce_scatter(inp, *, out, addend=None, plan=None):
            calls.append(("reduce_scatter", inp.clone(), None if addend is None else addend.clone(), out.shape))
            addend_ptrs.append(None if addend is None else addend.untyped_storage().data_ptr())
            src = inp if addend is None else inp + addend
            out.copy_(src[: out.shape[0]])
    else:
        def reduce_scatter(inp, *, out, plan=None):
            calls.append(("reduce_scatter", inp.clone(), None, out.shape))
            addend_ptrs.append(None)
            out.copy_(inp[: out.shape[0]])

    group = object()
    return SimpleNamespace(
        world_size=world,
        pipe_bytes=pipe_bytes,
        group=group,
        _group=group,
        should_reduce_scatter=lambda inp: True,
        should_gather_shards=lambda inp: True,
        reduce_scatter=reduce_scatter,
        calls=calls,
        addend_ptrs=addend_ptrs,
    )


@pytest.fixture
def patched_roce(monkeypatch):
    from ignition.components import roce as roce_mod

    monkeypatch.setattr(roce_mod, "PROXY_ABI_VERSION", 11)
    monkeypatch.setattr(collectives, "_roce", lambda runtime: True)
    monkeypatch.setattr(collectives, "_dma", lambda runtime: False)
    monkeypatch.setattr(collectives, "_island_row_shard", lambda runtime: False)
    declared = []
    plan = SimpleNamespace(request=lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(collectives, "_roce_plan", lambda runtime, coordinator, surface: plan)
    monkeypatch.setattr(collectives, "declare", lambda session, requests, **kwargs: declared.extend(requests))
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda group: [0, 1])
    return declared, plan


def test_roce_reduce_scatter_fuses_addend_and_shares_priming_buffer(patched_roce):
    declared, _ = patched_roce
    runtime = _roce_runtime(world=2, supports_addend=True)
    session = _Session()
    coordinator = SimpleNamespace(hosts=())
    source_a = torch.randn((8, 64), dtype=torch.bfloat16)
    shard_a = torch.empty((4, 64), dtype=torch.bfloat16)
    source_b = torch.randn((4, 64), dtype=torch.bfloat16)
    shard_b = torch.empty((2, 64), dtype=torch.bfloat16)

    op_a = PreparedReduceScatter(
        source_a, shard_a, runtime=runtime, session=session, coordinator=coordinator,
        name="layer0.mlp_reduce", has_addend=True,
    )
    op_b = PreparedReduceScatter(
        source_b, shard_b, runtime=runtime, session=session, coordinator=coordinator,
        name="layer1.mlp_reduce", has_addend=True,
    )
    assert op_a.fused_addend is True
    assert op_b.fused_addend is True

    # Priming uses the session-scoped shared zero buffer rather than allocating per layer,
    # and does not retain it in PreparedCall.owners past tuning.
    call_a = declared[0].prepare_call(runtime)
    call_b = declared[1].prepare_call(runtime)
    call_a.run()
    zero_a = runtime.calls[-1][2]
    ptr_a = runtime.addend_ptrs[-1]
    call_b.run()
    zero_b = runtime.calls[-1][2]
    ptr_b = runtime.addend_ptrs[-1]
    assert zero_a is not None and zero_b is not None
    assert ptr_a == ptr_b
    assert torch.count_nonzero(zero_a) == 0
    assert all(not isinstance(owner, torch.Tensor) or owner.untyped_storage().data_ptr() != ptr_a for owner in call_a.owners)
    assert all(not isinstance(owner, torch.Tensor) or owner.untyped_storage().data_ptr() != ptr_b for owner in call_b.owners)

    # Direct, dependency-ordered, and channel-ordered calls pass addend straight through.
    addend = torch.randn_like(source_a)
    dep = torch.zeros(1, dtype=torch.int32)
    out = op_a(source_a, addend=addend)
    torch.testing.assert_close(out, (source_a + addend)[:4], rtol=0, atol=0)
    assert torch.equal(runtime.calls[-1][2], addend)

    out_dep = op_a(source_a, addend=addend, dependencies=[dep])
    torch.testing.assert_close(out_dep, (source_a + addend)[:4], rtol=0, atol=0)
    assert torch.equal(runtime.calls[-1][2], addend)

    channel = torch.zeros(1, dtype=torch.int32)
    out_sync = PreparedGlmLayer._sync_reduce(op_a, source_a, channel, addend=addend)
    torch.testing.assert_close(out_sync, (source_a + addend)[:4], rtol=0, atol=0)
    assert torch.equal(runtime.calls[-1][2], addend)


def test_roce_reduce_scatter_falls_back_when_runtime_lacks_addend_kwarg(patched_roce):
    declared, _ = patched_roce
    runtime = _roce_runtime(world=2, supports_addend=False)
    source = torch.randn((8, 64), dtype=torch.bfloat16)
    shard = torch.empty((4, 64), dtype=torch.bfloat16)
    addend = torch.randn_like(source)

    op = PreparedReduceScatter(
        source, shard, runtime=runtime, session=_Session(),
        coordinator=SimpleNamespace(hosts=()), name="layer0.mlp_reduce", has_addend=True,
    )
    assert op.fused_addend is False

    # Priming omits addend on runtimes that do not accept it.
    declared[0].prepare_call(runtime).run()
    assert runtime.calls[-1][2] is None

    # Direct and ordered calls fall back to source + addend before reduce_scatter.
    out = op(source, addend=addend)
    torch.testing.assert_close(out, (source + addend)[:4], rtol=0, atol=0)
    assert runtime.calls[-1][2] is None

    channel = torch.zeros(1, dtype=torch.int32)
    out_sync = PreparedGlmLayer._sync_reduce(op, source, channel, addend=addend)
    torch.testing.assert_close(out_sync, (source + addend)[:4], rtol=0, atol=0)
    assert runtime.calls[-1][2] is None


def test_single_rank_reduce_scatter_with_addend_adds_in_place():
    source = torch.randn((4, 16), dtype=torch.bfloat16)
    addend = torch.randn((4, 16), dtype=torch.bfloat16)
    output = torch.empty_like(source)
    op = PreparedReduceScatter(
        source, output, runtime=None, session=None, coordinator=None, name="single", has_addend=True,
    )
    assert op.single is True
    assert op.fused_addend is False

    torch.testing.assert_close(op(source, addend=addend), source + addend, rtol=0, atol=0)

    channel = torch.zeros(1, dtype=torch.int32)
    output.zero_()
    ordered_reduce_scatter_addend(source, addend, output, channel, [], op.handle)
    torch.testing.assert_close(output, source + addend, rtol=0, atol=0)


def test_roce_reduce_scatter_addend_ops_trace_under_fullgraph_compile(patched_roce):
    runtime = _roce_runtime(world=2, supports_addend=True)
    source = torch.randn((8, 64), dtype=torch.bfloat16)
    addend = torch.randn_like(source)
    shard = torch.empty((4, 64), dtype=torch.bfloat16)
    op = PreparedReduceScatter(
        source, shard, runtime=runtime, session=_Session(),
        coordinator=SimpleNamespace(hosts=()), name="layer0.mlp_reduce", has_addend=True,
    )
    op.functional(session=SimpleNamespace())
    channel = torch.zeros(1, dtype=torch.int32)

    @torch.compile(backend="eager", fullgraph=True)
    def run(x, y, tok):
        a = op(x, addend=y)
        b = op(x, addend=y, dependencies=[a])
        c = PreparedGlmLayer._sync_reduce(op, x, tok, dependencies=[b], addend=y)
        return a, b, c

    a, b, c = run(source, addend, channel)
    expected = (source + addend)[:4]
    torch.testing.assert_close(a, expected, rtol=0, atol=0)
    torch.testing.assert_close(b, expected, rtol=0, atol=0)
    torch.testing.assert_close(c, expected, rtol=0, atol=0)


def test_roce_reduce_scatter_unweakrefable_sessions_fall_back_without_aliasing_runtime(patched_roce):
    declared, _ = patched_roce

    class _SlotsOnly:
        __slots__ = ()

    class _Unhashable:
        __hash__ = None

    runtime = _roce_runtime(world=2, supports_addend=True)
    source = torch.randn((8, 64), dtype=torch.bfloat16)
    shard = torch.empty((4, 64), dtype=torch.bfloat16)

    for idx, bad_session in enumerate((object(), _SlotsOnly(), _Unhashable())):
        op = PreparedReduceScatter(
            source, shard, runtime=runtime, session=bad_session,
            coordinator=SimpleNamespace(hosts=()), name=f"layer{idx}.mlp_reduce", has_addend=True,
        )
        assert op.fused_addend is True
        call = declared[-1].prepare_call(runtime)
        call.run()
        zero_buf = runtime.calls[-1][2]
        zero_ptr = runtime.addend_ptrs[-1]
        assert zero_buf is not None
        assert zero_buf.shape == source.shape and zero_buf.dtype == source.dtype
        assert torch.count_nonzero(zero_buf) == 0
        assert all(
            not isinstance(owner, torch.Tensor) or owner.untyped_storage().data_ptr() != zero_ptr
            for owner in call.owners
        )

    assert runtime not in collectives._ZERO_ADDENDS
    assert runtime not in collectives._ZERO_ADDEND_MAX


def test_pcie_dma_reduce_scatter_keeps_fused_addend_false_and_falls_back(monkeypatch):
    from b12x.comm import pcie as pcie_mod

    dma_calls = []

    class _FakeDmaRuntime:
        world_size = 2
        group = object()

        def should_reduce_scatter(self, inp):
            return True

        def should_all_gather(self, inp):
            return True

        def reduce_scatter(self, inp, *, out, plan=None):
            dma_calls.append(inp.clone())
            out.copy_(inp[: out.shape[0]])

    runtime = _FakeDmaRuntime()
    declared = []
    plan = SimpleNamespace(request=lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(collectives, "_dma", lambda rt: rt is runtime)
    monkeypatch.setattr(collectives, "_island_row_shard", lambda rt: False)
    monkeypatch.setattr(collectives, "_row_shard_capacity_bytes", lambda rt: 1 << 26)
    monkeypatch.setattr(pcie_mod, "dma_query_from_metadata", lambda rt, shape, dtype: object())
    monkeypatch.setattr(pcie_mod, "plan", lambda query, runtime: plan)
    monkeypatch.setattr(collectives, "declare", lambda session, requests, **kwargs: declared.extend(requests))
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda group: [0, 1])

    source = torch.randn((8, 64), dtype=torch.bfloat16)
    addend = torch.randn_like(source)
    shard = torch.empty((4, 64), dtype=torch.bfloat16)
    op = PreparedReduceScatter(
        source, shard, runtime=runtime, session=_Session(),
        coordinator=SimpleNamespace(hosts=()), name="dma.mlp_reduce", has_addend=True,
    )
    assert op.pcie is True
    assert op.fused_addend is False

    out = op(source, addend=addend)
    torch.testing.assert_close(out, (source + addend)[:4], rtol=0, atol=0)
    torch.testing.assert_close(dma_calls[-1], source + addend, rtol=0, atol=0)


@pytest.mark.parametrize("row_sharded", [True, False])
@pytest.mark.parametrize("fused_addend", [True, False])
@pytest.mark.parametrize("with_channel_token", [False, True])
def test_glm53_serial_layer_wires_moe_addend_through_reduce_scatter(
    monkeypatch, patched_roce, row_sharded, fused_addend, with_channel_token
):
    from hyperflare_recipes.components.mhc import MHCScratch
    from hyperflare_recipes.recipes.glm53 import decoder
    from hyperflare_recipes.recipes.glm53.weights import MoEWeights

    mlp_calls = []
    all_reduce_inits = []
    ordered_calls = []

    class _StubMHC:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, x, *carry):
            return x, x, x, x

    class _StubPost:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, mlp, res, post, comb):
            return mlp

    class _StubAttn:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, x, metadata, **kwargs):
            return x

    class _StubGather:
        single = True

        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, x, **kwargs):
            return torch.cat([x, x], dim=0)

    class _StubAllReduce:
        single = False

        def __init__(self, source, output, **kwargs):
            self.output = output
            self.fused_addend = bool(kwargs.get("has_addend") and fused_addend)
            all_reduce_inits.append((kwargs.get("name"), kwargs.get("has_addend", False)))

        def __call__(self, source, output=None, *, addend=None, dependencies=()):
            ordered_calls.append(("all_reduce", addend is not None))
            return source if addend is None else (source + addend)

    class _StubGlmMoe:
        def __init__(self, *args, num_valid_tokens, **kwargs):
            assert num_valid_tokens is preparation_count

        def __call__(self, x, *, num_valid_tokens=None, combine_output=True):
            mlp_calls.append((num_valid_tokens, combine_output))
            live = torch.arange(x.shape[0]) < num_valid_tokens
            routed = (x * 2) * live[:, None]
            shared = x * 3
            if not combine_output:
                return routed, shared
            return routed + shared

    real_ordered_rs = decoder.ordered_reduce_scatter
    real_ordered_rs_addend = decoder.ordered_reduce_scatter_addend

    def _spy_ordered_rs(*args):
        ordered_calls.append(("ordered_reduce_scatter", False))
        return real_ordered_rs(*args)

    def _spy_ordered_rs_addend(*args):
        ordered_calls.append(("ordered_reduce_scatter_addend", True))
        return real_ordered_rs_addend(*args)

    monkeypatch.setattr(decoder, "_install_mhc", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder, "_collect_plans", lambda *args: ())
    monkeypatch.setattr(decoder, "PreparedMHC", _StubMHC)
    monkeypatch.setattr(decoder, "PreparedMHCPost", _StubPost)
    monkeypatch.setattr(decoder, "PreparedGlmMLA", _StubAttn)
    monkeypatch.setattr(decoder, "PreparedGatherShards", _StubGather)
    monkeypatch.setattr(decoder, "PreparedAllReduce", _StubAllReduce)
    monkeypatch.setattr(decoder, "PreparedGlmMoe", _StubGlmMoe)
    monkeypatch.setattr(decoder, "ordered_reduce_scatter", _spy_ordered_rs)
    monkeypatch.setattr(decoder, "ordered_reduce_scatter_addend", _spy_ordered_rs_addend)

    runtime = _roce_runtime(world=2, supports_addend=fused_addend)
    rows = 4
    tokens = 8 if row_sharded else 4
    hidden = 4096
    hc_attn = MHCScratch.allocate(rows, hidden, "cpu")
    hc_mlp = MHCScratch.allocate(rows, hidden, "cpu")
    layer_scratch = SimpleNamespace(
        attention_hc=hc_attn,
        mlp_hc=hc_mlp,
        attention=SimpleNamespace(output=torch.zeros((tokens, hidden), dtype=torch.bfloat16)),
        mlp=SimpleNamespace(output=torch.zeros((tokens, hidden), dtype=torch.bfloat16)),
        attention_output=torch.zeros((rows, hidden), dtype=torch.bfloat16),
        mlp_output=torch.zeros((rows, hidden), dtype=torch.bfloat16),
    )
    module = SimpleNamespace(
        block_type="indexed_attention",
        self_attn=SimpleNamespace(),
        mlp=SimpleNamespace(),
        attn_hc=SimpleNamespace(input_norm=SimpleNamespace(eps=1e-6), hc_eps=1e-6, hc_sinkhorn_iters=20),
        input_layernorm=SimpleNamespace(variance_epsilon=1e-6),
        ffn_hc=SimpleNamespace(),
        post_attention_layernorm=SimpleNamespace(),
    )
    mlp_weights = MoEWeights(
        router=None, correction=None, shared=None, experts=None, experts_a4_prefill=False,
    )
    gathered_input = torch.zeros((tokens, hidden), dtype=torch.bfloat16) if row_sharded else None
    preparation_count = torch.tensor([tokens], dtype=torch.int32)
    live = 6 if row_sharded else 3
    valid_tokens = torch.tensor([live], dtype=torch.int32)
    source = torch.zeros((rows, 4, hidden), dtype=torch.bfloat16)
    output = torch.zeros((rows, 4, hidden), dtype=torch.bfloat16)
    layer = decoder.PreparedGlmLayer(
        module, SimpleNamespace(), mlp_weights, SimpleNamespace(),
        source, output, layer_scratch,
        None, None,
        mode="prefill", runtime=runtime, coordinator=SimpleNamespace(hosts=()), session=_Session(),
        name="layer0", workspace=SimpleNamespace(overlap=False),
        gathered_input=gathered_input,
        num_valid_tokens=preparation_count,
    )

    if row_sharded:
        assert isinstance(layer.mlp_reduce, PreparedReduceScatter)
        assert layer.mlp_reduce.fused_addend is fused_addend
    else:
        mlp_inits = [entry for entry in all_reduce_inits if "mlp_" in entry[0]]
        assert mlp_inits == [("layer0.mlp_reduce", True)]

    x = torch.ones((rows, hidden), dtype=torch.bfloat16)
    channel_token = torch.zeros(1, dtype=torch.int32) if with_channel_token else None
    out, _ = layer(x, metadata=None, channel_token=channel_token, num_valid_tokens=valid_tokens)
    expected = torch.full_like(x, 3)
    expected[:min(live, rows)] += 2
    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    assert mlp_calls == [(valid_tokens, not fused_addend)]
    if row_sharded:
        # Runtime received addend iff fused_addend is enabled, with gathered rows masked at live=6 (> rows=4).
        inp, addend = runtime.calls[-1][1], runtime.calls[-1][2]
        assert (addend is not None) is fused_addend
        gathered_expected = torch.full((tokens, hidden), 3, dtype=torch.bfloat16)
        gathered_expected[:live] += 2
        torch.testing.assert_close(inp if addend is None else inp + addend, gathered_expected, rtol=0, atol=0)
        if with_channel_token:
            expected_op = "ordered_reduce_scatter_addend" if fused_addend else "ordered_reduce_scatter"
            assert ordered_calls[-1] == (expected_op, fused_addend)
        else:
            assert ordered_calls == []
    else:
        assert ordered_calls[-1] == ("all_reduce", fused_addend)


@pytest.mark.parametrize(
    ("case", "expect_fused"),
    [
        ("ring_rs_unfused", False),
        ("ring_rs_fused", True),
        ("ring_rs_kwonly_operation", False),
        ("ring_rs_legacy_sig", False),
        ("ring_rs_below_threshold", True),
    ],
)
def test_roce_reduce_scatter_addend_capability_gating(patched_roce, case, expect_fused):
    declared, _ = patched_roce
    runtime = _roce_runtime(world=2, supports_addend=True)
    if case == "ring_rs_unfused":
        runtime._uses_ring_rs_ag = lambda nbytes, operation="ring_rs": operation == "ring_rs" and nbytes >= 1024
    elif case == "ring_rs_fused":
        runtime.supports_ring_rs_addend = True
        runtime._uses_ring_rs_ag = lambda nbytes, operation="ring_rs": operation == "ring_rs" and nbytes >= 1024
    elif case == "ring_rs_kwonly_operation":
        def _kwonly_uses_ring_rs(nbytes, *, operation="ring_rs"):
            return operation == "ring_rs" and nbytes >= 1024

        runtime._uses_ring_rs_ag = _kwonly_uses_ring_rs
    elif case == "ring_rs_legacy_sig":
        runtime._uses_ring_rs_ag = lambda nbytes: nbytes >= 1024
    elif case == "ring_rs_below_threshold":
        runtime._uses_ring_rs_ag = lambda nbytes, operation="ring_rs": nbytes >= 1 << 20

    session = _Session()
    source = torch.randn((8, 64), dtype=torch.bfloat16)  # 1024 bytes
    shard = torch.empty((4, 64), dtype=torch.bfloat16)
    addend = torch.randn_like(source)
    op = PreparedReduceScatter(
        source, shard, runtime=runtime, session=session,
        coordinator=SimpleNamespace(hosts=()), name=f"gate.{case}", has_addend=True,
    )
    assert op.fused_addend is expect_fused

    declared[-1].prepare_call(runtime).run()
    assert (runtime.calls[-1][2] is not None) is expect_fused
    assert (session in collectives._ZERO_ADDENDS) is expect_fused

    out = op(source, addend=addend)
    torch.testing.assert_close(out, (source + addend)[:4], rtol=0, atol=0)
    assert (runtime.calls[-1][2] is not None) is expect_fused


@pytest.mark.parametrize(
    ("world_size", "ring", "ring_open", "ring_rs_ag", "shape", "expect_fused"),
    [
        # 2-node direct: fused scatter-gather for all shapes
        (2, False, False, False, (256, 4096), True),
        (2, False, False, False, (4096, 4096), True),
        # 3-node open ring: fused scatter-gather
        (3, False, True, False, (3072, 4096), True),
        # 4-node closed ring: below 4 MiB threshold uses fused scatter-gather;
        # at/above 4 MiB uses fused ring_rs iff the live runtime advertises supports_ring_rs_addend.
        (4, True, False, True, (256, 4096), True),
        (4, True, False, True, (1024, 4096), None),
        (4, True, False, True, (4096, 4096), None),
    ],
)
def test_roce_supports_reduce_scatter_addend_matches_live_b12x_contract(
    world_size, ring, ring_open, ring_rs_ag, shape, expect_fused
):
    from ignition.components.roce import _preparation as roce_prep
    from ignition.components.roce.roce_oneshot import RoceOneshotAllReduce

    runtime = object.__new__(RoceOneshotAllReduce)
    runtime.world_size = world_size
    runtime.ring = ring
    runtime.ring_open = ring_open
    runtime.ring_rs_ag = ring_rs_ag
    runtime._ring_rs_min_bytes = 4 << 20
    runtime._ring_ag_min_bytes = 4 << 20

    source = torch.empty(shape, dtype=torch.bfloat16)
    expected = bool(getattr(runtime, "supports_ring_rs_addend", False)) if expect_fused is None else expect_fused
    assert collectives._accepts_keyword(RoceOneshotAllReduce.reduce_scatter, "addend") is True
    assert collectives._accepts_keyword(roce_prep._PreparedRoce.reduce_scatter, "addend") is True
    assert collectives._roce_supports_reduce_scatter_addend(runtime, source) is expected


def test_reduce_scatter_addend_defensive_guards(patched_roce):
    runtime = _roce_runtime(world=2, supports_addend=False)
    source = torch.randn((8, 64), dtype=torch.bfloat16)
    shard = torch.empty((4, 64), dtype=torch.bfloat16)
    op = PreparedReduceScatter(
        source, shard, runtime=runtime, session=_Session(),
        coordinator=SimpleNamespace(hosts=()), name="guard.rs", has_addend=True,
    )
    assert op.fused_addend is False

    # Direct misuse of ordered_reduce_scatter_addend on an unfused multi-rank op fails fast.
    channel = torch.zeros(1, dtype=torch.int32)
    with pytest.raises(ValueError, match="fused_addend"):
        ordered_reduce_scatter_addend(source, torch.randn_like(source), shard, channel, [], op.handle)

    # Geometry/contiguity mismatches fail fast at trace/call time.
    with pytest.raises(ValueError, match="contiguous"):
        op(source, addend=torch.randn((4, 64), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="contiguous"):
        op(source, addend=torch.randn((8, 64), dtype=torch.float32))
    with pytest.raises(ValueError, match="contiguous"):
        op(source, addend=torch.randn((8, 128), dtype=torch.bfloat16)[:, ::2])


def test_shared_zero_addend_releases_via_session_finalizer_before_session_gc(patched_roce):
    declared, _ = patched_roce
    runtime = _roce_runtime(world=2, supports_addend=True)

    class _SessionWithFinalizers:
        def __init__(self):
            self.finalizers = []

        def register_finalizer(self, callback):
            self.finalizers.append(callback)

    session = _SessionWithFinalizers()
    source = torch.randn((8, 64), dtype=torch.bfloat16)
    shard = torch.empty((4, 64), dtype=torch.bfloat16)
    PreparedReduceScatter(
        source, shard, runtime=runtime, session=session,
        coordinator=SimpleNamespace(hosts=()), name="layer0.mlp_reduce", has_addend=True,
    )
    PreparedReduceScatter(
        source, shard, runtime=runtime, session=session,
        coordinator=SimpleNamespace(hosts=()), name="layer1.mlp_reduce", has_addend=True,
    )
    # Exactly one cleanup finalizer registered per session.
    assert len(session.finalizers) == 1

    declared[-1].prepare_call(runtime).run()
    assert session in collectives._ZERO_ADDENDS
    assert session in collectives._ZERO_ADDEND_MAX

    # Running session finalizers drops shared priming storage while the session is still live.
    session.finalizers[0]()
    assert session not in collectives._ZERO_ADDENDS
    assert session not in collectives._ZERO_ADDEND_MAX


def _patch_cpu_cuda_streams(monkeypatch):
    from contextlib import nullcontext

    events_recorded = []
    events_waited = []

    class _FakeEvent:
        def record(self, stream):
            events_recorded.append(stream)

    class _FakeStream:
        def __init__(self, stream_id=0, device=None):
            self.cuda_stream = stream_id
            self.device = device

        def wait_event(self, event):
            events_waited.append((self.cuda_stream, event))

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FakeStream(0, device))
    monkeypatch.setattr(torch.cuda, "ExternalStream", lambda stream, device=None: _FakeStream(stream, device))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    return events_recorded, events_waited


def test_async_ordered_collective_addend_paths_guards_and_fullgraph_compile(monkeypatch, patched_roce):
    _patch_cpu_cuda_streams(monkeypatch)
    source = torch.randn((8, 64), dtype=torch.bfloat16)
    addend = torch.randn_like(source)
    channel = torch.zeros(1, dtype=torch.int32)
    handoff = StreamEventSlot()

    # 1. Single-rank op uses dma_reduce_addend_enqueue (3-tuple pending) and adds in place.
    single_out = torch.empty_like(source)
    single_op = PreparedReduceScatter(
        source, single_out, runtime=None, session=None, coordinator=None, name="single.async", has_addend=True,
    ).functional(session=SimpleNamespace())
    async_single = AsyncOrderedCollective(single_op, kind="reduce", stream_handle=11, handoff_ev=handoff)
    pending_single = async_single.start(source, channel, addend=addend)
    assert len(pending_single) == 3
    out_single = async_single.finish(pending_single, (source, addend))
    torch.testing.assert_close(out_single, source + addend, rtol=0, atol=0)

    # 2. Fused multi-rank RoCE op dispatches dma_reduce_addend_enqueue -> runtime.reduce_scatter(..., addend=...).
    rt_fused = _roce_runtime(world=2, supports_addend=True)
    shard = torch.empty((4, 64), dtype=torch.bfloat16)
    op_fused = PreparedReduceScatter(
        source, shard, runtime=rt_fused, session=_Session(),
        coordinator=SimpleNamespace(hosts=()), name="fused.async", has_addend=True,
    ).functional(session=SimpleNamespace())
    assert op_fused.fused_addend is True
    async_fused = AsyncOrderedCollective(op_fused, kind="reduce", stream_handle=12, handoff_ev=handoff)
    pending_fused = async_fused.start(source, channel, addend=addend)
    assert len(pending_fused) == 3
    out_fused = async_fused.finish(pending_fused, (source, addend))
    torch.testing.assert_close(out_fused, (source + addend)[:4], rtol=0, atol=0)
    assert rt_fused.calls[-1][2] is not None

    # 3. Unfused multi-rank RoCE op falls back to source + addend + dma_reduce_enqueue (2-tuple pending),
    #    and direct misuse of dma_reduce_addend_enqueue fails closed with ValueError.
    rt_unfused = _roce_runtime(world=2, supports_addend=False)
    op_unfused = PreparedReduceScatter(
        source, shard, runtime=rt_unfused, session=_Session(),
        coordinator=SimpleNamespace(hosts=()), name="unfused.async", has_addend=True,
    ).functional(session=SimpleNamespace())
    assert op_unfused.fused_addend is False
    async_unfused = AsyncOrderedCollective(op_unfused, kind="reduce", stream_handle=13, handoff_ev=handoff)
    pending_unfused = async_unfused.start(source, channel, addend=addend)
    assert len(pending_unfused) == 2
    out_unfused = async_unfused.finish(pending_unfused, source)
    torch.testing.assert_close(out_unfused, (source + addend)[:4], rtol=0, atol=0)
    assert rt_unfused.calls[-1][2] is None

    with pytest.raises(ValueError, match="fused_addend"):
        dma_reduce_addend_enqueue(
            source, addend, torch.empty_like(shard), channel, [], op_unfused.handle, 13, handoff.handle, -1,
        )

    # 4. Defensive guards: gather rejects addend, and mismatched/non-contiguous addends fail fast.
    async_gather = AsyncOrderedCollective(op_fused, kind="gather", stream_handle=14, handoff_ev=handoff)
    with pytest.raises(ValueError, match="gather does not accept an addend"):
        async_gather.start(source, channel, addend=addend)
    with pytest.raises(ValueError, match="contiguous"):
        async_fused.start(source, channel, addend=torch.randn((4, 64), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="contiguous"):
        async_fused.start(source, channel, addend=torch.randn((8, 64), dtype=torch.float32))
    with pytest.raises(ValueError, match="contiguous"):
        async_fused.start(source, channel, addend=torch.randn((8, 128), dtype=torch.bfloat16)[:, ::2])

    # 5. Fullgraph torch.compile traces dma_reduce_addend_enqueue and stream_event_wait cleanly.
    @torch.compile(backend="eager", fullgraph=True)
    def run_compiled(x, y, tok):
        p = async_fused.start(x, tok, addend=y)
        return async_fused.finish(p, (x, y))

    out_compiled = run_compiled(source, addend, channel)
    torch.testing.assert_close(out_compiled, (source + addend)[:4], rtol=0, atol=0)


def test_glm53_pre_projection_preserves_pipelined_mhc_and_reductions(monkeypatch, patched_roce):
    from hyperflare_recipes.components import mhc
    from hyperflare_recipes.recipes.glm53 import decoder
    from hyperflare_recipes.recipes.glm53.steering import LayerSteering
    from hyperflare_recipes.recipes.glm53.weights import MoEWeights

    # Keep the layer, mHC, collective and overlap declarations. Only device plans are unavailable.
    class Attention:
        projections = {}
        conv_plan, recurrent_plan = "conv", "kda"

        def __init__(self, *args, steering, overlap_gate, **kwargs):
            self.steering, self.overlap_gate = steering, overlap_gate

    class Experts:
        router_projection = shared = None
        routing, experts = SimpleNamespace(plan="router"), SimpleNamespace(plan="experts")

        def __init__(self, *args, reserve_sms, **kwargs):
            self.reserve_sms = reserve_sms

    rows, hidden = 4, 4096
    runtime = _roce_runtime(supports_addend=True)
    runtime.pipe_blocks = 4
    _, plan = patched_roce
    monkeypatch.setattr(decoder, "_roce", collectives._roce)
    monkeypatch.setattr(decoder, "PreparedGlmKDA", Attention)
    monkeypatch.setattr(decoder, "PreparedGlmMoe", Experts)
    monkeypatch.setattr(mhc.mhc, "plan", lambda caps, invocation: plan)
    monkeypatch.setattr(mhc, "declare", collectives.declare)
    monkeypatch.setattr(mhc, "register_finalizer", lambda session, callback: session.append(callback))
    weights = mhc.MHCWeights(torch.empty(24, 4 * hidden), torch.empty(3), torch.empty(24), torch.empty(hidden))
    monkeypatch.setattr(decoder, "_install_mhc", lambda *args: weights)
    module = SimpleNamespace(block_type="linear_attention", self_attn=None, mlp=None, ffn_hc=None,
                             attn_hc=SimpleNamespace(input_norm=SimpleNamespace(eps=1e-6), hc_eps=1e-6,
                                                     hc_sinkhorn_iters=20),
                             input_layernorm=SimpleNamespace(variance_epsilon=1e-6), post_attention_layernorm=None)
    full = torch.ones(2 * rows, hidden, dtype=torch.bfloat16)
    scratch = decoder.LayerScratch(
        mhc.MHCScratch.allocate(rows, hidden, "cpu"), mhc.MHCScratch.allocate(rows, hidden, "cpu"),
        SimpleNamespace(output=full), torch.empty_like(full[:rows]),
        SimpleNamespace(output=full.clone()), torch.empty_like(full[:rows]),
    )
    basis = torch.eye(1, hidden)
    pre = LayerSteering(1.0, basis, torch.eye(1, 2048), "pre_o_proj")
    post = LayerSteering(1.0, basis)
    for steering in (None, pre, post):
        parallel = []
        workspace = SimpleNamespace(overlap=True, auxiliary_stream=SimpleNamespace(cuda_stream=99),
                                    register_parallel=lambda op, other, reserve_sms: parallel.append((other, reserve_sms)))
        layer = PreparedGlmLayer(
            module, {}, MoEWeights(None, None, None, None), {}, full[:rows], scratch.mlp_hc.residual,
            scratch, None, None, mode="prefill", runtime=runtime, coordinator=SimpleNamespace(hosts=()),
            session=[], name="layer", workspace=workspace, gathered_input=full, pipelined=True,
            carry=scratch.mlp_hc, defer_post=True, steering=steering,
        )
        assert layer.attention.steering is steering
        assert layer.attention_hc.operation == layer.mlp_hc.operation == "post_pre"
        assert layer.defer_post and layer.post is None
        assert layer.mlp_reduce_a.fused_addend and layer.mlp_reduce_b.fused_addend
        assert layer.mlp.reserve_sms == 4 and parallel
        operations = (layer.cr_attention_gather_a, layer.cr_attention_gather_b, layer.cr_attention_reduce_a,
                      layer.cr_attention_reduce_b, layer.cr_mlp_gather_a, layer.cr_mlp_gather_b,
                      layer.cr_mlp_reduce_a, layer.cr_mlp_reduce_b)
        layout = (type(layer.attention_hc), type(layer.mlp_hc), layer.attention.overlap_gate, parallel,
                  [(type(op), type(op.op), op.kind, op.stream_handle) for op in operations])
        if steering is None:
            baseline = layout
        else:
            assert layout == baseline
        reduced = layer.attention_reduce_a(full)
        result = layer._apply_attention_steering(reduced, torch.ones(rows, 1))
        if steering is post:
            assert torch.equal(result, reduced - basis.bfloat16())
        else:
            assert result is reduced


@pytest.mark.parametrize("fused_addend", [True, False])
@pytest.mark.parametrize("mlp_quarters", [False, True])
def test_glm53_pipelined_ffn_wires_moe_addend_and_quarter_ops(monkeypatch, patched_roce, fused_addend, mlp_quarters):
    from hyperflare_recipes.components.mhc import MHCScratch
    from hyperflare_recipes.recipes.glm53 import decoder
    from hyperflare_recipes.recipes.glm53.weights import MoEWeights

    _patch_cpu_cuda_streams(monkeypatch)
    mlp_calls = []

    class _StubMHC:
        def __init__(self, *args, **kwargs):
            pass

    class _StubPost:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, mlp, res, post, comb):
            return mlp

    class _StubAttn:
        def __init__(self, *args, **kwargs):
            pass

    class _StubGather:
        single = True
        handle = 0

        def __init__(self, source, destination, **kwargs):
            self.output = destination

        def functional(self, *, session):
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
            return self

    class _StubGlmMoe:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, x, *, combine_output=True):
            mlp_calls.append(combine_output)
            routed = x * 2
            shared = x * 3
            return (routed, shared) if not combine_output else (routed + shared)

    monkeypatch.setattr(decoder, "_install_mhc", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder, "_collect_plans", lambda *args: ())
    monkeypatch.setattr(decoder, "PreparedMHC", _StubMHC)
    monkeypatch.setattr(decoder, "PreparedMHCPost", _StubPost)
    monkeypatch.setattr(decoder, "PreparedGlmMLA", _StubAttn)
    monkeypatch.setattr(decoder, "PreparedGatherShards", _StubGather)
    monkeypatch.setattr(decoder, "PreparedGlmMoe", _StubGlmMoe)

    runtime = _roce_runtime(world=2, supports_addend=fused_addend)
    runtime.pipe_blocks = 4
    rows = 4
    half = 8
    hc_rows = rows // 2 if mlp_quarters else rows
    mlp_tokens = half // 2 if mlp_quarters else half
    hidden = 4096
    layer_scratch = SimpleNamespace(
        attention_hc=MHCScratch.allocate(hc_rows, hidden, "cpu"),
        mlp_hc=MHCScratch.allocate(hc_rows, hidden, "cpu"),
        attention=SimpleNamespace(output=torch.zeros((half * 2, hidden), dtype=torch.bfloat16)),
        mlp=SimpleNamespace(output=torch.zeros((mlp_tokens, hidden), dtype=torch.bfloat16)),
        attention_output=torch.zeros((hc_rows, hidden), dtype=torch.bfloat16),
        mlp_output=torch.zeros((hc_rows, hidden), dtype=torch.bfloat16),
    )
    module = SimpleNamespace(
        block_type="indexed_attention",
        self_attn=SimpleNamespace(),
        mlp=SimpleNamespace(),
        attn_hc=SimpleNamespace(input_norm=SimpleNamespace(eps=1e-6), hc_eps=1e-6, hc_sinkhorn_iters=20),
        input_layernorm=SimpleNamespace(variance_epsilon=1e-6),
        ffn_hc=SimpleNamespace(),
        post_attention_layernorm=SimpleNamespace(),
    )
    mlp_weights = MoEWeights(
        router=None, correction=None, shared=None, experts=None, experts_a4_prefill=False,
    )
    workspace = SimpleNamespace(
        overlap=True,
        auxiliary_stream=SimpleNamespace(cuda_stream=99),
        register_parallel=lambda *args, **kwargs: None,
    )
    extra_kwargs = {}
    if mlp_quarters:
        extra_kwargs.update(
            contiguous_shards=True,
            row_shard_attention=True,
            replicated_attention=SimpleNamespace(),
            context=SimpleNamespace(records=object(), shards=SimpleNamespace(world=2)),
            row_shard_buffers=SimpleNamespace(
                attn_norm=torch.zeros((rows, hidden), dtype=torch.bfloat16),
                cache_sh=torch.zeros((rows, 768), dtype=torch.bfloat16),
                cache_full=torch.zeros((half, 768), dtype=torch.bfloat16),
            ),
        )
    layer = decoder.PreparedGlmLayer(
        module, SimpleNamespace(), mlp_weights, SimpleNamespace(),
        torch.zeros((hc_rows, 4, hidden), dtype=torch.bfloat16),
        torch.zeros((hc_rows, 4, hidden), dtype=torch.bfloat16),
        layer_scratch, None, None,
        mode="prefill", runtime=runtime, coordinator=SimpleNamespace(hosts=()), session=_Session(),
        name="layer0", workspace=workspace,
        gathered_input=torch.zeros((half, hidden), dtype=torch.bfloat16),
        full_attention_input=torch.zeros((half * 2, hidden), dtype=torch.bfloat16),
        gathered_mlp=torch.zeros((mlp_tokens, hidden), dtype=torch.bfloat16) if mlp_quarters else None,
        pipelined=True,
        mlp_quarters=mlp_quarters,
        **extra_kwargs,
    )

    if mlp_quarters:
        # Quarter-MLP never passes an addend, so quarter reduce-scatters must not enable fused_addend.
        assert all(op.fused_addend is False for op in layer.mlp_reduce_q)
        return

    layer.cr_mlp_gather_b.functional(session=SimpleNamespace())
    layer.cr_mlp_reduce_a.functional(session=SimpleNamespace())
    layer.cr_mlp_reduce_b.functional(session=SimpleNamespace())

    assert layer.mlp_reduce_a.fused_addend is fused_addend
    assert layer.mlp_reduce_b.fused_addend is fused_addend

    # Spy on AsyncOrderedCollective start/finish inside _finish_pipelined_ffn.
    finish_deps = []
    start_addends = []
    orig_start = AsyncOrderedCollective.start
    orig_finish = AsyncOrderedCollective.finish

    def _spy_start(self, src, tok, *, dependencies=(), addend=None):
        start_addends.append((self.kind, addend is not None))
        return orig_start(self, src, tok, dependencies=dependencies, addend=addend)

    def _spy_finish(self, pending, dependency):
        finish_deps.append((self.kind, isinstance(dependency, tuple), len(dependency) if isinstance(dependency, tuple) else 1))
        return orig_finish(self, pending, dependency)

    monkeypatch.setattr(AsyncOrderedCollective, "start", _spy_start)
    monkeypatch.setattr(AsyncOrderedCollective, "finish", _spy_finish)
    monkeypatch.setattr(
        collectives, "dma_gather_enqueue",
        lambda src, out, *args: out.copy_(torch.cat([src, src], dim=0)),
    )

    ffn_a = torch.full((half, hidden), 1.0, dtype=torch.bfloat16)
    ffn_b_sh = torch.full((rows, hidden), 2.0, dtype=torch.bfloat16)
    carry = (torch.zeros((rows, hidden)), torch.zeros((rows, hidden)), torch.zeros((rows, hidden)))
    channel = torch.zeros(1, dtype=torch.int32)
    (out_a, out_b), pend_b, pending_next_w = layer._finish_pipelined_ffn(
        ffn_a, ffn_b_sh, carry, carry, channel_token=channel,
    )
    assert pend_b is None and pending_next_w is None
    torch.testing.assert_close(out_a, torch.full((rows, hidden), 5.0, dtype=torch.bfloat16), rtol=0, atol=0)
    torch.testing.assert_close(out_b, torch.full((rows, hidden), 10.0, dtype=torch.bfloat16), rtol=0, atol=0)
    assert mlp_calls == [not fused_addend, not fused_addend]
    assert start_addends == [("gather", False), ("reduce", fused_addend), ("reduce", fused_addend)]
    # When fused, both routed and shared outputs anchor cr_mlp_gather_b.finish and cr_mlp_reduce_a.finish.
    if fused_addend:
        assert finish_deps[:2] == [("gather", True, 2), ("reduce", True, 2)]
    else:
        assert finish_deps[:2] == [("gather", False, 1), ("reduce", False, 1)]
