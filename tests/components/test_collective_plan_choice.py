# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared reductions preserve the selected surface's capture and ownership contract."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("surface", ["PCIeTwoShotBF16.all_reduce", "OneshotAllReduce.all_reduce"])
def test_preparation_uses_selected_surface_and_retains_storage(monkeypatch, surface):
    from b12x.comm import pcie
    from b12x.preparation import PreparedCall
    from hyperflare_recipes.components import collectives

    source = torch.full((32, 5120), 3, dtype=torch.bfloat16)
    output = torch.empty_like(source)
    callbacks, calls, selected = [], [], []
    plan = SimpleNamespace(query=SimpleNamespace(surface=surface))
    plan.request = lambda **kwargs: callbacks.append(kwargs) or object()
    runtime = SimpleNamespace(algorithm="oneshot", world_size=4, single_channel=True,
                              exchange_group=object(), for_stream=lambda: SimpleNamespace(),
                              plan=lambda *_args, **_kwargs: plan)
    monkeypatch.setattr(collectives, "_roce", lambda _: False)
    monkeypatch.setattr(collectives, "declare", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda _: [0, 1, 2, 3])

    def two_call(state, *, payload, out):
        calls.append("two")
        assert payload is source and out is output
        call = PreparedCall(run=lambda: out.copy_(payload), output=out, capture_safe=False,
                            owners=(state, payload, out))
        selected.append(call)
        return call

    monkeypatch.setattr(pcie, "twoshot_prepared_call", two_call)
    operation = collectives.PreparedAllReduce(source, output, runtime=runtime,
        session=object(), coordinator=object(), name="hidden.reduce")
    state = SimpleNamespace(query=plan.query,
        bind_input=lambda tensor: calls.append("bind") or None,
        run_plain=lambda inp, out: out.copy_(inp))
    prepared = callbacks[0]["prepare_call"](state)
    if selected:
        assert prepared is selected[0]
    else:
        assert prepared.owners == (runtime,)
    assert prepared.capture_safe is (surface != "PCIeTwoShotBF16.all_reduce")
    prepared.run()
    assert torch.equal(source, output)
    assert calls == (["two"] if surface == "PCIeTwoShotBF16.all_reduce" else ["bind"])
    assert operation.runtime is runtime and operation.plan is plan


@pytest.mark.parametrize("world", [2, 4])
def test_single_host_varlen_gather_plans_the_pcie_counted_byte_surface(monkeypatch, world):
    from b12x.comm import pcie
    from hyperflare_recipes.components import collectives
    from hyperflare_recipes.components.collectives import VARLEN_BANK_BYTES

    queries, requests = [], []
    plan = SimpleNamespace(request=lambda **kwargs: requests.append(kwargs) or object())
    runtime = SimpleNamespace(exchange_group=object(), world_size=world)
    monkeypatch.setattr(pcie, "query_from_runtime",
                        lambda runtime, *, surface, call: queries.append((surface, call)) or "query")
    monkeypatch.setattr(pcie, "plan", lambda query, *, runtime: plan if query == "query" else None)
    monkeypatch.setattr(collectives, "_roce", lambda _: False)
    monkeypatch.setattr(collectives, "declare", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda _: list(range(world)))
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    output = torch.zeros((world, 528 * 16), dtype=torch.uint8)
    counts = torch.zeros(world, dtype=torch.int64)
    operation = collectives.PreparedVarlenGather(output, counts, runtime=runtime, session=None,
                                                 coordinator=None, name="records")
    assert operation.plan is plan
    assert [(surface, call["bank_bytes"]) for surface, call in queries] == [
        ("DcpAllToAll.all_gather_varlen", VARLEN_BANK_BYTES)]
    assert queries[0][1]["out"] is output and queries[0][1]["counts"] is counts
    assert [request["name"] for request in requests] == ["records"]


@pytest.mark.parametrize("surface", ["OneshotAllReduce.all_reduce", "PCIeTwoShotBF16.all_reduce"])
def test_static_prepared_all_reduce_enables_fused_addend(monkeypatch, surface):
    from b12x.comm import pcie
    from b12x.preparation import PreparedCall
    from hyperflare_recipes.components import collectives

    plan_calls, callbacks, run_calls = [], [], []
    plan = SimpleNamespace(query=SimpleNamespace(surface=surface))
    plan.request = lambda **kwargs: callbacks.append(kwargs) or object()
    channel = SimpleNamespace(_eager_ptrs=((1,), (2,)))
    runtime = SimpleNamespace(algorithm="oneshot", world_size=4, single_channel=True,
                              exchange_group=object(), for_stream=lambda: channel,
                              plan=lambda *_args, **kwargs: plan_calls.append(kwargs) or plan)
    monkeypatch.setattr(collectives, "_roce", lambda _: False)
    monkeypatch.setattr(collectives, "declare", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda _: [0, 1, 2, 3])

    def two_call(state, *, payload, out, addend=None):
        run_calls.append(("two", addend is not None))
        return PreparedCall(run=lambda: out.copy_(payload + addend), output=out, capture_safe=False,
                            owners=(state, payload, out))

    monkeypatch.setattr(pcie, "twoshot_prepared_call", two_call)
    source = torch.full((4, 64), 2.0, dtype=torch.bfloat16)
    output = torch.empty_like(source)
    operation = collectives.PreparedAllReduce(source, output, runtime=runtime,
        session=object(), coordinator=object(),
        name="mlp.reduce", has_addend=True)
    assert operation.fused_addend is True
    assert plan_calls == [dict(out=output, has_addend=True)]

    state = SimpleNamespace(query=plan.query,
        bind_input=lambda tensor: run_calls.append(("bind", tensor is source)),
        run_plain=lambda inp, out, addend=None: (run_calls.append(("plain", addend is not None)), out.copy_(inp + addend)))
    prepared = callbacks[0]["prepare_call"](state)
    prepared.run()
    assert torch.equal(output, source)
    assert run_calls == ([("two", True)] if surface == "PCIeTwoShotBF16.all_reduce"
                         else [("bind", True), ("plain", True)])


def test_static_prepared_all_gather_enables_gate(monkeypatch):
    from b12x.comm import pcie
    from hyperflare_recipes.components import collectives

    queries, callbacks, runs = [], [], []
    plan = SimpleNamespace(request=lambda **kwargs: callbacks.append(kwargs) or object())
    runtime = SimpleNamespace(exchange_group=object(), world_size=4, device=torch.device("cpu"),
                              max_batch_size=8, heads_per_rank=1, total_heads=4, query_head_dim=64)
    monkeypatch.setattr(pcie, "query_from_runtime",
                        lambda rt, *, surface, call: queries.append((surface, dict(call))) or "query")
    monkeypatch.setattr(pcie, "plan", lambda query, *, runtime: plan if query == "query" else None)
    monkeypatch.setattr(collectives, "_roce", lambda _: False)
    monkeypatch.setattr(collectives, "declare", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda _: [0, 1, 2, 3])

    source = torch.zeros((2, 64), dtype=torch.bfloat16)
    output = torch.zeros((2, 256), dtype=torch.bfloat16)
    operation = collectives.PreparedAllGather(source, output, runtime=runtime,
        session=object(), coordinator=object(),
        name="logprobs.exchange", has_gate=True)
    assert operation.gated is True
    assert queries[0][0] == "DcpAllToAll.all_gather_heads"
    assert queries[0][1]["has_gate"] is True
    state = SimpleNamespace(run=lambda **kwargs: runs.append(kwargs))
    prepared = callbacks[0]["prepare_call"](state)
    prepared.run()
    assert "has_gate" not in runs[0]
    assert runs[0]["gate"].dtype == torch.int32 and runs[0]["gate"].item() == 1


@pytest.mark.parametrize(
    "case,expect_fused",
    [
        ("legacy_no_addend", False),
        ("oneshot_with_addend", True),
        ("twoshot_without_addend", False),
        ("twoshot_with_addend", True),
        ("predicate_false", False),
        ("predicate_true", True),
        ("has_addend_false", False),
    ],
)
def test_roce_prepared_all_reduce_fused_addend_capability(monkeypatch, case, expect_fused):
    from hyperflare_recipes.components import collectives

    callbacks, run_calls, prime_calls = [], [], []
    plan = SimpleNamespace(request=lambda **kwargs: callbacks.append(kwargs) or object())

    class _BaseRoceRuntime:
        max_size = 1 << 20
        pipe_bytes = 4 << 20
        group = object()
        _group = group

    if case == "legacy_no_addend":
        class _Runtime(_BaseRoceRuntime):
            def all_reduce(self, inp, *, out=None, plan=None):
                run_calls.append(("legacy", inp.clone(), out))
                out.copy_(inp)
                return out
    elif case == "oneshot_with_addend":
        class _Runtime(_BaseRoceRuntime):
            def _uses_pipe(self, nbytes):
                return False

            def _launch_twoshot(self, inp, out, nbytes, prepared, capturing):
                pass

            def all_reduce(self, inp, *, out=None, addend=None, plan=None):
                run_calls.append(("fused", addend is not None))
                out.copy_(inp if addend is None else (inp + addend))
                return out
    elif case == "twoshot_without_addend":
        class _Runtime(_BaseRoceRuntime):
            def _uses_pipe(self, nbytes):
                return True

            def _launch_twoshot(self, inp, out, nbytes, prepared, capturing):
                pass

            def all_reduce(self, inp, *, out=None, addend=None, plan=None):
                run_calls.append(("twoshot_no_addend", addend is not None))
                out.copy_(inp if addend is None else (inp + addend))
                return out
    elif case == "twoshot_with_addend":
        class _Runtime(_BaseRoceRuntime):
            def _uses_pipe(self, nbytes):
                return True

            def _launch_twoshot(self, inp, out, nbytes, prepared, capturing, *, addend=None):
                pass

            def all_reduce(self, inp, *, out=None, addend=None, plan=None):
                run_calls.append(("twoshot_addend", addend is not None))
                out.copy_(inp if addend is None else (inp + addend))
                return out
    elif case == "predicate_false":
        class _Runtime(_BaseRoceRuntime):
            def should_allreduce_addend(self, inp):
                return False

            def all_reduce(self, inp, *, out=None, addend=None, plan=None):
                run_calls.append(("pred_false", addend is not None))
                out.copy_(inp)
                return out
    elif case == "predicate_true":
        class _Runtime(_BaseRoceRuntime):
            def should_allreduce_addend(self, inp):
                return True

            def all_reduce(self, inp, *, out=None, addend=None, plan=None):
                run_calls.append(("pred_true", addend is not None))
                out.copy_(inp if addend is None else (inp + addend))
                return out
    else:
        class _Runtime(_BaseRoceRuntime):
            def all_reduce(self, inp, *, out=None, addend=None, plan=None):
                run_calls.append(("disabled", addend is not None))
                out.copy_(inp)
                return out

    runtime = _Runtime()
    monkeypatch.setattr(collectives, "_roce", lambda rt: rt is runtime)
    monkeypatch.setattr(collectives, "_roce_plan", lambda rt, coord, surface: plan)
    monkeypatch.setattr(collectives, "declare", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda _: [0, 1, 2, 3])

    source = torch.full((4, 64), 2.0, dtype=torch.bfloat16)
    addend = torch.full((4, 64), 3.0, dtype=torch.bfloat16)
    output = torch.empty_like(source)
    operation = collectives.PreparedAllReduce(
        source, output, runtime=runtime, session=object(), coordinator=object(),
        name="mlp.reduce", has_addend=(case != "has_addend_false"),
    )
    assert operation.fused_addend is expect_fused

    if case == "legacy_no_addend":
        class _State:
            def all_reduce(self, inp, *, out=None):
                prime_calls.append(("legacy",))
                out.copy_(inp)
    else:
        class _State:
            def all_reduce(self, inp, *, out=None, addend=None):
                prime_calls.append(("addend", addend is not None))
                out.copy_(inp if addend is None else (inp + addend))

    prepared = callbacks[0]["prepare_call"](_State())
    prepared.run()
    assert torch.equal(output, source)
    if expect_fused:
        assert prime_calls == [("addend", True)]
        assert prepared.owners == (runtime,)
    else:
        assert prime_calls == ([("legacy",)] if case == "legacy_no_addend" else [("addend", False)])
        assert prepared.owners == (runtime,)

    result = operation(source, addend=addend)
    assert torch.equal(result, source + addend)
    if expect_fused:
        assert run_calls[-1][1] is True
    elif case == "legacy_no_addend":
        assert run_calls[-1][0] == "legacy"
    else:
        assert run_calls[-1][1] is False


@pytest.mark.parametrize(
    "world_size,ring,ring_open,shape,dtype,pipe_threshold,slot_bytes,expect_fused",
    [
        # 4-rank closed ring, BF16, one-shot (< pipe_threshold, <= slot_bytes, % 32 == 0) -> True
        (4, True, False, (6, 5120), torch.bfloat16, 1 << 20, 2 << 20, True),
        # Pipelined two-shot size (>= pipe_threshold) -> False
        (4, True, False, (128, 5120), torch.bfloat16, 1 << 20, 2 << 20, False),
        # Exceeds slot_bytes -> False
        (4, True, False, (6, 5120), torch.bfloat16, 1 << 20, 32768, False),
        # Not 32-byte aligned (16 bytes) -> False
        (4, True, False, (1, 8), torch.bfloat16, 1 << 20, 2 << 20, False),
        # Non-BF16 -> False
        (4, True, False, (6, 5120), torch.float32, 1 << 20, 2 << 20, False),
        # Open ring -> False
        (4, False, True, (6, 5120), torch.bfloat16, 1 << 20, 2 << 20, False),
        # Non-ring (direct mesh) -> False
        (4, False, False, (6, 5120), torch.bfloat16, 1 << 20, 2 << 20, False),
        # Non-4-rank closed ring -> False
        (2, True, False, (6, 5120), torch.bfloat16, 1 << 20, 2 << 20, False),
    ],
)
def test_roce_supports_addend_matches_live_ring2_contract(
    world_size, ring, ring_open, shape, dtype, pipe_threshold, slot_bytes, expect_fused
):
    from ignition.components.roce import _preparation as roce_prep
    from ignition.components.roce.roce_oneshot import RoceOneshotAllReduce
    from hyperflare_recipes.components import collectives

    if not hasattr(RoceOneshotAllReduce, "_uses_ring2"):
        pytest.skip("installed ignition predates RoCE ring2 addend/gate support")

    runtime = object.__new__(RoceOneshotAllReduce)
    runtime.world_size = world_size
    runtime.ring = ring
    runtime.ring_open = ring_open
    runtime.max_size = 2 << 20
    runtime.pipe_bytes = 4 << 20
    runtime.pipe_threshold = pipe_threshold
    runtime._slot_bytes = slot_bytes

    source = torch.empty(shape, dtype=dtype)
    assert runtime._uses_ring2(dtype, source.numel() * source.element_size()) is expect_fused
    expected = True if getattr(runtime, "supports_all_peer_auxiliary", False) else expect_fused
    assert collectives._roce_supports_addend(runtime, source) is expected
    assert collectives._accepts_keyword(roce_prep._PreparedRoce.all_reduce, "addend") is True
    assert collectives._accepts_keyword(RoceOneshotAllReduce.all_gather, "gate") is True
    assert collectives._accepts_keyword(RoceOneshotAllReduce._run_prepared_all_gather, "gate") is True
    assert collectives._accepts_keyword(roce_prep._PreparedRoce.all_gather, "gate") is True


def test_roce_supports_addend_prefers_all_peer_auxiliary_over_ring2_fallback():
    from hyperflare_recipes.components import collectives

    class _AllPeerAndRing2Runtime:
        supports_all_peer_auxiliary = True

        def all_reduce(self, inp, *, out=None, addend=None, plan=None):
            return out

        def _uses_ring2(self, dtype, nbytes):
            return False

    class _Ring2OnlyRuntime:
        supports_all_peer_auxiliary = False

        def all_reduce(self, inp, *, out=None, addend=None, plan=None):
            return out

        def _uses_ring2(self, dtype, nbytes):
            return nbytes % 32 == 0

    small_16b = torch.empty((1, 8), dtype=torch.bfloat16)
    wide_32b = torch.empty((1, 16), dtype=torch.bfloat16)
    assert collectives._roce_supports_addend(_AllPeerAndRing2Runtime(), small_16b) is True
    assert collectives._roce_supports_addend(_Ring2OnlyRuntime(), small_16b) is False
    assert collectives._roce_supports_addend(_Ring2OnlyRuntime(), wide_32b) is True


@pytest.mark.parametrize(
    "has_gate,runtime_supports_gate,expect_gated",
    [
        (True, True, True),
        (True, False, False),
        (False, True, False),
    ],
)
def test_roce_prepared_all_gather_gate_wiring_and_fx(
    monkeypatch, has_gate, runtime_supports_gate, expect_gated
):
    from torch.fx.experimental.proxy_tensor import make_fx
    from hyperflare_recipes.components import collectives

    callbacks, prime_calls, run_calls = [], [], []
    plan = SimpleNamespace(request=lambda **kwargs: callbacks.append(kwargs) or object())

    if runtime_supports_gate:
        class _RoceGatherRuntime:
            world_size = 4
            max_gather_bytes = 1 << 20
            group = object()
            _group = group

            def run_prepared_all_gather(self, inp, *, prepared, dim=-1, out=None, gate=None):
                prime_calls.append((dim, gate))
                return out

            _run_prepared_all_gather = run_prepared_all_gather

            def all_gather(self, inp, *, dim=-1, out=None, gate=None, plan=None):
                run_calls.append((dim, gate, plan))
                return out
    else:
        class _RoceGatherRuntime:
            world_size = 4
            max_gather_bytes = 1 << 20
            group = object()
            _group = group

            def run_prepared_all_gather(self, inp, *, prepared, dim=-1, out=None):
                prime_calls.append((dim, None))
                return out

            _run_prepared_all_gather = run_prepared_all_gather

            def all_gather(self, inp, *, dim=-1, out=None, plan=None):
                run_calls.append((dim, None, plan))
                return out

    runtime = _RoceGatherRuntime()
    monkeypatch.setattr(collectives, "_roce", lambda rt: rt is runtime)
    monkeypatch.setattr(collectives, "_roce_plan", lambda rt, coord, surface: plan)
    monkeypatch.setattr(collectives, "declare", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda _: [0, 1, 2, 3])

    source = torch.zeros((2, 64), dtype=torch.bfloat16)
    output = torch.zeros((2, 256), dtype=torch.bfloat16)
    operation = collectives.PreparedAllGather(
        source, output, runtime=runtime, session=object(), coordinator=object(),
        name="logprobs.exchange", has_gate=has_gate,
    )
    assert operation.roce is True
    assert operation.gated is expect_gated

    prepared = callbacks[0]["prepare_call"](object())
    prepared.run()
    assert len(prime_calls) == 1 and prime_calls[0][0] == -1
    if expect_gated:
        prime_gate = prime_calls[0][1]
        assert prime_gate is not None and prime_gate.dtype == torch.int32 and prime_gate.shape == (1,)
        assert prime_gate.item() == 1
        assert prepared.owners == (runtime, prime_gate)
    else:
        assert prime_calls[0][1] is None
        assert prepared.owners == (runtime,)

    gate = torch.zeros((1,), dtype=torch.int32)
    operation(source, gate=gate)
    assert len(run_calls) == 1 and run_calls[0][0] == -1 and run_calls[0][2] is plan
    assert run_calls[0][1] is (gate if expect_gated else None)

    traced = make_fx(lambda src, g: operation(src, gate=g), tracing_mode="fake", _allow_non_fake_inputs=True)(
        source, gate
    )
    targets = [str(node.target) for node in traced.graph.nodes if node.op == "call_function"]
    if expect_gated:
        assert any("pcie_all_gather_gated" in t for t in targets)
    else:
        assert any("pcie_all_gather" in t and "gated" not in t for t in targets)
