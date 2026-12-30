# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime row operands, contract validation, and SM120 codegen checks for PreparedTokenState."""

import os
import pathlib
import subprocess
import tempfile
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode

from hyperflare_recipes.components import token_state as ts_mod
from hyperflare_recipes.components.token_state import PreparedTokenState, _consume, _gather


def _fake_cuda_bundle(capacity: int = 4, rows: int = 4, tok_cap: int = 16, *, with_history: bool = True, shared_backing: bool = False):
    dev = torch.device("cuda:0")
    if shared_backing:
        backing = torch.empty((capacity + 2, 128), dtype=torch.int64, device=dev)
        consumed = backing[1 : 1 + capacity, 0]
        history = backing[1 : 1 + capacity, 1:3] if with_history else None
    else:
        consumed = torch.empty((capacity,), dtype=torch.int64, device=dev)
        history = torch.empty((capacity, 2), dtype=torch.int64, device=dev) if with_history else None
    state = SimpleNamespace(
        capacity=capacity,
        generation=torch.empty((capacity,), dtype=torch.int64, device=dev),
        status=torch.empty((capacity,), dtype=torch.int32, device=dev),
        error_code=torch.empty((capacity,), dtype=torch.int32, device=dev),
        pending_token=torch.empty((capacity,), dtype=torch.int64, device=dev),
        consumed_tokens=consumed,
    )
    tokens = torch.empty((tok_cap,), dtype=torch.int64, device=dev)
    spans = torch.empty((rows + 1,), dtype=torch.int32, device=dev)
    slots = torch.empty((rows,), dtype=torch.int32, device=dev)
    epochs = torch.empty((rows,), dtype=torch.int64, device=dev)
    live = torch.empty((1,), dtype=torch.int32, device=dev)
    return state, tokens, spans, slots, epochs, live, history


@pytest.mark.parametrize("dynamic", [False, True])
def test_functional_token_state_routes_row_operands(monkeypatch, dynamic):
    from ignition.preparation import triton as prepared_triton

    operation = PreparedTokenState.__new__(PreparedTokenState)
    rows = torch.tensor([3], dtype=torch.int32)
    generations = torch.tensor([7], dtype=torch.int64)
    live = torch.tensor([1], dtype=torch.int32)
    tokens = torch.tensor([11], dtype=torch.int64)
    boundaries = torch.tensor([0, 1], dtype=torch.int32)
    operation.state = SimpleNamespace(generation=torch.zeros(4, dtype=torch.int64))
    operation._rows, operation._token_capacity, operation._prepared = 1, 1, True
    state_values = tuple(torch.zeros(4, dtype=torch.int64) for _ in range(4))
    operation.pending_tokens = torch.empty(1, dtype=torch.int64)
    operation.positions = torch.empty(1, dtype=torch.int64)
    operation.history = None
    operation.active = torch.empty(1, dtype=torch.int32)
    operation._gather_args = (rows, generations, live, *state_values, None,
        operation.pending_tokens, operation.positions, None, operation.active, 1, 1, 0, False, 0, 4)
    operation._consume_args = (tokens, boundaries, rows, generations, live, *state_values,
                               None, 1, 1, 1, 0, False, 4)
    operation._gather = SimpleNamespace(kernel="gather", compiled=None, args=operation._gather_args,
                                        grid=(1, 1, 1), options={})
    operation._consume = SimpleNamespace(kernel="consume", compiled=None, args=operation._consume_args,
                                         grid=(1, 1, 1), options={})
    launches = []
    monkeypatch.setattr(prepared_triton, "launch_triton", lambda kernel, compiled, args, grid, **options:
                        launches.append((kernel, args)))
    operation.functional(dynamic_inputs=dynamic)
    replacement_rows = torch.tensor([1], dtype=torch.int32)
    replacement_generations = torch.tensor([9], dtype=torch.int64)
    replacement_live = torch.tensor([0], dtype=torch.int32)
    if dynamic:
        assert operation._gather_inputs[:3] == (None, None, None)
        assert operation._consume_inputs[:3] == (None, None, None)
        with pytest.raises(ValueError, match="runtime row operands"):
            operation.gather()
        with pytest.raises(ValueError, match="row_slot_ids"):
            operation.gather(replacement_rows.to(torch.int64), replacement_generations, replacement_live)
        operands = dict(row_slot_ids=replacement_rows, row_generations=replacement_generations,
                        live_rows=replacement_live)
    else:
        operands = {}
    operation.gather(**operands)
    operation.consume(tokens, boundaries, **operands)
    expected = (replacement_rows, replacement_generations, replacement_live) if dynamic else (rows, generations, live)
    assert all(actual is wanted for actual, wanted in zip(launches[0][1][:3], expected, strict=True))
    assert all(actual is wanted for actual, wanted in zip(launches[1][1][2:5], expected, strict=True))


def test_token_state_init_validates_contracts_strides_overlap_and_buffers():
    with FakeTensorMode():
        state, tokens, spans, slots, epochs, live, history = _fake_cuda_bundle(capacity=6, rows=4)
        # Valid non-power-of-two capacity succeeds.
        op = PreparedTokenState(state, tokens, spans, slots, epochs, live, history=history, history_pad_id=(1 << 40) + 7)
        assert op.pending_tokens.shape == (4,)
        assert op.history.shape == (4, 2)

        # Legitimate disjoint shared-backing layout (backing[1:5, 0] vs backing[1:5, 1:3]) succeeds.
        sh_state, sh_tok, sh_spans, sh_slots, sh_epochs, sh_live, sh_hist = _fake_cuda_bundle(
            capacity=4, rows=4, shared_backing=True
        )
        PreparedTokenState(sh_state, sh_tok, sh_spans, sh_slots, sh_epochs, sh_live, history=sh_hist)

        # Single-slot history with stride (1, 1) has only one row and no cross-row overlap.
        one_state, one_tok, one_spans, one_slots, one_epochs, one_live, _ = _fake_cuda_bundle(capacity=1, rows=1)
        one_hist = torch.empty((2,), dtype=torch.int64, device="cuda:0").as_strided((1, 2), (1, 1))
        PreparedTokenState(one_state, one_tok, one_spans, one_slots, one_epochs, one_live, history=one_hist)

        # Invalid history_pad_id (bool, float, out-of-range int64).
        for bad_pad in (True, 1.5, 1 << 63, -(1 << 63) - 1):
            with pytest.raises(ValueError, match="history_pad_id"):
                PreparedTokenState(state, tokens, spans, slots, epochs, live, history=history, history_pad_id=bad_pad)

        # Non-tensor operands raise TypeError.
        with pytest.raises(TypeError, match="row_slot_ids"):
            PreparedTokenState(state, tokens, spans, [0, 1, 2, 3], epochs, live)
        with pytest.raises(TypeError, match="token_ids"):
            PreparedTokenState(state, [1, 2, 3], spans, slots, epochs, live)
        with pytest.raises(TypeError, match="state.generation"):
            PreparedTokenState(SimpleNamespace(capacity=6, generation=None), tokens, spans, slots, epochs, live)

        # Overlapping history stride (1, 1) when capacity > 1 is rejected.
        bad_hist_overlap = torch.empty((16,), dtype=torch.int64, device="cuda:0").as_strided((6, 2), (1, 1))
        with pytest.raises(ValueError, match="non-overlapping positive row stride"):
            PreparedTokenState(state, tokens, spans, slots, epochs, live, history=bad_hist_overlap)

        # Non-contiguous history columns rejected.
        bad_hist_col = torch.empty((6, 4), dtype=torch.int64, device="cuda:0")[:, ::2]
        with pytest.raises(ValueError, match="non-overlapping positive row stride"):
            PreparedTokenState(state, tokens, spans, slots, epochs, live, history=bad_hist_col)

        # Zero-stride broadcast state.consumed_tokens rejected.
        bad_consumed = torch.empty((1,), dtype=torch.int64, device="cuda:0").expand(6)
        bad_state = SimpleNamespace(**{**state.__dict__, "consumed_tokens": bad_consumed})
        with pytest.raises(ValueError, match="consumed_tokens requires positive row stride"):
            PreparedTokenState(bad_state, tokens, spans, slots, epochs, live, history=history)

        # Shared-backing actual element overlap between consumed_tokens and history is rejected.
        backing = torch.empty((8, 128), dtype=torch.int64, device="cuda:0")
        overlap_state = SimpleNamespace(**{**sh_state.__dict__, "consumed_tokens": backing[1:5, 1]})
        with pytest.raises(ValueError, match="must not overlap: state.consumed_tokens and history"):
            PreparedTokenState(overlap_state, sh_tok, sh_spans, sh_slots, sh_epochs, sh_live, history=backing[1:5, 1:3])
        overlap_state2 = SimpleNamespace(**{**sh_state.__dict__, "consumed_tokens": backing[1:5, 2]})
        with pytest.raises(ValueError, match="must not overlap: state.consumed_tokens and history"):
            PreparedTokenState(overlap_state2, sh_tok, sh_spans, sh_slots, sh_epochs, sh_live, history=backing[1:5, 1:3])

        # Input token_ids overlapping mutable history or pending_token is rejected.
        aliased_tok = history.view(-1)
        with pytest.raises(ValueError, match="overlaps input: history and token_ids"):
            PreparedTokenState(state, aliased_tok, spans, slots, epochs, live, history=history)
        aliased_tok_pending = state.pending_token
        with pytest.raises(ValueError, match="overlaps input: state.pending_token and token_ids"):
            PreparedTokenState(state, aliased_tok_pending, spans, slots, epochs, live, history=history)

        # Custom buffers allocator returning overlapping output buffers is rejected.
        shared_out = torch.empty((16,), dtype=torch.int64, device="cuda:0")

        class _AliasingBuffers:
            def zeros(self, shape, dtype):
                if dtype == torch.int64 and shape == (4,):
                    return shared_out[:4]
                return torch.empty(shape, dtype=dtype, device="cuda:0")

        with pytest.raises(ValueError, match="must not overlap: pending_tokens and positions"):
            PreparedTokenState(state, tokens, spans, slots, epochs, live, buffers=_AliasingBuffers())

        # Cross-kernel aliasing from custom buffers allocator (gather outputs vs consume inputs/error_code).
        for alias_target, alias_shape, alias_dtype, expected_msg in (
            (tokens[:4], (4,), torch.int64, "overlaps input: pending_tokens and token_ids"),
            (spans[:4], (4,), torch.int32, "overlaps input: active and cu_seqlens"),
            (state.error_code[:4], (4,), torch.int32, "overlaps input: active and state.error_code"),
        ):
            class _CrossKernelAliasBuffers:
                def __init__(self, target, shape, dtype):
                    self.target, self.shape, self.dtype = target, shape, dtype
                    self.used = False

                def zeros(self, shape, dtype):
                    if not self.used and shape == self.shape and dtype == self.dtype:
                        self.used = True
                        return self.target
                    return torch.empty(shape, dtype=dtype, device="cuda:0")

            with pytest.raises(ValueError, match=expected_msg):
                PreparedTokenState(
                    state,
                    tokens,
                    spans,
                    slots,
                    epochs,
                    live,
                    buffers=_CrossKernelAliasBuffers(alias_target, alias_shape, alias_dtype),
                )

        # Lazy-negated view rejected.
        with pytest.raises(ValueError, match="lazy-negated"):
            PreparedTokenState(state, tokens._neg_view(), spans, slots, epochs, live)

    # Concrete CPU alignment and non-strided / nested / mixed FakeTensorMode checks.
    raw = bytearray(64)
    unaligned = torch.frombuffer(memoryview(raw)[1:33], dtype=torch.int64)
    with pytest.raises(ValueError, match="naturally aligned"):
        ts_mod._check_operand(unaligned, (4,), torch.int64, torch.device("cpu"), "token_ids")
    sparse = torch.zeros((4,), dtype=torch.int64).to_sparse()
    with pytest.raises(ValueError, match="strided non-nested"):
        ts_mod._check_operand(sparse, (4,), torch.int64, torch.device("cpu"), "token_ids")
    nested = torch.nested.nested_tensor([torch.zeros((2,), dtype=torch.int64)])
    with pytest.raises(ValueError, match="strided non-nested"):
        ts_mod._check_operand(nested, (2,), torch.int64, torch.device("cpu"), "token_ids")

    m1, m2 = FakeTensorMode(), FakeTensorMode()
    real_cpu = torch.zeros((4,), dtype=torch.int64)
    with m1:
        f1 = torch.empty((4,), dtype=torch.int64, device="cpu")
    with m2:
        f2 = torch.empty((4,), dtype=torch.int64, device="cpu")
        with pytest.raises(ValueError, match="mix real tensors and FakeTensors"):
            ts_mod._check_fake_modes(f2, real_cpu)
        with pytest.raises(ValueError, match="share one FakeTensorMode"):
            ts_mod._check_fake_modes(f1, f2)


def test_token_state_lifecycle_prepare_idempotence_and_functional_overlap(monkeypatch):
    from ignition.preparation import triton as prepared_triton

    compile_calls = []

    def _fake_compile(kernel, args, grid):
        compile_calls.append(kernel)
        if len(compile_calls) == 2 and getattr(_fake_compile, "fail_second", False):
            raise RuntimeError("simulated second compile failure")
        return SimpleNamespace(kernel=kernel, compiled=lambda *_a: None, args=args, grid=grid, options={})

    launches = []
    monkeypatch.setattr(ts_mod, "_compile", _fake_compile)
    monkeypatch.setattr(prepared_triton, "launch_triton", lambda kernel, compiled, args, grid, **opts: launches.append((kernel, args)))

    with FakeTensorMode():
        state, tokens, spans, slots, epochs, live, history = _fake_cuda_bundle(capacity=6, rows=4)
        op = PreparedTokenState(state, tokens, spans, slots, epochs, live, history=history)

        # Calls before prepare() raise RuntimeError.
        with pytest.raises(RuntimeError, match="prepare\\(\\) must complete"):
            op.functional()
        with pytest.raises(RuntimeError, match="prepare\\(\\) must complete"):
            op.gather()
        with pytest.raises(RuntimeError, match="prepare\\(\\) must complete"):
            op.consume()

        # Partial compile failure leaves _prepared == False so retry works cleanly.
        _fake_compile.fail_second = True
        with pytest.raises(RuntimeError, match="simulated second compile failure"):
            op.prepare()
        assert not op._prepared
        _fake_compile.fail_second = False
        compile_calls.clear()

        # prepare() compiles once and is idempotent both before and after functional().
        op.prepare()
        assert len(compile_calls) == 2
        op.prepare()
        assert len(compile_calls) == 2

        # Bound gather/consume reject runtime operands.
        with pytest.raises(ValueError, match="require functional token state"):
            op.gather(row_slot_ids=slots)
        with pytest.raises(ValueError, match="require functional token state"):
            op.consume(tokens, spans)

        # dynamic_inputs must be strictly bool.
        with pytest.raises(ValueError, match="dynamic_inputs must be a bool"):
            op.functional(dynamic_inputs=1)

        # functional(False) -> functional(False) -> functional(True) -> prepare() all valid;
        # functional(True) -> functional(False) rejected.
        op.functional(dynamic_inputs=False)
        op.prepare()
        assert len(compile_calls) == 2
        op.functional(dynamic_inputs=False)
        op.functional(dynamic_inputs=True)
        op.functional(dynamic_inputs=True)
        with pytest.raises(ValueError, match="cannot revert to bound row operands"):
            op.functional(dynamic_inputs=False)

        # Functional consume rejects runtime input overlapping mutable state or lazy-negated views.
        state2, tokens2, spans2, slots2, epochs2, live2, history2 = _fake_cuda_bundle(capacity=6, rows=4, tok_cap=12)
        op2 = PreparedTokenState(state2, tokens2, spans2, slots2, epochs2, live2, history=history2)
        op2.prepare()
        op2.functional(dynamic_inputs=True)
        with pytest.raises(ValueError, match="overlaps input: history and token_ids"):
            op2.consume(history2.view(-1), spans2, row_slot_ids=slots2, row_generations=epochs2, live_rows=live2)
        with pytest.raises(ValueError, match="lazy-negated"):
            op2.consume(tokens2._neg_view(), spans2, row_slot_ids=slots2, row_generations=epochs2, live_rows=live2)

    # Traced make_fx and compiled graphs preserve the consume overlap guard across runtime calls.
    from torch.fx.experimental.proxy_tensor import make_fx

    st_cpu = torch.zeros((4,), dtype=torch.int32)
    err_cpu = torch.zeros((4,), dtype=torch.int32)
    pend_cpu = torch.full((4,), -1, dtype=torch.int64)
    cons_cpu = torch.zeros((4,), dtype=torch.int64)
    hist_cpu = torch.zeros((4, 2), dtype=torch.int64)
    tok_ok = torch.zeros((8,), dtype=torch.int64)
    tok_alias = hist_cpu.view(-1)
    cu_cpu = torch.zeros((5,), dtype=torch.int32)
    sl_cpu = torch.zeros((4,), dtype=torch.int32)
    ep_cpu = torch.zeros((4,), dtype=torch.int64)
    lv_cpu = torch.zeros((1,), dtype=torch.int32)
    gen_cpu = torch.zeros((4,), dtype=torch.int64)

    def _guard_fn(st, err, pend, cons, hist, toks, cu, sl, ep, lv, gen):
        ts_mod._guard_consume(
            st,
            [err, pend, cons, hist],
            [toks, cu, sl, ep, lv, gen],
            "state.status,state.error_code,state.pending_token,state.consumed_tokens,history",
            "token_ids,cu_seqlens,row_slot_ids,row_generations,live_rows,state.generation",
        )
        return toks + 0

    ok_args = (st_cpu, err_cpu, pend_cpu, cons_cpu, hist_cpu, tok_ok, cu_cpu, sl_cpu, ep_cpu, lv_cpu, gen_cpu)
    bad_args = (st_cpu, err_cpu, pend_cpu, cons_cpu, hist_cpu, tok_alias, cu_cpu, sl_cpu, ep_cpu, lv_cpu, gen_cpu)
    raw_guard = bytearray(80)
    tok_misaligned = torch.frombuffer(memoryview(raw_guard)[1:65], dtype=torch.int64)
    misaligned_args = (st_cpu, err_cpu, pend_cpu, cons_cpu, hist_cpu, tok_misaligned, cu_cpu, sl_cpu, ep_cpu, lv_cpu, gen_cpu)
    for mode in ("fake", "real"):
        gm = make_fx(_guard_fn, tracing_mode=mode)(*ok_args)
        assert gm(*ok_args).shape == tok_ok.shape
        with pytest.raises(ValueError, match="overlaps input: history and token_ids"):
            gm(*bad_args)
        with pytest.raises(ValueError, match="naturally aligned"):
            gm(*misaligned_args)
    torch._dynamo.reset()
    compiled_guard = torch.compile(_guard_fn, backend="eager", fullgraph=True, dynamic=False)
    assert compiled_guard(*ok_args).shape == tok_ok.shape
    with torch._dynamo.config.patch(error_on_recompile=True):
        with pytest.raises(ValueError, match="overlaps input: history and token_ids"):
            compiled_guard(*bad_args)
        with pytest.raises(ValueError, match="naturally aligned"):
            compiled_guard(*misaligned_args)
    torch._dynamo.reset()

    # End-to-end functional gather() emits the guard covering all 4 outputs and all 8 inputs.
    captured_gather_guards = []
    orig_guard = ts_mod._guard_consume

    def _spy_guard(anchor, other_writes, reads, write_names, read_names):
        captured_gather_guards.append((write_names, read_names))
        return orig_guard(anchor, other_writes, reads, write_names, read_names)

    op_g = PreparedTokenState.__new__(PreparedTokenState)
    op_g.state = SimpleNamespace(generation=gen_cpu)
    op_g._rows, op_g._token_capacity, op_g._prepared = 4, 8, True
    op_g.pending_tokens = torch.empty(4, dtype=torch.int64)
    op_g.positions = torch.empty(4, dtype=torch.int64)
    op_g.history = torch.empty((4, 2), dtype=torch.int64)
    op_g.active = torch.empty(4, dtype=torch.int32)
    op_g._gather_args = (
        sl_cpu, ep_cpu, lv_cpu, gen_cpu, st_cpu, pend_cpu, cons_cpu, hist_cpu,
        op_g.pending_tokens, op_g.positions, op_g.history, op_g.active, 4, 1, 2, True, 0, 4,
    )
    op_g._consume_args = (
        tok_ok, cu_cpu, sl_cpu, ep_cpu, lv_cpu, gen_cpu, st_cpu, err_cpu, pend_cpu, cons_cpu, hist_cpu,
        4, 8, 1, 2, True, 4,
    )
    op_g._gather = SimpleNamespace(kernel="gather", compiled=None, args=op_g._gather_args, grid=(4, 1, 1), options={})
    op_g._consume = SimpleNamespace(kernel="consume", compiled=None, args=op_g._consume_args, grid=(4, 1, 1), options={})
    op_g.functional(dynamic_inputs=True)

    with monkeypatch.context() as mp:
        mp.setattr(ts_mod, "_guard_consume", _spy_guard)
        mp.setattr(torch.compiler, "is_compiling", lambda: True)
        op_g.gather(sl_cpu, ep_cpu, lv_cpu)
        assert captured_gather_guards == [(
            "pending_tokens,positions,packed_history,active",
            "row_slot_ids,row_generations,live_rows,state.generation,state.status,state.pending_token,state.consumed_tokens,history",
        )]
        # A misaligned retained state tensor or misaligned runtime row operand is caught by the gather guard.
        raw_ep = bytearray(48)
        ep_misaligned = torch.frombuffer(memoryview(raw_ep)[1:33], dtype=torch.int64)
        with pytest.raises(ValueError, match="row_generations requires naturally aligned"):
            op_g.gather(sl_cpu, ep_misaligned, lv_cpu)
        raw_hist = bytearray(80)
        hist_misaligned = torch.frombuffer(memoryview(raw_hist)[1:65], dtype=torch.int64).view(4, 2)
        op_g._gather_inputs = (*op_g._gather_inputs[:7], hist_misaligned)
        with pytest.raises(ValueError, match="history requires naturally aligned"):
            op_g.gather(sl_cpu, ep_cpu, lv_cpu)


def test_token_state_launch_device_context_and_faketensor_scoping(monkeypatch):
    from ignition.preparation import triton as prepared_triton

    active_devices: list[torch.device] = []

    class _RecordingCudaDevice:
        def __init__(self, dev):
            self.dev = dev

        def __enter__(self):
            active_devices.append(self.dev)
            return self

        def __exit__(self, exc_type, exc, tb):
            popped = active_devices.pop()
            assert popped == self.dev
            return False

    def _forbid_cuda_device(dev):
        raise AssertionError(f"torch.cuda.device({dev}) must not be entered")

    dev1 = torch.device("cuda:1")
    with FakeTensorMode():
        fake_c1 = torch.empty((4,), dtype=torch.int64, device=dev1)
    # Escaped FakeTensor and FunctionalTensor-wrapped escaped FakeTensor both skip cuda.device.
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "device", _forbid_cuda_device)
        mp.setattr(ts_mod, "_cuda_is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 2)
        with ts_mod._launch_device_context(dev1, fake_c1):
            pass
        with FunctionalTensorMode():
            wrapped = FunctionalTensor.to_functional(fake_c1)
            with ts_mod._launch_device_context(dev1, wrapped):
                pass

        # Unavailable CUDA and out-of-range ordinal under Dynamo skip cuda.device.
        mp.setattr(torch.compiler, "is_dynamo_compiling", lambda: True)
        mp.setattr(ts_mod, "_cuda_is_available", lambda: False)
        with ts_mod._launch_device_context(dev1, fake_c1):
            pass
        mp.setattr(ts_mod, "_cuda_is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 1)
        with ts_mod._launch_device_context(dev1, fake_c1):
            pass

        # In-range ordinal under Dynamo enters/exits cleanly.
        mp.setattr(torch.cuda, "device", _RecordingCudaDevice)
        mp.setattr(torch.cuda, "device_count", lambda: 2)
        with ts_mod._launch_device_context(dev1, fake_c1):
            assert active_devices == [dev1]
        assert not active_devices

        # Real non-fake tensor skips CPU and enters/exits CUDA cleanly.
        mp.setattr(torch.compiler, "is_dynamo_compiling", lambda: False)
        real_cpu = torch.empty((4,), dtype=torch.int64)
        with ts_mod._launch_device_context(torch.device("cpu"), real_cpu):
            assert not active_devices
        with ts_mod._launch_device_context(dev1, real_cpu):
            assert active_devices == [dev1]
        assert not active_devices

    # End-to-end FakeTensorMode cuda:1 prepare/gather/consume never touches torch.cuda.device.
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "device", _forbid_cuda_device)
        mp.setattr(ts_mod, "_cuda_is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 1)
        mp.setattr(ts_mod, "_compile", lambda k, a, g: SimpleNamespace(kernel=k, compiled=lambda *_a: None, args=a, grid=g, options={}))
        mp.setattr(prepared_triton, "launch_triton", lambda *_a, **_kw: None)
        with FakeTensorMode():
            dev_c1 = torch.device("cuda:1")
            state = SimpleNamespace(
                capacity=3,
                generation=torch.empty((3,), dtype=torch.int64, device=dev_c1),
                status=torch.empty((3,), dtype=torch.int32, device=dev_c1),
                error_code=torch.empty((3,), dtype=torch.int32, device=dev_c1),
                pending_token=torch.empty((3,), dtype=torch.int64, device=dev_c1),
                consumed_tokens=torch.empty((3,), dtype=torch.int64, device=dev_c1),
            )
            tokens = torch.empty((8,), dtype=torch.int64, device=dev_c1)
            spans = torch.empty((4,), dtype=torch.int32, device=dev_c1)
            slots = torch.empty((3,), dtype=torch.int32, device=dev_c1)
            epochs = torch.empty((3,), dtype=torch.int64, device=dev_c1)
            live = torch.empty((1,), dtype=torch.int32, device=dev_c1)
            hist = torch.empty((3, 2), dtype=torch.int64, device=dev_c1)
            op = PreparedTokenState(state, tokens, spans, slots, epochs, live, history=hist)
            op.prepare()
            op.functional(dynamic_inputs=True)
            pending, pos, h_out, active = op.gather(slots, epochs, live)
            assert pending.device == dev_c1 and pos.device == dev_c1 and h_out.device == dev_c1 and active.device == dev_c1
            op.consume(tokens, spans, row_slot_ids=slots, row_generations=epochs, live_rows=live)


@pytest.mark.parametrize("rows,slots", [(1, 1), (3, 3), (3, 6), (6, 6), (12, 12), (24, 24), (64, 64), (1536, 1536)])
@pytest.mark.parametrize("with_history", [False, True])
def test_token_state_sm120_ttir_ptx_non_pow2_and_zero_spills(rows, slots, with_history):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation is unavailable under TRITON_INTERPRET=1")
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    ptxas = pathlib.Path(triton.__file__).parent / "backends/nvidia/bin/ptxas-blackwell"
    if not ptxas.is_file():
        pytest.skip("bundled ptxas-blackwell is unavailable")

    target = GPUTarget("cuda", 120, 32)
    gather_sig = {
        "Slots": "*i32",
        "Epochs": "*i64",
        "Live": "*i32",
        "Generation": "*i64",
        "Status": "*i32",
        "Pending": "*i64",
        "Consumed": "*i64",
        "History": "*i64" if with_history else "constexpr",
        "PackedPending": "*i64",
        "PackedPositions": "*i64",
        "PackedHistory": "*i64" if with_history else "constexpr",
        "PackedActive": "*i32",
    }
    gather_consts = {
        "ROWS": rows,
        "CS": 128,
        "HS": 128 if with_history else 0,
        "HISTORY": with_history,
        "PAD": (1 << 40) + 7,
        "SLOTS": slots,
    }
    if not with_history:
        gather_consts["History"] = None
        gather_consts["PackedHistory"] = None

    consume_sig = {
        "Tokens": "*i64",
        "CuSeq": "*i32",
        "Slots": "*i32",
        "Epochs": "*i64",
        "Live": "*i32",
        "Generation": "*i64",
        "Status": "*i32",
        "Error": "*i32",
        "Pending": "*i64",
        "Consumed": "*i64",
        "History": "*i64" if with_history else "constexpr",
    }
    consume_consts = {
        "ROWS": rows,
        "CAPACITY": 4096,
        "CS": 128,
        "HS": 128 if with_history else 0,
        "HISTORY": with_history,
        "SLOTS": slots,
    }
    if not with_history:
        consume_consts["History"] = None

    for name, kernel, sig, consts in (
        ("gather", _gather, gather_sig, gather_consts),
        ("consume", _consume, consume_sig, consume_consts),
    ):
        compiled = triton_compile(
            ASTSource(fn=kernel, signature=sig, constexprs=consts),
            target=target,
            options={"num_warps": 4, "enable_fp_fusion": False},
        )
        ttir = compiled.asm["ttir"]
        assert "tt.addptr" in ttir, f"{name} TTIR missing tt.addptr"
        assert "tt.divisibility" not in ttir, f"{name} unexpectedly specialized pointer alignment:\n{ttir}"
        with tempfile.TemporaryDirectory() as td:
            ptx_path = pathlib.Path(td) / f"{name}.ptx"
            cubin_path = pathlib.Path(td) / f"{name}.cubin"
            ptx_path.write_text(compiled.asm["ptx"], encoding="utf-8")
            subprocess.run(
                [str(ptxas), "--gpu-name=sm_120a", "--warn-on-spills", "--warning-as-error", str(ptx_path), "-o", str(cubin_path)],
                check=True,
                capture_output=True,
                text=True,
            )
