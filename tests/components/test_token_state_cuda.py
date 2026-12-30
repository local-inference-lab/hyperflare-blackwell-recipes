# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native token consumption with and without recipe-owned previous-token history."""

import os

import pytest
import torch

from ignition.components.sampling import DeviceRequestState, RequestAdmission
from hyperflare_recipes.components.token_state import PreparedTokenState
from ignition.preparation.compilation import compile_forward
from ignition.preparation.graphs import PreparedGraphBundle

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device")


@pytest.mark.parametrize("with_history", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
@torch.no_grad()
def test_packed_consumption_and_pending_guards(with_history, compiled):
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    state = DeviceRequestState.allocate("cuda", vocab_size=154880)
    history = torch.zeros((4, 2), dtype=torch.int64, device="cuda") if with_history else None
    tokens = torch.arange(65, dtype=torch.int64, device="cuda")
    spans = torch.tensor([0, 63, 64, 64, 65], dtype=torch.int32, device="cuda")
    slots = torch.tensor([2, 0, 3, 1], dtype=torch.int32, device="cuda")
    epochs = torch.full((4,), 7, dtype=torch.int64, device="cuda")
    live = torch.full((1,), 4, dtype=torch.int32, device="cuda")
    operation = PreparedTokenState(state, tokens, spans, slots, epochs, live,
                                   history=history, history_pad_id=99)
    operation.prepare()

    def forward():
        operation.gather()
        operation.consume()

    call = compile_forward(forward) if compiled else forward
    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    bundle = PreparedGraphBundle(device=0, graphs={"consume": graph}, buffers={"tokens": tokens},
        resources=(state, history, operation, call, spans, slots, epochs, live))
    worker = bundle.start_worker()
    try:
        for fault in (None, "pending", "duplicate", "stale"):
            slots.copy_(torch.tensor([2, 0, 3, 1], dtype=torch.int32))
            epochs.fill_(7)
            for slot in range(4):
                state.admit(slot, RequestAdmission(7, 13), [5, 6, 7], consumed_tokens=3)
            state.pending_token[1] = 64
            if history is not None:
                history.copy_(torch.tensor([[5, 6]] * 4))
            expected_counts = [4, 4, 66, 3]
            expected_status = [1] * 4
            expected_errors = [0] * 4
            expected_history = [[6, 63], [6, 64], [61, 62], [5, 6]]
            if fault == "pending":
                state.pending_token[2] = 0
                expected_counts[2], expected_status[2], expected_errors[2] = 3, 3, 3
                expected_history[2] = [5, 6]
            elif fault == "duplicate":
                slots[1] = 2
                expected_counts[0], expected_counts[2] = 3, 3
                expected_status[2], expected_errors[2] = 3, 4
                expected_history[0] = expected_history[2] = [5, 6]
            elif fault == "stale":
                epochs[0] = 6
                expected_counts[2] = 3
                expected_history[2] = [5, 6]
            torch.cuda.synchronize()
            before = torch.cuda.memory_stats()
            ticket = worker.submit(0)
            completion = worker.poll(timeout_ms=30000)
            assert completion is not None and completion.ticket == ticket and completion.error is None
            after = torch.cuda.memory_stats()
            for key in ("allocation.all.allocated", "allocation.all.freed", "segment.all.allocated", "segment.all.freed"):
                assert before[key] == after[key], key
            assert state.consumed_tokens.cpu().tolist() == expected_counts
            assert state.status.cpu().tolist() == expected_status
            assert state.error_code.cpu().tolist() == expected_errors
            assert state.pending_token[1] == -1
            assert state.histogram.sum() == 12 and not state.rng_counter.count_nonzero()
            if history is None:
                assert operation.history is None
            else:
                assert history.cpu().tolist() == expected_history
                gathered = [[99, 99] if fault == "stale" and row == 0 else [5, 6] for row in range(4)]
                assert operation.history.cpu().tolist() == gathered
    finally:
        worker.close()
        graph.reset()


@pytest.mark.parametrize("capacity,rows", [(3, 3), (6, 4), (12, 9)])
@pytest.mark.parametrize("with_history", [False, True])
@torch.no_grad()
def test_non_pow2_capacities_and_strided_shared_backing_cuda(capacity, rows, with_history):
    backing = torch.full((capacity + 2, 128), -33, dtype=torch.int64, device="cuda")
    consumed_view = backing[1 : 1 + capacity, 0]
    history_view = backing[1 : 1 + capacity, 1:3] if with_history else None
    state = DeviceRequestState.allocate("cuda", vocab_size=256, capacity=capacity, consumed_tokens=consumed_view)
    for slot in range(capacity):
        state.admit(slot, RequestAdmission(5, slot), list(range(1, 30)), consumed_tokens=10 + slot)
    if history_view is not None:
        for slot in range(capacity):
            history_view[slot, 0] = 100 + slot
            history_view[slot, 1] = 200 + slot

    # Build spans with lengths: 2, 1, 0, then 1 for remaining rows.
    span_list = [0]
    for r in range(rows):
        step = 2 if r == 0 else (0 if r == 2 else 1)
        span_list.append(span_list[-1] + step)
    tok_cap = max(span_list[-1], 4)
    tokens = torch.arange(500, 500 + tok_cap, dtype=torch.int64, device="cuda")
    spans = torch.tensor(span_list, dtype=torch.int32, device="cuda")
    order = [(capacity - 1 - r) for r in range(rows)]
    slots = torch.tensor(order, dtype=torch.int32, device="cuda")
    epochs = torch.full((rows,), 5, dtype=torch.int64, device="cuda")
    # Mark the final row stale so gather must emit the 64-bit history_pad_id and consume must leave its slot untouched.
    stale_row = rows - 1
    epochs[stale_row] = 999
    live = torch.tensor([rows], dtype=torch.int32, device="cuda")
    pad_id = (1 << 40) + 19

    op = PreparedTokenState(state, tokens, spans, slots, epochs, live, history=history_view, history_pad_id=pad_id)
    op.prepare()
    # Verify real JIT warmup TTIR carries no pointer alignment specialization.
    assert "tt.divisibility" not in op._gather.compiled.asm["ttir"]
    assert "tt.divisibility" not in op._consume.compiled.asm["ttir"]
    op.gather()
    op.consume()
    torch.cuda.synchronize()

    assert op.active.cpu().tolist() == [0 if r == stale_row else 1 for r in range(rows)]
    assert op.positions.cpu().tolist() == [0 if r == stale_row else 10 + s for r, s in enumerate(order)]
    if history_view is not None:
        assert op.history.cpu().tolist() == [
            [pad_id, pad_id] if r == stale_row else [100 + s, 200 + s] for r, s in enumerate(order)
        ]

    expected_consumed = [10 + s for s in range(capacity)]
    expected_hist = [[100 + s, 200 + s] for s in range(capacity)]
    for r, s in enumerate(order):
        if r == stale_row:
            continue
        start, end = span_list[r], span_list[r + 1]
        length = end - start
        expected_consumed[s] += length
        if length == 1:
            expected_hist[s] = [200 + s, 500 + end - 1]
        elif length >= 2:
            expected_hist[s] = [500 + end - 2, 500 + end - 1]

    assert state.consumed_tokens.cpu().tolist() == expected_consumed
    assert state.status.cpu().tolist() == [1] * capacity
    assert state.error_code.cpu().tolist() == [0] * capacity
    if history_view is not None:
        assert history_view.cpu().tolist() == expected_hist
    # Sentinel lanes outside consumed_tokens (col 0) and history (cols 1:3) remain untouched.
    assert backing[0].eq(-33).all()
    assert backing[-1].eq(-33).all()
    assert backing[:, 3:].eq(-33).all()


@torch.no_grad()
def test_functional_unaligned_slices_and_torch_compile_fullgraph_cuda():
    capacity, rows, tok_cap = 6, 4, 8
    state = DeviceRequestState.allocate("cuda", vocab_size=128, capacity=capacity)
    history = torch.zeros((capacity, 2), dtype=torch.int64, device="cuda")
    proto_tokens = torch.zeros((tok_cap,), dtype=torch.int64, device="cuda")
    proto_spans = torch.zeros((rows + 1,), dtype=torch.int32, device="cuda")
    proto_slots = torch.zeros((rows,), dtype=torch.int32, device="cuda")
    proto_epochs = torch.zeros((rows,), dtype=torch.int64, device="cuda")
    proto_live = torch.zeros((1,), dtype=torch.int32, device="cuda")

    op = PreparedTokenState(state, proto_tokens, proto_spans, proto_slots, proto_epochs, proto_live,
                            history=history, history_pad_id=77)
    op.prepare()
    op.functional(dynamic_inputs=True)

    # Create intentionally 4-byte / 8-byte aligned (NOT 16-byte aligned) contiguous slices.
    tok_pad = torch.zeros((tok_cap + 1,), dtype=torch.int64, device="cuda")
    span_pad = torch.zeros((rows + 2,), dtype=torch.int32, device="cuda")
    slot_pad = torch.zeros((rows + 1,), dtype=torch.int32, device="cuda")
    epoch_pad = torch.zeros((rows + 1,), dtype=torch.int64, device="cuda")
    live_pad = torch.zeros((2,), dtype=torch.int32, device="cuda")

    rt_tokens = tok_pad[1:]
    rt_spans = span_pad[1:]
    rt_slots = slot_pad[1:]
    rt_epochs = epoch_pad[1:]
    rt_live = live_pad[1:]
    assert rt_tokens.data_ptr() % 16 == 8
    assert rt_spans.data_ptr() % 16 == 4
    assert rt_slots.data_ptr() % 16 == 4

    def _step(toks, cu, sl, ep, lv):
        pending, pos, hist_out, active = op.gather(sl, ep, lv)
        op.consume(toks, cu, row_slot_ids=sl, row_generations=ep, live_rows=lv)
        return pending, pos, hist_out, active

    compiled_step = torch.compile(_step, backend="inductor", fullgraph=True, dynamic=False)

    for fn in (_step, compiled_step):
        for s in range(capacity):
            state.admit(s, RequestAdmission(3, s), list(range(1, 20)), consumed_tokens=5 + s)
            history[s, 0], history[s, 1] = 10 + s, 20 + s
        rt_tokens.copy_(torch.tensor([40, 41, 42, 43, 44, 45, 46, 47], dtype=torch.int64, device="cuda"))
        rt_spans.copy_(torch.tensor([0, 2, 3, 3, 6], dtype=torch.int32, device="cuda"))
        rt_slots.copy_(torch.tensor([5, 2, 0, 4], dtype=torch.int32, device="cuda"))
        rt_epochs.fill_(3)
        rt_live.fill_(4)

        pending, pos, hist_out, active = fn(rt_tokens, rt_spans, rt_slots, rt_epochs, rt_live)
        torch.cuda.synchronize()
        assert active.cpu().tolist() == [1, 1, 1, 1]
        assert pos.cpu().tolist() == [10, 7, 5, 9]
        assert pending.cpu().tolist() == [-1, -1, -1, -1]
        assert hist_out.cpu().tolist() == [[15, 25], [12, 22], [10, 20], [14, 24]]
        assert state.consumed_tokens[5].item() == 12 and history[5].cpu().tolist() == [40, 41]
        assert state.consumed_tokens[2].item() == 8 and history[2].cpu().tolist() == [22, 42]
        assert state.consumed_tokens[0].item() == 5 and history[0].cpu().tolist() == [10, 20]
        assert state.consumed_tokens[4].item() == 12 and history[4].cpu().tolist() == [44, 45]

    # Compiled fullgraph functional consume rejects runtime token_ids aliasing mutable history without recompiling.
    aliased_tokens = history.view(-1)[:tok_cap]
    with torch._dynamo.config.patch(error_on_recompile=True):
        with pytest.raises(ValueError, match="overlaps input: history and token_ids"):
            compiled_step(aliased_tokens, rt_spans, rt_slots, rt_epochs, rt_live)
    torch._dynamo.reset()
