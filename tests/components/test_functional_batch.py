# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for metadata packing and prepared token operand routing."""

from dataclasses import fields
from types import SimpleNamespace
import weakref

import pytest
import torch

from hyperflare_recipes.components import paged_batch, token_state
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from ignition.components.state import StateLayout
from ignition.components.sampling import DeviceRequestState, ERROR, RUNNING
from ignition.preparation.triton import PreparedTriton


def _assert_metadata_equal(actual, expected):
    for field in fields(Metadata):
        left, right = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        else:
            assert left == right


@pytest.mark.parametrize("lengths,capacity", [
    ([3], 5), ([0], 5), ([3, 1], 7), ([0, 4], 7),
    ([1, 0, 3, 2], 9), ([0, 0, 0, 0], 9),
])
def test_pack_matches_bound_metadata(lengths, capacity):
    rows, width = len(lengths), 4
    starts = torch.arange(rows, dtype=torch.int64) * 128 + 126
    lengths = torch.tensor(lengths, dtype=torch.int32)
    state_rows = torch.arange(1, rows + 1)
    pages = torch.arange(rows * 2, dtype=torch.int32).reshape(rows, 2)
    tokens = torch.arange(rows * width).reshape(rows, width)
    live_rows = torch.tensor([rows], dtype=torch.int32)
    expected = Metadata.allocate(capacity, rows, 2, "cpu", samples=rows * width, max_query_tokens=width)
    expected.set(starts, lengths, state_rows, pages, tokens, live_rows)
    actual = Metadata.pack(starts, lengths, state_rows, pages, tokens, live_rows,
                           token_capacity=capacity, sample_count=rows * width, max_query_tokens=width)
    _assert_metadata_equal(actual, expected)
    starts.zero_()
    lengths.zero_()
    pages.fill_(-1)
    _assert_metadata_equal(actual, expected)
    if rows == 1:
        assert actual.token_page_table.untyped_storage() is actual.page_table.untyped_storage()
        assert actual.token_page_table.stride(0) == 0


@pytest.fixture
def cpu_token_kernels(monkeypatch):
    """Replace CUDA launches while exercising prepared operand ownership and routing."""
    calls = []

    class Compiled:
        def __init__(self, kernel):
            self.kernel = kernel

        def __getitem__(self, grid):
            def launch(*args):
                calls.append((self.kernel, args))
                if self.kernel is not token_state._gather:
                    return
                (slots, epochs, live, generation, status, pending, consumed, history,
                 packed_pending, positions, packed_history, active, rows, *_) = args
                safe = slots.long().clamp(0, generation.numel() - 1)
                valid = (torch.arange(rows) < live) & (slots >= 0) & (slots < generation.numel())
                valid &= (generation[safe] == epochs) & (status[safe] == RUNNING)
                packed_pending.copy_(torch.where(valid, pending[safe], -1))
                positions.copy_(torch.where(valid, consumed[safe], 0))
                active.copy_(valid)
                if history is not None:
                    packed_history.copy_(torch.where(valid[:, None], history[safe], args[-2]))
            return launch

    def compile_kernel(kernel, args, grid):
        return PreparedTriton(kernel, Compiled(kernel), args, grid, {})

    def make_state(state, tokens, cu, slots, epochs, live, *, history=None, history_pad_id=0, buffers=None):
        owner = token_state.PreparedTokenState.__new__(token_state.PreparedTokenState)
        rows = slots.numel()
        owner.state, owner._rows, owner._token_capacity = state, rows, tokens.numel()
        owner.pending_tokens = torch.empty(rows, dtype=torch.int64)
        owner.positions = torch.empty_like(owner.pending_tokens)
        owner.active = torch.empty(rows, dtype=torch.int32)
        owner.history = None if history is None else torch.empty((rows, 2), dtype=torch.int64)
        owner._gather_args = (slots, epochs, live, state.generation, state.status,
            state.pending_token, state.consumed_tokens, history, owner.pending_tokens, owner.positions,
            owner.history, owner.active, rows, state.consumed_tokens.stride(0),
            0 if history is None else history.stride(0), history is not None, history_pad_id, state.capacity)
        owner._consume_args = (tokens, cu, slots, epochs, live, state.generation, state.status,
            state.error_code, state.pending_token, state.consumed_tokens, history, rows, tokens.numel(),
            state.consumed_tokens.stride(0), 0 if history is None else history.stride(0),
            history is not None, state.capacity)
        owner._prepared = False
        return owner

    monkeypatch.setattr(token_state, "_compile", compile_kernel)
    monkeypatch.setattr(paged_batch, "PreparedTokenState", make_state)
    return make_state, calls


def _make_batch(mode):
    requests = DeviceRequestState.allocate("cpu", vocab_size=32, capacity=4)
    requests.generation.fill_(7)
    requests.status.fill_(RUNNING)
    requests.consumed_tokens.copy_(torch.tensor([0, 127, 255, 3]))
    requests.pending_token.copy_(torch.tensor([11, 12, 13, 14]) if mode == "decode"
                                 else torch.full((4,), -1))
    rows, tokens = (4, 4) if mode == "decode" else (1, 6)
    inputs = BatchInputs.allocate(tokens, 4, "cpu", capacity=4)
    inputs.row_slot_ids[:rows].copy_(torch.tensor([1, 3, 0, 2])[:rows])
    inputs.row_generations[:rows].fill_(7)
    inputs.live_rows.fill_(rows)
    inputs.request_state_rows[:, 0].copy_(torch.arange(1, 5))
    inputs.page_tables.copy_(torch.arange(16, dtype=torch.int32).reshape(4, 4))
    inputs.query_lengths.fill_(3 if mode == "prefill" else 1)
    inputs.token_ids.copy_(torch.arange(tokens) + 1)
    metadata = Metadata.allocate(tokens, rows, 4, "cpu")
    return PreparedBatch(inputs, requests, metadata, mode=mode,
                         shard=SimpleNamespace(world_size=2),
                         pool=SimpleNamespace(memory_capacity=torch.tensor([5, 16])))


def _rotary_pool(declared):
    """Storage with a ``rotary_offset`` region whose row ``r`` holds the offset ``10 r``."""
    region = torch.arange(5, dtype=torch.int64).reshape(5, 1) * 10
    layout = StateLayout.from_specs((("rotary_offset", (1,), torch.int64),),
        rotary_region="rotary_offset" if declared else None)
    return SimpleNamespace(layout=layout, region=lambda name: region, memory_capacity=torch.tensor([5, 16]))


def test_layout_declaration_selects_the_rotary_batch(cpu_token_kernels):
    """A layout selects offsets by declaring ``rotary_region``, not by a region's name."""
    template = _make_batch("decode")
    inputs = paged_batch.RotaryBatchInputs(**template.inputs.buffers(),
        prefill_positions=torch.zeros((template.tokens, 3), dtype=torch.int64))

    def batch(pool):
        return paged_batch.prepare_batch(inputs, template.requests, template.metadata, mode="decode",
            shard=template.shard, pool=pool)

    for pool in (_rotary_pool(False), SimpleNamespace(memory_capacity=torch.tensor([5, 16]))):
        plain = batch(pool)
        assert type(plain) is PreparedBatch
        validation, present = plain.validate()
        metadata = plain.begin(validation * plain.shard.world_size, present=present)
        assert metadata.rotary_positions is None and paged_batch.row_rotary_offsets(metadata) is None
    assert type(batch(_rotary_pool(True))) is paged_batch.RotaryBatch


def test_rotary_batch_reads_offsets_only_through_sanitized_state_rows(cpu_token_kernels):
    """Rows that are inactive or fail validation read the reserved row zero.

    Row 1 belongs to a running slot whose state row lies outside the pool, which
    validation reports as error 32; row 2 names a slot with a stale generation. An
    out-of-range gather index raises on this device.
    """
    template = _make_batch("decode")
    inputs, requests = template.inputs, template.requests
    inputs.request_state_rows[3, 0] = 1 << 40
    inputs.request_state_rows[0, 0] = -7
    requests.generation[0] = 8
    batch = paged_batch.prepare_batch(inputs, requests, template.metadata, mode="decode",
        shard=template.shard, pool=_rotary_pool(True))
    validation, present = batch.validate()
    metadata = batch.begin(validation * batch.shard.world_size, present=present)
    assert requests.status.tolist() == [RUNNING, RUNNING, RUNNING, ERROR]
    assert requests.error_code[3].item() == 32
    assert metadata.lengths.tolist() == [1, 0, 0, 1] and metadata.state_rows.tolist() == [2, 0, 0, 3]
    assert metadata.positions.tolist() == [127, 255, -1, -1]
    assert metadata.rotary_positions[:, 0].tolist() == [147, 285, -1, -1]
    assert paged_batch.row_rotary_offsets(metadata).tolist() == [20, 0, 0, 30]


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("fault", [None, "pending", "duplicate", "stale", "missing_rank", "pages"])
def test_batch_validation_and_packing_preserve_slot_contract(cpu_token_kernels, mode, fault):
    batch = _make_batch(mode)
    if fault == "pending":
        batch.requests.pending_token[1] = 99
    elif fault == "duplicate" and mode == "decode":
        batch.inputs.row_slot_ids[1] = 1
    elif fault == "stale":
        batch.inputs.row_generations[0] = 6
    elif fault == "pages":
        batch.inputs.page_tables[1, 0] = -1
    template = weakref.ref(batch.metadata)
    batch.functional()
    assert template() is None
    assert batch.validation_input is batch.validation_sum is None
    assert batch.token_state.pending_tokens is batch.token_state.positions is None
    assert batch.token_state._gather.args is batch.token_state._consume.args is None

    slots = [1, 3, 0, 2] if mode == "decode" else [1]
    if fault == "duplicate" and mode == "decode":
        slots[1] = 1
    resident = [fault != "stale" or index != 0 for index in range(len(slots))]
    invalid = fault in ("pending", "pages") or (fault == "duplicate" and mode == "decode")
    expected_present = torch.tensor([any(live and slot == index for slot, live in zip(slots, resident))
                                     for index in range(4)])
    expected_bad = torch.tensor([False, invalid, False, False])
    expected_validation = torch.cat((expected_bad, expected_present)).to(torch.bfloat16).view(1, 8)
    validation, present = batch.validate()
    torch.testing.assert_close(validation, expected_validation, rtol=0, atol=0)
    torch.testing.assert_close(present, expected_present, rtol=0, atol=0)
    totals = validation * 2
    if fault == "missing_rank":
        totals[0, batch.requests.capacity + 1] = 1
    actual = batch.begin(totals, present=present)
    failed = invalid or fault == "missing_rank"
    expected_status = torch.full((4,), RUNNING, dtype=batch.requests.status.dtype)
    expected_errors = torch.zeros(4, dtype=batch.requests.error_code.dtype)
    if failed:
        expected_status[1], expected_errors[1] = ERROR, 32
    torch.testing.assert_close(batch.requests.status, expected_status, rtol=0, atol=0)
    torch.testing.assert_close(batch.requests.error_code, expected_errors, rtol=0, atol=0)

    active = torch.tensor([live and not (failed and slot == 1) for slot, live in zip(slots, resident)])
    slot_ids = torch.tensor(slots)
    starts = torch.tensor([0, 127, 255, 3])[slot_ids].masked_fill(~active, 0)
    lengths = active.to(torch.int32) * (3 if mode == "prefill" else 1)
    states = (slot_ids + 1).masked_fill(~active, 0)
    pages = batch.inputs.page_tables[slot_ids].masked_fill(~active[:, None], -1)
    tokens = (batch.inputs.token_ids.view(1, -1) if mode == "prefill"
              else batch.requests.pending_token[slot_ids].view(-1, 1))
    expected = Metadata.allocate(batch.tokens, batch.rows, 4, "cpu")
    expected.set(starts, lengths, states, pages, tokens, batch.inputs.live_rows)
    expected.sample_indices.copy_((lengths.cumsum(0) - 1).clamp_min(0))
    _assert_metadata_equal(actual, expected)
    batch.finish(actual)
    kernel, args = cpu_token_kernels[1][-1]
    assert kernel is token_state._consume
    assert args[0] is actual.token_ids and args[1] is actual.query_start_loc


@pytest.mark.parametrize("with_history", [False, True])
def test_functional_token_state_returns_fresh_operands(cpu_token_kernels, with_history):
    factory, calls = cpu_token_kernels
    requests = DeviceRequestState.allocate("cpu", vocab_size=32, capacity=4)
    requests.generation.fill_(2)
    requests.status.fill_(RUNNING)
    requests.pending_token.copy_(torch.tensor([11, 12, 13, 14]))
    requests.consumed_tokens.copy_(torch.tensor([1, 2, 3, 4]))
    history = torch.arange(16, dtype=torch.int64).reshape(4, 4)[:, :2] if with_history else None
    owner = factory(requests, torch.zeros(2, dtype=torch.int64), torch.zeros(3, dtype=torch.int32),
                    torch.tensor([3, 1], dtype=torch.int32), torch.tensor([2, 2]),
                    torch.tensor([2], dtype=torch.int32), history=history)
    owner.prepare()
    owner.functional()
    first, second = owner.gather(), owner.gather()
    assert first[0].tolist() == [14, 12]
    assert first[1].tolist() == [4, 2]
    assert first[3].tolist() == [1, 1]
    if with_history:
        assert first[2].tolist() == [[12, 13], [4, 5]]
    else:
        assert first[2] is None
    for left, right in zip(first, second):
        if left is not None:
            assert left.data_ptr() != right.data_ptr()
    boundaries = torch.tensor([0, 1, 2], dtype=torch.int32)
    owner.consume(second[0], boundaries)
    assert calls[-1][1][0] is second[0] and calls[-1][1][1] is boundaries
    assert calls[-1][1][8] is requests.pending_token
    with pytest.raises(ValueError, match="requires tokens"):
        owner.consume()
    with pytest.raises(ValueError, match="cu_seqlens"):
        owner.consume(second[0], boundaries.to(torch.int64))


def test_width_one_speculative_validation_rejects_invalid_lengths_while_ordinary_decode_ignores_them(
    cpu_token_kernels,
):
    """Ordinary decode ignores query_lengths; explicit validate_query_lengths=True enforces width-1 bounds."""
    ordinary = _make_batch("decode")
    ordinary.inputs.query_lengths.copy_(torch.tensor([0, 3, -1, 2], dtype=torch.int32))
    validation, present = ordinary.validate()
    actual = ordinary.begin(validation * ordinary.shard.world_size, present=present)
    assert ordinary.validate_query_lengths is False
    assert ordinary.requests.status.eq(RUNNING).all()
    assert ordinary.requests.error_code.eq(0).all()
    assert actual.lengths.tolist() == [1, 1, 1, 1]
    assert actual.query_start_loc.tolist() == [0, 1, 2, 3, 4]

    # Passing the default verification_width=1 without validate_query_lengths=True matches ordinary decode.
    default_width_base = _make_batch("decode")
    default_width_base.inputs.query_lengths.copy_(torch.tensor([0, 3, -1, 2], dtype=torch.int32))
    default_width = PreparedBatch(
        default_width_base.inputs,
        default_width_base.requests,
        Metadata.allocate(4, 4, 4, "cpu"),
        mode="decode",
        shard=default_width_base.shard,
        pool=default_width_base.pool,
        verification_width=1,
    )
    assert default_width.validate_query_lengths is False
    validation, present = default_width.validate()
    default_packed = default_width.begin(validation * default_width.shard.world_size, present=present)
    assert default_width.requests.status.eq(RUNNING).all()
    assert default_packed.lengths.tolist() == [1, 1, 1, 1]

    # Disabling query-length validation on prefill or multi-token verification is rejected.
    prefill_base = _make_batch("prefill")
    with pytest.raises(ValueError, match="validate query_lengths"):
        PreparedBatch(
            prefill_base.inputs,
            prefill_base.requests,
            Metadata.allocate(8, 1, 4, "cpu"),
            mode="prefill",
            shard=prefill_base.shard,
            pool=prefill_base.pool,
            validate_query_lengths=False,
        )
    with pytest.raises(ValueError, match="validate query_lengths"):
        PreparedBatch(
            ordinary.inputs,
            ordinary.requests,
            Metadata.allocate(4, 4, 4, "cpu"),
            mode="decode",
            shard=ordinary.shard,
            pool=ordinary.pool,
            verification_width=2,
            validate_query_lengths=False,
        )

    # Row-to-slot map from _make_batch("decode") is [1, 3, 0, 2]; row 1 (slot 3) is the sole valid length.
    speculative_base = _make_batch("decode")
    speculative_base.inputs.query_lengths.copy_(torch.tensor([2, 1, 0, -1], dtype=torch.int32))
    speculative = PreparedBatch(
        speculative_base.inputs,
        speculative_base.requests,
        Metadata.allocate(4, 4, 4, "cpu"),
        mode="decode",
        shard=speculative_base.shard,
        pool=speculative_base.pool,
        verification_width=1,
        target_token_capacity=4,
        validate_query_lengths=True,
    )
    assert speculative.validate_query_lengths is True
    validation, present = speculative.validate()
    packed = speculative.begin(validation * speculative.shard.world_size, present=present)
    assert speculative.requests.status.tolist() == [ERROR, ERROR, ERROR, RUNNING]
    assert speculative.requests.error_code.tolist() == [32, 32, 32, 0]
    assert packed.lengths.tolist() == [0, 1, 0, 0]
    assert packed.state_rows.tolist() == [0, 4, 0, 0]
    assert packed.query_start_loc.tolist() == [0, 0, 1, 1, 1]

    # Individually valid rows whose total exceeds target_token_capacity still fail together.
    overflow_base = _make_batch("decode")
    overflow_base.inputs.live_rows.fill_(2)
    overflow_base.inputs.query_lengths.copy_(torch.tensor([3, 1, 0, 0], dtype=torch.int32))
    overflow = PreparedBatch(
        overflow_base.inputs,
        overflow_base.requests,
        Metadata.allocate(2, 2, 4, "cpu"),
        mode="decode",
        shard=overflow_base.shard,
        pool=overflow_base.pool,
        verification_width=4,
        target_token_capacity=3,
    )
    assert overflow.validate_query_lengths is True
    validation, present = overflow.validate()
    overflow_packed = overflow.begin(validation * overflow.shard.world_size, present=present)
    assert overflow.requests.status[[1, 3]].eq(ERROR).all()
    assert overflow.requests.error_code[[1, 3]].eq(32).all()
    assert overflow_packed.lengths.tolist() == [0, 0]
