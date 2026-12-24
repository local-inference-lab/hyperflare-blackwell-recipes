# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for extending _fused_speculative_commit_kernel eligibility to batch <= 256 / capacity <= 512."""

import os
from types import SimpleNamespace

import pytest
import torch
import triton

from hyperflare_recipes.components.speculation import (
    DUPLICATE_SLOT,
    INVALID_DISTRIBUTION,
    INVALID_SPECULATION,
    PreparedSpeculativeStateCommit,
    SpeculativeAcceptance,
    SpeculativeCommitOutput,
    SpeculativeRngState,
    _fused_speculative_commit_kernel,
)
from ignition.components.sampling import (
    ERROR,
    FINISHED,
    RUNNING,
    DeviceRequestState,
)


def _fake_cuda_tensor(shape, dtype=torch.int64, *, stride=None):
    numel = 1
    for dim in shape:
        numel *= dim
    st = stride
    if st is None:
        st = []
        acc = 1
        for dim in reversed(shape):
            st.append(acc)
            acc *= dim
        st = tuple(reversed(st))
    return SimpleNamespace(
        shape=shape,
        ndim=len(shape),
        dtype=dtype,
        is_cuda=True,
        is_contiguous=lambda: True,
        numel=lambda: numel,
        stride=lambda d: st[d],
    )


@pytest.mark.parametrize(
    ("batch", "capacity", "width", "expected"),
    [
        (16, 128, 8, True),
        (64, 128, 8, True),
        (128, 128, 8, True),
        (128, 128, 1, True),
        (128, 64, 8, True),
        (128, 256, 8, True),
        (256, 128, 8, True),
        (256, 256, 8, True),
        (256, 256, 1, True),
        (256, 512, 8, True),
        (64, 256, 16, True),
        (32, 256, 32, True),
        (64, 64, 32, False),
        (128, 128, 16, False),
        (256, 256, 16, False),
        (512, 512, 8, False),
        (257, 256, 8, False),
        (256, 513, 8, False),
    ],
)
def test_can_fuse_triton_c128_gate(batch, capacity, width, expected):
    commit = PreparedSpeculativeStateCommit.__new__(PreparedSpeculativeStateCommit)
    commit.history = _fake_cuda_tensor((capacity, 2), torch.int64)
    commit.rng = SimpleNamespace(
        generation=_fake_cuda_tensor((capacity,), torch.int64),
        target_offset=_fake_cuda_tensor((capacity,), torch.int64),
    )
    commit.records = _fake_cuda_tensor((1, capacity, 16 + width), torch.int64)
    commit.survival = _fake_cuda_tensor((1, capacity, max(1, width - 1)), torch.float32)
    t1_c = _fake_cuda_tensor((capacity,), torch.int64)
    state = SimpleNamespace(
        capacity=capacity,
        consumed_tokens=t1_c,
        rng_counter=t1_c,
        generation=t1_c,
        status=_fake_cuda_tensor((capacity,), torch.int32),
        error_code=_fake_cuda_tensor((capacity,), torch.int32),
        generated_tokens=t1_c,
        pending_token=t1_c,
        max_new_tokens=t1_c,
        eos_count=_fake_cuda_tensor((capacity,), torch.int32),
        eos_token_ids=_fake_cuda_tensor((capacity, 2), torch.int64),
        histogram=_fake_cuda_tensor((capacity, 32), torch.int32),
    )
    t_b = _fake_cuda_tensor((batch,), torch.int32)
    t_bw = _fake_cuda_tensor((batch, width), torch.int64)
    out = SimpleNamespace(
        emitted_ids=t_bw,
        committed_input_ids=t_bw,
        emitted_count=t_b,
        accepted_count=t_b,
        accepted_drafts=t_b,
        commit_column=t_b,
        consumed_before=_fake_cuda_tensor((batch,), torch.int64),
        generated_before=_fake_cuda_tensor((batch,), torch.int64),
        history_before=_fake_cuda_tensor((batch, 2), torch.int64),
    )
    assert commit._can_fuse_triton(state, t_bw, out) is expected


def _build_commit_fixture(batch: int, capacity: int, width: int, vocab: int, *, seed: int):
    g = torch.Generator().manual_seed(seed)
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=capacity)
    state.status.fill_(RUNNING)
    state.generation.fill_(7)
    state.consumed_tokens.copy_(torch.randint(5, 25, (capacity,), generator=g, dtype=torch.int64))
    state.generated_tokens.copy_(torch.randint(1, 5, (capacity,), generator=g, dtype=torch.int64))
    state.pending_token.copy_(torch.randint(2, vocab - 2, (capacity,), generator=g, dtype=torch.int64))
    state.max_new_tokens.fill_(20)
    state.eos_token_ids[:, 0] = 1
    state.eos_count.fill_(1)
    state.rng_counter.copy_(torch.randint(0, 100, (capacity,), generator=g, dtype=torch.int64))

    rng = SpeculativeRngState(
        generation=torch.full((capacity,), 7, dtype=torch.int64),
        target_offset=torch.randint(0, 40, (capacity,), generator=g, dtype=torch.int64),
    )
    history = torch.randint(0, vocab, (capacity, 2), generator=g, dtype=torch.int64)
    token_capacity = width
    rec_fields = 16 + token_capacity
    records = torch.full((2, capacity, rec_fields), 99, dtype=torch.int64)
    survival = torch.full((2, capacity, width - 1), 0.5, dtype=torch.float32)
    frame = torch.tensor([1], dtype=torch.int32)
    sequence = torch.tensor([42], dtype=torch.int64)

    # Leave trailing rows/slots unowned so idle record/survival clearing runs for slots < 64 and >= 64.
    live_count = max(8, batch - 6)
    slots = torch.arange(batch, dtype=torch.int32) % capacity
    if batch >= 128:
        # Leave slot 2, slot 71, and slots 122..127 unowned.
        slots[2] = 75
        slots[71] = 10
        # Duplicate slot pair crossing the 64-row tile boundary (rows 5 and 80 share slot 5)
        # and a 3-way duplicate spanning 3 tiles of 32 (rows 1, 65, 115 share slot 1).
        slots[80] = 5
        slots[65] = 1
        slots[115] = 1
        if batch >= 256:
            # Also exercise duplicate rows and unowned slots crossing the 128-row boundary.
            slots[200] = 5
            slots[190] = 10
            if capacity >= 256:
                slots[150] = 155
    else:
        slots[3] = 90
        slots[7] = 110
        slots[1] = slots[6]

    generations = torch.full((batch,), 7, dtype=torch.int64)
    generations[live_count - 1] = 999  # stale generation -> unselected
    live_rows = torch.tensor([live_count], dtype=torch.int32)

    inputs = torch.zeros((batch, width), dtype=torch.int64)
    acc = SpeculativeAcceptance.allocate(batch, width, "cpu")
    acc.valid.fill_(True)
    acc.offered_drafts.fill_(width - 1)
    acc.rng_increment.fill_(12)
    acc.survival.copy_(torch.rand((batch, width - 1), generator=g, dtype=torch.float32))
    token_limits = torch.full((batch,), width, dtype=torch.int32)

    for row in range(batch):
        s = int(slots[row].item())
        pend = int(state.pending_token[s].item())
        proposed = 1 + (row % width)
        acc.proposed_count[row] = proposed
        acc.accepted_drafts[row] = proposed - 1
        toks = torch.randint(2, vocab - 2, (width,), generator=g, dtype=torch.int64)
        inputs[row, 0] = pend
        inputs[row, 1:] = toks[:-1]
        acc.token_ids[row] = toks
        if row % 11 == 0:
            token_limits[row] = max(1, proposed - 1)

    # Exercise INVALID_DISTRIBUTION, INVALID_SPECULATION, EOS hit, and max_new_tokens termination.
    acc.valid[4] = False
    if batch >= 128:
        acc.valid[5] = False  # lower duplicate row; leader row 80 has valid=True, both mark DUPLICATE_SLOT
        acc.proposed_count[80] = 0
        acc.accepted_drafts[80] = 0
        acc.valid[82] = False
        acc.proposed_count[82] = 0
        acc.accepted_drafts[82] = 0
        acc.offered_drafts[83] = 0
        acc.proposed_count[83] = 3
        acc.accepted_drafts[83] = 2  # offered < accepted -> INVALID_SPECULATION
        acc.token_ids[84, 0] = 1  # EOS hit on col 0
        inputs[84, 1] = 1
        acc.proposed_count[84] = 4
        acc.accepted_drafts[84] = 3
        s_term = int(slots[85].item())
        state.max_new_tokens[s_term] = state.generated_tokens[s_term] + 2
        acc.proposed_count[85] = 5
        acc.accepted_drafts[85] = 4
    else:
        acc.offered_drafts[2] = 0
        acc.proposed_count[2] = 3
        acc.accepted_drafts[2] = 2
        acc.token_ids[5, 0] = 1
        inputs[5, 1] = 1
        s_term = int(slots[7].item())
        state.max_new_tokens[s_term] = state.generated_tokens[s_term] + 1

    return state, rng, history, records, survival, frame, sequence, slots, generations, live_rows, inputs, acc, token_limits


@pytest.mark.parametrize("stage_pool", [False, True])
@pytest.mark.parametrize(
    ("batch", "capacity", "width"),
    [(128, 128, 8), (64, 128, 8), (16, 128, 8), (128, 256, 8), (256, 256, 8), (256, 512, 8)],
)
def test_fused_speculative_commit_c128_interpret_parity(batch, capacity, width, stage_pool):
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("run with TRITON_INTERPRET=1 to interpret _fused_speculative_commit_kernel on CPU")
    vocab = 32
    ref_args = _build_commit_fixture(batch, capacity, width, vocab, seed=100 + batch + int(stage_pool))
    tri_args = _build_commit_fixture(batch, capacity, width, vocab, seed=100 + batch + int(stage_pool))

    (r_state, r_rng, r_hist, r_rec, r_surv, r_frame, r_seq, r_slots, r_gens, r_live, r_inps, r_acc, r_lim) = ref_args
    (t_state, t_rng, t_hist, t_rec, t_surv, t_frame, t_seq, t_slots, t_gens, t_live, t_inps, t_acc, t_lim) = tri_args

    ref_commit = PreparedSpeculativeStateCommit(
        r_state, r_acc, r_inps, r_slots, r_gens, r_live, None, r_frame, r_seq,
        rng=r_rng, token_limits=r_lim, verification_width=None,
    )
    ref_commit.history = r_hist
    ref_commit.records = r_rec
    ref_commit.survival = r_surv
    ref_commit._survival = torch.zeros((capacity, width - 1), dtype=torch.float32)
    ref_commit.token_capacity = width
    ref_commit.verification_width = width
    ref_commit._prepared = True
    ref_out = ref_commit(acceptance=r_acc, inputs=r_inps, token_limits=r_lim)

    t_out = SpeculativeCommitOutput(
        emitted_ids=torch.full((batch, width), -9, dtype=torch.int64),
        committed_input_ids=torch.full((batch, width), -9, dtype=torch.int64),
        emitted_count=torch.full((batch,), -9, dtype=torch.int32),
        accepted_count=torch.full((batch,), -9, dtype=torch.int32),
        accepted_drafts=torch.full((batch,), -9, dtype=torch.int32),
        commit_column=torch.full((batch,), -9, dtype=torch.int32),
        consumed_before=torch.full((batch,), -9, dtype=torch.int64),
        generated_before=torch.full((batch,), -9, dtype=torch.int64),
        history_before=torch.full((batch, 2), -9, dtype=torch.int64),
    )
    consumed_stage = torch.empty((capacity,), dtype=torch.int64)
    history_stage = torch.empty((capacity, 2), dtype=torch.int64)
    block_b = triton.next_power_of_2(batch)
    block_c = triton.next_power_of_2(capacity)
    block_w = max(8, triton.next_power_of_2(width))
    _fused_speculative_commit_kernel[(1,)](
        t_state.generation, t_state.status, t_state.error_code, t_state.consumed_tokens,
        t_state.generated_tokens, t_state.pending_token, t_state.max_new_tokens,
        t_state.eos_token_ids, t_state.eos_count, t_state.rng_counter, t_state.histogram,
        t_hist, t_rng.generation, t_rng.target_offset, t_lim,
        t_rec, t_surv, t_frame, t_seq, t_acc.survival,
        t_slots, t_gens, t_live, t_inps, t_acc.token_ids,
        t_acc.proposed_count, t_acc.accepted_drafts, t_acc.offered_drafts, t_acc.valid, t_acc.rng_increment,
        t_out.emitted_ids, t_out.committed_input_ids, t_out.emitted_count,
        t_out.accepted_count, t_out.accepted_drafts, t_out.commit_column,
        t_out.consumed_before, t_out.generated_before, t_out.history_before,
        consumed_stage, history_stage,
        t_state.consumed_tokens.stride(0), t_state.rng_counter.stride(0), t_hist.stride(0),
        BATCH=batch, CAPACITY=capacity, WIDTH=width,
        TOKEN_CAPACITY=width, VERIFICATION_WIDTH=width,
        VOCAB_SIZE=vocab, EOS_WIDTH=t_state.eos_token_ids.shape[1], DRAFT_CONTEXT_LAG=1,
        HAS_HISTORY=True, HAS_RNG=True, HAS_TOKEN_LIMITS=True,
        HAS_RECORDS=True, HAS_SURVIVAL=True, STAGE_POOL_STATE=stage_pool,
        BLOCK_B=block_b, BLOCK_C=block_c, BLOCK_W=block_w,
        RUNNING_STATE=RUNNING, FINISHED_STATE=FINISHED, ERROR_STATE=ERROR,
        ERR_INVALID_DIST=INVALID_DISTRIBUTION, ERR_DUP_SLOT=DUPLICATE_SLOT,
        ERR_INVALID_SPEC=INVALID_SPECULATION,
    )
    if stage_pool:
        t_state.consumed_tokens.copy_(consumed_stage)
        t_hist.copy_(history_stage)

    for field in (
        "emitted_ids", "committed_input_ids", "emitted_count", "accepted_count",
        "accepted_drafts", "commit_column", "consumed_before", "generated_before", "history_before",
    ):
        assert torch.equal(getattr(t_out, field), getattr(ref_out, field)), f"mismatch in out.{field}"
    for field in (
        "status", "error_code", "consumed_tokens", "generated_tokens",
        "pending_token", "rng_counter", "histogram",
    ):
        assert torch.equal(getattr(t_state, field), getattr(r_state, field)), f"mismatch in state.{field}"
    assert torch.equal(t_hist, r_hist)
    assert torch.equal(t_rng.generation, r_rng.generation)
    assert torch.equal(t_rng.target_offset, r_rng.target_offset)
    assert torch.equal(t_rec, r_rec)
    torch.testing.assert_close(t_surv, r_surv, atol=0.0, rtol=0.0)
    if batch >= 128:
        assert int(t_state.error_code[1].item()) == DUPLICATE_SLOT
        assert int(t_state.error_code[5].item()) == DUPLICATE_SLOT
        assert int(t_state.error_code[82].item()) == INVALID_DISTRIBUTION
        assert int(t_state.error_code[83].item()) == INVALID_SPECULATION
        assert int(t_state.status[84].item()) == FINISHED
        assert int(t_state.status[85].item()) == FINISHED
        assert int(t_rec[1, batch - 3, 4].item()) == -1
        assert float(t_surv[1, batch - 3, 0].item()) == -1.0
        assert int(t_rec[1, 65, 4].item()) == -1  # vacated by moving row 65 to slot 1
        assert int(t_rec[1, 71, 4].item()) == -1  # vacated by moving row 71 to slot 10
        if batch >= 256:
            assert int(t_rec[1, 190, 4].item()) == -1  # vacated by moving row 190 to slot 10
            assert int(t_rec[1, 200, 4].item()) == -1  # vacated by moving row 200 to slot 5
            if capacity >= 256:
                assert int(t_rec[1, 150, 4].item()) == -1
            if capacity > batch:
                assert int(t_rec[1, capacity - 1, 4].item()) == -1
