# SPDX-License-Identifier: Apache-2.0
"""Contract, dispatch, and CUDA parity tests for fused Metadata.pack_verify."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import parallel_draft
from hyperflare_recipes.components.paged_batch import Metadata


def _make_cpu_pack_verify_inputs(rows: int = 4, width: int = 4, capacity: int = 8, blocks: int = 4):
    return dict(
        starts=torch.zeros((rows,), dtype=torch.int64),
        row_slots=torch.arange(rows, dtype=torch.int32),
        proposal_active=torch.ones((rows,), dtype=torch.bool),
        proposal_valid=torch.ones((rows,), dtype=torch.bool),
        query_limits=torch.full((rows,), width, dtype=torch.int32),
        request_state_rows=torch.zeros((capacity, 2), dtype=torch.int64),
        capacity=capacity,
        pages=torch.zeros((capacity, blocks), dtype=torch.int32),
        tokens=torch.ones((rows, width), dtype=torch.int64),
        live_rows=torch.tensor(rows, dtype=torch.int32),
    )


def test_pack_verify_validates_shapes_capacities_contiguity_and_steering_dtype() -> None:
    """Metadata.pack_verify validates all inputs identically to Metadata.pack and rejects invalid bounds."""
    base = _make_cpu_pack_verify_inputs(rows=4, width=4, capacity=8, blocks=4)

    # Non-divisible sample_count (e.g. rows=4, sample_count=6)
    with pytest.raises(ValueError, match="sample capacity"):
        Metadata.pack_verify(**base, token_capacity=16, sample_count=6, max_query_tokens=4)

    # Zero sample_count
    with pytest.raises(ValueError, match="sample capacity"):
        Metadata.pack_verify(**base, token_capacity=16, sample_count=0, max_query_tokens=4)

    # Non-contiguous tokens slice
    bad_tokens = torch.ones((4, 8), dtype=torch.int64)[:, :4]
    assert not bad_tokens.is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        Metadata.pack_verify(**{**base, "tokens": bad_tokens}, token_capacity=16, sample_count=16)

    # token_capacity > 96 rejected instead of compiling a 1-warp oversized block
    with pytest.raises(ValueError, match="token_capacity <= 96"):
        Metadata.pack_verify(**base, token_capacity=4096, sample_count=16)

    # sample_cols > 16 rejected
    with pytest.raises(ValueError, match="sample_cols <= 16"):
        Metadata.pack_verify(**base, token_capacity=16, sample_count=4 * 17)

    # rotary_offset shape mismatch
    with pytest.raises(ValueError, match="rotary offsets"):
        Metadata.pack_verify(
            **base,
            token_capacity=16,
            sample_count=16,
            rotary_offset=torch.zeros((3,), dtype=torch.int64),
        )

    # Non-FP32 steering_scales rejected to match gather_token_steering_scale contract
    with pytest.raises(ValueError, match="1D FP32"):
        Metadata.pack_verify(
            **base,
            token_capacity=16,
            sample_count=16,
            steering_scales=torch.ones((8,), dtype=torch.float16),
        )

    # Non-row-major pages rejected
    bad_pages = torch.zeros((4, 8), dtype=torch.int32).t()
    assert bad_pages.stride(1) != 1
    with pytest.raises(ValueError, match="pages"):
        Metadata.pack_verify(**{**base, "pages": bad_pages}, token_capacity=16, sample_count=16)

    # Valid shapes on CPU still fail closed because pack_verify executes a CUDA Triton kernel
    with pytest.raises(ValueError, match="CUDA tensors"):
        Metadata.pack_verify(**base, token_capacity=16, sample_count=16)


def test_metadata_pack_rejects_non_fp32_steering_scales_even_with_fuse_prologue() -> None:
    """Metadata.pack raises ValueError for non-FP32 steering_scales identically with or without fusion."""
    rows, width = 2, 4
    with pytest.raises(ValueError, match="FP32"):
        Metadata.pack(
            torch.zeros((rows,), dtype=torch.int64),
            torch.full((rows,), width, dtype=torch.int32),
            torch.zeros((rows,), dtype=torch.int64),
            torch.zeros((rows, 2), dtype=torch.int32),
            torch.ones((rows, width), dtype=torch.int64),
            torch.tensor([rows], dtype=torch.int32),
            token_capacity=rows * width,
            sample_count=rows * width,
            steering_scales=torch.ones((rows,), dtype=torch.float16),
            fuse_decode_prologue=True,
        )


def test_parallel_draft_verify_dispatches_pack_verify_and_rejects_non_fp32_steering(monkeypatch) -> None:
    """PreparedParallelDraftRound.verify routes eligible CUDA rounds to pack_verify and falls back otherwise."""
    b, w, hidden, vocab = 2, 4, 8, 16
    events: list[str] = []

    class _FakeCudaTensor:
        def __init__(self, shape, dtype, *, contiguous=True, stride=None):
            self.shape = tuple(shape)
            self.dtype = dtype
            self.device = torch.device("cuda", 0)
            self.is_cuda = True
            self.ndim = len(self.shape)
            self._contiguous = contiguous
            self._stride = stride if stride is not None else tuple([1] * self.ndim)

        def is_contiguous(self):
            return self._contiguous

        def stride(self, dim):
            return self._stride[dim]

        def __getitem__(self, item):
            return self

    fake_meta = SimpleNamespace(
        state_rows=torch.zeros((b,), dtype=torch.int64),
        sample_indices=torch.arange(b * w, dtype=torch.int64),
        lengths=torch.full((b,), w, dtype=torch.int32),
        query_start_loc=torch.tensor([0, w, 2 * w], dtype=torch.int32),
        positions=torch.arange(b * w, dtype=torch.int64),
        requests=torch.zeros((b * w,), dtype=torch.int64),
    )

    def _fake_pack_verify(*_a, **_kw):
        events.append("pack_verify")
        return fake_meta

    def _fake_pack(*_a, **_kw):
        events.append("pack")
        return fake_meta

    monkeypatch.setattr(parallel_draft.Metadata, "pack_verify", staticmethod(_fake_pack_verify))
    monkeypatch.setattr(parallel_draft.Metadata, "pack", staticmethod(_fake_pack))
    monkeypatch.setattr(parallel_draft, "save_hidden", lambda *_a, **_kw: None)

    class _FakeDecoder:
        def __call__(self, metadata, **_kw):
            events.append("decoder")
            return (
                torch.zeros((b * w, hidden), dtype=torch.bfloat16),
                torch.zeros((b * w, vocab), dtype=torch.float32),
                torch.zeros((b * w, hidden), dtype=torch.bfloat16),
                None,
            )

        def commit(self, counts, records, metadata):
            events.append("decoder_commit")

    class _FakeTarget:
        layout = {"probabilities": ((b, w, vocab), torch.float32), "valid": ((b, w), torch.bool)}

        def run(self, *_a, **_kw):
            events.append("target_run")

    class _FakeVerify:
        layout = {}

        def run(self, *_a, **_kw):
            events.append("verify_run")
            return SimpleNamespace(valid=torch.ones((b,), dtype=torch.bool))

    def _fake_commit(*_a, **_kw):
        events.append("commit")
        return SimpleNamespace(emitted_count=torch.ones((b,), dtype=torch.int32))

    def _make_step(*, cuda_inputs: bool, fuse_prologue: bool, target_cap: int = b * w, steering_dtype=None):
        step = object.__new__(parallel_draft.PreparedParallelDraftRound)
        step.batch = b
        step.width = w
        step.target_token_capacity = target_cap
        step.vocabulary_parallel = False
        step.sparse_verification = False
        step.fuse_decode_prologue = fuse_prologue
        step.use_compact_target_logits = False
        step.overlap_context = False
        step.overlap_context_main = False
        step.decoder = _FakeDecoder()
        step.context = None
        step.operations = (_FakeTarget(), None, _FakeVerify(), _fake_commit)
        if cuda_inputs:
            steering = None if steering_dtype is None else _FakeCudaTensor((4,), steering_dtype)
            inputs = SimpleNamespace(
                row_slot_ids=_FakeCudaTensor((b,), torch.int32),
                query_lengths=_FakeCudaTensor((b,), torch.int32),
                request_state_rows=_FakeCudaTensor((4, 1), torch.int64, stride=(1, 1)),
                page_tables=_FakeCudaTensor((4, 2), torch.int32, stride=(2, 1)),
                live_rows=_FakeCudaTensor((1,), torch.int32),
                steering_scales=steering,
            )
            proposal = SimpleNamespace(
                before=_FakeCudaTensor((b,), torch.int64),
                active=_FakeCudaTensor((b,), torch.bool),
                candidates=_FakeCudaTensor((b, w), torch.int64),
                drafts=torch.zeros((b, w - 1), dtype=torch.int64),
                valid=torch.ones((b, w - 1), dtype=torch.bool),
                rotary_offsets=None,
                features=None,
                confidence=None,
                early_embed_prefetched=False,
            )
        else:
            steering = None if steering_dtype is None else torch.ones((4,), dtype=steering_dtype)
            inputs = SimpleNamespace(
                row_slot_ids=torch.arange(b, dtype=torch.int32),
                query_lengths=torch.full((b,), w, dtype=torch.int32),
                request_state_rows=torch.zeros((4, 1), dtype=torch.int64),
                page_tables=torch.zeros((4, 2), dtype=torch.int32),
                live_rows=torch.tensor([b], dtype=torch.int32),
                steering_scales=steering,
            )
            proposal = SimpleNamespace(
                before=torch.zeros((b,), dtype=torch.int64),
                active=torch.ones((b,), dtype=torch.bool),
                candidates=torch.zeros((b, w), dtype=torch.int64),
                drafts=torch.zeros((b, w - 1), dtype=torch.int64),
                valid=torch.ones((b, w - 1), dtype=torch.bool),
                rotary_offsets=None,
                features=None,
                confidence=None,
                early_embed_prefetched=False,
            )
        step.owner = SimpleNamespace(
            inputs=inputs,
            requests=SimpleNamespace(capacity=4),
            weights=SimpleNamespace(config=SimpleNamespace(text={"hidden_size": hidden})),
            pool=SimpleNamespace(last_hidden=torch.zeros((4, hidden), dtype=torch.bfloat16)),
            completion=None,
            logit_offset=0,
        )
        return step, proposal

    probs = torch.zeros((b, w - 1, vocab), dtype=torch.float32)

    # Eligible CUDA + FP32 steering_scales dispatches pack_verify.
    events.clear()
    step, proposal = _make_step(cuda_inputs=True, fuse_prologue=True, steering_dtype=torch.float32)
    step.verify(probabilities=probs, proposal=proposal)
    assert events[0] == "pack_verify"

    # CPU inputs fall back to Metadata.pack even when fuse_decode_prologue=True.
    events.clear()
    step, proposal = _make_step(cuda_inputs=False, fuse_prologue=True)
    step.verify(probabilities=probs, proposal=proposal)
    assert events[0] == "pack"

    # Non-FP32 steering_scales must NOT enter pack_verify; it must fall back to Metadata.pack
    # so the fallback path's ValueError contract is preserved.
    orig_empty = torch.empty
    monkeypatch.setattr(
        parallel_draft.torch,
        "empty",
        lambda shape, *a, dtype=None, device=None, **kw: orig_empty(
            shape, dtype=dtype, device="cpu"
        ),
    )

    class _FakeKernel:
        def __getitem__(self, grid):
            return lambda *a, **kw: events.append("verify_prologue_kernel")

    monkeypatch.setattr(parallel_draft.torch.library, "wrap_triton", lambda fn: _FakeKernel())
    events.clear()
    step, proposal = _make_step(cuda_inputs=True, fuse_prologue=True, steering_dtype=torch.float16)
    step.verify(probabilities=probs, proposal=proposal)
    assert events[:2] == ["verify_prologue_kernel", "pack"]

    # target_token_capacity > 96 falls back from Metadata.pack_verify to _verify_prologue_kernel + Metadata.pack.
    events.clear()
    step, proposal = _make_step(cuda_inputs=True, fuse_prologue=True, target_cap=128)
    step.verify(probabilities=probs, proposal=proposal)
    assert events[:2] == ["verify_prologue_kernel", "pack"]


def _assert_pack_metadata_exact(got: Metadata, ref: Metadata, *, has_rotary: bool, has_steering: bool) -> None:
    assert torch.equal(got.token_ids, ref.token_ids)
    assert torch.equal(got.sample_indices, ref.sample_indices)
    assert torch.equal(got.query_start_loc, ref.query_start_loc)
    assert torch.equal(got.state_rows, ref.state_rows)
    assert torch.equal(got.starts, ref.starts)
    assert torch.equal(got.lengths, ref.lengths)
    assert torch.equal(got.requests, ref.requests)
    assert torch.equal(got.positions, ref.positions)
    assert torch.equal(got.live_counts, ref.live_counts)
    assert torch.equal(got.page_table, ref.page_table)
    assert torch.equal(got.token_page_table, ref.token_page_table)
    if has_rotary:
        assert got.rotary_positions is not None and ref.rotary_positions is not None
        assert torch.equal(got.rotary_positions, ref.rotary_positions)
    else:
        assert got.rotary_positions is None and ref.rotary_positions is None
    if has_steering:
        assert got.steering_scale is not None and ref.steering_scale is not None
        assert torch.equal(got.steering_scale, ref.steering_scale)
    else:
        assert got.steering_scale is None and ref.steering_scale is None


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)
@pytest.mark.parametrize("rows,width,token_capacity", [(1, 8, 8), (2, 8, 16), (4, 8, 32), (8, 8, 64)])
def test_pack_verify_matches_reference_with_per_trial_poisoned_allocator(
    rows: int, width: int, token_capacity: int
) -> None:
    """Metadata.pack_verify matches reference Metadata.pack bit-for-bit across C=1, 2, 4, and 8.

    Re-poisons the CUDA caching allocator with 0x5A5A5A5A immediately before every
    Metadata.pack_verify invocation so any uninitialized output lane or cross-lane
    RAW hazard is detected deterministically on every trial.
    """
    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(12345 + rows * 31)
    capacity = 64
    blocks = 64

    pages = torch.randint(0, 1024, (capacity, blocks), dtype=torch.int32, generator=gen).to(device)
    req_state_rows = torch.randint(0, capacity, (capacity, 4), dtype=torch.int64, generator=gen).to(device)

    for trial in range(40):
        starts = torch.randint(0, 4096, (rows,), dtype=torch.int64, generator=gen).to(device)
        row_slots = torch.randint(0, capacity, (rows,), dtype=torch.int32, generator=gen).to(device)
        if trial == 0:
            # All rows inactive edge case.
            proposal_active = torch.zeros((rows,), dtype=torch.bool, device=device)
            proposal_valid = None
        elif trial == 1:
            # Alternating active/inactive rows stress multi-row prefix sum and request mapping.
            proposal_active = torch.tensor([(i % 2) == 0 for i in range(rows)], dtype=torch.bool, device=device)
            proposal_valid = torch.ones((rows,), dtype=torch.bool, device=device)
        else:
            proposal_active = (torch.randint(0, 2, (rows,), generator=gen) != 0).to(device)
            proposal_valid = (
                (torch.randint(0, 2, (rows,), generator=gen) != 0).to(device)
                if (trial % 2 == 0)
                else None
            )
        query_limits = torch.randint(0, width + 1, (rows,), dtype=torch.int32, generator=gen).to(device)
        tokens = torch.randint(1, 128000, (rows, width), dtype=torch.int64, generator=gen).to(device)
        live_rows = torch.tensor(int(proposal_active.sum().item()), dtype=torch.int32, device=device)
        rotary_offset = (
            torch.randint(-16, 16, (rows,), dtype=torch.int64, generator=gen).to(device)
            if (trial % 3 == 0)
            else None
        )
        steering_scales = (
            torch.rand((rows,), dtype=torch.float32, generator=gen).to(device)
            if (trial % 4 == 0)
            else None
        )

        # Reference path: explicit prologue + Metadata.pack
        safe_ref = row_slots.long().clamp(0, capacity - 1)
        active_ref = proposal_active if proposal_valid is None else (proposal_active & proposal_valid)
        limits_ref = torch.where(active_ref, query_limits, 0)
        states_ref = req_state_rows[safe_ref, 0]
        ref = Metadata.pack(
            starts,
            limits_ref,
            states_ref,
            pages,
            tokens,
            live_rows,
            token_capacity=token_capacity,
            sample_count=rows * width,
            max_query_tokens=width,
            rotary_offset=rotary_offset,
            steering_scales=steering_scales,
            page_row_indices=safe_ref,
            fuse_decode_prologue=False,
        )

        # Re-poison the caching allocator inside every trial right before pack_verify.
        poison = torch.empty((4 * 1024 * 1024,), dtype=torch.int32, device=device)
        poison.fill_(0x5A5A5A5A)
        torch.cuda.synchronize(device)
        del poison

        got = Metadata.pack_verify(
            starts,
            row_slots,
            proposal_active,
            proposal_valid,
            query_limits,
            req_state_rows,
            capacity,
            pages,
            tokens,
            live_rows,
            token_capacity=token_capacity,
            sample_count=rows * width,
            max_query_tokens=width,
            rotary_offset=rotary_offset,
            steering_scales=steering_scales,
        )
        torch.cuda.synchronize(device)

        _assert_pack_metadata_exact(
            got,
            ref,
            has_rotary=rotary_offset is not None,
            has_steering=steering_scales is not None,
        )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)
def test_pack_verify_cuda_rejects_non_fp32_steering_scales_like_fallback() -> None:
    """On CUDA, both Metadata.pack_verify and Metadata.pack reject FP16 steering_scales with ValueError."""
    device = torch.device("cuda:0")
    rows, width, capacity = 4, 8, 64
    starts = torch.zeros((rows,), dtype=torch.int64, device=device)
    row_slots = torch.arange(rows, dtype=torch.int32, device=device)
    active = torch.ones((rows,), dtype=torch.bool, device=device)
    limits = torch.full((rows,), width, dtype=torch.int32, device=device)
    req_state_rows = torch.zeros((capacity, 2), dtype=torch.int64, device=device)
    pages = torch.zeros((capacity, 16), dtype=torch.int32, device=device)
    tokens = torch.ones((rows, width), dtype=torch.int64, device=device)
    live_rows = torch.tensor(rows, dtype=torch.int32, device=device)
    fp16_scales = torch.ones((capacity,), dtype=torch.float16, device=device)

    with pytest.raises(ValueError, match="FP32"):
        Metadata.pack_verify(
            starts,
            row_slots,
            active,
            None,
            limits,
            req_state_rows,
            capacity,
            pages,
            tokens,
            live_rows,
            token_capacity=rows * width,
            sample_count=rows * width,
            max_query_tokens=width,
            steering_scales=fp16_scales,
        )

    with pytest.raises(ValueError, match="FP32"):
        Metadata.pack(
            starts,
            limits,
            req_state_rows[:rows, 0],
            pages,
            tokens,
            live_rows,
            token_capacity=rows * width,
            sample_count=rows * width,
            max_query_tokens=width,
            page_row_indices=row_slots.long(),
            steering_scales=fp16_scales,
            fuse_decode_prologue=True,
        )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)
@pytest.mark.parametrize(
    "rows,width,token_capacity,raw_limits,dtype,expected_limits",
    [
        # Packed capacity (3 * 5 = 15 > 12): fitting cohort survives intact.
        (3, 5, 12, [4, 4, 4], torch.int32, [4, 4, 4]),
        # Packed capacity overflow: individually valid rows summing to 13 > 12 zero the cohort.
        (3, 5, 12, [5, 4, 4], torch.int32, [0, 0, 0]),
        # Out-of-range rows (-1, 6 > width) zero out without poisoning valid sibling (4 <= 12).
        (3, 5, 12, [-1, 6, 4], torch.int32, [0, 0, 4]),
        # Zero-length and out-of-range rows on width-1 decode.
        (3, 1, 3, [2, 1, 0], torch.int32, [0, 1, 0]),
        # Direct int64 caller with value >= 2**32 must reject rather than wrap to 1 in int32.
        (3, 5, 12, [(1 << 32) + 1, 4, 3], torch.int64, [0, 4, 3]),
    ],
)
def test_pack_verify_and_prologue_cuda_bounds_and_packed_overflow(
    rows: int,
    width: int,
    token_capacity: int,
    raw_limits: list[int],
    dtype: torch.dtype,
    expected_limits: list[int],
) -> None:
    """CUDA parity for _verify_metadata_pack_kernel and _verify_prologue_kernel bounds & packed-capacity checks."""
    import triton

    device = torch.device("cuda:0")
    capacity, blocks = 16, 8
    starts = torch.tensor([10 + i * 7 for i in range(rows)], dtype=torch.int64, device=device)
    row_slots = torch.tensor([(i * 3 + 1) % capacity for i in range(rows)], dtype=torch.int32, device=device)
    proposal_active = torch.ones((rows,), dtype=torch.bool, device=device)
    proposal_valid = torch.ones((rows,), dtype=torch.bool, device=device)
    query_limits = torch.tensor(raw_limits, dtype=dtype, device=device)
    req_state_rows = torch.arange(capacity * 2, dtype=torch.int64, device=device).view(capacity, 2)
    pages = torch.arange(capacity * blocks, dtype=torch.int32, device=device).view(capacity, blocks)
    tokens = torch.arange(1, rows * width + 1, dtype=torch.int64, device=device).view(rows, width)
    live_rows = torch.tensor(rows, dtype=torch.int32, device=device)

    # Reference eager bounds + packed capacity + Metadata.pack
    safe_ref = row_slots.long().clamp(0, capacity - 1)
    qlen_i64 = query_limits.to(torch.int64)
    active_ref = proposal_active & proposal_valid & (qlen_i64 > 0) & (qlen_i64 <= width)
    limits_ref = torch.where(active_ref, qlen_i64, 0)
    if token_capacity < rows * width:
        fits_ref = limits_ref.sum() <= token_capacity
        active_ref = active_ref & fits_ref
        limits_ref = torch.where(active_ref, limits_ref, 0)
    limits_ref = limits_ref.to(torch.int32)
    assert limits_ref.tolist() == expected_limits

    ref = Metadata.pack(
        starts,
        limits_ref,
        req_state_rows[safe_ref, 0],
        pages,
        tokens,
        live_rows,
        token_capacity=token_capacity,
        sample_count=rows * width,
        max_query_tokens=width,
        page_row_indices=safe_ref,
        fuse_decode_prologue=False,
    )

    got = Metadata.pack_verify(
        starts,
        row_slots,
        proposal_active,
        proposal_valid,
        query_limits,
        req_state_rows,
        capacity,
        pages,
        tokens,
        live_rows,
        token_capacity=token_capacity,
        sample_count=rows * width,
        max_query_tokens=width,
    )
    torch.cuda.synchronize(device)
    _assert_pack_metadata_exact(got, ref, has_rotary=False, has_steering=False)
    assert got.lengths.tolist() == expected_limits

    # Direct CUDA parity for _verify_prologue_kernel with W and TOKEN_CAP constexpr bounds
    safe_out = torch.empty((rows,), dtype=torch.int64, device=device)
    limits_out = torch.empty((rows,), dtype=torch.int32, device=device)
    states_out = torch.empty((rows,), dtype=torch.int64, device=device)
    torch.library.wrap_triton(parallel_draft._verify_prologue_kernel)[(1,)](
        row_slots,
        proposal_active,
        proposal_valid,
        query_limits,
        req_state_rows,
        safe_out,
        limits_out,
        states_out,
        req_state_rows.stride(0),
        B=rows,
        CAPACITY=capacity,
        BLOCK_B=max(16, triton.next_power_of_2(rows)),
        HAS_PROPOSAL_VALID=True,
        W=width,
        TOKEN_CAP=token_capacity,
        num_warps=1,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(safe_out, safe_ref)
    assert limits_out.tolist() == expected_limits
    assert torch.equal(states_out, req_state_rows[safe_ref, 0])


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)
def test_verify_valid_and_logprobs_gate_kernel_accepts_int32_limits_on_cuda() -> None:
    """_verify_valid_and_logprobs_gate_kernel masks acceptance.valid against int32 limits != 0 and sets gate."""
    import triton
    from hyperflare_recipes.components.vocabulary_logprobs import _verify_valid_and_logprobs_gate_kernel

    device = torch.device("cuda:0")
    b, slots = 4, 8
    acc_valid = torch.tensor([True, True, False, True], dtype=torch.bool, device=device)
    limits = torch.tensor([0, 3, 2, 5], dtype=torch.int32, device=device)
    requested = torch.zeros((slots,), dtype=torch.bool, device=device)
    requested[5] = True
    row_slots = torch.tensor([1, 5, 2, 3], dtype=torch.int32, device=device)
    live_rows = torch.tensor([b], dtype=torch.int32, device=device)
    gate = torch.empty((1,), dtype=torch.int32, device=device)

    torch.library.wrap_triton(_verify_valid_and_logprobs_gate_kernel)[(1,)](
        acc_valid,
        limits,
        requested,
        row_slots,
        live_rows,
        gate,
        BATCH=b,
        SLOTS=slots,
        PAD=max(16, triton.next_power_of_2(b)),
        HAS_PROPOSAL_VALID=True,
        num_warps=1,
    )
    torch.cuda.synchronize(device)
    assert acc_valid.tolist() == [False, True, False, True]
    assert int(gate.item()) == 1
