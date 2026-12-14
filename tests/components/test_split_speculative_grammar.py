# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and Triton-interpreter contracts for split speculative rounds and packed grammar masks."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from ignition.components.sampling import RUNNING, DeviceRequestState

from hyperflare_recipes.components import packed_speculation as ps
from hyperflare_recipes.components.parallel_draft import (
    DraftProposalState,
    PreparedParallelDraftRound,
)
from hyperflare_recipes.components.speculation import PreparedSpeculativeDistributions

VOCAB, WIDTH = 96, 8
PLAIN = range(32)
FRESH_KEY, CLOSE_TAG, USED_KEY = 40, 64, 70
WORDS = (VOCAB + 31) // 32


def _words(ids):
    words = torch.zeros((WORDS,), dtype=torch.int64)
    for token in ids:
        words[token // 32] |= 1 << (token % 32)
    return torch.where(words >= 1 << 31, words - (1 << 32), words).to(torch.int32)


class _CpuCausalPrefixAllocator:
    def functional(self):
        return self

    def __call__(self, confidence, slots, submitted, source_valid, prefix_limits, query_lengths):
        admitted = submitted & source_valid
        query_lengths.copy_(torch.where(admitted, prefix_limits, 0))
        return admitted


def _make_split_owner(*, batch=2, capacity=4, width=4, target_width=4, vocab=16, world_size=4, runtime=None, live=2):
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=capacity)
    state.generation.fill_(1)
    state.status.fill_(RUNNING)
    query_lengths = torch.zeros(capacity, dtype=torch.int32)
    prefix_limits = torch.full((capacity,), min(width, target_width), dtype=torch.int32)
    row_slot_ids = torch.arange(capacity, dtype=torch.int32)
    row_generations = torch.ones(capacity, dtype=torch.int64)
    live_rows = torch.tensor([live], dtype=torch.int32)
    frame = torch.tensor([1], dtype=torch.int32)
    owner = SimpleNamespace(
        inputs=SimpleNamespace(
            query_lengths=query_lengths,
            row_slot_ids=row_slot_ids,
            row_generations=row_generations,
            live_rows=live_rows,
        ),
        requests=state,
        pool=SimpleNamespace(backing=torch.empty(0)),
        weights=SimpleNamespace(
            shard=SimpleNamespace(rank=0, world_size=world_size),
            draft=SimpleNamespace(confidence_head=None),
        ),
        collectives={"runtime": runtime, "vocabulary_runtime": None, "coordinator": None},
        session=None,
        frame=frame,
    )
    depth = width - 1
    candidates = torch.arange(1, 1 + batch * width, dtype=torch.int64).view(batch, width) % vocab
    drafts = candidates[:, 1:].clone()
    conf = torch.full((batch, depth), 0.75, dtype=torch.float32)
    tile_masses = torch.full((batch, depth, 2), 0.5, dtype=torch.float32)
    rotary_offsets = torch.arange(batch, dtype=torch.int64) * 3
    committed_rng = []

    def fake_propose(advance_rng=False, probabilities=None):
        assert advance_rng is False
        probabilities.fill_(1.0 / vocab)
        return DraftProposalState(
            before=torch.arange(batch, dtype=torch.int64) + 10,
            active=torch.arange(batch) < live,
            candidates=candidates.clone(),
            drafts=drafts.clone(),
            valid=torch.ones((batch, depth), dtype=torch.bool),
            base_offset=torch.arange(batch, dtype=torch.int64) + 10,
            metadata=None,
            rotary_offsets=rotary_offsets.clone(),
            tile_masses=tile_masses.clone(),
            confidence=conf.clone(),
        )

    captured = {}

    def fake_verify(admitted, *, probabilities, proposal):
        captured["admitted"] = admitted.clone()
        captured["probabilities_ptr"] = probabilities.data_ptr()
        captured["probabilities"] = probabilities.clone()
        captured["proposal"] = proposal
        return admitted

    source = SimpleNamespace(
        batch=batch,
        width=width,
        owner=owner,
        probability_shape=(batch, depth, vocab),
        distribution_confidence=True,
        propose=fake_propose,
        commit_draft_rng=lambda *, proposal: committed_rng.append(proposal.drafts.clone()),
    )
    target = SimpleNamespace(
        batch=batch,
        width=target_width,
        owner=owner,
        target_token_capacity=batch * target_width,
        verify=fake_verify,
    )
    confidence_out = torch.zeros((2, capacity, depth), dtype=torch.float32)
    return owner, source, target, prefix_limits, confidence_out, captured, committed_rng


def test_split_proposal_storage_allocate_geometry_and_validation():
    storage = ps.SplitProposalStorage.allocate(4, 8, 32, device="cpu", mass_blocks=2, has_rotary_offsets=True)
    assert storage.probabilities.shape == (4, 7, 32) and storage.probabilities.dtype == torch.float32
    assert storage.candidates.shape == (4, 8) and storage.candidates.dtype == torch.int64
    assert storage.drafts.shape == (4, 7) and storage.drafts.dtype == torch.int64
    assert storage.valid.shape == (4, 7) and storage.valid.dtype == torch.bool
    assert storage.confidence.shape == (4, 7) and storage.confidence.dtype == torch.float32
    assert storage.generations.shape == (4,) and storage.generations.dtype == torch.int64
    assert storage.live_rows.shape == (1,) and storage.live_rows.dtype == torch.int32
    assert storage.proposal_batch.shape == (1,) and storage.proposal_batch.dtype == torch.int32
    assert storage.tile_masses.shape == (4, 7, 2)
    assert storage.rotary_offsets.shape == (4,) and storage.rotary_offsets.dtype == torch.int64
    assert not storage.probabilities.any() and not storage.drafts.any()
    assert not storage.generations.any() and not storage.live_rows.any() and not storage.proposal_batch.any()

    plain = ps.SplitProposalStorage.allocate(2, 4, 16, device="cpu")
    assert plain.tile_masses is None and plain.rotary_offsets is None

    from ignition.preparation.disposable import storage_ranges

    assert len(storage_ranges([storage])) == 15
    assert len(storage_ranges([plain])) == 13

    for args in ((0, 8, 16), (2, 1, 16), (2, 8, 0)):
        with pytest.raises(ValueError):
            ps.SplitProposalStorage.allocate(*args, device="cpu")


def test_split_rounds_validate_prefix_overlap_and_grammar_draft_buffer():
    owner, source, target, _, confidence_out, _, _ = _make_split_owner(batch=2, capacity=4, width=4)
    storage = ps.SplitProposalStorage.allocate(4, 4, 16, device="cpu")
    backing = torch.zeros(5, dtype=torch.int32)
    limits = backing[:4]
    owner.inputs.query_lengths = backing[1:]

    with pytest.raises(ValueError, match="must not overlap"):
        ps.PreparedSplitProposalRound(source, limits, confidence_out, storage, name="prop")
    with pytest.raises(ValueError, match="must not overlap"):
        ps.PreparedSplitVerifyRound(target, limits, storage, proposal_width=4, name="ver")

    owner.inputs.query_lengths = torch.zeros(4, dtype=torch.int32)
    with pytest.raises(ValueError, match="split grammar output"):
        ps.PreparedSplitProposalRound(
            source, limits, confidence_out, storage, name="prop",
            packed_grammar_drafts=torch.zeros((2, 2), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="split grammar output"):
        ps.PreparedSplitProposalRound(
            source, limits, confidence_out, storage, name="prop",
            packed_grammar_drafts=torch.zeros((2, 3), dtype=torch.int64),
        )
    wider_storage = ps.SplitProposalStorage.allocate(4, 6, 16, device="cpu")
    with pytest.raises(ValueError, match="split grammar output"):
        ps.PreparedSplitProposalRound(
            source, limits, confidence_out, wider_storage, name="prop",
            packed_grammar_drafts=torch.zeros((2, 3), dtype=torch.int32),
        )

    source.distribution_confidence = False
    with pytest.raises(ValueError, match="confidence head"):
        ps.PreparedSplitProposalRound(source, limits, confidence_out, storage, name="prop")


@pytest.mark.parametrize("target_width", [3, 4])
def test_split_proposal_to_verify_roundtrip_single_collective_and_dp_ep(monkeypatch, target_width):
    class _SingleAllReduce:
        single = True

        def __init__(self, *args, **kwargs):
            pass

        def functional(self, *, session=None):
            return self

        def __call__(self, tensor):
            return tensor.clone()

    monkeypatch.setattr(ps, "PreparedAllReduce", _SingleAllReduce)
    monkeypatch.setattr(ps, "PreparedCausalPrefixAllocation", lambda *a, **kw: _CpuCausalPrefixAllocator())

    owner, source, target, limits, confidence_out, captured, committed_rng = _make_split_owner(
        batch=2, capacity=4, width=4, target_width=target_width, vocab=16, world_size=4, runtime=None, live=1,
    )
    storage = ps.SplitProposalStorage.allocate(4, 4, 16, device="cpu", mass_blocks=2, has_rotary_offsets=True)
    proposal_op = ps.PreparedSplitProposalRound(source, limits, confidence_out, storage, name="prop")
    verify_op = ps.PreparedSplitVerifyRound(target, limits, storage, proposal_width=4, name="ver")

    assert verify_op.world == 1
    proposal_op()
    assert len(committed_rng) == 1
    assert torch.equal(confidence_out[1, 0], torch.full((3,), 0.75))
    assert torch.equal(confidence_out[1, 1], torch.zeros(3))
    assert not confidence_out[0].any()

    admitted = verify_op()
    assert admitted.tolist() == [True, False]
    assert owner.inputs.query_lengths[:2].tolist() == [min(4, target_width), 0]
    prop = captured["proposal"]
    assert prop.candidates.shape == (2, target_width)
    assert prop.drafts.shape == (2, target_width - 1)
    assert prop.valid.shape == (2, target_width - 1)
    assert captured["probabilities"].shape == (2, target_width - 1, 16)
    assert prop.tile_masses.shape == (2, target_width - 1, 2)
    assert prop.confidence.shape == (2, target_width - 1)
    assert prop.base_offset is None
    assert torch.equal(prop.rotary_offsets, torch.tensor([0, 3]))

    # Defensively reject sparse_verification rounds since SplitProposalStorage carries dense probs only.
    source.sparse_verification = True
    with pytest.raises(ValueError, match="sparse verification"):
        ps.PreparedSplitProposalRound(source, limits, confidence_out, storage, name="sparse_prop")
    source.sparse_verification = False
    target.sparse_verification = True
    with pytest.raises(ValueError, match="sparse verification"):
        ps.PreparedSplitVerifyRound(target, limits, storage, proposal_width=4, name="sparse_ver")
    target.sparse_verification = False


def test_split_verify_rejects_all_rows_on_cross_rank_disagreement(monkeypatch):
    class _DisagreeingAllReduce:
        single = False

        def __init__(self, *args, **kwargs):
            pass

        def functional(self, *, session=None):
            return self

        def __call__(self, tensor):
            return tensor * 3

    monkeypatch.setattr(ps, "PreparedAllReduce", _DisagreeingAllReduce)
    monkeypatch.setattr(ps, "PreparedCausalPrefixAllocation", lambda *a, **kw: _CpuCausalPrefixAllocator())

    owner, source, target, limits, confidence_out, captured, _ = _make_split_owner(
        batch=2, capacity=4, width=4, target_width=4, vocab=16, world_size=4, runtime=object(), live=2,
    )
    storage = ps.SplitProposalStorage.allocate(4, 4, 16, device="cpu")
    ps.PreparedSplitProposalRound(source, limits, confidence_out, storage, name="prop")()
    verify_op = ps.PreparedSplitVerifyRound(target, limits, storage, proposal_width=4, name="ver")
    assert verify_op.world == 4
    admitted = verify_op()
    assert admitted.tolist() == [False, False]
    assert owner.inputs.query_lengths[:2].tolist() == [0, 0]
    assert captured["admitted"].tolist() == [False, False]


def test_split_verify_allocator_binds_storage_confidence_strides(monkeypatch):
    seen = {}

    class _RecordingAllocator:
        def __init__(self, confidence, slots, submitted, source_valid, prefix_limits,
                     output_lengths, valid_output, *, token_capacity, request_capacity):
            seen["confidence_ptr"] = confidence.data_ptr()
            seen["confidence_shape"] = tuple(confidence.shape)
            seen["confidence_stride"] = tuple(confidence.stride())
            seen["slots_ptr"] = slots.data_ptr()
            seen["submitted_ptr"] = submitted.data_ptr()
            seen["source_valid_ptr"] = source_valid.data_ptr()

        def functional(self):
            return self

    class _SingleAllReduce:
        single = True

        def __init__(self, *args, **kwargs):
            pass

        def functional(self, *, session=None):
            return self

    monkeypatch.setattr(ps, "PreparedAllReduce", _SingleAllReduce)
    monkeypatch.setattr(ps, "PreparedCausalPrefixAllocation", _RecordingAllocator)

    _, _, target, limits, _, _, _ = _make_split_owner(batch=2, capacity=4, width=4, target_width=4, vocab=16)
    wider_storage = ps.SplitProposalStorage.allocate(4, 6, 16, device="cpu")
    ps.PreparedSplitVerifyRound(target, limits, wider_storage, proposal_width=4, name="ver-wide")

    assert seen["confidence_ptr"] == wider_storage.confidence.data_ptr()
    assert seen["confidence_shape"] == (2, 3)
    assert seen["confidence_stride"] == (5, 1)
    assert seen["slots_ptr"] == wider_storage.slots.data_ptr()
    assert seen["submitted_ptr"] == wider_storage.submitted.data_ptr()
    assert seen["source_valid_ptr"] == wider_storage.source_valid.data_ptr()


def test_split_verify_fails_closed_on_mispaired_or_stale_storage(monkeypatch):
    class _SingleAllReduce:
        single = True

        def __init__(self, *args, **kwargs):
            pass

        def functional(self, *, session=None):
            return self

        def __call__(self, tensor):
            return tensor.clone()

    monkeypatch.setattr(ps, "PreparedAllReduce", _SingleAllReduce)
    monkeypatch.setattr(ps, "PreparedCausalPrefixAllocation", lambda *a, **kw: _CpuCausalPrefixAllocator())

    owner, source, target, limits, confidence_out, captured, _ = _make_split_owner(
        batch=2, capacity=4, width=4, target_width=4, vocab=16, world_size=4, runtime=None, live=2,
    )
    storage = ps.SplitProposalStorage.allocate(4, 4, 16, device="cpu")
    proposal_op = ps.PreparedSplitProposalRound(source, limits, confidence_out, storage, name="prop")
    verify_op = ps.PreparedSplitVerifyRound(target, limits, storage, proposal_width=4, name="ver")

    # 1. Verify on fresh zero-initialized storage without a prior proposal fails closed.
    admitted = verify_op()
    assert admitted.tolist() == [False, False]
    assert owner.inputs.query_lengths[:2].tolist() == [0, 0]

    # 2. Mismatched row_slot_ids between proposal and verify fails closed.
    proposal_op()
    owner.inputs.row_slot_ids[0] = 3
    admitted = verify_op()
    assert admitted.tolist() == [False, False]
    assert owner.inputs.query_lengths[:2].tolist() == [0, 0]
    owner.inputs.row_slot_ids[0] = 0

    # 3. Mismatched row_generations between proposal and verify fails closed.
    proposal_op()
    owner.inputs.row_generations[1] = 99
    admitted = verify_op()
    assert admitted.tolist() == [False, False]
    assert owner.inputs.query_lengths[:2].tolist() == [0, 0]
    owner.inputs.row_generations[1] = 1

    # 4. Changed live_rows (including zero-live) after non-empty proposal fails closed.
    for stale_live in (1, 0):
        owner.inputs.live_rows.fill_(2)
        proposal_op()
        owner.inputs.live_rows.fill_(stale_live)
        admitted = verify_op()
        assert admitted.tolist() == [False, False]
        assert owner.inputs.query_lengths[:2].tolist() == [0, 0]
    owner.inputs.live_rows.fill_(2)

    # 5. Mispaired larger proposal batch (4) followed by narrower verify batch (2) fails closed.
    _, src4, _, _, conf4, _, _ = _make_split_owner(
        batch=4, capacity=4, width=4, target_width=4, vocab=16, world_size=4, runtime=None, live=2,
    )
    src4.owner = owner
    ps.PreparedSplitProposalRound(src4, limits, conf4, storage, name="prop4")()
    admitted = verify_op()
    assert admitted.tolist() == [False, False]
    assert owner.inputs.query_lengths[:2].tolist() == [0, 0]

    # 6. Legitimate paired launch succeeds once, then a duplicate verify without a fresh proposal fails closed.
    proposal_op()
    assert verify_op().tolist() == [True, True]
    assert owner.inputs.query_lengths[:2].tolist() == [4, 4]
    admitted = verify_op()
    assert admitted.tolist() == [False, False]
    assert owner.inputs.query_lengths[:2].tolist() == [0, 0]
    assert captured["admitted"].tolist() == [False, False]

    # 7. Paired zero-live proposal -> zero-live verify stays idle cleanly.
    owner.inputs.live_rows.fill_(0)
    proposal_op()
    assert verify_op().tolist() == [False, False]
    assert owner.inputs.query_lengths[:2].tolist() == [0, 0]


def test_split_proposal_defers_early_embed_prefetch_when_supported():
    owner, source, _, limits, confidence_out, _, _ = _make_split_owner(
        batch=2, capacity=4, width=4, target_width=4, vocab=16, world_size=1, runtime=None, live=2,
    )
    seen = {}
    orig_propose = source.propose

    def recording_propose(advance_rng=False, probabilities=None, defer_early_embed_prefetch=False):
        seen["defer_early_embed_prefetch"] = defer_early_embed_prefetch
        return orig_propose(advance_rng=advance_rng, probabilities=probabilities)

    source.propose = recording_propose
    source.run_deferred_early_embed_prefetch = lambda *a, **kw: False
    storage = ps.SplitProposalStorage.allocate(4, 4, 16, device="cpu")
    ps.PreparedSplitProposalRound(source, limits, confidence_out, storage, name="prop")()
    assert seen["defer_early_embed_prefetch"] is True


def test_publish_packed_grammar_drafts_uses_runtime_count_and_fixed_block():
    assert "count" in ps._publish_packed_grammar_drafts.arg_names
    count_index = ps._publish_packed_grammar_drafts.arg_names.index("count")
    assert count_index not in ps._publish_packed_grammar_drafts.constexprs
    assert ps._PUBLISH_DRAFTS_BLOCK == 256


def _packed_distribution_case(with_plane: bool, *, chunk_width: int | None = None, disjoint_slot_mask: bool = False):
    state = DeviceRequestState.allocate("cpu", vocab_size=VOCAB, capacity=4)
    state.generation.fill_(3)
    state.status.fill_(RUNNING)
    state.parameters.copy_(torch.tensor([[1.0, 1.0, 0.0, 1.0, 0.0, 0.0]] * 4))
    state.grammar_mask.fill_(-1)
    if disjoint_slot_mask:
        # Restrict slot 2's 2-D position-0 mask strictly to FRESH_KEY so every token allowed at
        # prefix >= 1 in packed_grammar_mask (PLAIN / CLOSE_TAG) is forbidden by the 2-D slot mask.
        state.grammar_mask[2] = _words([FRESH_KEY])
    state.grammar_enabled.zero_()
    state.grammar_enabled[2] = 1
    # Row 0 maps to slot 2 (grammar_enabled=1) and row 1 maps to slot 0 (grammar_enabled=0)
    # so slot-indexed lookups read the wrong plane and unconditional enforcement is exercised.
    slots = torch.tensor([2, 0, 3, 1], dtype=torch.int32)
    generations = torch.full((4,), 3, dtype=torch.int64)
    live = torch.tensor([2], dtype=torch.int32)
    drafts = torch.tensor(
        [
            [FRESH_KEY, 5, 6, CLOSE_TAG, USED_KEY, 9, 10],
            [USED_KEY, USED_KEY, 1, 2, 3, 4, 5],
            [1, 2, 3, 4, 5, 6, 7],
            [1, 2, 3, 4, 5, 6, 7],
        ],
        dtype=torch.int64,
    )
    plane = torch.zeros((8, WIDTH, WORDS), dtype=torch.int32)
    plane[0, 0] = _words(i for i in range(VOCAB) if i != USED_KEY)
    plane[0, 1] = _words(PLAIN)
    plane[0, 2] = plane[0, 3] = _words([*PLAIN, CLOSE_TAG])
    plane[0, 4] = _words(i for i in range(VOCAB) if i not in (USED_KEY, FRESH_KEY))
    plane[0, 5:] = -1
    plane[1] = -1
    plane[1, 2] = _words(i for i in range(VOCAB) if i != CLOSE_TAG)
    logits = torch.randn((4, WIDTH, VOCAB), generator=torch.Generator().manual_seed(11))
    op = PreparedSpeculativeDistributions(
        logits, state, slots, generations, live, drafts,
        packed_grammar_mask=plane[:4] if with_plane else None,
        chunk_width=chunk_width,
    )
    scratch = {name: getattr(op, name) for name in op.layout}
    return op, scratch, logits


def test_packed_plane_masks_by_request_row_and_lifts_position_zero_cut_on_cpu():
    op, scratch, logits = _packed_distribution_case(True)
    op._prepare_scores(scratch, logits)
    scores, valid = scratch["scores"], scratch["valid"]
    drafts = op.candidates
    assert all(torch.isfinite(scores[0, j, drafts[0, j]]) for j in range(4))
    assert torch.isneginf(scores[0, 0, USED_KEY])
    assert torch.isneginf(scores[0, 1, CLOSE_TAG]) and torch.isfinite(scores[0, 1, list(PLAIN)]).all()
    assert torch.isneginf(scores[0, 4, USED_KEY]) and torch.isneginf(scores[0, 4, FRESH_KEY])
    assert valid[0].all()
    # Unconstrained row (grammar_enabled == 0) still applies packed_grammar_mask unconditionally.
    assert torch.isneginf(scores[1, 2, CLOSE_TAG])
    assert torch.isfinite(scores[1, 0]).all() and valid[1].all()
    assert not valid[2:].any()

    # Chunked scoring with col_offset > 0 indexes the offset verification column.
    chunk_op, chunk_raw, _ = _packed_distribution_case(True, chunk_width=4)
    chunk_scratch = dict(
        chunk_raw,
        maximum=chunk_raw["maximum"][:, :4].contiguous(),
        valid=chunk_raw["valid"][:, :4].contiguous(),
    )
    chunk_op._prepare_scores(chunk_scratch, logits[:, 4:8].contiguous(), col_offset=4, total_width=WIDTH, cur_width=4)
    assert torch.equal(chunk_scratch["scores"], scores[:, 4:8])
    assert torch.equal(chunk_scratch["valid"], valid[:, 4:8])

    plain_op, plain_scratch, plain_logits = _packed_distribution_case(False)
    plain_op._prepare_scores(plain_scratch, plain_logits)
    assert torch.isfinite(plain_scratch["scores"][0, 4, USED_KEY])
    assert plain_scratch["valid"][0].tolist() == [True] + [False] * (WIDTH - 1)


def test_packed_grammar_replaces_disjoint_position_zero_slot_mask_on_cpu():
    op, scratch, logits = _packed_distribution_case(True, disjoint_slot_mask=True)
    op._prepare_scores(scratch, logits)
    scores, valid = scratch["scores"], scratch["valid"]
    # Position 1 allows PLAIN and position 2 allows PLAIN + CLOSE_TAG, all forbidden by slot 2's
    # 2-D position-0 grammar_mask ({FRESH_KEY}). All verification positions must stay finite and valid.
    assert valid[0].all()
    assert torch.isfinite(scores[0, 1, list(PLAIN)]).all()
    assert torch.isfinite(scores[0, 2, CLOSE_TAG])
    assert torch.isneginf(scores[0, 1, CLOSE_TAG])
    assert torch.isneginf(scores[0, 0, USED_KEY])
    assert torch.isfinite(scores[0, 0, 5])


def test_unfused_reference_matches_prepared_scores_with_packed_grammar_mask():
    from tests.components.target_score_reference import UnfusedSpeculativeDistributions

    op, scratch, logits = _packed_distribution_case(True, disjoint_slot_mask=True)
    op._prepare_scores(scratch, logits)
    ref = UnfusedSpeculativeDistributions(
        logits, op.state, op.slots, op.generations, op.live_rows, op.candidates,
        packed_grammar_mask=op.packed_grammar_mask,
    )
    ref.prepare_scores()
    assert torch.equal(ref.scores, scratch["scores"])
    assert torch.equal(ref.maximum, scratch["maximum"])
    assert torch.equal(ref.valid, scratch["valid"])

    # Verify prefix_offset > 0 indexes the shifted verification column in both oracle and candidate.
    sub_logits = logits[:, 2:6].contiguous()
    sub_op = PreparedSpeculativeDistributions(
        sub_logits, op.state, op.slots, op.generations, op.live_rows, op.candidates,
        prefix_offset=2, packed_grammar_mask=op.packed_grammar_mask,
    )
    sub_scratch = {name: getattr(sub_op, name) for name in sub_op.layout}
    sub_op._prepare_scores(sub_scratch, sub_logits)
    sub_ref = UnfusedSpeculativeDistributions(
        sub_logits, op.state, op.slots, op.generations, op.live_rows, op.candidates,
        prefix_offset=2, packed_grammar_mask=op.packed_grammar_mask,
    )
    sub_ref.prepare_scores()
    assert torch.equal(sub_ref.scores, sub_scratch["scores"])
    assert torch.equal(sub_ref.maximum, sub_scratch["maximum"])
    assert torch.equal(sub_ref.valid, sub_scratch["valid"])
    assert sub_ref.valid[0].all()

    slot_3d = torch.full((4, WIDTH, WORDS), -1, dtype=torch.int32)
    slot_cnt = torch.full((4,), WIDTH, dtype=torch.int32)
    with pytest.raises(ValueError, match="per-slot conditional grammar"):
        UnfusedSpeculativeDistributions(
            logits, op.state, op.slots, op.generations, op.live_rows, op.candidates,
            grammar_masks=slot_3d, grammar_mask_count=slot_cnt,
            packed_grammar_mask=op.packed_grammar_mask,
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("offset", [0, 1])
def test_disjoint_packed_grammar_mask_cuda_test_logic_on_cpu(dtype, offset):
    from tests.components import test_conditional_scores_cuda as cuda_scores

    def check_scores_cpu(reference, candidate, *, mutations=True):
        before = cuda_scores._request_snapshot(candidate.state)
        for phase in range(4 if mutations else 1):
            cuda_scores._apply_score_mutation(candidate, phase)
            eager_safe, eager_params = reference.prepare_scores()
            safe, params = candidate.prepare_scores()
            cuda_scores._exact(safe, eager_safe)
            cuda_scores._exact(params, eager_params)
            assert params.shape == (candidate.slots.numel(), 6)
            for name in ("scores", "maximum", "valid", "packed_top_k", "packed_top_p"):
                cuda_scores._exact(getattr(candidate, name), getattr(reference, name))
            cuda_scores._assert_request_unchanged(candidate.state, before)

    cuda_scores._run_disjoint_packed_grammar_mask_case(
        dtype, offset, device="cpu", check_scores=check_scores_cpu,
    )


def test_packed_plane_distribution_validation_and_parallel_draft_guards():
    op, _, logits = _packed_distribution_case(True)
    slot_3d = torch.full((4, WIDTH, WORDS), -1, dtype=torch.int32)
    slot_cnt = torch.full((4,), WIDTH, dtype=torch.int32)
    with pytest.raises(ValueError, match="per-slot conditional grammar"):
        PreparedSpeculativeDistributions(
            logits, op.state, op.slots, op.generations, op.live_rows, op.candidates,
            grammar_masks=slot_3d, grammar_mask_count=slot_cnt,
            packed_grammar_mask=op.packed_grammar_mask,
        )
    with pytest.raises(ValueError, match="every verification position"):
        PreparedSpeculativeDistributions(
            logits, op.state, op.slots, op.generations, op.live_rows, op.candidates,
            packed_grammar_mask=op.packed_grammar_mask[:, : WIDTH - 1].contiguous(),
        )

    plane = torch.zeros((2, 4, WORDS), dtype=torch.int32)
    for owner_attrs, kwargs in (
        ({}, {"generate_proposals": True}),
        ({}, {"proposal_only": True}),
        ({"vocabulary_top_k": 8}, {"generate_proposals": False}),
    ):
        owner = SimpleNamespace(**owner_attrs)
        with pytest.raises(ValueError, match="verification-only"):
            PreparedParallelDraftRound(owner, 2, 4, "bad", packed_grammar_mask=plane, **kwargs)

    from hyperflare_recipes.components.vocabulary_sampling import (
        PreparedVocabularySoftmax,
    )

    vp_logits = torch.zeros((2, 4, VOCAB), dtype=torch.float32)
    vp_probs = torch.zeros_like(vp_logits)
    vp_valid = torch.zeros((2, 4), dtype=torch.bool)
    vp_slots = torch.tensor([0, 1], dtype=torch.int32)
    vp_gens = torch.ones((2,), dtype=torch.int64)
    vp_live = torch.tensor([2], dtype=torch.int32)
    with pytest.raises(ValueError, match="target distribution"):
        PreparedVocabularySoftmax(
            vp_logits, vp_probs, vp_valid, op.state, vp_slots, vp_gens, vp_live,
            torch.zeros((2, 4), dtype=torch.int64), start=0, runtime=None, session=None,
            coordinator=None, name="bad-sample", tokens=torch.zeros((2, 4), dtype=torch.int64),
            seeds=torch.zeros((2,), dtype=torch.int64), offsets=torch.zeros((2,), dtype=torch.int64),
            packed_grammar_mask=plane,
        )
    with pytest.raises(ValueError, match="every verification position"):
        PreparedVocabularySoftmax(
            vp_logits, vp_probs, vp_valid, op.state, vp_slots, vp_gens, vp_live,
            torch.zeros((2, 3), dtype=torch.int64), start=0, runtime=None, session=None,
            coordinator=None, name="bad-width",
            packed_grammar_mask=torch.zeros((2, 3, WORDS), dtype=torch.int32),
        )
    ok_vp = PreparedVocabularySoftmax(
        vp_logits, vp_probs, vp_valid, op.state, vp_slots, vp_gens, vp_live,
        torch.zeros((2, 3), dtype=torch.int64), start=0, runtime=None, session=None,
        coordinator=None, name="ok-target",
        packed_grammar_mask=torch.zeros((2, 8, WORDS), dtype=torch.int32),
    )
    assert ok_vp.packed_grammar_mask.shape == (2, 8, WORDS)


def _interpreted_kernels():
    import triton

    from hyperflare_recipes.components import speculation as s

    for with_plane, disjoint_slot_mask in ((False, False), (True, False), (True, True)):
        op, scratch, logits = _packed_distribution_case(with_plane, disjoint_slot_mask=disjoint_slot_mask)
        op._prepare_scores(scratch, logits)
        expected = {name: scratch[name].clone() for name in ("scores", "maximum", "valid")}
        state, batch, width, vocab = op.state, *logits.shape
        plane = op.packed_grammar_mask
        blocks = triton.cdiv(vocab, s._SCORE_BLOCK)
        block_max = torch.empty((batch * width, blocks), dtype=torch.float32)
        s._target_scores_kernel[(batch * width, blocks)](
            logits, state.histogram, op.candidates, op.slots, state.parameters,
            state.grammar_mask, state.grammar_enabled,
            op.slots, op.slots,
            scratch["scores"], block_max,
            op.slots if plane is None else plane,
            state.histogram.stride(0), state.grammar_mask.stride(0), 0, op.candidates.stride(0),
            batch * width,
            0 if plane is None else plane.stride(0), 0 if plane is None else plane.stride(1),
            CAPACITY=state.capacity, WIDTH=width, V=vocab, PREFIX_OFFSET=0, MAX_PREFIX=width - 1,
            HAS_3D_GRAMMAR=False, HAS_PACKED_GRAMMAR=plane is not None,
            HAS_TOKEN_LIMITS=False, HAS_SAMPLE_INDICES=False, COL_OFFSET=0,
            BLOCK=s._SCORE_BLOCK, BLOCKS=blocks,
        )
        s._target_scores_finish[(batch * width,)](
            block_max, op.candidates, op.slots, op.generations, op.live_rows,
            state.generation, state.status, state.top_k, state.parameters,
            state.grammar_enabled, op.slots, op.slots,
            scratch["maximum"], scratch["valid"], scratch["packed_top_k"], scratch["packed_top_p"],
            op.candidates.stride(0),
            CAPACITY=state.capacity, BATCH=batch, WIDTH=width, V=vocab, PREFIX_OFFSET=0,
            MAX_PREFIX=width - 1, HAS_3D_GRAMMAR=False, GRAMMAR_ROWS=0,
            HAS_PACKED_GRAMMAR=plane is not None, HAS_TOKEN_LIMITS=False,
            BLOCKS=blocks, BLOCK_COUNT=max(16, triton.next_power_of_2(blocks)), RUNNING_STATE=RUNNING,
        )
        for name, value in expected.items():
            assert torch.equal(scratch[name], value), (with_plane, disjoint_slot_mask, name)
        if disjoint_slot_mask:
            assert scratch["valid"][0].all()
            assert torch.isfinite(scratch["scores"][0, 2, CLOSE_TAG])

    # Exercise single-CTA (21, 252 <= 256) and multi-CTA (259, 1400 > 256) draft publication
    # using runtime `count` and fixed `BLOCK = 256`.
    for batch, depth in ((3, 7), (36, 7), (37, 7), (200, 7)):
        source = torch.arange(100, 100 + batch * depth, dtype=torch.int64).view(batch, depth)
        verify = torch.full((batch + 1, depth), -1, dtype=torch.int64)
        host = torch.full((batch + 1, depth), -1, dtype=torch.int32)
        count = batch * depth
        block = ps._PUBLISH_DRAFTS_BLOCK
        ps._publish_packed_grammar_drafts[(triton.cdiv(count, block),)](
            source, verify, host, count, BLOCK=block,
        )
        assert torch.equal(verify[:batch], source)
        assert torch.equal(host[:batch], source.to(torch.int32))
        assert (verify[batch] == -1).all() and (host[batch] == -1).all()


def test_triton_split_grammar_and_draft_publish_in_interpreter():
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        check=False,
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_replicated_compact_target_forwards_packed_grammar_mask(monkeypatch):
    """PreparedParallelDraftRound.prepare() must pass packed_grammar_mask on the compact_target branch."""
    from types import SimpleNamespace
    from hyperflare_recipes.components import parallel_draft as pd_mod

    mask = torch.full((2, 4, 2), -1, dtype=torch.int32)
    captured = {}

    class _StopAfterTarget(RuntimeError):
        pass

    def _capture_target(*args, **kwargs):
        captured["kwargs"] = kwargs
        raise _StopAfterTarget()

    monkeypatch.setattr(pd_mod, "PreparedSpeculativeDistributions", _capture_target)

    round_op = object.__new__(pd_mod.PreparedParallelDraftRound)
    round_op.operations = None
    round_op.batch = 2
    round_op.width = 4
    round_op.vocabulary_parallel = False
    round_op.sparse_verification = False
    round_op.use_compact_target_logits = True
    round_op.proposal_only = False
    round_op.packed_grammar_mask = mask
    round_op.drafts = torch.zeros((2, 3), dtype=torch.int64)
    round_op.decoder = SimpleNamespace(scratch=SimpleNamespace(logits=torch.zeros((5, 64))))
    round_op.metadata = SimpleNamespace(sample_indices=torch.zeros((2, 4), dtype=torch.int32))
    round_op.owner = SimpleNamespace(
        requests=SimpleNamespace(histogram=torch.zeros((4, 64), dtype=torch.int32)),
        inputs=SimpleNamespace(
            row_slot_ids=torch.zeros(4, dtype=torch.int32),
            row_generations=torch.zeros(4, dtype=torch.int64),
            live_rows=torch.tensor(2, dtype=torch.int32),
            query_lengths=torch.full((4,), 4, dtype=torch.int32),
        ),
    )

    with pytest.raises(_StopAfterTarget):
        round_op.prepare()

    assert captured["kwargs"]["packed_grammar_mask"] is mask
    assert captured["kwargs"]["sample_indices"] is round_op.metadata.sample_indices
    assert captured["kwargs"]["batch"] == 2
    assert captured["kwargs"]["width"] == 4


def test_split_verify_rejects_target_wider_than_proposal_and_avoids_copy_at_full_width(monkeypatch):
    class _SingleAllReduce:
        single = True

        def __init__(self, *args, **kwargs):
            pass

        def functional(self, *, session=None):
            return self

        def __call__(self, tensor):
            return tensor.clone()

    monkeypatch.setattr(ps, "PreparedAllReduce", _SingleAllReduce)
    monkeypatch.setattr(ps, "PreparedCausalPrefixAllocation", lambda *a, **kw: _CpuCausalPrefixAllocator())

    # Target width > proposal_width must fail closed instead of allocating padded bridge copies.
    _, _, wide_target, limits, _, _, _ = _make_split_owner(batch=4, capacity=4, width=4, target_width=6, vocab=16)
    storage = ps.SplitProposalStorage.allocate(4, 4, 16, device="cpu")
    with pytest.raises(ValueError, match="must not exceed proposal width"):
        ps.PreparedSplitVerifyRound(wide_target, limits, storage, proposal_width=4, name="ver-too-wide")

    # Full-width batched split verify (eff_width == proposal_width) stays zero-copy on probabilities & drafts.
    _, source, target, limits, confidence_out, captured, _ = _make_split_owner(
        batch=4, capacity=4, width=8, target_width=8, vocab=16, world_size=1, runtime=None, live=4,
    )
    full_storage = ps.SplitProposalStorage.allocate(4, 8, 16, device="cpu")
    prop_op = ps.PreparedSplitProposalRound(source, limits, confidence_out, full_storage, name="prop-full")
    ver_op = ps.PreparedSplitVerifyRound(target, limits, full_storage, proposal_width=8, name="ver-full")
    prop_op()
    ver_op()
    assert captured["probabilities_ptr"] == full_storage.probabilities.data_ptr()
    assert captured["proposal"].drafts.data_ptr() == full_storage.drafts.data_ptr()
    assert captured["proposal"].candidates.data_ptr() == full_storage.candidates.data_ptr()


if __name__ == "__main__":
    _interpreted_kernels()
