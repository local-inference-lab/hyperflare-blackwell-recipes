# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared round metadata must outlive both sequential sampling workspaces."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound, survival_prefix_limits
from tests.components.causal_prefix_oracle import allocate


def operands(*, distribution_confidence=False, confidence_head=None, device="cpu"):
    b = 4
    owner = SimpleNamespace(inputs=SimpleNamespace(query_lengths=torch.zeros(b, dtype=torch.int32, device=device)),
        requests=SimpleNamespace(capacity=b), pool=SimpleNamespace(backing=torch.empty(0, device=device)),
        weights=SimpleNamespace(shard=SimpleNamespace(world_size=1), draft=SimpleNamespace(confidence_head=confidence_head)),
        collectives=dict(runtime=None, vocabulary_runtime=None, coordinator=None), session=None)
    source = SimpleNamespace(batch=b, width=3, owner=owner, active=torch.zeros(b, dtype=torch.bool, device=device),
        rows=torch.arange(b, device=device), distribution_confidence=distribution_confidence,
        validator=SimpleNamespace(validation_input=torch.zeros((1, 8), dtype=torch.bfloat16, device=device)))
    target = SimpleNamespace(batch=b, width=6, owner=owner, target_token_capacity=8)
    return source, target


@pytest.mark.parametrize("independent_descriptor", [False, True])
def test_prefix_limits_cannot_alias_mutable_query_lengths(independent_descriptor):
    source, target = operands()
    backing = torch.zeros(5, dtype=torch.int32)
    limits = backing[:4]
    queries = backing[1:]
    if independent_descriptor:
        queries = torch.empty(0, dtype=torch.int32).set_(backing.untyped_storage()[4:], 0, (4,), (1,))
        assert queries.untyped_storage()._cdata != limits.untyped_storage()._cdata
    source.owner.inputs.query_lengths = queries
    with pytest.raises(ValueError, match="must not overlap"):
        PreparedPackedSpeculativeRound(source, target, limits, torch.zeros((2, 4, 2)), name="round")


def _survival_length(confidence, limit, minimum):
    """Scalar reference: keep the pending token, then drafts until cumulative confidence drops below the minimum."""
    length, survival = 1, 1.
    for value in confidence:
        survival *= value
        if not survival >= minimum or length >= limit:
            break
        length += 1
    return length


def test_minimum_survival_keeps_the_pending_token_and_includes_the_boundary():
    confidence = torch.tensor([[.5, 1., .5, 1.], [.25, 1., 1., 1.], [1., 1., 1., 1.], [0., 0., 0., 0.]])
    limits = torch.tensor([5, 5, 3, 5], dtype=torch.int32)
    bounded = survival_prefix_limits(confidence, limits, .5)
    assert bounded.tolist() == [3, 1, 3, 1]
    assert bounded.dtype == torch.int32 and bounded.is_contiguous()
    assert limits.tolist() == [5, 5, 3, 5]


@pytest.mark.parametrize("token_capacity", [2, 4, 6])
def test_minimum_survival_allocates_the_reference_prefix_within_the_row_capacity(token_capacity):
    generator = torch.Generator().manual_seed(41)
    confidence = torch.rand((500, 5), generator=generator).sqrt()
    limits = torch.randint(1, 7, (500,), generator=generator, dtype=torch.int32)
    shortened = 0
    for minimum in (.2, .45, .9):
        bounded = survival_prefix_limits(confidence, limits, minimum)
        assert torch.all(bounded <= limits)
        for row, limit, new in zip(confidence.tolist(), limits.tolist(), bounded.tolist()):
            lengths, valid = allocate([row], [0], [True], [True], [new], token_capacity, 1)
            assert valid == [True]
            assert lengths == [min(_survival_length(row, limit, minimum), token_capacity)]
            shortened += lengths[0] < min(limit, token_capacity)
    assert shortened > 0


def test_minimum_survival_ignores_later_confidence():
    """The decision to verify a draft must not depend on confidence computed from that draft or a later one."""
    confidence = torch.tensor([[.9, .4, .9, .9]])
    limits = torch.tensor([5], dtype=torch.int32)
    for tail in (0., .5, 1.):
        changed = confidence.clone()
        changed[:, 2:] = tail
        assert survival_prefix_limits(changed, limits, .5).tolist() == [2]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -.1, 1.1])
@pytest.mark.parametrize("position", [0, 1, 3])
def test_minimum_survival_leaves_invalid_cohorts_for_the_allocator_to_reject(bad, position):
    confidence = torch.tensor([[1., .1, 1., 1.]])
    confidence[0, position] = bad
    limit = survival_prefix_limits(confidence, torch.tensor([5], dtype=torch.int32), .5).tolist()
    assert allocate(confidence.tolist(), [0], [True], [True], limit, 5, 1) == ([0], [False])
    for invalid in (-3, 0, 6):
        limit = survival_prefix_limits(torch.ones(1, 4), torch.tensor([invalid], dtype=torch.int32), .5).tolist()
        assert limit == [invalid]


def test_round_without_a_minimum_hands_the_host_limits_to_the_allocator():
    round_op = object.__new__(PreparedPackedSpeculativeRound)
    round_op.prefix_limits = torch.tensor([5, 4, 3, 2], dtype=torch.int32)
    confidence = torch.full((2, 4), .5)
    for minimum in (None, 0.):
        if minimum is not None:
            round_op.minimum_survival = minimum
        limits = round_op.admission_limits(confidence)
        assert limits.data_ptr() == round_op.prefix_limits.data_ptr() and limits.tolist() == [5, 4]
    round_op.minimum_survival = .25
    assert round_op.admission_limits(confidence).tolist() == [3, 3]
    assert round_op.prefix_limits.tolist() == [5, 4, 3, 2]


@pytest.mark.parametrize("minimum", [-.1, 1.5, float("nan")])
def test_round_rejects_a_minimum_survival_outside_the_unit_interval(minimum):
    source, target = operands()
    with pytest.raises(ValueError, match="minimum draft survival"):
        PreparedPackedSpeculativeRound(source, target, torch.zeros(4, dtype=torch.int32), torch.zeros((2, 4, 2)),
                                       name="round", minimum_survival=minimum)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_distribution_confidence_skips_redundant_broadcast():
    from unittest.mock import patch

    source, target = operands(distribution_confidence=True, confidence_head=None, device="cuda")
    limits = torch.zeros(4, dtype=torch.int32, device="cuda")
    round_op = PreparedPackedSpeculativeRound(
        source, target, limits, torch.zeros((2, 4, 2), device="cuda"), name="round",
    )
    assert round_op.confidence_head is None
    assert round_op.broadcast is None

    source_head, target_head = operands(
        distribution_confidence=False,
        confidence_head=torch.zeros((1, 4), device="cuda"),
        device="cuda",
    )
    with patch("hyperflare_recipes.components.packed_speculation.PreparedDraftConfidence", return_value=object()):
        round_with_head = PreparedPackedSpeculativeRound(
            source_head, target_head, limits, torch.zeros((2, 4, 2), device="cuda"), name="round_head",
        )
    assert round_with_head.confidence_head is not None
    assert round_with_head.broadcast is not None


@pytest.mark.parametrize("has_prefetcher", [False, True])
def test_parallel_draft_fused_gather_tracks_active_early_embed_prefetcher(monkeypatch, has_prefetcher):
    from hyperflare_recipes.components import packed_speculation as ps
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

    b, depth = 4, 4
    runtime = SimpleNamespace(world_size=4, max_gather_bytes=4096)

    class StubDeviceTensor:
        def __init__(self, shape, dtype=torch.int32):
            self._t = torch.zeros(shape, dtype=dtype)
            self.shape = self._t.shape
            self.ndim = self._t.ndim
            self.dtype = self._t.dtype
            self.device = SimpleNamespace(type="cuda")
            self.is_cuda = True

        def __getitem__(self, key):
            sub = self._t[key]
            out = StubDeviceTensor.__new__(StubDeviceTensor)
            out._t = sub
            out.shape = sub.shape
            out.ndim = sub.ndim
            out.dtype = sub.dtype
            out.device = self.device
            out.is_cuda = True
            return out

        def untyped_storage(self):
            return self._t.untyped_storage()

        def storage_offset(self):
            return self._t.storage_offset()

        def numel(self):
            return self._t.numel()

        def element_size(self):
            return self._t.element_size()

        def stride(self):
            return self._t.stride()

        def is_contiguous(self):
            return self._t.is_contiguous()

        def data_ptr(self):
            return self._t.data_ptr()

    owner = SimpleNamespace(
        inputs=SimpleNamespace(query_lengths=torch.zeros(b, dtype=torch.int32)),
        requests=SimpleNamespace(capacity=b),
        pool=SimpleNamespace(backing=SimpleNamespace(device=SimpleNamespace(type="cuda"))),
        weights=SimpleNamespace(
            shard=SimpleNamespace(world_size=4),
            draft=SimpleNamespace(confidence_head=torch.zeros((1, 4))),
        ),
        collectives=dict(runtime=runtime, vocabulary_runtime=runtime, coordinator=None),
        result_runtime=runtime,
        session=None,
        policy=SimpleNamespace(decode=SimpleNamespace(fuse_decode_prologue=True)),
    )
    source = object.__new__(PreparedParallelDraftRound)
    source.batch = b
    source.width = depth + 1
    source.owner = owner
    source.proposal_only = True
    source.decoder = None
    source.distribution_confidence = False

    prefetcher_probes = 0

    def _probe_prefetcher(_self):
        nonlocal prefetcher_probes
        prefetcher_probes += 1
        return (lambda *a, **kw: True) if has_prefetcher else None

    monkeypatch.setattr(
        PreparedParallelDraftRound,
        "_early_embed_prefetcher",
        property(_probe_prefetcher),
    )

    class StubOp:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def functional(self, *args, **kwargs):
            return self

    monkeypatch.setattr(ps, "PreparedDraftConfidence", StubOp)
    monkeypatch.setattr(ps, "PreparedCausalPrefixAllocation", StubOp)
    monkeypatch.setattr(ps, "PreparedAllGather", StubOp)
    monkeypatch.setattr(ps, "PreparedAllReduce", StubOp)
    monkeypatch.setattr(ps, "PreparedBroadcast", StubOp)
    monkeypatch.setattr(ps, "_roce", lambda rt: True)

    real_empty = torch.empty
    real_zeros = torch.zeros
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: real_empty(*a, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch, "zeros", lambda *a, **kw: real_zeros(*a, **{**kw, "device": "cpu"}))

    target = SimpleNamespace(batch=b, width=depth + 1, owner=owner, target_token_capacity=8)
    limits = StubDeviceTensor((b,), torch.int32)
    confidence_out = StubDeviceTensor((2, b, depth), torch.float32)

    op = PreparedPackedSpeculativeRound(source, target, limits, confidence_out, name="round")
    assert prefetcher_probes == 1
    assert op.fuse_decode_prologue is True
    assert op.early_engram_publish is True
    assert op._can_defer_early_prefetch is has_prefetcher
    assert op.fused_gather is (not has_prefetcher)
    if has_prefetcher:
        assert op.gather is None
        assert op.broadcast is not None
        assert op.validation is not None
    else:
        assert op.gather is not None
        assert op.broadcast is None
        assert op.validation is None
