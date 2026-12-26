# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared round metadata must outlive both sequential sampling workspaces."""

from types import SimpleNamespace
from dataclasses import dataclass

import pytest
import torch

from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound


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


@pytest.mark.parametrize("broadcast", [False, True])
def test_host_gets_raw_confidence_and_device_uses_calibration(monkeypatch, broadcast):
    from hyperflare_recipes.components import packed_speculation as ps

    @dataclass
    class Proposal:
        active: torch.Tensor
        confidence: torch.Tensor
        candidates: torch.Tensor

    source, target = operands()
    target.width = source.width
    target.priced_limits = None
    owner = source.owner
    owner.inputs.row_slot_ids = torch.arange(4)
    owner.inputs.row_generations = owner.requests.generation = torch.ones(4)
    owner.requests.status = torch.tensor([0, 2, 0, 0])
    owner.inputs.live_rows = 2
    owner.frame = torch.tensor([1])
    raw = torch.tensor([[.3, .6]] * 4)
    adjusted = torch.zeros_like(raw)
    adjusted[0] = torch.tensor([.8, .4])
    proposal = Proposal(torch.ones(4, dtype=torch.bool), raw, torch.zeros(4, 3, dtype=torch.long))
    source.probability_shape = (4, 2, 8)
    source.propose = lambda **kw: proposal
    source.commit_draft_rng = lambda **kw: None
    target.verify = lambda admitted, *, proposal, probabilities: (
        admitted, proposal.confidence, SimpleNamespace(emitted_count=torch.ones(4))
    )
    op = object.__new__(PreparedPackedSpeculativeRound)
    op.source, op.target = source, target
    op.adaptive = (torch.zeros(9, 9), torch.zeros(8), None)
    op.prefix_limits = torch.full((4,), 3, dtype=torch.int32)
    op.confidence_output = torch.full((2, 5, 3), -1.)
    op.fused_gather = False
    op.broadcast = (lambda tensors: None) if broadcast else None
    op.on_tokens_ready = None

    def head(p):
        return p.confidence

    def allocate(confidence, slots, submitted, valid, *args):
        torch.testing.assert_close(confidence, adjusted)
        return submitted & valid

    head.offset = 0
    op.confidence_head = head
    op.allocator = allocate
    def features(*args, realized=False, draw_limits=None):
        assert not realized and draw_limits is None
        return adjusted, torch.ones_like(raw)

    monkeypatch.setattr(ps, "price_features", features)
    monkeypatch.setattr(torch.library, "wrap_triton", lambda kernel: {(1,): lambda *a, **kw: None})
    admitted, survival, _ = op()
    assert admitted.tolist() == [True, False, False, False]
    torch.testing.assert_close(survival, adjusted)
    expected = torch.zeros(5, 3)
    expected[0, :2] = torch.tensor([.3, .6])
    torch.testing.assert_close(op.confidence_output[1], expected)
    assert (op.confidence_output[0] == -1.).all()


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
