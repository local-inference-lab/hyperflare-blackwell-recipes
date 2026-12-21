# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for vocabulary top-k policy bounds, packet sizing, and sparse draft broadcast."""

from types import SimpleNamespace

import pytest
import torch

from ignition.declaration import SamplingDefaults, SamplingRange
from hyperflare_recipes.components.draft_sampling import DRAFT_CANDIDATES, PreparedDraftBlockBroadcast
from hyperflare_recipes.components.vocabulary_topk import (
    DEFAULT_TOP_K,
    MAX_TOP_K,
    _plan_stage1,
    bounded_vocabulary_top_k,
    topk_packet_bf16_cols,
)


def test_bounded_vocabulary_top_k_respects_defaults_and_ranges():
    fixed_20 = SamplingDefaults(temperature=1.0, top_p=0.95, top_k=20)
    assert bounded_vocabulary_top_k(fixed_20) == DEFAULT_TOP_K
    assert bounded_vocabulary_top_k(fixed_20, capacity=20) == 20
    assert bounded_vocabulary_top_k(fixed_20, capacity=16) is None

    ranged_ok = SamplingDefaults(
        temperature=1.0, top_p=0.95, top_k=20,
        ranges={"top_k": SamplingRange(1, 32)},
    )
    assert bounded_vocabulary_top_k(ranged_ok) == 32

    ranged_too_wide = SamplingDefaults(
        temperature=1.0, top_p=0.95, top_k=20,
        ranges={"top_k": SamplingRange(1, 64)},
    )
    assert bounded_vocabulary_top_k(ranged_too_wide) is None
    assert bounded_vocabulary_top_k(ranged_too_wide, capacity=64) == 64

    ranged_allows_disable = SamplingDefaults(
        temperature=1.0, top_p=0.95, top_k=20,
        ranges={"top_k": SamplingRange(-1, 20)},
    )
    assert bounded_vocabulary_top_k(ranged_allows_disable) is None

    unbounded = SamplingDefaults(temperature=1.0, top_p=0.95, top_k=-1)
    assert bounded_vocabulary_top_k(unbounded) is None
    assert bounded_vocabulary_top_k(None) is None


def test_topk_packet_cols_and_stage1_plan_invariants():
    assert topk_packet_bf16_cols(1) == 64
    assert topk_packet_bf16_cols(16) == 64
    assert topk_packet_bf16_cols(20) == 128
    assert topk_packet_bf16_cols(32) == 128
    assert topk_packet_bf16_cols(64) == 256
    for k in (1, 5, 16, 20, 32, 48, 64):
        cols = topk_packet_bf16_cols(k)
        assert cols % 64 == 0
        assert cols // 2 >= 2 * k

    with pytest.raises(ValueError):
        topk_packet_bf16_cols(0)
    with pytest.raises(ValueError):
        topk_packet_bf16_cols(MAX_TOP_K + 1)

    for rows, local_vocab, k in (
        (1, 124160, 32),
        (8, 124160, 32),
        (256, 124160, 32),
        (256, 248320, 32),
        (256, 62080, 32),
        (4, 257, 32),
        (4, 20, 32),
        (8, 248320, 64),
    ):
        tile, tpc, num_chunks, num_warps = _plan_stage1(rows, local_vocab, k)
        assert num_chunks >= 1
        assert num_chunks * tile * tpc >= local_vocab
        assert num_chunks * k <= 2048
        assert num_warps in (1, 2, 4)


def test_draft_block_broadcast_write_dense_false_deduplicates_token_zero_and_skips_dense_zero():
    """write_dense=False skips probabilities.zero_() and converts scatter-padded token-zero slots to unit mass."""
    batch, depth = 4, 3

    class FakeProposal:
        broadcast = None

        def __init__(self):
            self.bound = None
            self.proposal = self

        def bind_support(self, ids, probs, *, write_dense=True):
            self.bound = (ids.shape, probs.shape, write_dense)

    proposals = tuple(FakeProposal() for _ in range(depth))
    drafts = torch.zeros((batch, depth), dtype=torch.int64)
    valid = torch.zeros((batch, depth), dtype=torch.bool)
    sampled = torch.zeros((batch,), dtype=torch.int64)
    block = PreparedDraftBlockBroadcast(
        proposals, drafts, None, valid, sampled,
        runtime=None, session=None, coordinator=None, name="sparse.block",
        write_dense=False,
    )
    assert block.write_dense is False
    for prop in proposals:
        assert prop.bound == ((batch, DRAFT_CANDIDATES), (batch, DRAFT_CANDIDATES), False)

    state = block.begin(torch.device("cpu"))
    state["support_ids"].zero_()
    state["support_probabilities"].zero_()
    state["sampled"].zero_()
    state["valid"].fill_(True)

    # Row 0: token 0 kept at slot 0 (prob 0.25), tokens 4 and 7 at slots 1..2, remaining 61 padding slots repeat (0, 0.25).
    state["support_ids"][0, 0, :3] = torch.tensor([0, 4, 7])
    state["support_probabilities"][0, 0, :] = 0.25
    state["support_probabilities"][0, 0, 1] = 0.35
    state["support_probabilities"][0, 0, 2] = 0.40
    # Row 1: token 0 kept at slot 2 (prob 0.15), non-zero tokens before and after, padding slots repeat (0, 0.15).
    state["support_ids"][0, 1, :4] = torch.tensor([11, 22, 0, 33])
    state["support_probabilities"][0, 1, :] = 0.15
    state["support_probabilities"][0, 1, 0] = 0.45
    state["support_probabilities"][0, 1, 1] = 0.25
    state["support_probabilities"][0, 1, 3] = 0.15
    # Row 2: token 0 not kept (zero_prob = 0.0), tokens 5 and 9 kept.
    state["support_ids"][0, 2, :2] = torch.tensor([5, 9])
    state["support_probabilities"][0, 2, :2] = torch.tensor([0.6, 0.4])
    # Row 3: invalid row with all slots (0, 1.0) matching _select_and_sample / _fused_selector_draft_walk.
    state["valid"][0, 3] = False
    state["support_probabilities"][0, 3, :] = 1.0
    # Populate depths 1 and 2 with simple valid distributions.
    for d in (1, 2):
        state["support_ids"][d, :, 0] = 10 + d
        state["support_probabilities"][d, :, 0] = 1.0

    class ForbiddenDenseTensor:
        def zero_(self):
            raise AssertionError("write_dense=False must not zero dense probabilities")

        def scatter_(self, *args, **kwargs):
            raise AssertionError("write_dense=False must not scatter dense probabilities")

    active = torch.tensor([True, True, True, True])
    limits = torch.tensor([4, 4, 4, 4], dtype=torch.int32)
    support_ids, support_probs = block.finish(
        state, drafts, ForbiddenDenseTensor(), valid, sampled, active, limits,
    )
    assert support_ids.shape == (batch, depth, DRAFT_CANDIDATES)
    assert support_probs.shape == (batch, depth, DRAFT_CANDIDATES)
    assert support_ids.is_contiguous() and support_probs.is_contiguous()

    # Every row sums to exactly 1.0 and preserves exact q(0) under ID summation.
    torch.testing.assert_close(support_probs.sum(-1), torch.ones((batch, depth)), atol=1e-6, rtol=1e-6)
    q0_row0 = support_probs[0, 0][support_ids[0, 0] == 0].sum().item()
    q0_row1 = support_probs[1, 0][support_ids[1, 0] == 0].sum().item()
    q0_row2 = support_probs[2, 0][support_ids[2, 0] == 0].sum().item()
    q0_row3 = support_probs[3, 0][support_ids[3, 0] == 0].sum().item()
    assert q0_row0 == pytest.approx(0.25)
    assert q0_row1 == pytest.approx(0.15)
    assert q0_row2 == pytest.approx(0.0)
    assert q0_row3 == pytest.approx(1.0)
    assert not valid[3, 0].item()
    assert valid[0, 0].item() and valid[1, 0].item() and valid[2, 0].item()


def test_vocabulary_topk_rejects_zero_local_vocab():
    from ignition.components.sampling import DeviceRequestState
    from hyperflare_recipes.components.vocabulary_topk import PreparedVocabularyTopKDistributions

    device = torch.device("cpu")
    state = DeviceRequestState.allocate(device, vocab_size=64, capacity=4)
    logits = torch.zeros((2, 2, 0), dtype=torch.bfloat16, device=device)
    slots = torch.arange(2, dtype=torch.int32, device=device)
    gens = torch.ones((2,), dtype=torch.int64, device=device)
    live = torch.tensor([2], dtype=torch.int32, device=device)
    candidates = torch.zeros((2, 1), dtype=torch.int64, device=device)
    with pytest.raises(ValueError, match="vocabulary top-k shards"):
        PreparedVocabularyTopKDistributions(
            logits, state, slots, gens, live, candidates,
            start=0, runtime=None, session=None, coordinator=None, name="empty.shard",
        )


def test_plan_stage1_scales_wave_target_with_active_sms():
    # SM103 (160) and SM120 (170, 188) preserve the exact 1920-CTA floor plan.
    for rows, local_vocab, k in (
        (1, 124160, 32),
        (16, 248320, 32),
        (32, 248320, 32),
        (64, 124160, 32),
        (128, 124160, 32),
        (256, 248320, 64),
    ):
        baseline = _plan_stage1(rows, local_vocab, k)
        for sms in (160, 170, 188):
            assert _plan_stage1(rows, local_vocab, k, active_sms=sms) == baseline

    # 40-48-SM SM121 and 32-SM Green Context partitions coalesce into a single resident wave (<= 16 CTAs/SM).
    for rows, local_vocab, k in (
        (16, 248320, 32),
        (32, 248320, 32),
        (64, 248320, 32),
        (64, 124160, 32),
        (128, 124160, 32),
    ):
        _, base_tpc, base_chunks, _ = _plan_stage1(rows, local_vocab, k, active_sms=170)
        for sms in (32, 40, 44, 48):
            tile, tpc, num_chunks, num_warps = _plan_stage1(rows, local_vocab, k, active_sms=sms)
            assert num_chunks >= 1
            assert num_chunks * tile * tpc >= local_vocab
            assert num_chunks * k <= 2048
            assert tile * tpc <= 65536
            assert num_warps == 1
            assert tpc > base_tpc
            assert num_chunks < base_chunks
            assert rows * num_chunks <= sms * 16

    # Shapes that cannot fit inside one resident wave at the tpc=64 ceiling retain the 1920-CTA floor
    # rather than stepping into a partial second wave (~21 CTAs/SM).
    assert _plan_stage1(256, 124160, 32, active_sms=48) == _plan_stage1(256, 124160, 32, active_sms=170)

    for bad_sms in (0, -4, True, 48.0):
        for local_vocab in (256, 248320):
            with pytest.raises(ValueError, match="positive integer"):
                _plan_stage1(32, local_vocab, 32, active_sms=bad_sms)


def test_prepared_vocabulary_topk_uses_active_sm_count_and_session_identity(monkeypatch):
    from ignition.components.sampling import DeviceRequestState
    from hyperflare_recipes.components import vocabulary_topk as vtk
    from hyperflare_recipes.components.vocabulary_topk import (
        PreparedVocabularyTopKDistributions,
        _resolve_stage1_active_sms,
    )

    device = torch.device("cpu")
    batch, width, vocab, max_top_k = 8, 4, 248320, 32
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    logits = torch.empty((batch, width, vocab), dtype=torch.bfloat16, device=device)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.ones((batch,), dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    candidates = torch.zeros((batch, width - 1), dtype=torch.int64, device=device)

    sess_48 = SimpleNamespace(device_identity=SimpleNamespace(sm_count=48))
    sess_170 = SimpleNamespace(device_identity=SimpleNamespace(sm_count=170))
    op_48 = PreparedVocabularyTopKDistributions(
        logits, state, slots, gens, live, candidates,
        start=0, runtime=None, session=sess_48, coordinator=None, name="topk.sm48",
        max_top_k=max_top_k,
    )
    op_170 = PreparedVocabularyTopKDistributions(
        logits, state, slots, gens, live, candidates,
        start=0, runtime=None, session=sess_170, coordinator=None, name="topk.sm170",
        max_top_k=max_top_k,
    )
    assert (op_48._tpc, op_48._num_chunks) == (32, 16)
    assert (op_170._tpc, op_170._num_chunks) == (8, 61)
    assert op_48._stage1_keys.shape == (batch * width, 16 * max_top_k)
    assert op_170._stage1_keys.shape == (batch * width, 61 * max_top_k)

    seen_devices = []

    def fake_active_sm_count(dev):
        seen_devices.append(dev)
        return 32

    monkeypatch.setattr(vtk, "get_active_sm_count", fake_active_sm_count)
    cuda_dev = torch.device("cuda", 0)
    assert _resolve_stage1_active_sms(cuda_dev) == 32
    assert seen_devices == [cuda_dev]
    assert _resolve_stage1_active_sms(device, None) is None
    assert _resolve_stage1_active_sms(device, SimpleNamespace(device_identity=SimpleNamespace(sm_count=0))) is None
