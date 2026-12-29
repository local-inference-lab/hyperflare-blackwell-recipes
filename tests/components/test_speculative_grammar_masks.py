# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for per-position speculative grammar masks and target-distribution parity."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components import speculation as spec_mod
from hyperflare_recipes.components.speculation import (
    FINISHED,
    RUNNING,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)
from dataclasses import dataclass

from hyperflare_recipes.components.speculative_grammar import grammar_mask_words
from ignition.components.completion import COMPLETION_FRAMES, CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import DeviceRequestState
from .target_score_reference import UnfusedSpeculativeDistributions


@dataclass(frozen=True)
class SpeculativeGrammarBuffers:
    """Local test fixture mirroring device-resident per-position grammar masks and counts."""

    mask: torch.Tensor
    count: torch.Tensor

    @classmethod
    def allocate(cls, capacity: int, positions: int, vocab_size: int, device) -> SpeculativeGrammarBuffers:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("speculative grammar capacity must be a positive integer")
        if type(positions) is not int or not 1 <= positions < (1 << 31):
            raise ValueError("speculative grammar positions must be a positive Int32 count")
        words = grammar_mask_words(vocab_size)
        mask = torch.full((capacity, positions, words), -1, dtype=torch.int32, device=device)
        count = torch.zeros((capacity,), dtype=torch.int32, device=device)
        return cls(mask=mask, count=count)

    @property
    def positions(self) -> int:
        return int(self.mask.shape[1])

    def target_kwargs(self) -> dict[str, torch.Tensor]:
        return {
            "grammar_masks": self.mask,
            "grammar_mask_count": self.count,
        }

_CUDA_TESTS_ENABLED = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()


def _make_request_state(*, capacity: int = 4, vocab_size: int = 64, device: str = "cpu") -> DeviceRequestState:
    state = DeviceRequestState.allocate(device, vocab_size=vocab_size, capacity=capacity)
    for slot in range(capacity):
        state.generation[slot] = slot + 1
        state.status[slot] = RUNNING
        state.max_new_tokens[slot] = 32
        state.consumed_tokens[slot] = 4
        state.generated_tokens[slot] = 1
        state.pending_token[slot] = 3
        state.parameters[slot] = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device)
        state.top_k[slot] = 0
        state.grammar_enabled[slot] = 0
        state.grammar_mask[slot].fill_(-1)
    return state


def _metadata(batch: int, *, live: int | None = None, device: str = "cpu"):
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    generations = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
    live_rows = torch.tensor([batch if live is None else live], dtype=torch.int32, device=device)
    return slots, generations, live_rows


def _bitmask_row(allowed_ids: list[int] | set[int], vocab_size: int) -> torch.Tensor:
    words = grammar_mask_words(vocab_size)
    row = torch.zeros(words, dtype=torch.int32)
    for tok in allowed_ids:
        assert 0 <= tok < vocab_size
        word_idx = tok // 32
        bit = 1 << (tok % 32)
        val = int(row[word_idx].item()) | bit
        if val >= (1 << 31):
            val -= 1 << 32
        row[word_idx] = val
    return row


class _NoLogprobs:
    def prepare(self):
        pass

    def functional(self, *, session=None, dynamic_inputs=False):
        return self

    def __call__(self):
        raise AssertionError("unexpected logprobs invocation when logprobs are disabled")

    def run(self, logits, *, slots=None, generations=None, live_rows=None, sample_indices=None):
        raise AssertionError("unexpected logprobs invocation when logprobs are disabled")


def _exact(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    if actual.is_floating_point():
        assert torch.equal(torch.isnan(actual), torch.isnan(expected))
        non_nan = ~torch.isnan(expected)
        assert torch.equal(actual.view(torch.int32)[non_nan], expected.view(torch.int32)[non_nan])
    else:
        assert torch.equal(actual, expected)


# ---------------------------------------------------------------------------
# 1. Buffer helpers
# ---------------------------------------------------------------------------


def test_speculative_grammar_buffers():
    bufs = SpeculativeGrammarBuffers.allocate(capacity=4, positions=5, vocab_size=65, device="cpu")
    assert bufs.positions == 5
    assert bufs.mask.shape == (4, 5, 3)
    assert bufs.count.shape == (4,)
    assert bufs.mask.dtype == torch.int32
    assert bufs.count.dtype == torch.int32
    assert bool((bufs.mask == -1).all())
    assert bool((bufs.count == 0).all())
    assert bufs.target_kwargs() == {"grammar_masks": bufs.mask, "grammar_mask_count": bufs.count}

    # Invalid / bool arguments are rejected.
    with pytest.raises(ValueError, match="positive integer"):
        SpeculativeGrammarBuffers.allocate(capacity=True, positions=4, vocab_size=32, device="cpu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive Int32"):
        SpeculativeGrammarBuffers.allocate(capacity=2, positions=0, vocab_size=32, device="cpu")
    with pytest.raises(ValueError, match="positive integer"):
        grammar_mask_words(0)


# ---------------------------------------------------------------------------
# 2. PreparedSpeculativeDistributions 3D grammar masking, oracle parity, tracing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "width,offset,prefix_masks,positions",
    [(2, 1, True, 8), (4, 1, True, 5), (5, 0, True, 5), (6, 0, True, 8), (8, 0, True, 8), (3, 0, False, 8)],
)
def test_unfused_target_score_reference_parity_matches_prepared_scores(width, offset, prefix_masks, positions):
    """Mirror test_conditional_scores_cuda.py on CPU: oracle and PreparedSpeculativeDistributions stay bit-exact."""
    batch, vocab, capacity = 4, 256, 4
    generator = torch.Generator().manual_seed(932 + batch * 10 + width)
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=capacity)
    state.generation.fill_(7)
    state.status.fill_(RUNNING)
    state.histogram.copy_(torch.randint(0, 3, state.histogram.shape, generator=generator, dtype=torch.int32))
    state.parameters.copy_(
        torch.tensor(
            [
                [0.0, 0.95, 0.0, 0.8, -0.1, 0.3],
                [0.7, 0.9, 0.1, 1.3, 0.2, -0.05],
                [1.2, 1.0, 0.05, 1.0, -0.2, 0.1],
                [1.0, 0.8, 0.0, 1.1, 0.3, -0.1],
            ]
        )
    )
    state.top_k.copy_(torch.tensor([0, 17, 32, 100], dtype=torch.int32))
    state.grammar_enabled.copy_(torch.tensor([0, 1, 0, 1], dtype=torch.int32))
    state.grammar_mask.fill_(-1)
    slots = torch.tensor([3, 0, 2, 1], dtype=torch.int32)
    epochs = torch.tensor([7, 7, 99, 7], dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    candidates = torch.tensor([[7, 7, -1, 9, vocab, 3, 4, 5]] * batch, dtype=torch.int64)
    logits = torch.randn((batch, width, vocab), generator=generator, dtype=torch.float32)
    masks = state.grammar_mask[:, None].expand(-1, positions, -1).clone() if prefix_masks else None
    counts = torch.full((capacity,), 2, dtype=torch.int32) if prefix_masks else None
    options = dict(prefix_offset=offset, grammar_masks=masks, grammar_mask_count=counts)

    reference = UnfusedSpeculativeDistributions(logits, state, slots, epochs, live, candidates, **options)
    candidate = PreparedSpeculativeDistributions(logits, state, slots, epochs, live, candidates, **options)

    for phase in range(5):
        if phase == 1:
            live.fill_(batch - 1)
            if counts is not None:
                counts[0] = 0
                counts[1] = positions + 1
                counts[3] = 2
        elif phase == 2:
            live.fill_(batch)
            logits[0, 0, 5] = float("nan")
            logits[0, 0, 6] = float("inf")
            logits[0, 0, 7] = -float("inf")
            logits[0, 0, 0] = 0.0
            logits[0, 0, 1] = -0.0
            if masks is not None:
                masks.zero_()
                masks[..., 0] = 1 << 4
                logits[:, :, 4] = 1.0
                logits[:, :, 5] = float("nan")
        elif phase == 3:
            live.fill_(batch)
            if counts is not None:
                # Exercise count <= 0 on grammar-enabled slots (slot 3 -> row 0, slot 1 -> row 3).
                counts[3] = 0
                counts[1] = -1
        elif phase == 4:
            live.fill_(-1)

        ref_safe, ref_params = reference.prepare_scores()
        cand_safe, cand_params = candidate.prepare_scores()
        _exact(cand_safe, ref_safe)
        _exact(cand_params, ref_params)
        for name in ("scores", "maximum", "valid", "packed_top_k", "packed_top_p"):
            _exact(getattr(candidate, name), getattr(reference, name))

        # Explicitly verify inactive 3D grammar rows mask to -inf in both oracle and candidate.
        if prefix_masks and phase == 1:
            # Row 0 maps to slot 3 (grammar_enabled=1, count=2): prefixes >= 2 must be -inf and invalid.
            for c_idx in range(width):
                if c_idx + offset >= 2:
                    assert bool(torch.isneginf(reference.scores[0, c_idx]).all())
                    assert bool(torch.isneginf(reference.maximum[0, c_idx]))
                    assert not bool(reference.valid[0, c_idx].item())
            # Row 3 maps to slot 1 (grammar_enabled=1, count=9 > 8): all positions masked to -inf.
            assert bool(torch.isneginf(reference.scores[3]).all())
            assert bool(torch.isneginf(reference.maximum[3]).all())
            assert not bool(reference.valid[3].any().item())
        if prefix_masks and phase == 3:
            # Row 0 (slot 3, grammar_enabled=1, count=0) and row 3 (slot 1, grammar_enabled=1, count=-1).
            for r_idx in (0, 3):
                assert bool(torch.isneginf(reference.scores[r_idx]).all())
                assert bool(torch.isneginf(reference.maximum[r_idx]).all())
                assert not bool(reference.valid[r_idx].any().item())


@pytest.mark.parametrize("tail_poison", [0, -1, 0x55555555])
def test_3d_grammar_mask_per_position_and_unread_tail_contract(tail_poison):
    vocab = 64
    batch, width, positions = 4, 4, 4
    state = _make_request_state(capacity=4, vocab_size=vocab)
    state.grammar_enabled[:] = torch.tensor([1, 1, 1, 0], dtype=torch.int32)

    bufs = SpeculativeGrammarBuffers.allocate(capacity=4, positions=positions, vocab_size=vocab, device="cpu")
    bufs.mask.fill_(tail_poison)
    bufs.mask[0, 0] = _bitmask_row([5, 10], vocab)
    bufs.mask[0, 1] = _bitmask_row([12], vocab)
    bufs.mask[0, 2] = _bitmask_row([33, 63], vocab)
    bufs.mask[3].fill_(0)
    bufs.count[:] = torch.tensor([3, -1, 5, 0], dtype=torch.int32)

    logits = torch.arange(batch * width * vocab, dtype=torch.float32).reshape(batch, width, vocab) / 100.0
    candidates = torch.tensor([[5, 12, 33], [1, 2, 3], [1, 2, 3], [1, 2, 3]], dtype=torch.int64)
    op = PreparedSpeculativeDistributions(
        logits,
        state,
        *_metadata(batch),
        candidates,
        **bufs.target_kwargs(),
    )
    op.prepare_scores()

    assert op.valid[0].tolist() == [True, True, True, False]
    assert op.valid[1].tolist() == [False, False, False, False]
    assert op.valid[2].tolist() == [False, False, False, False]
    assert op.valid[3].tolist() == [True, True, True, True]

    for pos, allowed in ((0, {5, 10}), (1, {12}), (2, {33, 63})):
        for tok in range(vocab):
            if tok in allowed:
                assert op.scores[0, pos, tok].item() == pytest.approx(logits[0, pos, tok].item())
            else:
                assert op.scores[0, pos, tok].item() == float("-inf")
    assert bool(torch.isneginf(op.scores[0, 3]).all())
    assert bool(torch.isneginf(op.scores[1]).all())
    assert bool(torch.isneginf(op.scores[2]).all())
    torch.testing.assert_close(op.scores[3], logits[3], rtol=0, atol=0)


def test_3d_grammar_mask_non_multiple_of_32_vocab_and_sign_bit_tokens():
    vocab = 65
    state = _make_request_state(capacity=2, vocab_size=vocab)
    state.grammar_enabled[:] = torch.tensor([1, 1], dtype=torch.int32)
    bufs = SpeculativeGrammarBuffers.allocate(capacity=2, positions=3, vocab_size=vocab, device="cpu")
    bufs.mask[0, 0] = _bitmask_row([0, 31], vocab)
    bufs.mask[0, 1] = _bitmask_row([32, 63], vocab)
    bufs.mask[0, 2] = _bitmask_row([64], vocab)
    bufs.mask[1, 0] = _bitmask_row([], vocab)
    bufs.count[:] = torch.tensor([3, 1], dtype=torch.int32)

    logits = torch.linspace(-1.0, 2.0, 2 * 3 * vocab).reshape(2, 3, vocab)
    candidates = torch.tensor([[31, 63], [0, 0]], dtype=torch.int64)
    op = PreparedSpeculativeDistributions(logits, state, *_metadata(2), candidates, **bufs.target_kwargs())
    op.prepare_scores()

    assert op.valid[0].tolist() == [True, True, True]
    assert op.valid[1].tolist() == [False, False, False]
    assert op.scores[0, 0, 31].item() == pytest.approx(logits[0, 0, 31].item())
    assert op.scores[0, 0, 30].item() == float("-inf")
    assert op.scores[0, 1, 63].item() == pytest.approx(logits[0, 1, 63].item())
    assert op.scores[0, 1, 62].item() == float("-inf")
    assert op.scores[0, 2, 64].item() == pytest.approx(logits[0, 2, 64].item())
    assert op.scores[0, 2, 0].item() == float("-inf")


def test_3d_grammar_mask_chunked_col_offset_and_prefix_offset_parity():
    vocab = 64
    batch, width = 2, 4
    state = _make_request_state(capacity=2, vocab_size=vocab)
    state.grammar_enabled[:] = torch.tensor([1, 1], dtype=torch.int32)
    bufs = SpeculativeGrammarBuffers.allocate(capacity=2, positions=6, vocab_size=vocab, device="cpu")
    for p_idx in range(6):
        bufs.mask[0, p_idx] = _bitmask_row([p_idx, p_idx + 10, 60 - p_idx], vocab)
        bufs.mask[1, p_idx] = _bitmask_row([2 * p_idx + 1], vocab)
    bufs.count[:] = torch.tensor([5, 3], dtype=torch.int32)

    logits = torch.randn((batch, width, vocab), generator=torch.Generator().manual_seed(7))
    candidates = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int64)
    limits = torch.tensor([4, 2], dtype=torch.int32)

    full = PreparedSpeculativeDistributions(
        logits,
        state,
        *_metadata(batch),
        candidates,
        prefix_offset=1,
        token_limits=limits,
        **bufs.target_kwargs(),
    )
    full.prepare_scores()

    chunked = PreparedSpeculativeDistributions(
        logits,
        state,
        *_metadata(batch),
        candidates,
        prefix_offset=1,
        token_limits=limits,
        chunk_width=2,
        **bufs.target_kwargs(),
    )
    for c0 in range(0, width, 2):
        sub_scratch = {
            "scores": torch.empty((batch, 2, vocab), dtype=torch.float32),
            "maximum": torch.empty((batch, 2), dtype=torch.float32),
            "valid": torch.empty((batch, 2), dtype=torch.bool),
            "packed_top_k": torch.empty((batch * 2,), dtype=torch.int32),
            "packed_top_p": torch.empty((batch * 2,), dtype=torch.float32),
        }
        chunked._prepare_scores(
            sub_scratch, logits[:, c0 : c0 + 2].contiguous(), col_offset=c0, total_width=width, cur_width=2
        )
        torch.testing.assert_close(sub_scratch["scores"], full.scores[:, c0 : c0 + 2], rtol=0, atol=0)
        torch.testing.assert_close(sub_scratch["maximum"], full.maximum[:, c0 : c0 + 2], rtol=0, atol=0)
        assert torch.equal(sub_scratch["valid"], full.valid[:, c0 : c0 + 2])


def test_legacy_2d_grammar_fallback_invalidates_positions_past_zero():
    vocab = 64
    state = _make_request_state(capacity=2, vocab_size=vocab)
    state.grammar_enabled[:] = torch.tensor([1, 0], dtype=torch.int32)
    state.grammar_mask[0] = _bitmask_row([7, 8], vocab)

    logits = torch.randn((2, 3, vocab), generator=torch.Generator().manual_seed(11))
    candidates = torch.tensor([[7, 8], [1, 2]], dtype=torch.int64)
    op = PreparedSpeculativeDistributions(logits, state, *_metadata(2), candidates)
    op.prepare_scores()
    assert op.valid[0].tolist() == [True, False, False]
    assert op.valid[1].tolist() == [True, True, True]


def test_3d_grammar_scores_trace_under_fake_tensor_mode_and_dynamo_eager():
    vocab = 64
    state = _make_request_state(capacity=2, vocab_size=vocab)
    state.grammar_enabled[:] = torch.tensor([1, 0], dtype=torch.int32)
    bufs = SpeculativeGrammarBuffers.allocate(capacity=2, positions=4, vocab_size=vocab, device="cpu")
    bufs.mask[0, 0] = _bitmask_row([2, 3], vocab)
    bufs.mask[0, 1] = _bitmask_row([4, 5], vocab)
    bufs.mask[0, 2] = _bitmask_row([6, 7], vocab)
    bufs.count[:] = torch.tensor([3, 0], dtype=torch.int32)

    logits = torch.randn((2, 3, vocab), generator=torch.Generator().manual_seed(13))
    candidates = torch.tensor([[2, 4], [1, 2]], dtype=torch.int64)

    ref = PreparedSpeculativeDistributions(logits, state, *_metadata(2), candidates, **bufs.target_kwargs())
    ref.prepare_scores()

    op = PreparedSpeculativeDistributions(
        torch.zeros_like(logits),
        state,
        *_metadata(2),
        torch.full_like(candidates, -1),
        **bufs.target_kwargs(),
    ).functional()

    def run_scores(x, cand):
        scratch = {
            "scores": torch.empty((2, 3, vocab), dtype=torch.float32, device=x.device),
            "maximum": torch.empty((2, 3), dtype=torch.float32, device=x.device),
            "valid": torch.empty((2, 3), dtype=torch.bool, device=x.device),
            "packed_top_k": torch.empty((6,), dtype=torch.int32, device=x.device),
            "packed_top_p": torch.empty((6,), dtype=torch.float32, device=x.device),
        }
        op._prepare_scores(scratch, x, candidates=cand)
        return scratch["scores"], scratch["maximum"], scratch["valid"]

    compiled = torch.compile(run_scores, backend="aot_eager", fullgraph=True)
    scores, maximum, valid = compiled(logits, candidates)
    torch.testing.assert_close(scores, ref.scores, rtol=0, atol=0)
    torch.testing.assert_close(maximum, ref.maximum, rtol=0, atol=0)
    assert torch.equal(valid, ref.valid)

    with FakeTensorMode(allow_non_fake_inputs=True):
        fake_logits = torch.empty_like(logits)
        fake_cands = torch.empty_like(candidates)
        f_scores, f_max, f_valid = run_scores(fake_logits, fake_cands)
        assert f_scores.shape == (2, 3, vocab)
        assert f_max.shape == (2, 3)
        assert f_valid.shape == (2, 3)


# ---------------------------------------------------------------------------
# 3. Component-level JSON schema pipeline (Distributions -> StochasticVerification -> Commit)
# ---------------------------------------------------------------------------

_JSON_VOCAB = [
    "{",        # 0
    '"ok"',     # 1
    ":",        # 2
    "true",     # 3
    "false",    # 4
    ",",        # 5
    '"n"',      # 6
    "0",        # 7
    "1",        # 8
    "2",        # 9
    "}",        # 10
    "<eos>",    # 11
    "BAD_A",    # 12 (never legal under schema)
    "BAD_B",    # 13 (never legal under schema)
]
_JSON_VOCAB_SIZE = 32
_JSON_EOS = 11

# Deterministic DFA for {"ok":(true|false),"n":(0|1|2)}<eos>:
_JSON_DFA: dict[int, tuple[list[int], dict[int, int]]] = {
    0: ([0], {0: 1}),
    1: ([1], {1: 2}),
    2: ([2], {2: 3}),
    3: ([3, 4], {3: 4, 4: 4}),
    4: ([5], {5: 5}),
    5: ([6], {6: 6}),
    6: ([2], {2: 7}),
    7: ([7, 8, 9], {7: 8, 8: 8, 9: 8}),
    8: ([10], {10: 9}),
    9: ([11], {11: 10}),
    10: ([], {}),
}


class _JsonGrammarTracker:
    def __init__(self, state_id: int = 0):
        self.state_id = state_id

    def allowed(self, state_id: int | None = None) -> list[int]:
        sid = self.state_id if state_id is None else state_id
        return list(_JSON_DFA[sid][0])

    def advance(self, token_id: int) -> None:
        _, trans = _JSON_DFA[self.state_id]
        assert token_id in trans, f"Illegal token {token_id} in grammar state {self.state_id}"
        self.state_id = trans[token_id]

    def build_forced_prefix_masks(self, max_positions: int, vocab_size: int) -> tuple[torch.Tensor, int]:
        masks = torch.zeros((max_positions, grammar_mask_words(vocab_size)), dtype=torch.int32)
        sid = self.state_id
        count = 0
        while count < max_positions:
            allowed, trans = _JSON_DFA[sid]
            if not allowed:
                break
            masks[count] = _bitmask_row(allowed, vocab_size)
            count += 1
            if len(allowed) != 1:
                break
            sid = trans[allowed[0]]
        return masks, count

    def build_draft_ahead_masks(
        self,
        draft_tokens: list[int],
        max_positions: int,
        vocab_size: int,
    ) -> tuple[torch.Tensor, int]:
        masks = torch.zeros((max_positions, grammar_mask_words(vocab_size)), dtype=torch.int32)
        sid = self.state_id
        count = 0
        while count < max_positions:
            allowed, trans = _JSON_DFA[sid]
            if not allowed:
                break
            masks[count] = _bitmask_row(allowed, vocab_size)
            count += 1
            if count >= max_positions:
                break
            if count - 1 < len(draft_tokens) and draft_tokens[count - 1] in trans:
                sid = trans[draft_tokens[count - 1]]
            elif len(allowed) == 1:
                sid = trans[allowed[0]]
            else:
                break
        return masks, count


def _target_logits_for_prefix(history: list[int], vocab_size: int) -> torch.Tensor:
    step = len(history)
    gen = torch.Generator().manual_seed(1000 + step * 37 + sum((i + 1) * t for i, t in enumerate(history)))
    logits = torch.randn(vocab_size, generator=gen)
    logits[12] = 9.5
    logits[13] = 8.5
    return logits


def _cpu_target_probs_from_scores(scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    probs = torch.zeros_like(scores)
    for b in range(scores.shape[0]):
        for w in range(scores.shape[1]):
            if valid[b, w]:
                probs[b, w] = torch.softmax(scores[b, w], dim=-1)
            else:
                probs[b, w, 0] = 1.0
    return probs


def _make_cpu_verify_chain(*, greedy: bool, rng: torch.Generator):
    """Exact CPU reference drop-in for FlashInfer's CUDA-only verify_chain."""

    def _chain(draft_probs, ids, target_probs, independent_accepted, emitted_drafts, *, seed, offset):
        batch, width, _ = target_probs.shape
        out_tokens = torch.full((batch, width), -1, dtype=torch.int64, device=target_probs.device)
        for b in range(batch):
            accepted = 0
            for k in range(width - 1):
                tok = int(ids[b, k].item())
                if greedy:
                    best = int(target_probs[b, k].argmax().item())
                    if tok == best:
                        out_tokens[b, k] = tok
                        accepted += 1
                    else:
                        out_tokens[b, k] = best
                        break
                else:
                    p_t = float(target_probs[b, k, tok].item())
                    q_t = float(draft_probs[b, k, tok].item())
                    accept_prob = 1.0 if q_t <= 0.0 and p_t > 0.0 else (0.0 if q_t <= 0.0 else min(1.0, p_t / q_t))
                    if float(torch.rand((), generator=rng).item()) < accept_prob:
                        out_tokens[b, k] = tok
                        accepted += 1
                    else:
                        residual = (target_probs[b, k] - draft_probs[b, k]).clamp_min(0.0)
                        residual = residual / residual.sum()
                        out_tokens[b, k] = int(torch.multinomial(residual, 1, generator=rng).item())
                        break
            else:
                if greedy:
                    out_tokens[b, width - 1] = int(target_probs[b, width - 1].argmax().item())
                else:
                    out_tokens[b, width - 1] = int(torch.multinomial(target_probs[b, width - 1], 1, generator=rng).item())
            emitted_drafts[b] = accepted
            independent_accepted[b] = accepted
        return out_tokens, independent_accepted, emitted_drafts

    return _chain


def _run_width1_constrained_greedy(vocab_size: int) -> list[int]:
    tracker = _JsonGrammarTracker()
    emitted: list[int] = []
    state = _make_request_state(capacity=1, vocab_size=vocab_size)
    state.grammar_enabled[0] = 1
    state.parameters[0, 0] = 0.05
    bufs = SpeculativeGrammarBuffers.allocate(capacity=1, positions=1, vocab_size=vocab_size, device="cpu")
    while tracker.allowed():
        masks, count = tracker.build_forced_prefix_masks(1, vocab_size)
        bufs.mask[0].copy_(masks)
        bufs.count[0] = count
        logits = _target_logits_for_prefix(emitted, vocab_size).view(1, 1, vocab_size)
        op = PreparedSpeculativeDistributions(
            logits,
            state,
            *_metadata(1),
            torch.zeros((1, 0), dtype=torch.int64),
            **bufs.target_kwargs(),
        )
        op.prepare_scores()
        assert bool(op.valid[0, 0])
        tok = int(op.scores[0, 0].argmax().item())
        emitted.append(tok)
        tracker.advance(tok)
        if tok == _JSON_EOS:
            break
    return emitted


@pytest.mark.parametrize("width", [2, 3, 4])
@pytest.mark.parametrize("mode", ["forced_prefix", "draft_ahead", "adversarial_drafts"])
def test_component_json_schema_pipeline_via_stochastic_verification(monkeypatch, width, mode):
    """Exercise PreparedSpeculativeDistributions -> PreparedStochasticVerification -> PreparedSpeculativeCommit."""
    expected_tokens = _run_width1_constrained_greedy(_JSON_VOCAB_SIZE)
    expected_json = "".join(_JSON_VOCAB[t] for t in expected_tokens[:-1])
    parsed = json.loads(expected_json)
    assert isinstance(parsed["ok"], bool) and isinstance(parsed["n"], int)

    rng = torch.Generator().manual_seed(42 + width)
    monkeypatch.setattr(
        spec_mod,
        "verify_chain",
        _make_cpu_verify_chain(greedy=(mode != "adversarial_drafts"), rng=rng),
    )

    tracker = _JsonGrammarTracker()
    emitted: list[int] = []
    state = _make_request_state(capacity=1, vocab_size=_JSON_VOCAB_SIZE)
    state.grammar_enabled[0] = 1
    state.eos_count[0] = 1
    state.eos_token_ids[0, 0] = _JSON_EOS
    state.parameters[0, 0] = 0.05
    spec_rng = SpeculativeRngState.allocate("cpu", capacity=1)
    bufs = SpeculativeGrammarBuffers.allocate(capacity=1, positions=width, vocab_size=_JSON_VOCAB_SIZE, device="cpu")
    completion = CompletionOutputs.allocate((COMPLETION_FRAMES, 1, VECTOR_TOKENS_FIELD + width), device="cpu")
    frame = torch.tensor([0], dtype=torch.int32)
    sequence = torch.tensor([1], dtype=torch.int64)

    pending_next_drafts: list[int] = []
    rounds = 0
    while tracker.allowed() and rounds < 32:
        rounds += 1
        if mode == "forced_prefix":
            masks, count = tracker.build_forced_prefix_masks(width, _JSON_VOCAB_SIZE)
        else:
            masks, count = tracker.build_draft_ahead_masks(pending_next_drafts, width, _JSON_VOCAB_SIZE)
        assert count >= 1
        bufs.mask[0].fill_(0x55555555)
        bufs.mask[0, :count].copy_(masks[:count])
        bufs.count[0] = count

        round_limit = min(width, count)
        if mode == "draft_ahead" and pending_next_drafts:
            round_drafts = pending_next_drafts[: round_limit - 1]
        elif mode == "adversarial_drafts":
            round_drafts = [12 if (k % 2 == 0) else 13 for k in range(round_limit - 1)]
        else:
            round_drafts = []
            sim_hist = list(emitted)
            for k in range(round_limit - 1):
                l_k = _target_logits_for_prefix(sim_hist, _JSON_VOCAB_SIZE)
                allowed_k = [t for t in range(_JSON_VOCAB_SIZE) if (int(masks[k, t // 32].item()) >> (t % 32)) & 1]
                best_k = max(allowed_k, key=lambda t: float(l_k[t].item()))
                round_drafts.append(best_k)
                sim_hist.append(best_k)

        padded_drafts = round_drafts + [0] * (width - 1 - len(round_drafts))
        candidates = torch.tensor([padded_drafts], dtype=torch.int64)
        logits_rows = []
        sim_hist = list(emitted)
        for pos in range(width):
            logits_rows.append(_target_logits_for_prefix(sim_hist, _JSON_VOCAB_SIZE))
            if pos < len(round_drafts):
                sim_hist.append(round_drafts[pos])
        logits = torch.stack(logits_rows, dim=0).unsqueeze(0)
        token_limits = torch.tensor([round_limit], dtype=torch.int32)

        # Stage 1: real PreparedSpeculativeDistributions._prepare_scores with 3D grammar masks.
        dist = PreparedSpeculativeDistributions(
            logits,
            state,
            *_metadata(1),
            candidates,
            token_limits=token_limits,
            **bufs.target_kwargs(),
        )
        dist.prepare_scores()
        assert dist.valid[0, :round_limit].all()
        assert not dist.valid[0, round_limit:].any()

        target_probs = _cpu_target_probs_from_scores(dist.scores, dist.valid)
        draft_probs = torch.full((1, width - 1, _JSON_VOCAB_SIZE), 1.0 / _JSON_VOCAB_SIZE, dtype=torch.float32)
        draft_valid = torch.zeros((1, width - 1), dtype=torch.bool)
        for k, d_tok in enumerate(round_drafts):
            draft_probs[0, k].fill_(1e-6)
            draft_probs[0, k, d_tok] = 1.0 - (_JSON_VOCAB_SIZE - 1) * 1e-6
            draft_valid[0, k] = True

        # Stage 2: real PreparedStochasticVerification (with CPU verify_chain drop-in).
        verifier = PreparedStochasticVerification(
            draft_probs,
            candidates,
            target_probs,
            state,
            *_metadata(1),
            rng=spec_rng,
            draft_valid=draft_valid,
            target_valid=dist.valid,
            token_limits=token_limits,
            grammar_mask_count=bufs.count,
        )
        verifier._prepared = True
        for mask_op in verifier.probability_masks:
            mask_op.prepared = True

            def _apply_mask(source, destination, valid_in, limits_in, dummy, *, offset=mask_op.limit_offset):
                cols = torch.arange(source.shape[1])[None, :]
                keep = valid_in[:, None] & (cols < limits_in[:, None] - offset)
                destination.copy_(torch.where(keep[:, :, None], source, dummy))

            monkeypatch.setattr(mask_op, "run_disjoint", _apply_mask)

        verifier.functional()
        v_scratch = {name: torch.empty(shape, dtype=dtype) for name, (shape, dtype) in verifier.layout.items()}
        acceptance = verifier.run(
            v_scratch,
            draft_probs,
            target_probs,
            dist.valid,
            drafts=candidates,
            draft_valid=draft_valid,
            disjoint=True,
        )
        assert bool(acceptance.valid[0].item())
        if mode == "adversarial_drafts" and len(round_drafts) > 0:
            # Illegal draft has target_prob == 0 -> verifier MUST reject at k=0 (survival[0] == 0).
            assert int(acceptance.accepted_drafts[0].item()) == 0
            assert float(acceptance.survival[0, 0].item()) == 0.0

        # Stage 3: real PreparedSpeculativeCommit.
        inputs = torch.tensor([[int(state.pending_token[0].item()), *padded_drafts]], dtype=torch.int64)
        commit = PreparedSpeculativeCommit(
            state,
            acceptance,
            inputs,
            *_metadata(1),
            completion,
            frame,
            sequence,
            logprobs=_NoLogprobs(),
            rng=spec_rng,
            token_limits=token_limits,
        )
        out = commit()
        emitted_cnt = int(out.emitted_count[0].item())
        assert emitted_cnt >= 1
        for tok in out.emitted_ids[0, :emitted_cnt].tolist():
            tracker.advance(tok)
            emitted.append(tok)

        if int(state.status[0].item()) != RUNNING:
            pending_next_drafts = []
            break
        if mode != "draft_ahead":
            pending_next_drafts = []
        else:
            sim_tracker = _JsonGrammarTracker(tracker.state_id)
            lookahead = []
            for _ in range(width - 1):
                allowed_next = sim_tracker.allowed()
                if not allowed_next:
                    break
                pick = allowed_next[0]
                lookahead.append(pick)
                sim_tracker.advance(pick)
            pending_next_drafts = lookahead

        frame.copy_(1 - frame)
        sequence.add_(1)

    assert emitted[-1] == _JSON_EOS
    decoded_json = "".join(_JSON_VOCAB[t] for t in emitted[:-1])
    decoded_obj = json.loads(decoded_json)
    assert isinstance(decoded_obj["ok"], bool) and isinstance(decoded_obj["n"], int)
    if mode in ("forced_prefix", "draft_ahead"):
        assert emitted == expected_tokens


def test_unconditional_token_limits_early_grammar_count_exact_enumeration_and_fail_closed(monkeypatch):
    """Exact-enumeration marginal check deriving weights directly from verifier-forwarded (dp, tp).

    Runs PreparedStochasticVerification (with CPU verify_chain and probability-mask stubs) and
    PreparedSpeculativeCommit across every nonzero-mass (d_0, accept/reject, residual_token)
    outcome. Captures the actual draft_probs and target_probs tensors passed to verify_chain,
    verifies row count-1 is forwarded unmodified and NaN tails [count, token_limits) become the
    exact dummy distribution, derives acceptance/residual weights from those captured tensors,
    commits both accepted and rejected branches, and asserts first-token TV <= 1e-6 (FP32 tolerance). Also
    verifies token_limits=None with grammar_mask_count, grammar_enabled=0 control, and fail-closed
    rejection of accepted non-EOS drafts past count.
    """
    vocab, width = 32, 2
    expected_dummy = (torch.arange(vocab) == 0).float()

    def _run_verifier(
        *,
        d0: int,
        count: int,
        p0: list[float],
        q0: list[float],
        eos_id: int | None,
        grammar_enabled: int,
        force_accept: bool,
        residual_token: int | None,
        use_token_limits: bool = True,
    ):
        state = _make_request_state(capacity=1, vocab_size=vocab)
        state.grammar_enabled[0] = grammar_enabled
        if eos_id is not None:
            state.eos_count[0] = 1
            state.eos_token_ids[0, 0] = eos_id
        bufs = SpeculativeGrammarBuffers.allocate(capacity=1, positions=width, vocab_size=vocab, device="cpu")
        bufs.count[0] = count

        target_probs = torch.zeros((1, width, vocab), dtype=torch.float32)
        for i, v in enumerate(p0):
            target_probs[0, 0, i] = v
        if grammar_enabled and count < width:
            target_probs[0, 1].fill_(float("nan"))
            target_valid = torch.tensor([[True, False]], dtype=torch.bool)
        else:
            target_probs[0, 1, 5] = 1.0
            target_valid = torch.tensor([[True, True]], dtype=torch.bool)

        draft_probs = torch.zeros((1, width - 1, vocab), dtype=torch.float32)
        for i, v in enumerate(q0):
            draft_probs[0, 0, i] = v
        draft_valid = torch.tensor([[True]], dtype=torch.bool)
        drafts = torch.tensor([[d0]], dtype=torch.int64)
        token_limits = torch.tensor([width], dtype=torch.int32) if use_token_limits else None
        spec_rng = SpeculativeRngState.allocate("cpu", capacity=1)
        captured: dict[str, torch.Tensor] = {}

        def _branch_chain(dp, ids, tp, indep, emitted, *, seed, offset):
            captured["dp"] = dp.clone()
            captured["tp"] = tp.clone()
            assert bool(torch.isfinite(tp).all()), "Unmasked NaN tail reached verify_chain"
            tok = int(ids[0, 0].item())
            out_toks = torch.full((1, width), -1, dtype=torch.int64)
            if force_accept:
                out_toks[0, 0] = tok
                out_toks[0, 1] = int(tp[0, 1].argmax().item())
                emitted[0] = 1
                indep[0] = 1
            else:
                assert residual_token is not None
                out_toks[0, 0] = residual_token
                emitted[0] = 0
                indep[0] = 0
            return out_toks, indep, emitted

        monkeypatch.setattr(spec_mod, "verify_chain", _branch_chain)
        verifier = PreparedStochasticVerification(
            draft_probs,
            drafts,
            target_probs,
            state,
            *_metadata(1),
            rng=spec_rng,
            draft_valid=draft_valid,
            target_valid=target_valid,
            token_limits=token_limits,
            grammar_mask_count=bufs.count,
        )
        verifier._prepared = True
        for mask_op in verifier.probability_masks:
            mask_op.prepared = True

            def _apply_mask(src, dst, v, lim, dum, *, offset=mask_op.limit_offset):
                if lim is None:
                    keep = v[:, None].expand(src.shape[0], src.shape[1])
                else:
                    cols = torch.arange(src.shape[1])[None, :]
                    keep = v[:, None] & (cols < lim[:, None] - offset)
                dst.copy_(torch.where(keep[:, :, None], src, dum))

            monkeypatch.setattr(mask_op, "run_disjoint", _apply_mask)

        verifier.functional()
        scratch = {name: torch.empty(shape, dtype=dtype) for name, (shape, dtype) in verifier.layout.items()}
        acc = verifier.run(
            scratch,
            draft_probs,
            target_probs,
            target_valid,
            drafts=drafts,
            draft_valid=draft_valid,
            disjoint=True,
        )
        return state, acc, token_limits, captured

    def _commit_first_token(state, acc, d0: int, token_limits, eos_id: int | None):
        comp = CompletionOutputs.allocate((COMPLETION_FRAMES, 1, VECTOR_TOKENS_FIELD + width), device="cpu")
        commit = PreparedSpeculativeCommit(
            state,
            acc,
            torch.tensor([[3, d0]], dtype=torch.int64),
            *_metadata(1),
            comp,
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int64),
            logprobs=_NoLogprobs(),
            rng=SpeculativeRngState.allocate("cpu", capacity=1),
            token_limits=token_limits,
        )
        out = commit()
        assert int(out.emitted_count[0].item()) >= 1
        first_tok = int(out.emitted_ids[0, 0].item())
        if eos_id is not None and first_tok == eos_id:
            assert int(out.emitted_count[0].item()) == 1
            assert int(state.status[0].item()) == FINISHED
        return first_tok

    def _enumerate_marginal(*, p0: list[float], q0: list[float], eos_id: int | None, early_tokens: set[int]):
        marginal = [0.0] * len(p0)
        total_mass = 0.0
        for d0, q_d in enumerate(q0):
            if q_d <= 0.0:
                continue
            count = 1 if d0 in early_tokens else 2

            _, _, _, probe_cap = _run_verifier(
                d0=d0,
                count=count,
                p0=p0,
                q0=q0,
                eos_id=eos_id,
                grammar_enabled=1,
                force_accept=False,
                residual_token=0,
            )
            tp_row0 = probe_cap["tp"][0, 0]
            dp_row0 = probe_cap["dp"][0, 0]
            torch.testing.assert_close(tp_row0[: len(p0)], torch.tensor(p0), rtol=0, atol=0)
            torch.testing.assert_close(dp_row0[: len(q0)], torch.tensor(q0), rtol=0, atol=0)
            if count < width:
                assert torch.equal(probe_cap["tp"][0, 1], expected_dummy)
            else:
                assert int(probe_cap["tp"][0, 1].argmax().item()) == 5

            p_d = float(tp_row0[d0].item())
            q_cap = float(dp_row0[d0].item())
            accept_prob = min(1.0, p_d / q_cap)
            reject_prob = 1.0 - accept_prob

            if accept_prob > 0.0:
                state, acc, lim, cap = _run_verifier(
                    d0=d0,
                    count=count,
                    p0=p0,
                    q0=q0,
                    eos_id=eos_id,
                    grammar_enabled=1,
                    force_accept=True,
                    residual_token=None,
                )
                assert bool(acc.valid[0].item())
                assert torch.equal(cap["tp"][0, 0], tp_row0)
                assert torch.equal(cap["dp"][0, 0], dp_row0)
                first_tok = _commit_first_token(state, acc, d0, lim, eos_id)
                w = q_cap * accept_prob
                marginal[first_tok] += w
                total_mass += w

            if reject_prob > 0.0:
                res_tensor = (tp_row0 - dp_row0).clamp_min(0.0)
                res_sum = float(res_tensor.sum().item())
                assert res_sum > 0.0
                for y in range(len(p0)):
                    ry = float(res_tensor[y].item())
                    if ry <= 0.0:
                        continue
                    state, acc, lim, cap = _run_verifier(
                        d0=d0,
                        count=count,
                        p0=p0,
                        q0=q0,
                        eos_id=eos_id,
                        grammar_enabled=1,
                        force_accept=False,
                        residual_token=y,
                    )
                    assert bool(acc.valid[0].item())
                    assert int(acc.accepted_drafts[0].item()) == 0
                    assert torch.equal(cap["tp"][0, 0], tp_row0)
                    assert torch.equal(cap["dp"][0, 0], dp_row0)
                    first_tok = _commit_first_token(state, acc, d0, lim, eos_id)
                    assert first_tok == y
                    w = q_cap * reject_prob * (ry / res_sum)
                    marginal[first_tok] += w
                    total_mass += w

        assert total_mass == pytest.approx(1.0, abs=1e-6)
        tv = 0.5 * sum(abs(marginal[i] - p0[i]) for i in range(len(p0)))
        assert tv == pytest.approx(0.0, abs=1e-6)
        return marginal

    # 1. Forbidden-draft counterexample: M_0={0,1}, p_0=(0.5,0.5,0), q_0=(0.5,0,0.5).
    m1 = _enumerate_marginal(p0=[0.5, 0.5, 0.0], q0=[0.5, 0.0, 0.5], eos_id=None, early_tokens={2})
    assert m1 == pytest.approx([0.5, 0.5, 0.0], abs=1e-6)

    # 2. Legal-EOS counterexample: M_0={0,EOS}, p_0=(0.5,0.5), q_0=(0.8,0.2) across all 3 branches.
    m2 = _enumerate_marginal(p0=[0.5, 0.5], q0=[0.8, 0.2], eos_id=1, early_tokens={1})
    assert m2 == pytest.approx([0.5, 0.5], abs=1e-6)

    # 3. Grammar-disabled control: grammar_enabled=0 ignores count=0 and preserves bonus token 5.
    _, acc_off, _, cap_off = _run_verifier(
        d0=0,
        count=0,
        p0=[0.5, 0.5],
        q0=[0.5, 0.5],
        eos_id=1,
        grammar_enabled=0,
        force_accept=True,
        residual_token=None,
    )
    assert bool(acc_off.valid[0].item())
    assert int(cap_off["tp"][0, 1].argmax().item()) == 5
    assert int(acc_off.token_ids[0, 1].item()) == 5

    # 4. token_limits=None with grammar_mask_count: early count=1 masks NaN tail and rejects forbidden draft.
    _, acc_nolim, _, cap_nolim = _run_verifier(
        d0=2,
        count=1,
        p0=[0.5, 0.5, 0.0],
        q0=[0.5, 0.0, 0.5],
        eos_id=None,
        grammar_enabled=1,
        force_accept=False,
        residual_token=1,
        use_token_limits=False,
    )
    assert bool(acc_nolim.valid[0].item())
    assert torch.equal(cap_nolim["tp"][0, 1], expected_dummy)

    # 5. Fail-closed guard: count=1 < token_limits=2 on accepted non-EOS draft d_0=0 -> valid=False.
    _, acc_bad, _, _ = _run_verifier(
        d0=0,
        count=1,
        p0=[0.5, 0.5],
        q0=[0.5, 0.5],
        eos_id=1,
        grammar_enabled=1,
        force_accept=True,
        residual_token=None,
    )
    assert not bool(acc_bad.valid[0].item())
    assert int(acc_bad.proposed_count[0].item()) == 0


# ---------------------------------------------------------------------------
# 4. Survival telemetry masking and functional/disjoint verification contracts
# ---------------------------------------------------------------------------


def test_survival_telemetry_masks_columns_at_or_past_grammar_count(monkeypatch):
    """Columns >= grammar_mask_count must emit -1.0 survival (never dummy-target ratios) on grammar-enabled slots."""
    vocab, width, batch = 16, 4, 4
    state = _make_request_state(capacity=batch, vocab_size=vocab)
    # Row 0: grammar_enabled=1, count=2 < width=4; draft 0 accepted, draft 1 at count-1 rejected -> survival[0, 2] == -1.0.
    # Row 1: grammar_enabled=1, count=1 < width=4; legal EOS draft 0 at count-1 rejected -> survival[1, 1:] == -1.0.
    # Row 2: grammar_enabled=0, count=0; unconstrained -> all 3 survival columns populated.
    # Row 3: grammar_enabled=1, count=4 == width; full mask count -> all 3 survival columns populated.
    state.grammar_enabled[:] = torch.tensor([1, 1, 0, 1], dtype=torch.int32)
    state.eos_count[1] = 1
    state.eos_token_ids[1, 0] = 5
    count = torch.tensor([2, 1, 0, 4], dtype=torch.int32)
    spec_rng = SpeculativeRngState.allocate("cpu", capacity=batch)

    target_probs = torch.zeros((batch, width, vocab), dtype=torch.float32)
    # Row 0: col 0 matches draft 2 (ratio=1.0), col 1 has p(3)=0.5 vs q(3)=1.0 (ratio=0.5), cols 2..3 poisoned NaN.
    target_probs[0, 0, 2] = 1.0
    target_probs[0, 1, 3] = 0.5
    target_probs[0, 1, 4] = 0.5
    target_probs[0, 2:].fill_(float("nan"))
    # Row 1: col 0 has p(5)=0.4 (EOS) vs q(5)=1.0 (ratio=0.4), cols 1..3 poisoned NaN.
    target_probs[1, 0, 5] = 0.4
    target_probs[1, 0, 6] = 0.6
    target_probs[1, 1:].fill_(float("nan"))
    # Rows 2..3: all cols valid with p(1)=1.0.
    target_probs[2, :, 1] = 1.0
    target_probs[3, :, 1] = 1.0

    target_valid = torch.tensor(
        [
            [True, True, False, False],
            [True, False, False, False],
            [True, True, True, True],
            [True, True, True, True],
        ],
        dtype=torch.bool,
    )
    draft_probs = torch.zeros((batch, width - 1, vocab), dtype=torch.float32)
    draft_probs[0, 0, 2] = 1.0
    draft_probs[0, 1, 3] = 1.0
    draft_probs[0, 2, 0] = 1.0  # Matches dummy e_0 on col 2: would leak ratio=1.0 if unmasked!
    draft_probs[1, 0, 5] = 1.0
    draft_probs[1, 1, 0] = 1.0
    draft_probs[1, 2, 0] = 1.0
    draft_probs[2, :, 1] = 1.0
    draft_probs[3, :, 1] = 1.0
    draft_valid = torch.ones((batch, width - 1), dtype=torch.bool)
    drafts = torch.tensor([[2, 3, 0], [5, 0, 0], [1, 1, 1], [1, 1, 1]], dtype=torch.int64)
    limits = torch.tensor([4, 4, 4, 4], dtype=torch.int32)

    def _stub_verify_chain(dp, dids, tp, indep, emitted_drafts, *, seed, offset):
        out_tokens = torch.full((batch, width), -1, dtype=torch.int64)
        # Row 0: accept d0=2, reject d1=3 -> emit residual 4 (accepted=1 < count=2, emitted=2 > emitted_drafts=1).
        out_tokens[0, 0] = 2
        out_tokens[0, 1] = 4
        emitted_drafts[0] = 1
        # Row 1: reject d0=5 (EOS) -> emit residual 6 (accepted=0 < count=1, emitted=1 > emitted_drafts=0).
        out_tokens[1, 0] = 6
        emitted_drafts[1] = 0
        # Rows 2..3: accept all 3 drafts + bonus token 1.
        out_tokens[2, :] = 1
        emitted_drafts[2] = 3
        out_tokens[3, :] = 1
        emitted_drafts[3] = 3
        return out_tokens, indep, emitted_drafts

    monkeypatch.setattr(spec_mod, "verify_chain", _stub_verify_chain)

    verifier = PreparedStochasticVerification(
        draft_probs,
        drafts,
        target_probs,
        state,
        *_metadata(batch),
        rng=spec_rng,
        draft_valid=draft_valid,
        target_valid=target_valid,
        token_limits=limits,
        grammar_mask_count=count,
    )
    verifier._prepared = True

    def _copy_mask(src, dst, valid_t, lim_t, dummy_t):
        dst.copy_(src)

    verifier.probability_masks = (
        SimpleNamespace(run_disjoint=_copy_mask),
        SimpleNamespace(run_disjoint=_copy_mask),
    )
    scratch = {name: getattr(verifier, name) for name in verifier.layout}
    acc = verifier.run(scratch, draft_probs, target_probs, target_valid, disjoint=True)

    assert acc.valid.tolist() == [True, True, True, True]
    assert acc.survival[0, 0].item() == pytest.approx(1.0)
    assert acc.survival[0, 1].item() == pytest.approx(0.5)
    assert acc.survival[0, 2].item() == -1.0
    assert acc.survival[1, 0].item() == pytest.approx(0.4)
    assert acc.survival[1, 1].item() == -1.0
    assert acc.survival[1, 2].item() == -1.0
    assert acc.survival[2].tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert acc.survival[3].tolist() == pytest.approx([1.0, 1.0, 1.0])

    # End-to-end through PreparedSpeculativeCommit: completion.speculative_survival must preserve -1.0 past count.
    completion = CompletionOutputs.allocate(
        (COMPLETION_FRAMES, batch, VECTOR_TOKENS_FIELD + width),
        device="cpu",
    )
    frame = torch.tensor([0], dtype=torch.int32)
    sequence = torch.tensor([1], dtype=torch.int64)
    inputs = torch.cat((state.pending_token[:, None], drafts), dim=1)
    commit = PreparedSpeculativeCommit(
        state,
        acc,
        inputs,
        *_metadata(batch),
        completion,
        frame,
        sequence,
        logprobs=_NoLogprobs(),
        rng=spec_rng,
        token_limits=limits,
    )
    commit()
    published = completion.speculative_survival[0]
    assert published[0, 0].item() == pytest.approx(1.0)
    assert published[0, 1].item() == pytest.approx(0.5)
    assert published[0, 2].item() == -1.0
    assert published[1, 0].item() == pytest.approx(0.4)
    assert published[1, 1].item() == -1.0
    assert published[1, 2].item() == -1.0
    assert published[2].tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert published[3].tolist() == pytest.approx([1.0, 1.0, 1.0])


@pytest.mark.parametrize("with_token_limits", [True, False])
def test_functional_disjoint_verification_routes_target_mask_limits(monkeypatch, with_token_limits):
    """Verify functional=True, disjoint=True path routes grammar-bounded draft/target limits to run_disjoint."""
    vocab, width, batch = 16, 3, 2
    state = _make_request_state(capacity=batch, vocab_size=vocab)
    state.grammar_enabled[:] = torch.tensor([1, 0], dtype=torch.int32)
    count = torch.tensor([1, 0], dtype=torch.int32)
    spec_rng = SpeculativeRngState.allocate("cpu", capacity=batch)

    target_probs = torch.zeros((batch, width, vocab), dtype=torch.float32)
    target_probs[0, 0, 1] = 1.0
    target_probs[0, 1:].fill_(float("nan"))
    target_probs[1, :, 2] = 1.0
    target_valid = torch.tensor([[True, False, False], [True, True, True]], dtype=torch.bool)

    draft_probs = torch.zeros((batch, width - 1, vocab), dtype=torch.float32)
    draft_probs[0, 0, 3] = 1.0
    draft_probs[0, 1, 0] = 1.0
    draft_probs[1, :, 2] = 1.0
    draft_valid = torch.ones((batch, width - 1), dtype=torch.bool)
    drafts = torch.tensor([[3, 0], [2, 2]], dtype=torch.int64)
    limits = torch.tensor([3, 3], dtype=torch.int32) if with_token_limits else None

    captured_calls: list[tuple[str, torch.Tensor | None]] = []

    def _make_recorder(tag: str):
        def _run_disjoint(src, dst, valid_t, lim_t, dummy_t):
            captured_calls.append((tag, None if lim_t is None else lim_t.clone()))
            dst.copy_(src)

        return _run_disjoint

    def _stub_verify(dp, dids, tp, indep, emitted_drafts, *, seed, offset):
        out_tokens = torch.full((batch, width), -1, dtype=torch.int64)
        out_tokens[0, 0] = 1
        emitted_drafts[0] = 0
        out_tokens[1, :] = 2
        emitted_drafts[1] = 2
        return out_tokens, indep, emitted_drafts

    monkeypatch.setattr(spec_mod, "verify_chain", _stub_verify)

    slots, gens, live = _metadata(batch)
    verifier = PreparedStochasticVerification(
        draft_probs,
        drafts,
        target_probs,
        state,
        slots,
        gens,
        live,
        rng=spec_rng,
        draft_valid=draft_valid,
        target_valid=target_valid,
        token_limits=limits,
        grammar_mask_count=count,
    )
    verifier._prepared = True
    # Verify both draft and target PreparedProbabilityMask are bound with non-None limits when grammar_mask_count is set.
    assert verifier.probability_masks[0].limits is not None
    assert verifier.probability_masks[1].limits is not None
    monkeypatch.setattr(verifier.probability_masks[0], "run_disjoint", _make_recorder("draft"))
    monkeypatch.setattr(verifier.probability_masks[1], "run_disjoint", _make_recorder("target"))
    verifier.functional(dynamic_inputs=False)
    assert verifier._draft_mask_limits is None
    assert verifier._target_mask_limits is None
    assert verifier.probability_masks[0].limits is None
    assert verifier.probability_masks[1].limits is None
    verifier.functional(dynamic_inputs=True)

    scratch = {
        name: torch.empty(shape, dtype=dtype, device="cpu")
        for name, (shape, dtype) in PreparedStochasticVerification.scratch_layout(batch, width, vocab).items()
    }
    acc = verifier.run(
        scratch,
        draft_probs,
        target_probs,
        target_valid,
        drafts=drafts,
        draft_valid=draft_valid,
        slots=slots,
        generations=gens,
        live_rows=live,
        token_limits=limits,
        disjoint=True,
    )
    assert acc.valid.tolist() == [True, True]
    assert acc.accepted_drafts.tolist() == [0, 2]
    assert acc.survival[0, 0].item() == pytest.approx(0.0)
    assert acc.survival[0, 1].item() == -1.0
    assert acc.survival[1].tolist() == pytest.approx([1.0, 1.0])

    assert [tag for tag, _ in captured_calls] == ["draft", "target"]
    draft_lim_seen, target_lim_seen = captured_calls[0][1], captured_calls[1][1]
    assert draft_lim_seen is not None and draft_lim_seen.tolist() == [2, 3]
    assert target_lim_seen is not None and target_lim_seen.tolist() == [1, 3]


# ---------------------------------------------------------------------------
# 5. CUDA SM120 Triton kernel parity tests (gated on FLARE_RUN_CUDA_TESTS=1)
# ---------------------------------------------------------------------------


def _grammar_score_case(device):
    state = _make_request_state(capacity=4, vocab_size=64, device=device)
    state.grammar_enabled[:3].fill_(1)
    bufs = SpeculativeGrammarBuffers.allocate(state.capacity, 2, state.vocab_size, device)
    bufs.mask.fill_(-1)
    bufs.count.copy_(torch.tensor([2, 1, 3, 0], dtype=torch.int32))
    # Uncovered positions allow every token in storage. Disabled grammar allows none in storage.
    bufs.mask[0, 0].copy_(_bitmask_row([7], state.vocab_size))
    bufs.mask[0, 1].copy_(_bitmask_row([37], state.vocab_size))
    bufs.mask[1, 0].copy_(_bitmask_row([11], state.vocab_size))
    bufs.mask[3].zero_()
    return state, bufs


@pytest.mark.skipif(not _CUDA_TESTS_ENABLED, reason="Set FLARE_RUN_CUDA_TESTS=1 with CUDA to run Triton parity")
def test_cuda_draft_scores_reference_matches_3d_grammar_bounds():
    from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
    from ignition.preparation.triton import prepare_triton
    from .draft_score_reference import draft_scores_reference

    state, bufs = _grammar_score_case("cuda")
    batch, vocab = state.capacity, state.vocab_size
    logits = torch.arange(batch * vocab, device="cuda", dtype=torch.float32).view(batch, 1, vocab)
    candidates = torch.zeros((batch, 1), dtype=torch.int64, device="cuda")
    seed = torch.zeros(batch, dtype=torch.int64, device="cuda")
    draft = PreparedDraftDistribution(
        logits, state, *_metadata(batch, device="cuda"), candidates, prefix_offset=1,
        seed=seed, offset=torch.zeros_like(seed), sampled=torch.empty_like(seed), **bufs.target_kwargs(),
    )
    draft.prepare()
    score, finish = draft._score_kernels
    reference = prepare_triton(draft_scores_reference, score.args, score.grid, **score.options)
    expected = torch.full_like(logits, -torch.inf)
    expected[0, 0, 37] = logits[0, 0, 37]
    expected[3] = logits[3]
    maximum = expected.amax(-1)
    for kernel in (score, reference):
        draft.scores.fill_(torch.nan)
        draft.block_max.fill_(torch.nan)
        kernel()
        finish()
        _exact(draft.scores, expected)
        _exact(draft.maximum, maximum)
        _exact(draft.valid, torch.isfinite(maximum))


@pytest.mark.skipif(not _CUDA_TESTS_ENABLED, reason="Set FLARE_RUN_CUDA_TESTS=1 with CUDA to run Triton parity")
def test_cuda_async_grammar_falls_back_to_counted_3d_masks():
    from ignition.components.grammar_delivery import GrammarDeliveryState, track_capture_grammar_delivery

    cpu_state, cpu_bufs = _grammar_score_case("cpu")
    batch, width, vocab = cpu_state.capacity, cpu_bufs.positions, cpu_state.vocab_size
    logits = torch.arange(batch * width * vocab, dtype=torch.float32).view(batch, width, vocab)
    candidates = torch.zeros((batch, width - 1), dtype=torch.int64)
    reference = UnfusedSpeculativeDistributions(
        logits, cpu_state, *_metadata(batch), candidates, **cpu_bufs.target_kwargs(),
    )
    reference.prepare_scores()

    state, bufs = _grammar_score_case("cuda")
    delivery = GrammarDeliveryState.attach(state, max_packed_rows=batch * width)
    try:
        delivery.row_mask_index.fill_(-1)
        # Only the first position has a compact mask. Its slot mask must not take precedence.
        delivery.row_mask_index[0] = 0
        delivery.masks[0].copy_(bufs.mask[0, 0])
        bufs.mask[0, 0].zero_()
        target = PreparedSpeculativeDistributions(
            logits.cuda(), state, *_metadata(batch, device="cuda"), candidates.cuda(), **bufs.target_kwargs(),
        )
        with track_capture_grammar_delivery() as trace:
            target.prepare_scores()
        assert delivery.ready.cuda_event in trace.freeze().waited_events
        _exact(target.scores.cpu(), reference.scores)
        _exact(target.maximum.cpu(), reference.maximum)
        _exact(target.valid.cpu(), reference.valid)
        assert target.valid.tolist() == [[True, True], [True, False], [False, False], [True, True]]
    finally:
        delivery.close()


@pytest.mark.skipif(not _CUDA_TESTS_ENABLED, reason="Set FLARE_RUN_CUDA_TESTS=1 with CUDA to run Triton parity")
@pytest.mark.parametrize("vocab", [65, 128, 4200])
@pytest.mark.parametrize("prefix_offset", [0, 1])
@pytest.mark.parametrize("chunk_width", [None, 2])
def test_cuda_triton_3d_grammar_scores_parity_against_cpu(vocab, prefix_offset, chunk_width):
    batch, width, positions = 4, 4, 5
    cpu_state = _make_request_state(capacity=4, vocab_size=vocab, device="cpu")
    cpu_state.grammar_enabled[:] = torch.tensor([1, 1, 1, 0], dtype=torch.int32)
    cpu_bufs = SpeculativeGrammarBuffers.allocate(capacity=4, positions=positions, vocab_size=vocab, device="cpu")
    cpu_bufs.mask.fill_(-1)
    for p_idx in range(positions):
        allowed = [0, 31, 32, 63, vocab - 1] if p_idx % 2 == 0 else [1, 30, 64 % vocab, vocab - 2]
        cpu_bufs.mask[0, p_idx] = _bitmask_row(allowed, vocab)
    cpu_bufs.mask[3].fill_(0)
    cpu_bufs.count[:] = torch.tensor([3, 0, positions + 1, 0], dtype=torch.int32)

    logits = torch.randn((batch, width, vocab), generator=torch.Generator().manual_seed(99 + vocab + prefix_offset))
    candidates = torch.tensor(
        [[1, 31, 63, 0], [2, 3, 4, 5], [5, 6, 7, 8], [8, 9, 10, 11]],
        dtype=torch.int64,
    )
    limits = torch.tensor([4, 2, 4, 3], dtype=torch.int32)

    cpu_op = PreparedSpeculativeDistributions(
        logits,
        cpu_state,
        *_metadata(batch, device="cpu"),
        candidates,
        prefix_offset=prefix_offset,
        token_limits=limits,
        chunk_width=chunk_width,
        **cpu_bufs.target_kwargs(),
    )
    cuda_state = _make_request_state(capacity=4, vocab_size=vocab, device="cuda")
    cuda_state.grammar_enabled.copy_(cpu_state.grammar_enabled.cuda())
    cuda_bufs = SpeculativeGrammarBuffers.allocate(capacity=4, positions=positions, vocab_size=vocab, device="cuda")
    cuda_bufs.mask.copy_(cpu_bufs.mask.cuda())
    cuda_bufs.count.copy_(cpu_bufs.count.cuda())

    cuda_op = PreparedSpeculativeDistributions(
        logits.cuda(),
        cuda_state,
        *_metadata(batch, device="cuda"),
        candidates.cuda(),
        prefix_offset=prefix_offset,
        token_limits=limits.cuda(),
        chunk_width=chunk_width,
        **cuda_bufs.target_kwargs(),
    )

    # Scores and maxima are defined only where columns fall inside the token limit:
    # the Triton kernel returns before writing columns at or past ``token_limits``
    # (valid=False on both paths), while the CPU path fills them.
    if chunk_width is None:
        cpu_op.prepare_scores()
        cuda_op.prepare_scores()
        in_limit = torch.arange(width)[None, :] < limits[:, None]
        assert torch.equal(cuda_op.valid.cpu(), cpu_op.valid)
        assert not bool(cpu_op.valid[~in_limit].any())
        torch.testing.assert_close(
            cuda_op.scores.cpu()[in_limit], cpu_op.scores[in_limit], rtol=1e-5, atol=1e-5, equal_nan=True
        )
        torch.testing.assert_close(
            cuda_op.maximum.cpu()[in_limit], cpu_op.maximum[in_limit], rtol=1e-5, atol=1e-5, equal_nan=True
        )
    else:
        for c0 in range(0, width, chunk_width):
            cw = min(chunk_width, width - c0)
            cpu_scratch = {
                "scores": torch.empty((batch, cw, vocab), dtype=torch.float32),
                "maximum": torch.empty((batch, cw), dtype=torch.float32),
                "valid": torch.empty((batch, cw), dtype=torch.bool),
                "packed_top_k": torch.empty((batch * cw,), dtype=torch.int32),
                "packed_top_p": torch.empty((batch * cw,), dtype=torch.float32),
            }
            cuda_scratch = {k: v.cuda() for k, v in cpu_scratch.items()}
            cpu_op._prepare_scores(
                cpu_scratch, logits[:, c0 : c0 + cw].contiguous(), col_offset=c0, total_width=width, cur_width=cw
            )
            cuda_op._prepare_scores(
                cuda_scratch,
                logits[:, c0 : c0 + cw].contiguous().cuda(),
                col_offset=c0,
                total_width=width,
                cur_width=cw,
            )
            in_limit = torch.arange(c0, c0 + cw)[None, :] < limits[:, None]
            assert torch.equal(cuda_scratch["valid"].cpu(), cpu_scratch["valid"])
            assert not bool(cpu_scratch["valid"][~in_limit].any())
            torch.testing.assert_close(
                cuda_scratch["scores"].cpu()[in_limit],
                cpu_scratch["scores"][in_limit],
                rtol=1e-5,
                atol=1e-5,
                equal_nan=True,
            )
            torch.testing.assert_close(
                cuda_scratch["maximum"].cpu()[in_limit],
                cpu_scratch["maximum"][in_limit],
                rtol=1e-5,
                atol=1e-5,
                equal_nan=True,
            )


@pytest.mark.skipif(not _CUDA_TESTS_ENABLED, reason="Set FLARE_RUN_CUDA_TESTS=1 with CUDA to run Triton parity")
def test_cuda_triton_legacy_2d_grammar_scores_parity_against_cpu():
    """Verify HAS_3D_GRAMMAR=False path has zero regressions after _target_scores_kernel signature update."""
    vocab, batch, width = 4200, 2, 3
    cpu_state = _make_request_state(capacity=2, vocab_size=vocab, device="cpu")
    cpu_state.grammar_enabled[:] = torch.tensor([1, 0], dtype=torch.int32)
    cpu_state.grammar_mask[0].copy_(_bitmask_row([0, 31, 4095, 4199], vocab))
    logits = torch.randn((batch, width, vocab), generator=torch.Generator().manual_seed(123))
    candidates = torch.tensor([[31, 4095], [1, 2]], dtype=torch.int64)

    cpu_op = PreparedSpeculativeDistributions(logits, cpu_state, *_metadata(batch, device="cpu"), candidates)
    cpu_op.prepare_scores()

    cuda_state = _make_request_state(capacity=2, vocab_size=vocab, device="cuda")
    cuda_state.grammar_enabled.copy_(cpu_state.grammar_enabled.cuda())
    cuda_state.grammar_mask.copy_(cpu_state.grammar_mask.cuda())
    cuda_op = PreparedSpeculativeDistributions(logits.cuda(), cuda_state, *_metadata(batch, device="cuda"), candidates.cuda())
    cuda_op.prepare_scores()

    assert torch.equal(cuda_op.valid.cpu(), cpu_op.valid)
    torch.testing.assert_close(cuda_op.scores.cpu(), cpu_op.scores, rtol=1e-5, atol=1e-5, equal_nan=True)
    torch.testing.assert_close(cuda_op.maximum.cpu(), cpu_op.maximum, rtol=1e-5, atol=1e-5, equal_nan=True)


@pytest.mark.skipif(not _CUDA_TESTS_ENABLED, reason="Set FLARE_RUN_CUDA_TESTS=1 with CUDA to run verification test")
@pytest.mark.parametrize("mode", ["bound_copy", "bound_inplace", "functional_disjoint"])
@pytest.mark.parametrize("with_token_limits", [True, False])
def test_cuda_stochastic_verification_early_grammar_count_with_poisoned_tail(mode, with_token_limits):
    """Verify CUDA PreparedStochasticVerification across bound, inplace, and Gemma 4 functional+disjoint paths."""
    vocab, width = 64, 3
    state = _make_request_state(capacity=4, vocab_size=vocab, device="cuda")
    # Row 0: constrained, count=1 < width=3, forbidden draft d_0=2, NaN tail -> valid=True, rejected -> in {0,1}
    # Row 1: constrained, count=1 < width=3, legal EOS draft d_0=1, d_1=2, NaN tail -> valid=True, accepted EOS
    # Row 2: constrained, count=1 < width=3, accepted non-EOS draft d_0=0, NaN tail -> FAIL CLOSED (valid=False)
    # Row 3: unconstrained (grammar_enabled=0), count=0, valid cols 0..2 -> valid=True, both drafts accepted
    state.grammar_enabled[:] = torch.tensor([1, 1, 1, 0], dtype=torch.int32, device="cuda")
    state.eos_count[:3] = 1
    state.eos_token_ids[:3, 0] = 1
    count = torch.tensor([1, 1, 1, 0], dtype=torch.int32, device="cuda")
    spec_rng = SpeculativeRngState.allocate("cuda", capacity=4)

    target_probs = torch.zeros((4, width, vocab), dtype=torch.float32, device="cuda")
    target_probs[0, 0, 0] = 0.5
    target_probs[0, 0, 1] = 0.5
    target_probs[0, 1:].fill_(float("nan"))
    target_probs[1, 0, 1] = 1.0
    target_probs[1, 1:].fill_(float("nan"))
    target_probs[2, 0, 0] = 1.0
    target_probs[2, 1:].fill_(float("nan"))
    target_probs[3, :, 0] = 1.0
    target_valid = torch.tensor(
        [
            [True, False, False],
            [True, False, False],
            [True, False, False],
            [True, True, True],
        ],
        dtype=torch.bool,
        device="cuda",
    )

    draft_probs = torch.zeros((4, width - 1, vocab), dtype=torch.float32, device="cuda")
    draft_probs[0, 0, 2] = 1.0
    draft_probs[0, 1, 0] = 1.0
    draft_probs[1, 0, 1] = 1.0
    draft_probs[1, 1, 0] = 1.0
    draft_probs[2, 0, 0] = 1.0
    draft_probs[2, 1, 2] = 1.0
    draft_probs[3, :, 0] = 1.0
    draft_valid = torch.ones((4, width - 1), dtype=torch.bool, device="cuda")
    drafts = torch.tensor([[2, 0], [1, 0], [0, 2], [0, 0]], dtype=torch.int64, device="cuda")
    limits = torch.tensor([width, width, width, width], dtype=torch.int32, device="cuda") if with_token_limits else None
    slots, gens, live = _metadata(4, device="cuda")

    verifier = PreparedStochasticVerification(
        draft_probs,
        drafts,
        target_probs,
        state,
        slots,
        gens,
        live,
        rng=spec_rng,
        draft_valid=draft_valid,
        target_valid=target_valid,
        token_limits=limits,
        grammar_mask_count=count,
        inplace_mask=(mode == "bound_inplace"),
    )
    verifier.prepare()
    if mode == "functional_disjoint":
        verifier.functional(dynamic_inputs=True)
        scratch = {
            name: torch.empty(shape, dtype=dtype, device="cuda")
            for name, (shape, dtype) in PreparedStochasticVerification.scratch_layout(4, width, vocab).items()
        }
        out = verifier.run(
            scratch,
            draft_probs,
            target_probs,
            target_valid,
            drafts=drafts,
            draft_valid=draft_valid,
            slots=slots,
            generations=gens,
            live_rows=live,
            token_limits=limits,
            disjoint=True,
        )
    else:
        if mode == "bound_inplace":
            assert verifier._target_mask_limits is None
            target_probs[:3, 1:].fill_(float("nan"))
        out = verifier()
    assert out.valid.cpu().tolist() == [True, True, False, True]
    assert int(out.accepted_drafts[0].item()) == 0
    assert int(out.token_ids[0, 0].item()) in (0, 1)
    assert out.survival[0, 0].item() == pytest.approx(0.0)
    assert out.survival[0, 1].item() == -1.0
    assert int(out.accepted_drafts[1].item()) == 1
    assert int(out.proposed_count[1].item()) == 2
    assert int(out.token_ids[1, 0].item()) == 1
    assert out.survival[1, 0].item() == pytest.approx(1.0)
    assert out.survival[1, 1].item() == -1.0
    assert int(out.proposed_count[2].item()) == 0
    assert out.survival[2].cpu().tolist() == [-1.0, -1.0]
    assert int(out.accepted_drafts[3].item()) == 2
    assert out.survival[3].cpu().tolist() == pytest.approx([1.0, 1.0])



def test_verification_no_token_limits_avoids_full_width_limit_allocation(monkeypatch):
    """Verify no-token-limits grammar count path avoids allocating a full-width limit vector via torch.full."""
    vocab, width, batch = 16, 4, 2
    state = _make_request_state(capacity=batch, vocab_size=vocab)
    state.grammar_enabled[:] = torch.tensor([1, 0], dtype=torch.int32)
    count = torch.tensor([2, 0], dtype=torch.int32)
    spec_rng = SpeculativeRngState.allocate("cpu", capacity=batch)

    target_probs = torch.zeros((batch, width, vocab), dtype=torch.float32)
    target_probs[0, :2, 1] = 1.0
    target_probs[0, 2:].fill_(float("nan"))
    target_probs[1, :, 2] = 1.0
    target_valid = torch.tensor([[True, True, False, False], [True, True, True, True]], dtype=torch.bool)

    draft_probs = torch.zeros((batch, width - 1, vocab), dtype=torch.float32)
    draft_probs[0, :, 1] = 1.0
    draft_probs[1, :, 2] = 1.0
    draft_valid = torch.ones((batch, width - 1), dtype=torch.bool)
    drafts = torch.tensor([[1, 1, 1], [2, 2, 2]], dtype=torch.int64)

    slots, gens, live = _metadata(batch)
    verifier = PreparedStochasticVerification(
        draft_probs,
        drafts,
        target_probs,
        state,
        slots,
        gens,
        live,
        rng=spec_rng,
        draft_valid=draft_valid,
        target_valid=target_valid,
        token_limits=None,
        grammar_mask_count=count,
    )
    verifier._prepared = True
    captured_target_limits: list[torch.Tensor] = []
    captured_draft_limits: list[torch.Tensor] = []
    disjoint_limit_args: list[tuple[str, torch.Tensor]] = []

    class _NoopMask:
        def __init__(self, role):
            self._role = role

        def stage(self):
            if self._role == "target":
                assert verifier._target_mask_limits is not None
                captured_target_limits.append(verifier._target_mask_limits.clone())
            else:
                assert verifier._draft_mask_limits is not None
                captured_draft_limits.append(verifier._draft_mask_limits.clone())

        def __call__(self):
            return None

        def run_disjoint(self, src, dst, valid_t, lim_t, dummy_t):
            disjoint_limit_args.append((self._role, lim_t))
            dst.copy_(src)

    verifier.probability_masks = (_NoopMask("draft"), _NoopMask("target"))
    verifier.safe_draft_probs.copy_(draft_probs)
    verifier.safe_target_probs.copy_(target_probs)

    full_calls: list[tuple] = []
    real_full = torch.full
    where_outs: list[torch.Tensor | None] = []
    where_int32_without_out: list[tuple] = []
    real_where = torch.where

    def _spy_full(*args, **kwargs):
        full_calls.append((args, kwargs))
        return real_full(*args, **kwargs)

    def _spy_where(*args, **kwargs):
        out_kw = kwargs.get("out")
        res = real_where(*args, **kwargs)
        if out_kw is not None:
            where_outs.append(out_kw)
        elif res.dtype == torch.int32 and res.shape == (batch,):
            where_int32_without_out.append((args, kwargs))
        return res

    monkeypatch.setattr(torch, "full", _spy_full)
    monkeypatch.setattr(torch, "where", _spy_where)
    full_calls_before_verify: list[int] = []
    where_int32_without_out_before_verify: list[int] = []

    def _stub_verify_and_check(dp, dids, tp, indep, emitted_drafts, *, seed, offset):
        full_calls_before_verify.append(len(full_calls))
        where_int32_without_out_before_verify.append(len(where_int32_without_out))
        out_tokens = real_full((batch, width), -1, dtype=torch.int64)
        out_tokens[0, :2] = 1
        emitted_drafts[0] = 1
        out_tokens[1, :] = 2
        emitted_drafts[1] = 3
        return out_tokens, indep, emitted_drafts

    monkeypatch.setattr(spec_mod, "verify_chain", _stub_verify_and_check)

    out = verifier()
    assert full_calls_before_verify == [0]
    assert where_int32_without_out_before_verify == [0]
    assert any(t is verifier._target_mask_limits for t in where_outs)
    assert any(t is verifier._draft_mask_limits for t in where_outs)
    assert len(captured_target_limits) == 1
    assert captured_target_limits[0].dtype == torch.int32
    assert captured_target_limits[0].tolist() == [2, width]
    assert captured_draft_limits[0].tolist() == [3, width]
    assert out.valid.tolist() == [True, True]
    assert out.accepted_drafts.tolist() == [1, 3]

    # Bound-copy path with explicit token_limits also writes directly into bound buffers.
    limits = torch.tensor([width, width - 1], dtype=torch.int32)
    verifier_lim = PreparedStochasticVerification(
        draft_probs,
        drafts,
        target_probs,
        state,
        slots,
        gens,
        live,
        rng=spec_rng,
        draft_valid=draft_valid,
        target_valid=target_valid,
        token_limits=limits,
        grammar_mask_count=count,
    )
    verifier_lim._prepared = True
    verifier_lim.probability_masks = (_NoopMask("draft"), _NoopMask("target"))
    verifier_lim.safe_draft_probs.copy_(draft_probs)
    verifier_lim.safe_target_probs.copy_(target_probs)
    where_outs.clear()
    where_int32_without_out.clear()
    where_int32_without_out_before_verify.clear()
    verifier_lim()
    assert where_int32_without_out_before_verify == [0]
    assert any(t is verifier_lim._target_mask_limits for t in where_outs)
    assert any(t is verifier_lim._draft_mask_limits for t in where_outs)
    assert verifier_lim._target_mask_limits.tolist() == [2, width - 1]
    assert verifier_lim._draft_mask_limits.tolist() == [3, width - 1]

    # Disjoint calls stay on invocation-owned storage and do not mutate bound buffers.
    verifier._target_mask_limits.fill_(99)
    verifier._draft_mask_limits.fill_(98)
    where_outs.clear()
    where_int32_without_out.clear()
    disjoint_limit_args.clear()
    scratch = {name: getattr(verifier, name) for name in verifier.layout}
    verifier.run(scratch, draft_probs, target_probs, target_valid, disjoint=True)
    assert verifier._target_mask_limits.tolist() == [99, 99]
    assert verifier._draft_mask_limits.tolist() == [98, 98]
    assert len(disjoint_limit_args) == 2
    assert all(
        lim is not verifier._target_mask_limits and lim is not verifier._draft_mask_limits
        for _, lim in disjoint_limit_args
    )


@pytest.mark.parametrize("source_kind", ["materialized", "bound_logits", "shortlist"])
@pytest.mark.parametrize("use_3d", [True, False])
def test_draft_distribution_3d_grammar_validation_kernel_wiring_and_sm120_compile(monkeypatch, source_kind, use_3d):
    """Exercise real PreparedDraftDistribution.prepare()/functional()/run() under FakeTensorMode and offline SM120 PTX compile."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from hyperflare_recipes.components import draft_sampling as draft
    from ignition.preparation import triton as triton_prep

    batch, vocab, capacity, positions = 2, 64, 4, 5

    class _FakePreparedKernel:
        def __init__(self, kernel, args, grid, options):
            self.kernel = kernel
            self.compiled = None
            self.args = tuple(args)
            self.grid = grid
            self.options = dict(options)
            self.scratch_slots = ()

        def __call__(self):
            return None

    monkeypatch.setattr(
        triton_prep,
        "prepare_triton",
        lambda kernel, args, grid, **options: _FakePreparedKernel(kernel, args, grid, options),
    )

    cuda_initialized_before = torch.cuda.is_initialized()
    with FakeTensorMode():
        state = DeviceRequestState.allocate("cuda", vocab_size=vocab, capacity=capacity)
        slots = torch.arange(batch, dtype=torch.int32, device="cuda")
        gens = torch.arange(1, batch + 1, dtype=torch.int64, device="cuda")
        live = torch.tensor([batch], dtype=torch.int32, device="cuda")
        candidates = torch.zeros((batch, 4), dtype=torch.int64, device="cuda")
        seed, offset, sampled = (torch.zeros(batch, dtype=torch.int64, device="cuda") for _ in range(3))
        logits = torch.zeros((batch, 1, vocab), dtype=torch.float32, device="cuda")
        bufs = SpeculativeGrammarBuffers.allocate(capacity=capacity, positions=positions, vocab_size=vocab, device="cuda")

        if source_kind == "materialized" and use_3d:
            with pytest.raises(ValueError, match="together"):
                draft.PreparedDraftDistribution(
                    logits, state, slots, gens, live, candidates,
                    seed=seed, offset=offset, sampled=sampled, prefix_offset=1,
                    grammar_masks=bufs.mask,
                )
            with pytest.raises(ValueError, match="exceeds prepared mask rows"):
                draft.PreparedDraftDistribution(
                    logits, state, slots, gens, live, torch.zeros((batch, positions + 1), dtype=torch.int64, device="cuda"),
                    seed=seed, offset=offset, sampled=sampled, prefix_offset=positions,
                    **bufs.target_kwargs(),
                )

        kwargs = bufs.target_kwargs() if use_3d else {}
        op = draft.PreparedDraftDistribution(
            logits, state, slots, gens, live, candidates,
            seed=seed, offset=offset, sampled=sampled, prefix_offset=1, **kwargs,
        )
        if source_kind == "bound_logits":
            src_logits = torch.zeros((batch, vocab), dtype=torch.bfloat16, device="cuda")
            op.bind_logits(src_logits)
        elif source_kind == "shortlist":
            sl_scores = torch.zeros((batch, 8), dtype=torch.float32, device="cuda")
            sl_ids = torch.arange(8, dtype=torch.int64, device="cuda")[None, :].expand(batch, -1).contiguous()
            op.bind_shortlist_scores(sl_scores, sl_ids)

        op.prepare()
        op.functional(dynamic_inputs=True)

        scratch = {name: torch.zeros(shape, dtype=dtype, device="cuda") for name, (shape, dtype) in op.layout.items()}
        rt_candidates = torch.zeros((batch, 6), dtype=torch.int64, device="cuda")[:, :4]
        rt_slots = torch.zeros(batch, dtype=torch.int32, device="cuda")
        rt_gens = torch.zeros(batch, dtype=torch.int64, device="cuda")
        rt_live = torch.zeros(1, dtype=torch.int32, device="cuda")
        rt_seed = torch.zeros(batch, dtype=torch.int64, device="cuda")
        rt_offset = torch.zeros(batch, dtype=torch.int64, device="cuda")
        rt_sampled = torch.zeros(batch, dtype=torch.int64, device="cuda")
        rt_source = (
            torch.zeros((batch, vocab + 16), dtype=torch.bfloat16, device="cuda")[:, :vocab]
            if source_kind == "bound_logits"
            else None
        )
        rt_sl_scores = (
            torch.zeros((batch, 12), dtype=torch.float32, device="cuda")[:, :8]
            if source_kind == "shortlist"
            else None
        )
        rt_sl_ids = (
            torch.zeros((batch, 12), dtype=torch.int64, device="cuda")[:, :8]
            if source_kind == "shortlist"
            else None
        )

        launches: list[tuple] = []
        monkeypatch.setattr(
            triton_prep,
            "launch_triton",
            lambda kernel, compiled, args, grid, **options: launches.append((kernel, args, options)),
        )
        op.run(
            scratch,
            logits if source_kind == "materialized" else None,
            source_logits=rt_source,
            shortlist_scores=rt_sl_scores,
            shortlist_ids=rt_sl_ids,
            candidates=rt_candidates,
            seed=rt_seed,
            offset=rt_offset,
            sampled=rt_sampled,
            slots=rt_slots,
            generations=rt_gens,
            live_rows=rt_live,
        )

    if not cuda_initialized_before:
        assert not torch.cuda.is_initialized()
    expected_kernel = {
        "materialized": draft._draft_scores,
        "bound_logits": draft._draft_score_candidates,
        "shortlist": draft._draft_shortlist_score_candidates,
    }[source_kind]
    first_kernel, first_args, first_opts = launches[0]
    assert first_kernel is expected_kernel
    arg_map = dict(zip(first_kernel.arg_names, first_args))
    assert arg_map["GrammarMask"] is (bufs.mask if use_3d else state.grammar_mask)
    assert arg_map["GrammarMaskCount"] is (bufs.count if use_3d else state.grammar_enabled)
    assert arg_map["mask_stride"] == (bufs.mask.stride(0) if use_3d else state.grammar_mask.stride(0))
    assert arg_map["mask_pos_stride"] == (bufs.mask.stride(1) if use_3d else 0)
    assert first_opts["HAS_3D_GRAMMAR"] is use_3d
    assert first_opts["GRAMMAR_ROWS"] == (positions if use_3d else 0)
    assert arg_map["Slots"] is rt_slots
    assert arg_map["candidate_stride"] == rt_candidates.stride(0)
    if source_kind == "materialized":
        assert arg_map["Candidates"] is rt_candidates
    elif source_kind == "bound_logits":
        assert arg_map["PrefixIds"] is rt_candidates
        assert arg_map["Logits"] is rt_source
        assert arg_map["logit_stride"] == rt_source.stride(0)
        assert arg_map["bias_stride"] == rt_source.stride(0)
    else:
        assert arg_map["PrefixIds"] is rt_candidates
        assert arg_map["ShortlistScores"] is rt_sl_scores
        assert arg_map["ShortlistIds"] is rt_sl_ids
        assert arg_map["score_stride"] == rt_sl_scores.stride(0)
        assert arg_map["id_stride"] == rt_sl_ids.stride(0)

    # Verify offline SM120 PTX compilation of each kernel variant under CPU-only execution.
    target = GPUTarget("cuda", 120, 32)
    dtype_map = {
        torch.float32: "*fp32",
        torch.bfloat16: "*bf16",
        torch.int64: "*i64",
        torch.int32: "*i32",
        torch.bool: "*i1",
    }
    sig = {
        name: (dtype_map[val.dtype] if isinstance(val, torch.Tensor) else "i32")
        for name, val in arg_map.items()
    }
    constexprs = {k: v for k, v in first_opts.items() if k in first_kernel.arg_names}
    compiled = triton.compile(ASTSource(fn=first_kernel, signature=sig, constexprs=constexprs), target=target)
    assert len(compiled.asm.get("ptx", "")) > 0


def test_distinct_consecutive_forced_span_proposal_and_verification_cpu(monkeypatch):
    """Verify distinct forced span A, B, C acceptance via CPU PreparedSpeculativeDistributions vs legacy 2D row-0 masking."""
    vocab, width, batch, capacity = 64, 4, 1, 2
    tok_a, tok_b, tok_c, tok_d = 5, 11, 23, 37
    state = _make_request_state(capacity=capacity, vocab_size=vocab)
    state.grammar_enabled[0] = 1
    state.grammar_mask[0].copy_(_bitmask_row([tok_a], vocab))
    bufs = SpeculativeGrammarBuffers.allocate(capacity=capacity, positions=width, vocab_size=vocab, device="cpu")
    bufs.mask[0, 0].copy_(_bitmask_row([tok_a], vocab))
    bufs.mask[0, 1].copy_(_bitmask_row([tok_b], vocab))
    bufs.mask[0, 2].copy_(_bitmask_row([tok_c], vocab))
    bufs.mask[0, 3].copy_(_bitmask_row([tok_d], vocab))
    bufs.count[0] = 4

    slots, gens, live = _metadata(batch)
    draft_logits = torch.zeros((batch, width - 1, vocab), dtype=torch.float32)
    target_logits = torch.zeros((batch, width, vocab), dtype=torch.float32)
    draft_logits[:, :, [tok_a, tok_b, tok_c, tok_d]] = 2.0
    target_logits[:, :, [tok_a, tok_b, tok_c, tok_d]] = 2.0

    def _run_forced_chain(*, use_3d_proposals: bool):
        drafts = torch.zeros((batch, width - 1), dtype=torch.int64)
        draft_probs = torch.zeros((batch, width - 1, vocab), dtype=torch.float32)
        draft_valid = torch.zeros((batch, width - 1), dtype=torch.bool)
        for i in range(width - 1):
            p_kwargs = bufs.target_kwargs() if use_3d_proposals else {}
            prop = PreparedSpeculativeDistributions(
                draft_logits[:, i : i + 1, :].contiguous(),
                state,
                slots,
                gens,
                live,
                drafts,
                prefix_offset=i,
                **p_kwargs,
            )
            prop.prepare_scores()
            probs = torch.softmax(prop.scores[:, 0], dim=-1)
            sampled = int(probs[0].argmax().item())
            drafts[0, i] = sampled
            draft_probs[0, i].copy_(probs[0])
            draft_valid[0, i] = bool(prop.valid[0, 0].item())

        target = PreparedSpeculativeDistributions(
            target_logits, state, slots, gens, live, drafts, **bufs.target_kwargs(),
        )
        target.prepare_scores()
        target_probs = torch.softmax(target.scores, dim=-1)
        return drafts, draft_probs, draft_valid, target_probs, target.valid

    # Legacy 2D proposals force pos 1 back to tok_a -> zero overlap with target pos 1 ({tok_b}).
    d2, dp2, _, tp2, _ = _run_forced_chain(use_3d_proposals=False)
    assert d2[0].tolist() == [tok_a, tok_a, tok_a]
    assert tp2[0, 1, tok_a].item() == 0.0
    assert tp2[0, 1, tok_b].item() == pytest.approx(1.0)
    assert dp2[0, 1, tok_a].item() == pytest.approx(1.0)

    # 3D per-position proposals select distinct forced tokens [tok_a, tok_b, tok_c] with unit acceptance ratio.
    d3, dp3, dv3, tp3, tv3 = _run_forced_chain(use_3d_proposals=True)
    assert d3[0].tolist() == [tok_a, tok_b, tok_c]
    assert dv3[0].tolist() == [True, True, True]
    assert tv3[0].tolist() == [True, True, True, True]
    for pos, tok in enumerate((tok_a, tok_b, tok_c)):
        assert dp3[0, pos, tok].item() == pytest.approx(1.0)
        assert tp3[0, pos, tok].item() == pytest.approx(1.0)
    assert tp3[0, 3, tok_d].item() == pytest.approx(1.0)

    def _exact_accept(dp, dids, tp, indep, emitted_drafts, *, seed, offset):
        out = torch.full((batch, width), -1, dtype=torch.int64)
        acc = 0
        for col in range(width - 1):
            tok = int(dids[0, col].item())
            if tp[0, col, tok].item() >= dp[0, col, tok].item() and tp[0, col, tok].item() > 0.0:
                out[0, col] = tok
                acc += 1
            else:
                out[0, col] = int(tp[0, col].argmax().item())
                break
        else:
            out[0, width - 1] = int(tp[0, width - 1].argmax().item())
        emitted_drafts[0] = acc
        return out, indep, emitted_drafts

    monkeypatch.setattr(spec_mod, "verify_chain", _exact_accept)
    spec_rng = SpeculativeRngState.allocate("cpu", capacity=capacity)
    verifier = PreparedStochasticVerification(
        dp3, d3, tp3, state, slots, gens, live,
        rng=spec_rng, draft_valid=dv3, target_valid=tv3,
        token_limits=torch.tensor([width], dtype=torch.int32),
        grammar_mask_count=bufs.count,
    )
    verifier._prepared = True
    class _NoopMask:
        def stage(self):
            return None

        def __call__(self):
            return None

    verifier.probability_masks = (_NoopMask(), _NoopMask())
    verifier.safe_draft_probs.copy_(dp3)
    verifier.safe_target_probs.copy_(tp3)
    out = verifier()
    assert out.valid.tolist() == [True]
    assert out.accepted_drafts.tolist() == [3]
    assert out.token_ids[0].tolist() == [tok_a, tok_b, tok_c, tok_d]
    assert out.survival[0].tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_verification_clamps_eos_accepted_drafts_against_dummy_target_tail(monkeypatch):
    """Ensure EOS accepted within [0, count) cannot inflate accepted_drafts when an unmasked tail draft matches dummy token 0."""
    vocab, width, batch = 16, 3, 2
    state = _make_request_state(capacity=batch, vocab_size=vocab)
    state.grammar_enabled[:] = torch.tensor([1, 0], dtype=torch.int32)
    state.eos_count[0] = 1
    state.eos_token_ids[0, 0] = 1
    count = torch.tensor([1, 0], dtype=torch.int32)
    spec_rng = SpeculativeRngState.allocate("cpu", capacity=batch)

    target_probs = torch.zeros((batch, width, vocab), dtype=torch.float32)
    target_probs[0, 0, 1] = 1.0
    target_probs[0, 1:, 0] = 1.0
    target_probs[1, :, 2] = 1.0
    target_valid = torch.tensor([[True, False, False], [True, True, True]], dtype=torch.bool)

    # Row 0: d_0=1 (EOS within count=1), d_1=0 (matches dummy one-hot(0) at col=1 >= count).
    draft_probs = torch.zeros((batch, width - 1, vocab), dtype=torch.float32)
    draft_probs[0, 0, 1] = 1.0
    draft_probs[0, 1, 0] = 1.0
    draft_probs[1, :, 2] = 1.0
    draft_valid = torch.ones((batch, width - 1), dtype=torch.bool)
    drafts = torch.tensor([[1, 0], [2, 2]], dtype=torch.int64)

    def _stub_verify_dummy_match(dp, dids, tp, indep, emitted_drafts, *, seed, offset):
        out_tokens = torch.tensor([[1, 0, 0], [2, 2, 2]], dtype=torch.int64)
        emitted_drafts[0] = 2
        emitted_drafts[1] = 2
        return out_tokens, indep, emitted_drafts

    monkeypatch.setattr(spec_mod, "verify_chain", _stub_verify_dummy_match)

    slots, gens, live = _metadata(batch)
    verifier = PreparedStochasticVerification(
        draft_probs, drafts, target_probs, state, slots, gens, live,
        rng=spec_rng, draft_valid=draft_valid, target_valid=target_valid,
        token_limits=torch.tensor([width, width], dtype=torch.int32),
        grammar_mask_count=count,
    )
    verifier._prepared = True

    class _NoopMask:
        def stage(self):
            return None

        def __call__(self):
            return None

    verifier.probability_masks = (_NoopMask(), _NoopMask())
    verifier.safe_draft_probs.copy_(draft_probs)
    verifier.safe_target_probs.copy_(target_probs)

    out = verifier()
    assert out.valid.tolist() == [True, True]
    assert out.accepted_drafts.tolist() == [1, 2]
    assert out.proposed_count.tolist() == [2, 3]
    assert out.survival[0].tolist() == pytest.approx([1.0, -1.0])
    assert out.survival[1].tolist() == pytest.approx([1.0, 1.0])


@pytest.mark.skipif(not _CUDA_TESTS_ENABLED, reason="Set FLARE_RUN_CUDA_TESTS=1 with CUDA to run proposal test")
@pytest.mark.parametrize("source_kind", ["materialized", "bound_logits", "shortlist"])
def test_cuda_draft_distribution_3d_grammar_forced_span_and_bounds(source_kind):
    """Exercise real CUDA PreparedDraftDistribution 3D grammar routing on distinct consecutive forced tokens A, B, C."""
    from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution

    batch, live_count, width, vocab, capacity, positions = 8, 5, 4, 64, 8, 5
    tok_a, tok_b, tok_c, tok_d = 5, 11, 23, 37
    state = _make_request_state(capacity=capacity, vocab_size=vocab, device="cuda")
    # Slot 0: constrained forced span A, B, C, D (count=4)
    # Slot 1: constrained count=1 with zero-poisoned tail (pos 0={tok_a} -> valid=True, pos 1+ -> fail closed valid=False)
    # Slot 2: constrained invalid count=0 with all-ones mask -> fail closed (valid=False)
    # Slot 3: unconstrained (grammar_enabled=0, count=0) -> valid=True
    # Slot 4: constrained out-of-bounds count=positions+1 with all-ones mask -> fail closed (valid=False)
    # Slots 5..7: inactive padding rows (row >= live_rows=5)
    state.grammar_enabled[:live_count] = torch.tensor([1, 1, 1, 0, 1], dtype=torch.int32, device="cuda")
    bufs = SpeculativeGrammarBuffers.allocate(capacity=capacity, positions=positions, vocab_size=vocab, device="cuda")
    for pos, tok in enumerate((tok_a, tok_b, tok_c, tok_d)):
        bufs.mask[0, pos].copy_(_bitmask_row([tok], vocab).cuda())
    bufs.mask[1, 0].copy_(_bitmask_row([tok_a], vocab).cuda())
    bufs.mask[1, 1:].zero_()
    bufs.count[:live_count] = torch.tensor([4, 1, 0, 0, positions + 1], dtype=torch.int32, device="cuda")

    slots, gens, live = _metadata(batch, live=live_count, device="cuda")
    drafts = torch.zeros((batch, width - 1), dtype=torch.int64, device="cuda")
    seed = torch.zeros(batch, dtype=torch.int64, device="cuda")
    offset = torch.zeros(batch, dtype=torch.int64, device="cuda")
    sampled = torch.zeros(batch, dtype=torch.int64, device="cuda")
    # Greedy top-k=1 on unconstrained slot 3 so the unique argmax (token 1) gets probability 1.0 deterministically.
    state.parameters[3, 0] = 0.0
    state.top_k[3] = 1
    logits = torch.zeros((batch, 1, vocab), dtype=torch.float32, device="cuda")
    logits[:, 0, [tok_a, tok_b, tok_c, tok_d]] = 2.0
    logits[3, 0, 1] = 5.0

    draft_probs = torch.zeros((batch, width - 1, vocab), dtype=torch.float32, device="cuda")
    draft_valid = torch.zeros((batch, width - 1), dtype=torch.bool, device="cuda")
    for pos, expected_forced in enumerate((tok_a, tok_b, tok_c)):
        op = PreparedDraftDistribution(
            logits.clone(), state, slots, gens, live, drafts,
            prefix_offset=pos, seed=seed, offset=offset, sampled=sampled,
            **bufs.target_kwargs(),
        )
        if source_kind == "bound_logits":
            op.bind_logits(logits[:, 0].to(torch.bfloat16).contiguous())
        elif source_kind == "shortlist":
            sl_ids = torch.tensor([1, tok_a, tok_b, tok_c, tok_d, 0, 2, 3], dtype=torch.int64, device="cuda")
            sl_ids = sl_ids[None, :].expand(batch, -1).contiguous()
            sl_scores = logits[:, 0].gather(-1, sl_ids).contiguous()
            op.bind_shortlist_scores(sl_scores, sl_ids)
        op.prepare()
        op.functional(dynamic_inputs=True)
        scratch = {name: torch.empty(shape, dtype=dtype, device="cuda") for name, (shape, dtype) in op.layout.items()}
        out_sampled = torch.full((batch,), -1, dtype=torch.int64, device="cuda")
        run_kwargs = dict(
            candidates=drafts, seed=seed, offset=offset + 4 * pos, sampled=out_sampled,
            slots=slots, generations=gens, live_rows=live,
        )
        if source_kind == "materialized":
            op.run(scratch, logits, **run_kwargs)
        elif source_kind == "bound_logits":
            op.run(scratch, source_logits=logits[:, 0].to(torch.bfloat16).contiguous(), **run_kwargs)
        else:
            op.run(scratch, shortlist_scores=sl_scores, shortlist_ids=sl_ids, **run_kwargs)
        torch.cuda.synchronize()
        assert scratch["valid"].squeeze(-1).cpu().tolist()[:live_count] == [True, pos == 0, False, True, False]
        assert scratch["valid"].squeeze(-1).cpu().tolist()[live_count:] == [False, False, False]
        assert int(out_sampled[0].item()) == expected_forced
        if pos == 0:
            assert int(out_sampled[1].item()) == tok_a
        assert int(out_sampled[3].item()) == 1
        drafts[:, pos].copy_(out_sampled)
        draft_probs[:, pos].copy_(scratch["probabilities"][:, 0])
        draft_valid[:, pos].copy_(scratch["valid"][:, 0])

    # Verify the full forced span on slot 0 is accepted end to end through target scoring + verification.
    target_logits = logits.expand(batch, width, vocab).contiguous()
    target = PreparedSpeculativeDistributions(
        target_logits, state, slots, gens, live, drafts, **bufs.target_kwargs(),
    )
    target.prepare()
    target()
    spec_rng = SpeculativeRngState.allocate("cuda", capacity=capacity)
    verifier = PreparedStochasticVerification(
        draft_probs, drafts, target.probabilities, state, slots, gens, live,
        rng=spec_rng, draft_valid=draft_valid, target_valid=target.valid,
        token_limits=torch.tensor([width, 1, width, width, width, width, width, width], dtype=torch.int32, device="cuda"),
        grammar_mask_count=bufs.count,
    )
    verifier.prepare()
    out = verifier()
    torch.cuda.synchronize()
    assert out.valid.cpu().tolist()[:live_count] == [True, True, False, True, False]
    assert out.valid.cpu().tolist()[live_count:] == [False, False, False]
    assert int(out.accepted_drafts[0].item()) == 3
    assert out.token_ids[0].cpu().tolist() == [tok_a, tok_b, tok_c, tok_d]
    assert out.survival[0].cpu().tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_unfused_oracle_gathers_safe_prefixes_and_fails_closed():
    vocab, batch, width, rows = 64, 4, 4, 4
    state = _make_request_state(capacity=batch, vocab_size=vocab)
    state.grammar_enabled.copy_(torch.tensor([1, 1, 0, 1], dtype=torch.int32))
    counts = torch.tensor([0, 2, 4, rows + 1], dtype=torch.int32)
    # Permissive padding must not authorize uncovered prefixes. Disabled masks must not reject tokens.
    masks = torch.full((batch, rows, grammar_mask_words(vocab)), -1, dtype=torch.int32)
    masks[1, 0].copy_(_bitmask_row([7], vocab))
    masks[1, 1].copy_(_bitmask_row([11], vocab))
    masks[2].zero_()
    slots, gens, live = _metadata(batch)
    candidates = torch.zeros((batch, width), dtype=torch.int64)
    logits = torch.full((batch, width, vocab), 1.5, dtype=torch.float32)
    indices = []

    class _TrackingMasks(torch.Tensor):
        def __getitem__(self, key):
            if isinstance(key, tuple) and len(key) == 2 and all(isinstance(k, torch.Tensor) for k in key):
                indices.append((key[0].tolist(), key[1].tolist()))
            return super().__getitem__(key)

    def check(ref, safe_prefixes, expected):
        indices.clear()
        ref.prepare_scores()
        assert indices == [(slots[:, None].expand_as(ref.valid).tolist(), safe_prefixes)]
        _exact(ref.scores, expected)
        maximum = expected.amax(-1)
        _exact(ref.maximum, maximum)
        _exact(ref.valid, torch.isfinite(maximum))

    masks = masks.as_subclass(_TrackingMasks)
    ref = UnfusedSpeculativeDistributions(
        logits, state, slots, gens, live, candidates,
        grammar_masks=masks, grammar_mask_count=counts,
    )
    expected = torch.full_like(logits, -torch.inf)
    expected[1, 0, 7] = expected[1, 1, 11] = 1.5
    expected[2] = logits[2]
    check(ref, [[0] * width, [0, 1, 0, 0], [0] * width, [0] * width], expected)

    ref_off = UnfusedSpeculativeDistributions(
        logits[:, :2].contiguous(), state, slots, gens, live, candidates,
        prefix_offset=1, grammar_masks=masks, grammar_mask_count=counts,
    )
    check(ref_off, [[0, 0], [1, 0], [0, 0], [0, 0]], expected[:, 1:3])

    counts.zero_()
    state.grammar_enabled.fill_(1)
    check(ref, [[0] * width] * batch, torch.full_like(logits, -torch.inf))

    # _NoLogprobs stub raises explicitly if disabled logprobs are mistakenly invoked.
    stub = _NoLogprobs()
    with pytest.raises(AssertionError, match="logprobs are disabled"):
        stub()
    with pytest.raises(AssertionError, match="logprobs are disabled"):
        stub.run(logits)

    # Control-row deterministic sampling contract: temperature=0 with top_k=1 selects the unique argmax
    # deterministically (top_k=0 keeps full softmax mass ~0.6263 on token 1, below the zero-seed Philox draw).
    ctrl_state = _make_request_state(capacity=4, vocab_size=64)
    ctrl_state.parameters[3, 0] = 0.0
    ctrl_state.top_k[3] = 1
    ctrl_logits = torch.zeros((4, 1, 64), dtype=torch.float32)
    ctrl_logits[:, 0, [5, 13, 29, 41]] = 2.0
    ctrl_logits[3, 0, 1] = 5.0
    ctrl_ref = UnfusedSpeculativeDistributions(
        ctrl_logits, ctrl_state, slots, gens, live, candidates,
    )
    ctrl_ref.prepare_scores()
    assert int(ctrl_ref.packed_top_k[3].item()) == 1
    assert int(ctrl_ref.scores[3, 0].argmax().item()) == 1
    assert float(torch.softmax(ctrl_ref.scores[3, 0], dim=-1)[1].item()) == pytest.approx(0.6263, abs=1e-3)


@pytest.mark.parametrize("with_grammar", [False, True])
def test_stochastic_verification_eos_columns_bound_and_functional_cleanup(with_grammar):
    batch, width, vocab, capacity = 2, 3, 64, 4
    state = _make_request_state(capacity=capacity, vocab_size=vocab)
    slots, gens, live = _metadata(batch, live=batch)
    draft_probs = torch.full((batch, width - 1, vocab), 1.0 / vocab, dtype=torch.float32)
    draft_ids = torch.zeros((batch, width - 1), dtype=torch.int64)
    target_probs = torch.full((batch, width, vocab), 1.0 / vocab, dtype=torch.float32)
    counts = torch.zeros(capacity, dtype=torch.int32) if with_grammar else None
    target_valid = torch.ones((batch, width), dtype=torch.bool) if with_grammar else None
    rng = SpeculativeRngState.allocate("cpu", capacity=capacity)
    verifier = PreparedStochasticVerification(
        draft_probs, draft_ids, target_probs, state, slots, gens, live,
        rng=rng, target_valid=target_valid, grammar_mask_count=counts,
    )
    if with_grammar:
        assert torch.equal(verifier.eos_columns, torch.arange(state.eos_token_ids.shape[1]))
    else:
        assert verifier.eos_columns is None
    verifier.functional()
    assert verifier.eos_columns is None


def test_production_cpu_prepare_scores_masks_uncovered_and_disabled_rows_fail_closed():
    """Production CPU _prepare_scores applies unified fail-closed 3D masking with in-bounds safe_prefix."""
    vocab, batch, width, rows = 64, 4, 4, 4
    state = _make_request_state(capacity=batch, vocab_size=vocab)
    state.grammar_enabled.copy_(torch.tensor([1, 1, 0, 1], dtype=torch.int32))
    bufs = SpeculativeGrammarBuffers.allocate(capacity=batch, positions=rows, vocab_size=vocab, device="cpu")
    bufs.mask[1, 0].copy_(_bitmask_row([7], vocab))
    bufs.mask[1, 1].copy_(_bitmask_row([9], vocab))
    # Poison uncovered slots/rows with all-ones to verify uncovered positions still fail closed.
    bufs.mask[0, :].fill_(-1)
    bufs.mask[1, 2:].fill_(-1)
    bufs.mask[3, :].fill_(-1)
    # Slot 0: enabled, count=0; Slot 1: enabled, count=2 (only pos 0, 1 valid);
    # Slot 2: disabled, count=0; Slot 3: enabled, count=rows+1 (out of range).
    bufs.count.copy_(torch.tensor([0, 2, 0, rows + 1], dtype=torch.int32))
    slots, gens, live = _metadata(batch, live=batch)
    logits = torch.zeros((batch, width, vocab), dtype=torch.float32)
    drafts = torch.zeros((batch, width - 1), dtype=torch.int64)
    op = PreparedSpeculativeDistributions(
        logits, state, slots, gens, live, drafts, **bufs.target_kwargs(),
    )
    scratch = {
        name: torch.empty(shape, dtype=dtype, device="cpu")
        for name, (shape, dtype) in op.layout.items()
    }
    op._prepare_scores(scratch, logits, candidates=drafts, slots=slots, generations=gens, live_rows=live)
    assert scratch["valid"].tolist() == [
        [False, False, False, False],
        [True, True, False, False],
        [True, True, True, True],
        [False, False, False, False],
    ]
    assert bool(torch.isneginf(scratch["scores"][0]).all())
    assert bool(torch.isneginf(scratch["scores"][1, 2:]).all())
    assert bool((scratch["scores"][2] == 0.0).all())
    assert bool(torch.isneginf(scratch["scores"][3]).all())


def test_verification_bounds_draft_validity_and_offered_drafts_by_grammar_count(monkeypatch):
    """Grammar coverage bounds draft_valid and out.offered_drafts while preserving EOS acceptance at g_count=1."""
    batch, width, vocab, capacity, rows = 4, 4, 64, 4, 4
    eos_tok = 2
    state = _make_request_state(capacity=capacity, vocab_size=vocab)
    state.grammar_enabled.copy_(torch.tensor([1, 1, 1, 0], dtype=torch.int32))
    state.eos_token_ids[:, 0] = eos_tok
    state.eos_count[:] = 1
    bufs = SpeculativeGrammarBuffers.allocate(capacity=capacity, positions=rows, vocab_size=vocab, device="cpu")
    # Slot 0: gram_en=1, count=1, draft 0 is EOS -> offered=1, accepted=1, valid=True
    # Slot 1: gram_en=1, count=2 (< width-1=3), draft 0 accepted -> offered=2 (not 3), accepted=1, valid=True
    # Slot 2: gram_en=1, count=0 -> offered=0, accepted=0, valid=False
    # Slot 3: gram_en=0, count=0 -> offered=3 (full width), accepted=2, valid=True
    bufs.count.copy_(torch.tensor([1, 2, 0, 0], dtype=torch.int32))
    slots, gens, live = _metadata(batch, live=batch)

    draft_probs = torch.full((batch, width - 1, vocab), float("nan"), dtype=torch.float32)
    draft_probs[0, 0] = 0.0
    draft_probs[0, 0, eos_tok] = 1.0
    draft_probs[1, :2] = 0.0
    draft_probs[1, :2, 5] = 1.0
    draft_probs[3, :] = 0.0
    draft_probs[3, :, 5] = 1.0
    draft_valid = torch.tensor(
        [
            [True, False, False],
            [True, True, False],
            [False, False, False],
            [True, True, True],
        ],
        dtype=torch.bool,
    )
    draft_ids = torch.tensor(
        [
            [eos_tok, -1, -1],
            [5, 5, -1],
            [-1, -1, -1],
            [5, 5, 5],
        ],
        dtype=torch.int64,
    )

    target_probs = torch.full((batch, width, vocab), float("nan"), dtype=torch.float32)
    target_probs[0, 0] = 0.0
    target_probs[0, 0, eos_tok] = 1.0
    target_probs[1, :2] = 0.0
    target_probs[1, :2, 5] = 1.0
    target_probs[3, :] = 0.0
    target_probs[3, :, 5] = 1.0
    target_valid = torch.tensor(
        [
            [True, False, False, False],
            [True, True, False, False],
            [False, False, False, False],
            [True, True, True, True],
        ],
        dtype=torch.bool,
    )

    def _stub_verify(dp, dids, tp, indep, emitted_drafts, *, seed, offset):
        assert torch.isfinite(dp[0]).all()
        assert torch.isfinite(tp[0]).all()
        out_tokens = torch.tensor(
            [
                [eos_tok, 0, 0, 0],
                [5, 6, 0, 0],
                [0, 0, 0, 0],
                [5, 5, 7, 0],
            ],
            dtype=torch.int64,
        )
        emitted_drafts[0] = 1
        emitted_drafts[1] = 1
        emitted_drafts[2] = 0
        emitted_drafts[3] = 2
        return out_tokens, indep, emitted_drafts

    monkeypatch.setattr(spec_mod, "verify_chain", _stub_verify)

    rng = SpeculativeRngState.allocate("cpu", capacity=capacity)
    verifier = PreparedStochasticVerification(
        draft_probs, draft_ids, target_probs, state, slots, gens, live,
        rng=rng, draft_valid=draft_valid, target_valid=target_valid,
        grammar_mask_count=bufs.count,
    )
    verifier._prepared = True
    for mask in verifier.probability_masks:
        monkeypatch.setattr(mask, "stage", lambda: None)
        monkeypatch.setattr(mask, "__call__", lambda: None)
    verifier.functional(dynamic_inputs=True)
    scratch = {
        name: torch.empty(shape, dtype=dtype, device="cpu")
        for name, (shape, dtype) in PreparedStochasticVerification.scratch_layout(batch, width, vocab).items()
    }
    for mask in verifier.probability_masks:
        monkeypatch.setattr(mask, "run_disjoint", lambda src, dst, v, lim, d: dst.copy_(torch.where(torch.isfinite(src), src, 0.0)))
    out = verifier.run(
        scratch, draft_probs, target_probs, target_valid,
        drafts=draft_ids, draft_valid=draft_valid,
        slots=slots, generations=gens, live_rows=live, disjoint=True,
    )
    assert out.valid.tolist() == [True, True, False, True]
    assert out.offered_drafts.tolist() == [1, 2, 0, 3]
    assert out.accepted_drafts.tolist() == [1, 1, 0, 2]
    assert int(out.token_ids[0, 0].item()) == eos_tok


@pytest.mark.parametrize("with_token_limits", [False, True])
def test_verification_draft_mask_limit_does_not_overflow_at_int32_max(monkeypatch, with_token_limits):
    """g_count == INT32_MAX must not wrap g_count + 1 to 1 and skip draft validation."""
    batch, width, vocab, capacity = 1, 2, 16, 2
    int32_max = (1 << 31) - 1
    state = _make_request_state(capacity=capacity, vocab_size=vocab)
    state.grammar_enabled[0] = 1
    g_count = torch.tensor([int32_max, 0], dtype=torch.int32)
    slots, gens, live = _metadata(batch, live=batch)

    draft_probs = torch.zeros((batch, width - 1, vocab), dtype=torch.float32)
    draft_probs[0, 0, 3] = 1.0
    draft_valid = torch.tensor([[False]], dtype=torch.bool)
    draft_ids = torch.tensor([[3]], dtype=torch.int64)

    target_probs = torch.zeros((batch, width, vocab), dtype=torch.float32)
    target_probs[0, :, 3] = 1.0
    target_valid = torch.tensor([[True, True]], dtype=torch.bool)
    limits = torch.tensor([width], dtype=torch.int32) if with_token_limits else None

    def _stub_verify(dp, dids, tp, indep, emitted_drafts, *, seed, offset):
        out_tokens = torch.tensor([[3, 3]], dtype=torch.int64)
        emitted_drafts[0] = 1
        return out_tokens, indep, emitted_drafts

    monkeypatch.setattr(spec_mod, "verify_chain", _stub_verify)
    rng = SpeculativeRngState.allocate("cpu", capacity=capacity)
    verifier = PreparedStochasticVerification(
        draft_probs, draft_ids, target_probs, state, slots, gens, live,
        rng=rng, draft_valid=draft_valid, target_valid=target_valid,
        token_limits=limits, grammar_mask_count=g_count,
    )
    verifier._prepared = True
    verifier.functional(dynamic_inputs=True)
    scratch = {
        name: torch.empty(shape, dtype=dtype, device="cpu")
        for name, (shape, dtype) in PreparedStochasticVerification.scratch_layout(batch, width, vocab).items()
    }
    for mask in verifier.probability_masks:
        monkeypatch.setattr(mask, "run_disjoint", lambda src, dst, v, lim, d: dst.copy_(src))
    out = verifier.run(
        scratch, draft_probs, target_probs, target_valid,
        drafts=draft_ids, draft_valid=draft_valid,
        slots=slots, generations=gens, live_rows=live, token_limits=limits, disjoint=True,
    )
    assert out.valid.tolist() == [False]


def _verify_async_grammar_fallback_3d_count_cases():
    for mask_count, use_col0_async in ((1, False), (1, True), (3, False)):
        batch, width, vocab, capacity, g_rows = 1, 3, 64, 2, 2
        block = 64
        blocks = 1
        state = _make_request_state(capacity=capacity, vocab_size=vocab, device="cpu")
        state.grammar_enabled[0] = 1
        slots, gens, live = _metadata(batch, live=batch, device="cpu")

        bufs = SpeculativeGrammarBuffers.allocate(capacity=capacity, positions=g_rows, vocab_size=vocab, device="cpu")
        # Plant all-ones in row 0 and row 1 of 3D GrammarMask so an unguarded fallback would allow col 1 (5.0).
        bufs.mask.fill_(-1)
        bufs.mask[0, 0].copy_(_bitmask_row([7], vocab))
        bufs.count[0] = mask_count

        logits = torch.full((batch, width, vocab), 5.0, dtype=torch.float32)
        candidates = torch.tensor([[7, 7]], dtype=torch.int64)
        row_mask_index = torch.full((batch * width,), -1, dtype=torch.int32)
        compact_masks = torch.zeros((batch * width, grammar_mask_words(vocab)), dtype=torch.int32)
        if use_col0_async:
            row_mask_index[0] = 0
            compact_masks[0].copy_(_bitmask_row([11], vocab))

        def _run_kernel(has_async: bool):
            scores = torch.empty((batch * width, vocab), dtype=torch.float32)
            block_max = torch.empty((batch * width, blocks), dtype=torch.float32)
            maximum = torch.empty((batch, width), dtype=torch.float32)
            valid = torch.empty((batch, width), dtype=torch.bool)
            packed_top_k = torch.empty((batch * width,), dtype=torch.int32)
            packed_top_p = torch.empty((batch * width,), dtype=torch.float32)
            spec_mod._target_scores_kernel[(batch * width, blocks)](
                logits, state.histogram, candidates, slots, state.parameters,
                bufs.mask, state.grammar_enabled, bufs.count,
                slots, slots, slots, row_mask_index, compact_masks,
                scores, block_max,
                state.histogram.stride(0), bufs.mask.stride(0), bufs.mask.stride(1),
                candidates.stride(0), batch * width,
                CAPACITY=capacity, WIDTH=width, V=vocab,
                PREFIX_OFFSET=0, MAX_PREFIX=width - 1,
                HAS_3D_GRAMMAR=True, HAS_TOKEN_LIMITS=False, HAS_SAMPLE_INDICES=False,
                HAS_ASYNC_GRAMMAR=has_async, HAS_ROW_OFFSETS=False,
                MAX_PACKED_ROWS=batch * width, ASYNC_MASK_WORDS=compact_masks.stride(0),
                MAX_MASK_ROWS=batch * width,
                COL_OFFSET=0, TOTAL_WIDTH=width,
                BLOCK=block, BLOCKS=blocks, GRAMMAR_ROWS=g_rows,
            )
            spec_mod._target_scores_finish[(batch * width,)](
                block_max, candidates, slots, gens, live,
                state.generation, state.status, state.top_k, state.parameters,
                state.grammar_enabled, bufs.count, slots,
                maximum, valid, packed_top_k, packed_top_p,
                candidates.stride(0), CAPACITY=capacity, BATCH=batch,
                WIDTH=width, V=vocab, PREFIX_OFFSET=0, MAX_PREFIX=width - 1,
                HAS_3D_GRAMMAR=True, GRAMMAR_ROWS=g_rows, HAS_TOKEN_LIMITS=False,
                BLOCKS=blocks, BLOCK_COUNT=16, RUNNING_STATE=RUNNING,
                COL_OFFSET=0, TOTAL_WIDTH=width,
            )
            return scores.view(batch, width, vocab), maximum, valid

        scores_async, max_async, valid_async = _run_kernel(True)
        if not use_col0_async:
            scores_sync, max_sync, valid_sync = _run_kernel(False)
            _exact(scores_async, scores_sync)
            _exact(max_async, max_sync)
            assert torch.equal(valid_async, valid_sync)

        if mask_count == 3:
            # count > GRAMMAR_ROWS fails closed across all columns without OOB access.
            assert bool((scores_async == -float("inf")).all())
            assert bool((max_async == -float("inf")).all())
            assert valid_async.tolist() == [[False, False, False]]
        else:
            allowed_tok = 11 if use_col0_async else 7
            assert float(scores_async[0, 0, allowed_tok].item()) == 5.0
            assert float(max_async[0, 0].item()) == 5.0
            # Uncovered col 1 (prefix=1 >= mask_count=1) and col 2 (prefix=2 >= GRAMMAR_ROWS=2) fail closed.
            assert bool((scores_async[0, 1:] == -float("inf")).all())
            assert max_async[0, 1:].tolist() == [-float("inf"), -float("inf")]
            assert valid_async.tolist() == [[True, False, False]]


def test_target_scores_kernel_async_grammar_fallback_fails_closed_on_3d_count():
    """HAS_ASYNC_GRAMMAR=True with row_mask_index == -1 must enforce 3D GrammarMaskCount and GRAMMAR_ROWS bounds."""
    import os
    import subprocess
    import sys

    from pathlib import Path

    test_path = Path(__file__).resolve()
    comp_dir = str(test_path.parent)
    test_file = str(test_path)
    repo_root = str(test_path.parents[2])
    py_path = os.pathsep.join([repo_root, *(p for p in sys.path if p and p != repo_root)])
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=py_path)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import importlib.util, sys, types; "
            "pkg = types.ModuleType('_hbr204_pkg'); "
            f"pkg.__path__ = [{comp_dir!r}]; "
            "sys.modules['_hbr204_pkg'] = pkg; "
            f"spec = importlib.util.spec_from_file_location('_hbr204_pkg.m', {test_file!r}); "
            "mod = importlib.util.module_from_spec(spec); "
            "sys.modules['_hbr204_pkg.m'] = mod; "
            "spec.loader.exec_module(mod); "
            "mod._verify_async_grammar_fallback_3d_count_cases()",
        ],
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_verification_grammar_mask_count_requires_target_valid(monkeypatch):
    """Grammar-aware verification rejects omitted target_valid and fails closed on normalized dummy token-0 probabilities."""
    batch, width, vocab, capacity, mask_rows = 1, 2, 64, 2, 2
    state = _make_request_state(capacity=capacity, vocab_size=vocab)
    state.grammar_enabled[0] = 1
    slots, gens, live = _metadata(batch)
    bufs = SpeculativeGrammarBuffers.allocate(capacity, mask_rows, vocab, device="cpu")
    bufs.mask.zero_()
    bufs.mask[0, 0, 0] = 1 << 7
    bufs.mask[0, 1, 0] = 1 << 9
    # Count exceeds allocated mask_rows (3 > 2).
    bufs.count[0] = 3

    drafts = torch.zeros((batch, width - 1), dtype=torch.int64)
    draft_probs = torch.zeros((batch, width - 1, vocab), dtype=torch.float32)
    draft_probs[0, 0, 0] = 1.0
    draft_valid = torch.ones((batch, width - 1), dtype=torch.bool)

    # Simulate target scoring + normalization producing dummy unit distribution on token 0
    # alongside target_valid == False when grammar_mask_count > GRAMMAR_ROWS.
    target_logits = torch.full((batch, width, vocab), 1.0, dtype=torch.float32)
    dist = PreparedSpeculativeDistributions(
        target_logits, state, slots, gens, live, drafts, **bufs.target_kwargs(),
    )
    dist_scratch = {name: getattr(dist, name) for name in dist.layout}
    dist._prepare_scores(dist_scratch, target_logits)
    assert dist.valid.tolist() == [[False, False]]
    dummy_target_probs = torch.zeros((batch, width, vocab), dtype=torch.float32)
    dummy_target_probs[:, :, 0] = 1.0

    spec_rng = SpeculativeRngState.allocate("cpu", capacity=capacity)
    with pytest.raises(ValueError, match="grammar_mask_count requires target_valid"):
        PreparedStochasticVerification(
            draft_probs,
            drafts,
            dummy_target_probs,
            state,
            slots,
            gens,
            live,
            rng=spec_rng,
            draft_valid=draft_valid,
            grammar_mask_count=bufs.count,
        )

    verifier = PreparedStochasticVerification(
        draft_probs,
        drafts,
        dummy_target_probs,
        state,
        slots,
        gens,
        live,
        rng=spec_rng,
        draft_valid=draft_valid,
        target_valid=dist.valid,
        grammar_mask_count=bufs.count,
    )
    verifier._prepared = True
    scratch = {name: getattr(verifier, name) for name in verifier.layout}
    with pytest.raises(ValueError, match="grammar_mask_count requires target_valid"):
        verifier.run(scratch, draft_probs, dummy_target_probs, None)

    for mask_op in verifier.probability_masks:
        mask_op.prepared = True
    monkeypatch.setattr(
        spec_mod,
        "verify_chain",
        _make_cpu_verify_chain(greedy=True, rng=torch.Generator().manual_seed(0)),
    )
    out = verifier()
    assert out.valid.tolist() == [False]
    assert out.accepted_drafts.tolist() == [0]
    assert out.token_ids.tolist() == [[-1, -1]]


@pytest.mark.skipif(not _CUDA_TESTS_ENABLED, reason="Set FLARE_RUN_CUDA_TESTS=1 with CUDA to run verification test")
def test_cuda_verification_grammar_count_over_capacity_fails_closed_with_dummy_probs():
    """Live CUDA target scoring + normalization + verification fails closed on count > GRAMMAR_ROWS with dummy token-0 probs."""
    batch, width, vocab, capacity, mask_rows = 1, 2, 64, 2, 2
    state = _make_request_state(capacity=capacity, vocab_size=vocab, device="cuda")
    state.grammar_enabled[0] = 1
    slots, gens, live = _metadata(batch, device="cuda")
    bufs = SpeculativeGrammarBuffers.allocate(capacity, mask_rows, vocab, device="cuda")
    bufs.mask.zero_()
    bufs.mask[0, 0, 0] = 1 << 7
    bufs.mask[0, 1, 0] = 1 << 9
    bufs.count[0] = 3

    drafts = torch.zeros((batch, width - 1), dtype=torch.int64, device="cuda")
    draft_probs = torch.zeros((batch, width - 1, vocab), dtype=torch.float32, device="cuda")
    draft_probs[0, 0, 0] = 1.0
    draft_valid = torch.ones((batch, width - 1), dtype=torch.bool, device="cuda")

    target_logits = torch.full((batch, width, vocab), 1.0, dtype=torch.float32, device="cuda")
    target = PreparedSpeculativeDistributions(
        target_logits, state, slots, gens, live, drafts, **bufs.target_kwargs(),
    )
    target.prepare()
    target()
    assert target.valid.tolist() == [[False, False]]
    assert torch.allclose(
        target.probabilities[0, :, 0],
        torch.ones(width, dtype=torch.float32, device="cuda"),
    )

    spec_rng = SpeculativeRngState.allocate("cuda", capacity=capacity)
    with pytest.raises(ValueError, match="grammar_mask_count requires target_valid"):
        PreparedStochasticVerification(
            draft_probs,
            drafts,
            target.probabilities,
            state,
            slots,
            gens,
            live,
            rng=spec_rng,
            draft_valid=draft_valid,
            grammar_mask_count=bufs.count,
        )

    verifier = PreparedStochasticVerification(
        draft_probs,
        drafts,
        target.probabilities,
        state,
        slots,
        gens,
        live,
        rng=spec_rng,
        draft_valid=draft_valid,
        target_valid=target.valid,
        grammar_mask_count=bufs.count,
    )
    verifier.prepare()
    out = verifier()
    assert out.valid.tolist() == [False]
    assert out.accepted_drafts.tolist() == [0]
    assert out.token_ids.tolist() == [[-1, -1]]
