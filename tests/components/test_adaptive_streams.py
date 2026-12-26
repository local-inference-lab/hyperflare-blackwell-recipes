# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Check speculative streams across admission, slot reuse and restoration."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch


def test_admission_streams():
    pytest.importorskip("triton")
    subprocess.run([sys.executable, "-m", __name__], env={**os.environ, "TRITON_INTERPRET": "1"}, check=True)


def _exercise():
    from hyperflare_recipes.components.adaptive_pricing import (
        AdaptiveStreams, STREAM_BUCKETS, STREAM_SPAN, STREAM_LIMIT,
    )
    from hyperflare_recipes.components.maintenance import _agree
    from hyperflare_recipes.components.parallel_draft import _commit_draft_rng_kernel

    assert 4 * 7 * (1 << 20) < STREAM_SPAN
    assert 4 * (STREAM_LIMIT * STREAM_SPAN + 8 * (1 << 20)) < 1 << 63
    slots = torch.tensor([3, 1, 2, 0], dtype=torch.int32)
    epochs = torch.tensor([9, 7, 4, 1])
    # The default key repeats. The last key collides in the folded table.
    keys = torch.tensor([0, -1, 0, 65537])
    admission = SimpleNamespace(admission_slots=slots, admission_generations=epochs, admission_seed_bits=keys)
    draft = SimpleNamespace(generation=torch.zeros(4, dtype=torch.int64), offset=torch.zeros(4, dtype=torch.int64),
                            rng=SimpleNamespace(generation=torch.zeros(4, dtype=torch.int64),
                                                target_offset=torch.zeros(4, dtype=torch.int64)),
                            requests=SimpleNamespace(capacity=4),
                            weights=SimpleNamespace(shard=SimpleNamespace(world_size=1)))
    counts = torch.zeros(STREAM_BUCKETS, dtype=torch.int64)
    def reserve():
        return AdaptiveStreams(admission, draft, counts, context=1 << 20, drafts=7)
    init, restore = reserve(), reserve()
    totals = torch.zeros(1, 8, dtype=torch.bfloat16)
    totals[0, 4:] = 1.
    init(totals)
    assert counts.sum() == counts[0] == 4
    assert keys.tolist() == [0, -1, 0, 65537]
    assert draft.generation.tolist() == draft.rng.generation.tolist() == [1, 7, 4, 9]
    assert (draft.offset - (1 << 61)).tolist() == draft.rng.target_offset.tolist() == [i * STREAM_SPAN for i in (4, 2, 3, 1)]

    # A failed transfer and inactive padding neither consume a range nor
    # disturb a live slot. A restored key can move to another physical slot.
    epochs.add_(10)
    slots.copy_(torch.tensor([1, 2, 3, -1]))
    keys.copy_(torch.tensor([0, 1, 0, 0]))
    totals[0, 2], totals[0, 7] = 1., 0.
    restore(totals)
    assert counts[0] == 5 and counts[1] == 1 and counts.sum() == 6
    assert draft.generation.tolist() == draft.rng.generation.tolist() == [1, 19, 17, 9]
    assert (draft.offset - (1 << 61)).tolist() == draft.rng.target_offset.tolist() == [i * STREAM_SPAN for i in (4, 5, 1, 1)]

    # Near saturation only the last legal range commits. Preserve its high
    # counter bits when advancing the complete seven-token draft walk.
    counts[0] = STREAM_LIMIT - 1
    keys.zero_()
    epochs.add_(10)
    init(totals)
    errors, rejected = torch.zeros(4, dtype=torch.int32), torch.zeros(4, dtype=torch.int32)
    _agree[(1,)](totals, errors, rejected, 1, True, 4)
    assert errors.tolist() == [0, 8, 8, 0]
    assert counts[0] == STREAM_LIMIT
    assert draft.generation.tolist() == draft.rng.generation.tolist() == [1, 29, 17, 9]
    base = STREAM_LIMIT * STREAM_SPAN
    assert draft.offset[1] - (1 << 61) == draft.rng.target_offset[1] == base
    _commit_draft_rng_kernel[(1,)](slots, torch.tensor([True, False, False, False]),
                                  torch.tensor([base + (1 << 61), 0, 0, 0]), draft.generation.clone(),
                                  draft.offset, draft.generation, 7, 4, 4, 4)
    assert draft.offset[1] == base + (1 << 61) + 28 and draft.rng.target_offset[1] == base

    # A fresh export starts a new history with the same deterministic first ranges.
    counts.zero_()
    totals[0, :4] = 0.
    slots.copy_(torch.arange(4))
    keys.copy_(torch.tensor([-(1 << 63), 0, 2, 0]))
    totals[0, 7] = 1.
    reserve()(totals)
    assert counts[32768] == 1 and counts[2] == 1 and counts[0] == 2
    assert (draft.offset - (1 << 61)).tolist() == draft.rng.target_offset.tolist() == [i * STREAM_SPAN for i in (1, 1, 1, 2)]
    draft.weights.shard.world_size = 3
    with pytest.raises(ValueError, match="TP1"):
        reserve()
    draft.weights.shard.world_size = 2
    totals[0, 4:] = torch.tensor([2., 1., 2., 2.])
    # Rank agreement rejects partial participation and errors on either GPU.
    totals[0, 2] = 1.
    keys.zero_()
    observed = []
    for _ in range(2):
        counts.zero_()
        draft.offset.zero_()
        draft.rng.target_offset.zero_()
        reserve()(totals)
        _agree[(1,)](totals, errors, rejected, 2, True, 4)
        assert errors.tolist() == [0, 8, 8, 0]
        assert counts[0] == counts.sum() == 2
        assert draft.rng.target_offset.tolist() == [STREAM_SPAN, 0, 0, STREAM_SPAN * 2]
        observed.append(draft.offset.tolist())
    assert observed[0] == observed[1]


@pytest.mark.parametrize(("world", "slabs", "vp", "priced", "expected"), [
    (1, True, True, False, False), (1, True, True, True, True),
    (2, True, True, False, True), (2, False, True, False, False),
    (2, True, False, False, False), (3, True, True, False, False),
])
def test_stream_profiles(world, slabs, vp, priced, expected):
    from hyperflare_recipes.recipes.deepseek41.bootstrap import _uses_speculative_streams

    params = SimpleNamespace(draft_adaptive_pricing=priced, tiered_moe_offload=SimpleNamespace(cross_layer_slabs=slabs))
    config = SimpleNamespace(parameters=params, draft_tokens=7, vocabulary_parallel_sampling=vp,
                             is_dfly2=False, devices=tuple(range(world)))
    assert _uses_speculative_streams(config) is expected
    if world == 2:
        config.draft_tokens = 0
        assert not _uses_speculative_streams(config)


def _scalar_drafts():
    # Some batch shapes use scalar categorical draws. Distinguish offsets
    # with identical low words using the existing reference and two fair IDs.
    from ignition.components.sampling import philox4x32_reference
    from hyperflare_recipes.components.draft_sampling import _select_and_sample

    counters = [0, 1 << 32, (1 << 61) + (1 << 25), (1 << 61) + (129 << 25)]
    b = len(counters)
    pool = torch.tensor([[2147483647, 2147483646]] * b)
    probabilities = torch.zeros(b, 2)
    slots = torch.arange(b, dtype=torch.int32)
    valid = torch.ones(b, dtype=torch.bool)
    draws = torch.zeros(b, dtype=torch.int64)
    _select_and_sample[(b,)](pool, torch.empty_like(pool), probabilities, valid,
                             torch.full((b,), 2, dtype=torch.int32), torch.ones(b), torch.zeros(b, 6), slots,
                             torch.zeros(b, dtype=torch.int64), torch.tensor(counters), draws,
                             2, 1, 2, 2, b, None, None, False)
    expect = []
    for c in counters:
        word = philox4x32_reference(0, c)[0]
        # Triton converts a negative signed 32-bit draw by complementing it.
        if word >= 1 << 31:
            word ^= (1 << 32) - 1
        expect.append(int(word >= 1 << 30))
    assert len(set(expect)) == 2
    assert valid.all() and draws.tolist() == expect
    assert torch.all(probabilities == .5)


if __name__ == "__main__":
    _exercise()
    _scalar_drafts()
