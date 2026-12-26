# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0


"""Replay packed single-rank block verification with both target head layouts."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound
from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
from tests.components.test_packed_speculation_cuda import (
    _DeterministicDecoder,
    _configure_parallel_owner,
    _fixture,
    pytestmark as pytestmark,
)


def _compact_decoder_factory(weights, tables, scratch, metadata, pool, *, compact_logits, **kwargs):
    assert compact_logits
    rows = metadata.token_ids.numel()
    packed = SimpleNamespace(hidden=scratch.hidden[:rows], logits=scratch.logits[:rows])
    decoder = _DeterministicDecoder(packed, metadata)
    decoder.compact_logits = True
    return decoder


@pytest.mark.parametrize("compact", [False, True])
@torch.no_grad()
def test_packed_block_replay_commits_bonus_correction_and_pending_only(compact):
    from unittest.mock import patch

    f = _fixture(3)
    _configure_parallel_owner(f)
    o = f.owner
    o.inputs.live_rows.fill_(3)
    f.prefix_limits.copy_(torch.tensor([1, 3, 4, 4], dtype=torch.int32, device="cuda"))
    if compact:
        o.forwards.decoder = _compact_decoder_factory
    target = PreparedParallelDraftRound(
        o, 4, 4, "test.block", generate_proposals=False,
        target_token_capacity=8, block_verification=True,
    )
    # Lane 0 gets only a target draw. Lane 1 replaces its second guess
    # at packed row 2 or logical row 5. Lane 2 takes the full bonus.
    assert target.use_compact_target_logits is compact
    logits = target.decoder.logits
    if compact:
        columns = torch.tensor([5, 5, 9, 7, 5, 6, 7, 8], device="cuda")
        logits.fill_(-torch.inf).scatter_(1, columns[:, None], 8.)
    else:
        logits[5].fill_(-torch.inf)
        logits[5, 9] = 8.
    target.prepare()
    with patch("hyperflare_recipes.components.packed_speculation.PreparedDraftConfidence",
               return_value=f.confidence):
        operation = PreparedPackedSpeculativeRound(
            f.source, target, f.prefix_limits, f.confidence_output, name="test.packed.block",
        )

    saved = [(tensor, tensor.clone()) for tensor in (
        *[v for v in vars(f.state).values() if isinstance(v, torch.Tensor)],
        *vars(f.rng).values(), o.offset, o.generation, o.pool.last_hidden,
    )]
    operation()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, acceptance, committed = operation()
    try:
        for tensor, initial in saved:
            tensor.copy_(initial)
        graph.replay()
        assert o.inputs.query_lengths.tolist() == [1, 3, 4, 0]
        assert acceptance.offered_drafts.tolist() == [0, 2, 3, 0]
        assert acceptance.accepted_drafts.tolist() == [0, 1, 3, 0]
        assert committed.emitted_count.tolist() == [1, 2, 4, 0]
        assert committed.emitted_ids[2].tolist() == [5, 6, 7, 8]
        assert committed.emitted_ids[1, :2].tolist() == [5, 9]
        # The input lanes refer to slots 3, 0, 2, 1, in that order.
        assert f.state.pending_token.tolist() == [9, 4, 8, 5]
        assert f.state.consumed_tokens.tolist() == [12, 10, 14, 11]
        assert o.offset.tolist() == [20, 12, 28, 32]
        assert f.rng.target_offset.tolist() == [124, 88, 8, 56]
    finally:
        graph.reset()
