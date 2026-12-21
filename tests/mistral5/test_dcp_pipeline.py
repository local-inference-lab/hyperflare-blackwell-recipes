# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for Mistral 5 DCP score-only merge and 2-stream pipeline teardown."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import side_streams
from hyperflare_recipes.recipes.mistral5.attention import (
    DCP_COMM_STREAM_PURPOSE,
    DSAIndexerScratch,
    PreparedSparseMQA,
    SparseMQAScratch,
)
from hyperflare_recipes.recipes.mistral5.config import DSAConfig
from hyperflare_recipes.recipes.mistral5.decoder import PreparedMistral5Decoder


def _mini_mqa_config() -> SimpleNamespace:
    return SimpleNamespace(
        dim=256,
        n_heads=16,
        n_kv_heads=1,
        head_dim=256,
        dsa=DSAConfig(
            topk=2048,
            n_heads=4,
            head_dim=128,
            rope_head_dim=0,
            match_nope=True,
            ssmax_scaling=False,
            norm_eps=1e-5,
            sharing="none",
            fp8_indexer=True,
            fp8_kv_cache=True,
        ),
    )


def test_dcp_double_buffered_scratch_cpu() -> None:
    """DCP scratch allocates double-buffered score-only indexer buffers and query slices with clean .rows() views."""
    cfg = _mini_mqa_config()
    idx_scratch = DSAIndexerScratch.allocate(512, cfg.dim, cfg.dsa, "cpu", context_world=2)
    assert idx_scratch.packed_scores is not None
    assert idx_scratch.packed_scores.shape == (2, 256, cfg.dsa.topk)
    assert idx_scratch.packed_scores.dtype == torch.float32
    assert idx_scratch.gathered_scores is not None
    assert idx_scratch.gathered_scores.shape == (2, 256, 2 * cfg.dsa.topk)
    assert idx_scratch.gathered_scores.dtype == torch.float32
    assert idx_scratch.merge_gate is not None
    assert idx_scratch.merge_gate.shape == (1,)
    assert idx_scratch.merge_gate.dtype == torch.int32

    idx_sub = idx_scratch.rows(64)
    assert idx_sub.packed_scores is not None and idx_sub.packed_scores.shape == (2, 64, cfg.dsa.topk)
    assert idx_sub.gathered_scores is not None and idx_sub.gathered_scores.shape == (2, 64, 2 * cfg.dsa.topk)
    assert idx_sub.merge_gate is idx_scratch.merge_gate

    mqa_scratch = SparseMQAScratch.allocate(512, cfg, "cpu", world_size=2, context_parallel=True)
    assert mqa_scratch.query_slice is not None
    assert mqa_scratch.query_slice.shape == (2, 256, cfg.n_heads // 2, cfg.head_dim)
    assert mqa_scratch.gathered_query is not None
    assert mqa_scratch.gathered_query.shape == (2, 256, cfg.n_heads, cfg.head_dim)
    assert mqa_scratch.partial_attn_out is not None
    assert mqa_scratch.partial_attn_out.shape == (2, 256, cfg.n_heads, cfg.head_dim)
    assert mqa_scratch.partial_lse is not None
    assert mqa_scratch.partial_lse.shape == (2, 256, cfg.n_heads)

    mqa_sub = mqa_scratch.rows(128)
    assert mqa_sub.query_slice is not None and mqa_sub.query_slice.shape == (2, 128, cfg.n_heads // 2, cfg.head_dim)
    assert mqa_sub.query_slice[0].is_contiguous() and mqa_sub.query_slice[1].is_contiguous()
    assert mqa_sub.gathered_query is not None and mqa_sub.gathered_query.shape == (2, 128, cfg.n_heads, cfg.head_dim)


def test_dcp_pipeline_close_releases_side_stream_tasks_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """PreparedMistral5Decoder.close() closes PreparedSparseMQA DCP comm tasks and clears side_streams._TASKS."""
    monkeypatch.setattr(
        side_streams,
        "side_stream",
        lambda device, purpose, *, low_priority=False, high_priority=False: SimpleNamespace(cuda_stream=99),
    )

    t_in = side_streams.register(lambda _i, _o: None, DCP_COMM_STREAM_PURPOSE, "cpu", high_priority=True)
    t_out = side_streams.register(lambda _i, _o: None, DCP_COMM_STREAM_PURPOSE, "cpu", high_priority=True)
    assert t_in.handle in side_streams._TASKS and t_out.handle in side_streams._TASKS

    mixer = PreparedSparseMQA.__new__(PreparedSparseMQA)
    mixer._dcp_pipeline_tasks = ((t_in, t_out),)
    mixer._dcp_pipelined = True

    decoder = PreparedMistral5Decoder.__new__(PreparedMistral5Decoder)
    decoder.blocks = (SimpleNamespace(routed_task=None, mixer=mixer),)

    decoder.close()
    assert t_in.handle not in side_streams._TASKS
    assert t_out.handle not in side_streams._TASKS
    assert mixer._dcp_pipeline_tasks == ()
    assert mixer._dcp_pipelined is False
    # Second close is idempotent.
    decoder.close()
