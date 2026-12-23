# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, inactive-row guard, and CUDAGraph tests for GLM-5.4 SWA ring staging/commit ops."""

from __future__ import annotations

import os

import pytest
import torch

from hyperflare_recipes.recipes.glm54 import stack as glm54_stack
from tests.components._triton_test_support import assert_cuda_graph_zero_alloc_replay


def _require_cuda() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires assigned CUDA device (FLARE_RUN_CUDA_TESTS=1)")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    return torch.device("cuda:0")


def _make_strided_ring(
    num_slots: int, window: int, rec_bytes: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate a non-contiguous state_pool-like ring view with extra trailing columns per slot."""
    backing = torch.randint(0, 255, (num_slots, window + 4, rec_bytes), dtype=torch.uint8, device=device)
    ring = backing[:, :window, :]
    assert not ring.is_contiguous()
    return backing, ring


def test_glm54_swa_ring_stage_and_commit_cuda_parity_and_inactive_rows():
    device = _require_cuda()
    window = 16
    rec_bytes = glm54_stack.LATENT_RECORD_BYTES
    seqs = 5
    seq_lens = [10, 20, 6, 8, 4]
    total_tokens = sum(seq_lens)
    q_start = torch.tensor([0, 10, 30, 36, 44, 48], dtype=torch.int32, device=device)
    # seq 2 has inactive state_slot=0; seq 3 has OOB state_slot=mem_cap; seq 4 has -1 sentinel.
    mem_cap = torch.tensor([4], dtype=torch.int64, device=device)
    state_slots = torch.tensor([1, 2, 0, 4, -1], dtype=torch.int64, device=device)
    positions = torch.empty((total_tokens,), dtype=torch.int64, device=device)
    for s, e, p0 in [(0, 10, 5), (10, 30, 30), (30, 36, 12), (36, 44, 12), (44, 48, 12)]:
        positions[s:e] = torch.arange(p0, p0 + (e - s), dtype=torch.int64, device=device)

    backing, ring = _make_strided_ring(4, window, rec_bytes, device)
    backing_guard_before = backing[:, window:, :].clone()
    chunk = torch.full((seqs * window + total_tokens, rec_bytes), 0xAB, dtype=torch.uint8, device=device)

    glm54_stack._stage_swa_prior_op(ring, chunk, positions, q_start, state_slots, mem_cap, window)

    # Verify seq 0 staged prior 5 records [0..4] and left [5..15] untouched sentinel 0xAB
    for j in range(5):
        assert torch.equal(chunk[0 * window + j], ring[1, j % window])
    assert torch.all(chunk[5:window] == 0xAB)
    # Verify seq 1 staged prior 16 records [14..29] modulo window
    for j in range(window):
        assert torch.equal(chunk[1 * window + j], ring[2, (30 - window + j) % window])
    # Verify inactive seqs 2, 3, and 4 did not touch chunk
    assert torch.all(chunk[2 * window : 5 * window] == 0xAB)

    # Fill chunk token region with fresh unique payload and commit back into strided ring
    fresh = torch.randint(0, 255, (total_tokens, rec_bytes), dtype=torch.uint8, device=device)
    chunk[seqs * window :] = fresh
    ring_before = ring.clone()
    glm54_stack._commit_swa_ring_op(chunk, ring, positions, q_start, state_slots, mem_cap, window)

    # seq 0 committed all 10 records at positions 5..14
    for i in range(10):
        assert torch.equal(ring[1, (5 + i) % window], fresh[0 + i])
    # seq 1 committed trailing 16 of 20 records at positions 34..49
    for j in range(window):
        local_idx = (20 - window) + j
        assert torch.equal(ring[2, (30 + local_idx) % window], fresh[10 + local_idx])
    # Slot 0, slot 3, and trailing strided backing columns must be untouched
    assert torch.equal(ring[0], ring_before[0])
    assert torch.equal(ring[3], ring_before[3])
    assert torch.equal(backing[:, window:, :], backing_guard_before)

    chunk_ref = chunk.clone()

    def _reset():
        ring.copy_(ring_before)
        chunk.copy_(chunk_ref)

    def _stage_and_commit():
        glm54_stack._stage_swa_prior_op(ring, chunk, positions, q_start, state_slots, mem_cap, window)
        glm54_stack._commit_swa_ring_op(chunk, ring, positions, q_start, state_slots, mem_cap, window)

    assert_cuda_graph_zero_alloc_replay(_stage_and_commit, reset=_reset)


def test_glm54_swa_ring_spec_commit_cuda_parity_and_graph_replay():
    device = _require_cuda()
    window = 16
    rec_bytes = glm54_stack.LATENT_RECORD_BYTES
    seqs = 4
    width = 4
    total_tokens = seqs * width
    q_start = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32, device=device)
    # seq 2 inactive (0); seq 3 inactive (-1)
    state_slots = torch.tensor([1, 2, 0, -1], dtype=torch.int64, device=device)
    emitted = torch.tensor([3, 1, 4, 4], dtype=torch.int32, device=device)
    mem_cap = torch.tensor([4], dtype=torch.int64, device=device)
    positions = torch.tensor(
        [20, 21, 22, 23, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17],
        dtype=torch.int64,
        device=device,
    )

    backing, ring = _make_strided_ring(4, window, rec_bytes, device)
    backing_guard_before = backing[:, window:, :].clone()
    records = torch.randint(0, 255, (total_tokens, rec_bytes), dtype=torch.uint8, device=device)
    ring_ref = ring.clone()

    def _run():
        glm54_stack._commit_spec_swa_ring_op(
            records, ring, positions, q_start, state_slots, emitted, mem_cap, width, window
        )

    # Eager warmup before CUDA graph capture so Triton compiles outside capture.
    _run()
    torch.cuda.synchronize(device)
    ring.copy_(ring_ref)

    assert_cuda_graph_zero_alloc_replay(_run, reset=lambda: ring.copy_(ring_ref))

    # Check exact accepted records updated and rejected/inactive slots + trailing stride preserved
    for col in range(3):
        assert torch.equal(ring[1, (20 + col) % window], records[col])
    assert torch.equal(ring[1, 23 % window], ring_ref[1, 23 % window])
    assert torch.equal(ring[2, 5 % window], records[4])
    for col in range(1, 4):
        assert torch.equal(ring[2, (5 + col) % window], ring_ref[2, (5 + col) % window])
    assert torch.equal(ring[0], ring_ref[0])
    assert torch.equal(ring[3], ring_ref[3])
    assert torch.equal(backing[:, window:, :], backing_guard_before)
