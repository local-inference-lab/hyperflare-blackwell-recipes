# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Replay packed ENCODE graphs across capacity changes with poisoned output storage."""

import os

import pytest
import torch

from hyperflare_recipes.recipes.qwen3_embedding_8b.bootstrap import PreparationConfig, capture
from hyperflare_recipes.recipes.qwen3_embedding_8b.kernels import swiglu_
from hyperflare_recipes.recipes.qwen3_embedding_8b.recipe import CONTEXT, INTERMEDIATE


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires CUDA")
def test_swiglu_reuses_gate_columns():
    packed = torch.randn(32, 2 * INTERMEDIATE, device="cuda", dtype=torch.bfloat16)
    gate, up = packed.clone().chunk(2, dim=1)
    expected = torch.nn.functional.silu(gate.float()).bfloat16() * up
    result = swiglu_(packed)
    assert result.data_ptr() == packed.data_ptr()
    assert result.stride() == packed.stride()
    assert torch.equal(packed[:, INTERMEDIATE:], up)
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=0.016)


@torch.no_grad()
def test_replay_preserves_frame_and_storage():
    snapshot = os.environ.get("FLARE_QWEN3_EMBEDDING_8B_SNAPSHOT")
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not snapshot:
        pytest.skip("requires CUDA and the Qwen3-Embedding-8B checkpoint")

    with capture(snapshot, PreparationConfig()) as prepared:
        buf = prepared.buffers
        expected = None
        for sequence, capacity in enumerate((32, CONTEXT, 64, 4096, 32), 1):
            frame = sequence % 2
            buf["frame_index"].fill_(frame)
            buf["submission_sequence"].fill_(sequence)
            buf["row_generations"].fill_(sequence)
            buf["query_lengths"][0] = 3
            buf["positions"][:3].copy_(torch.tensor([0, 1, 2]))
            buf["token_ids"].fill_(sequence)
            buf["token_ids"][:3].copy_(torch.tensor([123, 456, 151643]))
            buf["embeddings"].fill_(float("nan"))
            buf["completion_records"][frame].fill_(-99)
            other = buf["completion_records"][1 - frame].cpu()
            before = torch.cuda.memory_allocated()
            prepared.graphs[f"encode_{capacity}"].replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == before
            records = buf["completion_records"].cpu()
            assert torch.equal(records[1 - frame], other)
            assert records[frame, 0, :3].tolist() == [sequence, sequence, 3]
            assert records[frame, 0, 5] == 2
            assert (records[frame, 1:, :3] == 0).all()
            assert (records[frame, 1:, 5] == 0).all()
            row = buf["embeddings"][0].cpu()
            torch.testing.assert_close(row.norm(), torch.tensor(1.), rtol=0, atol=1e-5)
            if expected is None:
                expected = row
            else:
                assert torch.dot(row, expected) >= 0.999
