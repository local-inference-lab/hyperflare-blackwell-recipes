# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for batched BF16-to-NVFP4 expert staging."""

import torch

from hyperflare_recipes.components.weights import (
    _BF16_NVFP4_MAX_BATCH_EXPERTS,
    _BF16_NVFP4_STAGE_BUDGET_BYTES,
    _bf16_batch_amax,
    _bf16_nvfp4_stage_batch_size,
)


def test_bf16_nvfp4_stage_batch_size_respects_budget_and_caps():
    assert _bf16_nvfp4_stage_batch_size(0, 4096, 256, 256) == 0
    assert _bf16_nvfp4_stage_batch_size(4, 256, 512, 512) == 4
    # Small experts hit the max_batch cap of 16.
    assert _bf16_nvfp4_stage_batch_size(128, 4096, 256, 256) == _BF16_NVFP4_MAX_BATCH_EXPERTS
    # Aligned local == padded omits down_stage (3 * padded cols -> 12 MiB/expert -> 10 experts <= 128 MiB).
    b_aligned = _bf16_nvfp4_stage_batch_size(128, 4096, 512, 512)
    assert b_aligned == 10
    assert b_aligned * (2 * 4096 * 3 * 512) <= _BF16_NVFP4_STAGE_BUDGET_BYTES
    # Unaligned local < padded accounts for down_stage (3 * padded + local cols).
    b_unaligned = _bf16_nvfp4_stage_batch_size(128, 4096, 480, 512)
    assert b_unaligned < b_aligned
    assert b_unaligned * (2 * 4096 * (3 * 512 + 480)) <= _BF16_NVFP4_STAGE_BUDGET_BYTES
    # Large single expert clamps cleanly to 1.
    assert _bf16_nvfp4_stage_batch_size(256, 6144, 2048, 2048) == 1
    assert _bf16_nvfp4_stage_batch_size(256, 8192, 4096, 4096) == 1


def test_bf16_batch_amax_matches_abs_amax_including_nonfinite_cpu():
    batch = torch.tensor(
        [
            [[0.0, 0.0], [0.0, 0.0]],
            [[-3.5, 1.25], [2.0, -0.5]],
            [[0.5, 4.0], [-1.0, 2.0]],
            [[1.0, float("inf")], [-2.0, 0.0]],
            [[1.0, float("-inf")], [-2.0, 0.0]],
            [[1.0, float("nan")], [-2.0, 0.0]],
        ],
        dtype=torch.bfloat16,
    )
    got = _bf16_batch_amax(batch)
    ref = batch.abs().amax(dim=(1, 2)).float()
    assert got.dtype == torch.float32 and got.shape == (6,)
    assert torch.equal(got[:5], ref[:5])
    assert torch.isnan(got[5]) and torch.isnan(ref[5])
