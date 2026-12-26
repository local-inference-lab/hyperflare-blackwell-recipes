# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 single-token route placement and inactive expert outputs."""

import os
from pathlib import Path
import subprocess
import sys


def test_single_token_routes_preserve_weight_order_and_skip_inactive_tiles():
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve())], check=True,
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
    )


if __name__ == "__main__":
    import torch

    from hyperflare_recipes.components.bf16_experts import _moe_bf16_stage2_kernel
    from hyperflare_recipes.recipes.gemma4.moe import BLOCK_M, _expert_scratch, _single_token_pairs

    top_k, width = 8, 16
    layout = {key: ((top_k, width), torch.bfloat16) for key in ("intermediate", "routed_out")}
    pairs = _single_token_pairs(top_k, "cpu")
    compiled = torch.compile(_expert_scratch, backend="eager", fullgraph=True)
    source = torch.arange(width, dtype=torch.bfloat16)[None]
    # Powers of two keep the weighted products exact under the interpreter's
    # truncating BF16 conversion as well as round-to-nearest on the device.
    weights = torch.exp2(-torch.arange(1, top_k + 1, dtype=torch.float32))[None]
    indices = torch.tensor([[127, 2, 5, 90, 8, 0, 44, 13]])
    # The CPU interpreter uses NumPy for dot products. Exact integer products
    # isolate the route mapping from matrix-multiply precision.
    intermediate = torch.eye(width)[:top_k].contiguous()
    down = torch.arange(1, 129, dtype=torch.float32)[:, None, None] * torch.eye(width)
    for live in (1, 0, 1):
        count = torch.tensor([live], dtype=torch.int32)
        for bind in (_expert_scratch, compiled):
            scratch = bind(layout, source, indices, weights, count)
            _moe_bf16_stage2_kernel[(top_k, 1)](
                intermediate, down, scratch["top_k_weights"], pairs,
                scratch["tile_expert_ids"], scratch["routed_out"],
                width, width, BLOCK_M, width, width,
            )
            expected = intermediate * ((indices[0] + 1) * weights[0] * live)[:, None]
            torch.testing.assert_close(scratch["routed_out"], expected.bfloat16(), rtol=0, atol=0)
        indices = indices.roll(1, dims=1)
