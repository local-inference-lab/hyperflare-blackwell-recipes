# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA parity and auxiliary-stream tests for PreparedDualBf16Projection."""

from __future__ import annotations

import os

import pytest
import torch

from hyperflare_recipes.components.dual_bf16_gemv import (
    PreparedDualBf16Projection,
    dual_bf16_gemv_supported,
)

pytestmark = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)


@pytest.mark.parametrize("rows", [1, 8, 16, 32])
def test_prepared_dual_bf16_projection_parity_and_zero_weight_duplication(rows: int):
    """PreparedDualBf16Projection matches separate FP32 reference GEMMs without duplicating weights."""
    device = torch.device("cuda:0")
    hidden, n_a, n_b = 5120, 512, 512
    torch.manual_seed(rows)
    w_a = (torch.randn((n_a, hidden), dtype=torch.bfloat16, device=device) * 0.05).contiguous()
    w_b = (torch.randn((n_b, hidden), dtype=torch.bfloat16, device=device) * 0.05).contiguous()
    if not dual_bf16_gemv_supported(device, rows, hidden, w_a, w_b, out_a_fp32=True):
        pytest.skip("DualBf16TCGemv not supported on this CUDA device")

    proj = PreparedDualBf16Projection(w_a, w_b, max_rows=rows, out_a_fp32=True)
    assert proj.weight_a.data_ptr() == w_a.data_ptr()
    assert proj.weight_b.data_ptr() == w_b.data_ptr()

    x = (torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    out_a, out_b = proj(x)
    ref_a = x.float() @ w_a.float().T
    ref_b = x.float() @ w_b.float().T
    torch.testing.assert_close(out_a, ref_a, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(out_b, ref_b, rtol=1e-2, atol=2e-2)

    # Auxiliary stream custom-op path produces identical outputs.
    aux = torch.cuda.Stream(device=device)
    sa, sb, sc = proj.allocate_outputs(rows)
    proj.run_into(x, sa, sb, sc, stream_handle=aux.cuda_stream)
    torch.cuda.current_stream(device).wait_stream(aux)
    torch.testing.assert_close(sa, out_a, rtol=0, atol=0)
    torch.testing.assert_close(sb, out_b, rtol=0, atol=0)
