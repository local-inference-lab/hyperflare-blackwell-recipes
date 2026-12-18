# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit and contract tests for stateless 1xD BFP16-Row recurrent state compression."""

import pytest
import torch

from hyperflare_recipes.components.bfp16_recurrent_state import (
    Bfp16RecurrentStateSpec,
    dequantize_bfp16_row,
    quantize_bfp16_row,
    recurrent_bfp16_decode,
    recurrent_bfp16_pack,
    recurrent_bfp16_unpack,
)


def test_bfp16_spec_footprint_staging_and_validation():
    for hv, d in ((16, 64), (32, 128), (64, 256)):
        spec = Bfp16RecurrentStateSpec(value_heads=hv, head_dim=d)
        assert spec.mantissa_shape == (hv, d, d)
        assert spec.scale_shape == (hv, d)
        assert spec.bytes_per_element < 2.1
        assert spec.bytes_per_slot == hv * d * (d * 2 + 4)
        assert spec.staging_slots(4) == 9
        assert spec.staging_shape(4) == (9, hv, d, d)

    with pytest.raises(ValueError, match="value_heads"):
        Bfp16RecurrentStateSpec(value_heads=0, head_dim=128)
    with pytest.raises(ValueError, match="head_dim"):
        Bfp16RecurrentStateSpec(value_heads=16, head_dim=96)
    with pytest.raises(ValueError, match="max_seqs"):
        Bfp16RecurrentStateSpec(value_heads=16, head_dim=128).staging_slots(0)


def test_bfp16_row_quantization_precision_zero_row_and_zero_drift_recurrence():
    # Zero rows must stay zero without NaN or Inf.
    zeros = torch.zeros((4, 128, 128), dtype=torch.float32)
    z_m, z_sc = quantize_bfp16_row(zeros)
    assert z_m.dtype == torch.int16 and z_sc.dtype == torch.float32
    assert torch.all(z_m == 0)
    assert torch.all(dequantize_bfp16_row(z_m, z_sc) == 0.0)

    torch.manual_seed(0)
    hv, d = 8, 128
    s_fp32 = torch.zeros((hv, d, d), dtype=torch.float32)
    s_bfp = torch.zeros((hv, d, d), dtype=torch.float32)
    for _ in range(128):
        k = torch.randn((hv, d))
        k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        v = torch.randn((hv, d)) * 0.5
        alpha = 0.96
        beta = 0.25
        # Reference FP32 delta update
        s_fp32 = s_fp32 * alpha
        s_fp32 = s_fp32 + (beta * (v - (s_fp32 * k.unsqueeze(1)).sum(-1))).unsqueeze(-1) * k.unsqueeze(1)
        # BFP16-Row quantized update (pack/unpack every step)
        s_bfp = s_bfp * alpha
        s_bfp = s_bfp + (beta * (v - (s_bfp * k.unsqueeze(1)).sum(-1))).unsqueeze(-1) * k.unsqueeze(1)
        m, sc = quantize_bfp16_row(s_bfp)
        s_bfp = dequantize_bfp16_row(m, sc)

    cos = torch.nn.functional.cosine_similarity(s_fp32.reshape(-1), s_bfp.reshape(-1), dim=0).item()
    rel_err = (s_fp32 - s_bfp).norm().item() / s_fp32.norm().item()
    assert cos > 0.999999, f"expected near-exact cosine similarity, got {cos}"
    assert rel_err < 1e-4, f"expected <1e-4 relative drift over 128 steps, got {rel_err}"


def test_bfp16_gpu_entrypoints_reject_invalid_contracts_on_cpu():
    mantissa = torch.zeros((4, 4, 64, 64), dtype=torch.int16)
    scales = torch.ones((4, 4, 64), dtype=torch.float32)
    staging = torch.zeros((5, 4, 64, 64), dtype=torch.float32)
    idx = torch.zeros((2,), dtype=torch.int64)
    num_seqs = torch.tensor([1], dtype=torch.int32)

    with pytest.raises(ValueError, match="CUDA"):
        recurrent_bfp16_unpack(mantissa, scales, staging, idx, idx, idx, idx, idx, idx, num_seqs)
    with pytest.raises(ValueError, match="CUDA"):
        recurrent_bfp16_pack(staging, mantissa, scales, idx, idx, num_seqs)
    with pytest.raises(ValueError, match="CUDA"):
        recurrent_bfp16_decode(
            torch.zeros((2, 8 * 64), dtype=torch.bfloat16),
            torch.zeros((2, 4), dtype=torch.bfloat16),
            torch.zeros((2, 4), dtype=torch.bfloat16),
            torch.zeros((2, 4, 64), dtype=torch.bfloat16),
            torch.zeros((4,), dtype=torch.float32),
            torch.zeros((4,), dtype=torch.float32),
            torch.ones((64,), dtype=torch.bfloat16),
            mantissa,
            scales,
            torch.tensor([0, 2, 2], dtype=torch.int32),
            torch.tensor([1, 1], dtype=torch.int32),
            torch.ones((2, 2), dtype=torch.int32),
            num_seqs,
            eps=1e-6,
            scale=0.125,
            key_heads=2,
            value_heads=4,
        )
