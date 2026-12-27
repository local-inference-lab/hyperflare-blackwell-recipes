# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for SM120 fusion trio (#372/#377/#382) and PreparedWireMxfp8RSAG components."""

from __future__ import annotations

import inspect

import pytest
import torch

from hyperflare_recipes.components import collectives, gated_norm, paged_attention, rms_norm


def test_support_predicates_validate_geometry_and_reject_sm103(monkeypatch) -> None:
    monkeypatch.setattr(rms_norm.sm103, "is_sm103", lambda dev: True)
    assert rms_norm.supports_fused_rmsnorm_mxfp8(torch.device("cuda", 0), k=2048) is False

    monkeypatch.setattr(rms_norm.sm103, "is_sm103", lambda dev: False)
    assert rms_norm.supports_fused_rmsnorm_mxfp8(None, k=2048) is True
    assert rms_norm.supports_fused_rmsnorm_mxfp8(None, k=1536) is True
    assert rms_norm.supports_fused_rmsnorm_mxfp8(None, k=1024) is True
    assert rms_norm.supports_fused_rmsnorm_mxfp8(None, k=32) is False
    assert rms_norm.supports_fused_rmsnorm_mxfp8(None, k=96) is False
    assert rms_norm.supports_fused_rmsnorm_mxfp8(None, k=16384) is False
    assert rms_norm.supports_fused_rmsnorm_mxfp8(None, k=1024, scale_layout="linear", emit_scale_rows=True) is False

    monkeypatch.setattr(gated_norm.sm103, "is_sm103", lambda dev: True)
    assert (
        gated_norm.supports_fused_gated_rmsnorm_nvfp4(
            torch.device("cuda", 0), m=64, num_heads=16, head_dim=128
        )
        is False
    )

    monkeypatch.setattr(gated_norm.sm103, "is_sm103", lambda dev: False)
    assert (
        gated_norm.supports_fused_gated_rmsnorm_nvfp4(
            None, m=64, num_heads=16, head_dim=128, gate_activation="silu"
        )
        is True
    )
    assert (
        gated_norm.supports_fused_gated_rmsnorm_nvfp4(
            None, m=64, num_heads=16, head_dim=128, gate_activation="sigmoid"
        )
        is True
    )
    assert (
        gated_norm.supports_fused_gated_rmsnorm_nvfp4(
            None, m=64, num_heads=16, head_dim=96
        )
        is False
    )

    monkeypatch.setattr(paged_attention.sm103, "is_sm103", lambda dev: True)
    assert (
        paged_attention.supports_fused_rope_fp8_kv_write(
            torch.device("cuda", 0),
            num_q_heads=16,
            num_kv_heads=4,
            head_dim_k=128,
            head_dim_v=128,
            page_size=16,
        )
        is False
    )

    monkeypatch.setattr(paged_attention.sm103, "is_sm103", lambda dev: False)
    assert (
        paged_attention.supports_fused_rope_fp8_kv_write(
            None,
            num_q_heads=16,
            num_kv_heads=4,
            head_dim_k=256,
            head_dim_v=128,
            page_size=16,
            rotary_dim=64,
            rope_style="neox",
            kv_dtype=torch.float8_e4m3fn,
        )
        is True
    )
    assert (
        paged_attention.supports_fused_rope_fp8_kv_write(
            None,
            num_q_heads=16,
            num_kv_heads=4,
            head_dim_k=128,
            head_dim_v=128,
            page_size=16,
            rotary_dim=0,
            kv_dtype=torch.bfloat16,
        )
        is True
    )
    assert (
        paged_attention.supports_fused_rope_fp8_kv_write(
            None,
            num_q_heads=16,
            num_kv_heads=4,
            head_dim_k=96,
            head_dim_v=96,
            page_size=16,
        )
        is False
    )


def test_wire_mxfp8_rsag_default_lossless_bf16_and_validation() -> None:
    sig = inspect.signature(collectives.create_wire_mxfp8_rsag_runtime)
    assert sig.parameters["rs_wire"].default == "bf16"
    assert collectives.supports_wire_mxfp8_rsag(None, torch.zeros((4, 128), dtype=torch.bfloat16)) is False
    with pytest.raises(ValueError, match="WireMxfp8RSAG"):
        collectives.PreparedWireMxfp8RSAG(
            torch.zeros((4, 128), dtype=torch.bfloat16),
            torch.ones((128,), dtype=torch.bfloat16),
            runtime=object(),
            session=None,
            coordinator=None,
            name="bad",
        )


def test_ocr_fixed_k_rmsnorm_mxfp8_duplicates_are_retired() -> None:
    from hyperflare_recipes.recipes.dots_ocr import cute_kernels as dots_ck
    from hyperflare_recipes.recipes.ovis_ocr3 import cute_kernels as ovis_ck

    assert not hasattr(dots_ck, "cute_residual_rmsnorm_mxfp8")
    assert not hasattr(dots_ck, "_ResidualRMSNormMXFP8")
    assert not hasattr(ovis_ck, "cute_residual_rmsnorm_mxfp8_1024")
    assert not hasattr(ovis_ck, "_ResidualRMSNormMXFP8_1024")
