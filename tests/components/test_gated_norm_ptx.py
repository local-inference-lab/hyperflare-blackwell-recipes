# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 PTX contract tests for gated_norm streaming input loads."""

import os

import pytest
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

from hyperflare_recipes.components import gated_norm as gn


def test_gated_norm_kernels_sm120_ptx_emit_evict_first():
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    target = GPUTarget("cuda", 120, 32)
    common_const = {
        "EPS": 1e-6, "HEADS": 32, "DIM": 128, "HEAD_BLOCK": 2,
        "ROUND_NORMALIZED": False, "BF16_WEIGHT": True,
        "SILU_GATE": True, "NORM_BEFORE_GATE": True, "WEIGHT_PER_HEAD": False,
    }
    c_bf16 = triton_compile(
        ASTSource(
            fn=gn._gated_rms_norm,
            signature={
                "Hidden": "*bf16", "Gate": "*bf16", "Weight": "*bf16",
                "Output": "*bf16", "Live": "*i32", "gate_row_stride": "i64",
            },
            constexprs=common_const,
        ),
        target=target,
        options={"num_warps": 4},
    )
    assert any("evict_first" in line and "ld.global" in line for line in c_bf16.asm["ptx"].splitlines())

    c_mx = triton_compile(
        ASTSource(
            fn=gn._gated_rms_norm_mxfp8,
            signature={
                "Hidden": "*bf16", "Gate": "*bf16", "Weight": "*bf16",
                "Output": "*bf16", "Live": "*i32", "gate_row_stride": "i64",
                "Values": "*fp8e4nv", "ScaleRows": "*u8", "ScaleMma": "*u8",
            },
            constexprs={**common_const, "ROWS": 2048},
        ),
        target=target,
        options={"num_warps": 4},
    )
    assert any("evict_first" in line and "ld.global" in line for line in c_mx.asm["ptx"].splitlines())
