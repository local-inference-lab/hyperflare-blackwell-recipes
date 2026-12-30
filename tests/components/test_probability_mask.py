# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 PTX contract tests for PreparedProbabilityMask."""

import os

import pytest
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

from hyperflare_recipes.components import probability_mask as pm


def test_mask_probabilities_sm120_ptx_emits_evict_first():
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    signature = {
        "Source": "*fp32",
        "Destination": "*fp32",
        "Valid": "*i1",
        "Limits": "*i32",
        "Dummy": "*fp32",
    }
    constexprs = {
        "COLUMNS": 4,
        "VOCAB": 131072,
        "LIMITED": True,
        "LIMIT_OFFSET": 0,
        "BLOCK": pm._MASK_BLOCK,
    }
    compiled = triton_compile(
        ASTSource(fn=pm._mask_probabilities, signature=signature, constexprs=constexprs),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 8},
    )
    ptx = compiled.asm["ptx"]
    assert any(
        "evict_first" in line and "ld.global" in line for line in ptx.splitlines()
    )
