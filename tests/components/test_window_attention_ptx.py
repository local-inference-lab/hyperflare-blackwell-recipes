# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 PTX contract tests for window_attention._commit_circular_kv."""

import os

import pytest
import triton.compiler
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from hyperflare_recipes.components.window_attention import _commit_circular_kv


@pytest.mark.parametrize(("hist_type", "clamp_fp8"), [("*bf16", False), ("*fp8e4nv", True)])
def test_commit_circular_kv_sm120_ptx_emits_evict_first(hist_type, clamp_fp8):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation is unavailable under TRITON_INTERPRET=1")

    signature = {
        "Keys": "*bf16",
        "Values": "*bf16",
        "HistoryKeys": hist_type,
        "HistoryValues": hist_type,
        "Starts": "*i32",
        "Begins": "*i32",
        "Counts": "*i32",
        "StateRows": "*i32",
    }
    constexprs = {
        "HKS": 1024 * 2048,
        "HVS": 1024 * 2048,
        "KS": 2048,
        "VS": 2048,
        "WIDTH": 2048,
        "WINDOW": 1024,
        "CLAMP_FP8": clamp_fp8,
        "BLOCK": 256,
    }
    compiled = triton.compiler.compile(
        ASTSource(fn=_commit_circular_kv, signature=signature, constexprs=constexprs),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4},
    )
    ptx = compiled.asm["ptx"]
    evict_loads = [line for line in ptx.splitlines() if "ld.global" in line and "evict_first" in line]
    evict_stores = [line for line in ptx.splitlines() if "st.global" in line and "evict_first" in line]
    assert len(evict_loads) >= 2, f"expected >=2 evict_first ld.global in PTX, got {len(evict_loads)}"
    assert len(evict_stores) >= 2, f"expected >=2 evict_first st.global in PTX, got {len(evict_stores)}"
