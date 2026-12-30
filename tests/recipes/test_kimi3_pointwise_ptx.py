# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 PTX contract tests for kimi3.pointwise._situ."""

import os

import pytest
import triton.compiler
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from hyperflare_recipes.recipes.kimi3.pointwise import _situ


def test_situ_sm120_ptx_emits_evict_first():
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation is unavailable under TRITON_INTERPRET=1")

    signature = {
        "Source": "*bf16",
        "Output": "*bf16",
        "source_stride": "i32",
        "output_stride": "i32",
    }
    constexprs = {
        "WIDTH": 4096,
        "BLOCK": 1024,
    }
    compiled = triton.compiler.compile(
        ASTSource(fn=_situ, signature=signature, constexprs=constexprs),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4},
    )
    ptx = compiled.asm["ptx"]
    evict_loads = [line for line in ptx.splitlines() if "ld.global" in line and "evict_first" in line]
    evict_stores = [line for line in ptx.splitlines() if "st.global" in line and "evict_first" in line]
    assert len(evict_loads) >= 2, f"expected >=2 evict_first ld.global in _situ PTX, got {len(evict_loads)}"
    assert len(evict_stores) == 0, f"expected Output store to retain default L2 policy, got {len(evict_stores)}"
