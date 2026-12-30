# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 PTX contract tests for gated_compression._commit."""

import os

import pytest
import triton.compiler
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from hyperflare_recipes.components.gated_compression import _commit


def test_commit_sm120_ptx_emits_evict_first():
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation is unavailable under TRITON_INTERPRET=1")

    signature = {
        "Values": "*bf16",
        "Scores": "*bf16",
        "StateValues": "*bf16",
        "StateScores": "*bf16",
        "Starts": "*i32",
        "Begins": "*i32",
        "Counts": "*i32",
        "StateRows": "*i32",
    }
    constexprs = {
        "SS": 1024 * 1536,
        "TS": 1536,
        "WIDTH": 1536,
        "EXTENT": 1024,
        "BLOCK": 256,
    }
    compiled = triton.compiler.compile(
        ASTSource(fn=_commit, signature=signature, constexprs=constexprs),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4},
    )
    ptx = compiled.asm["ptx"]
    evict_loads = [line for line in ptx.splitlines() if "ld.global" in line and "evict_first" in line]
    evict_stores = [line for line in ptx.splitlines() if "st.global" in line and "evict_first" in line]
    assert len(evict_loads) >= 2, f"expected >=2 evict_first ld.global in _commit PTX, got {len(evict_loads)}"
    assert len(evict_stores) >= 2, f"expected >=2 evict_first st.global in _commit PTX, got {len(evict_stores)}"
