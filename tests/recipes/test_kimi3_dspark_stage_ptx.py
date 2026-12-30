# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 PTX contract tests for kimi3.dspark._draft_stage_kv_windows."""

import os

import pytest
import triton.compiler
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from hyperflare_recipes.recipes.kimi3.dspark import _draft_stage_kv_windows


@pytest.mark.parametrize("kv_heads", [1, 2])
@pytest.mark.parametrize("padded_head_dim", [64, 128])
def test_draft_stage_kv_windows_sm120_ptx_evict_first(kv_heads, padded_head_dim):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation is unavailable under TRITON_INTERPRET=1")

    pos_block = 16
    head_dim = 64
    signature = {
        "KeyHist": "*bf16",
        "ValHist": "*bf16",
        "CurKey": "*bf16",
        "QKV": "*bf16",
        "Starts": "*i64",
        "Lengths": "*i32",
        "StateRows": "*i64",
        "QStartLoc": "*i32",
        "StagedK": "*bf16",
        "StagedV": "*bf16",
        "LengthsOut": "*i32",
        "kh_row_stride": "i64",
        "kh_pos_stride": "i64",
        "kh_head_stride": "i64",
        "vh_row_stride": "i64",
        "vh_pos_stride": "i64",
        "vh_head_stride": "i64",
        "cur_k_stride": "i64",
        "qkv_stride": "i64",
        "qkv_v_offset": "i32",
    }
    constexprs = {
        "TOKENS": 128,
        "WINDOW": 2048,
        "CAPACITY": 2176,
        "KV_HEADS": kv_heads,
        "HEAD_DIM": head_dim,
        "PADDED_HEAD_DIM": padded_head_dim,
        "POS_BLOCK": pos_block,
    }
    compiled = triton.compiler.compile(
        ASTSource(fn=_draft_stage_kv_windows, signature=signature, constexprs=constexprs),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 2},
    )
    assert compiled.metadata.shared == 0

    ptx = compiled.asm["ptx"]
    assert "L2::evict_first" in ptx

    evict_loads = [line for line in ptx.splitlines() if "ld.global" in line and "evict_first" in line]
    normal_loads = [line for line in ptx.splitlines() if "ld.global" in line and "evict_first" not in line]
    evict_stores = [line for line in ptx.splitlines() if "st.global" in line and "evict_first" in line]
    normal_stores = [line for line in ptx.splitlines() if "st.global" in line and "evict_first" not in line]

    iters = pos_block * kv_heads
    cols_per_kv = 2 if padded_head_dim > head_dim else 1

    # History (KeyHist, ValHist) and current-block (CurKey, QKV) reads stream with evict_first.
    assert len(evict_loads) == 4 * iters, f"expected {4 * iters} evict_first ld.global ops, got {len(evict_loads)}"
    # Per-request metadata (Starts, Lengths, StateRows, QStartLoc) stays normal-cached.
    assert len(normal_loads) == 4, f"expected 4 normal-cached metadata ld.global ops, got {len(normal_loads)}"
    # Dead zero-pad tail stores stream with evict_first.
    assert len(evict_stores) == 2 * cols_per_kv * iters, (
        f"expected {2 * cols_per_kv * iters} evict_first dead-tail st.global ops, got {len(evict_stores)}"
    )
    # LengthsOut plus live StagedK/StagedV stores stay write-back for the immediate attention consumer.
    assert len(normal_stores) == 1 + 2 * cols_per_kv * iters, (
        f"expected {1 + 2 * cols_per_kv * iters} write-back live st.global ops, got {len(normal_stores)}"
    )
