# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract checks for Triton window staging query defaults, launch config, and SM120 PTX."""

import os

import pytest
import triton.compiler
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from hyperflare_recipes.components.window_staging import (
    CONTRACT,
    Query,
    _stage_config,
    _window_stage_kernel,
)


def test_window_staging_query_output_dtype_defaults_and_encodes():
    default_query = Query(heads=4, dim=128, capacity=2176, window=2048, history_dtype="float8_e4m3fn", first_position=0)
    assert default_query.zero_pad is True
    assert default_query.output_dtype == "float8_e4m3fn"

    bf16_query = Query(
        heads=4, dim=128, capacity=2176, window=2048,
        history_dtype="bfloat16", first_position=0, output_dtype="bfloat16",
    )
    assert bf16_query.zero_pad is True
    assert bf16_query.output_dtype == "bfloat16"
    assert CONTRACT.encode_query(default_query) != CONTRACT.encode_query(bf16_query)

    no_pad_bf16_query = Query(
        heads=4, dim=128, capacity=2176, window=2048,
        history_dtype="bfloat16", first_position=0, zero_pad=False, output_dtype="bfloat16",
    )
    assert CONTRACT.encode_query(bf16_query) != CONTRACT.encode_query(no_pad_bf16_query)


def test_window_staging_launch_config_bounds():
    assert _stage_config(rows=1, heads=4, capacity=2176, dim=128) == (128, 32, 4)
    assert _stage_config(rows=8, heads=4, capacity=2176, dim=128) == (128, 64, 8)
    assert _stage_config(rows=1, heads=3, capacity=65, dim=128) == (128, 32, 4)
    assert _stage_config(rows=2, heads=4, capacity=128, dim=256) == (256, 16, 4)


@pytest.mark.parametrize(
    ("hist_type", "out_type", "hist_is_fp8", "out_is_fp8"),
    [
        ("*fp8e4nv", "*fp8e4nv", True, True),
        ("*bf16", "*fp8e4nv", False, True),
        ("*fp8e4nv", "*bf16", True, False),
        ("*bf16", "*bf16", False, False),
    ],
)
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("zero_pad", [False, True])
def test_window_staging_sm120_ptx_evict_first(hist_type, out_type, hist_is_fp8, out_is_fp8, mixed, zero_pad):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation is unavailable under TRITON_INTERPRET=1")

    signature = {
        "HK": hist_type,
        "HV": hist_type,
        "Key": "*bf16",
        "Value": "*bf16",
        "OK": out_type,
        "OV": out_type,
        "Starts": "*i64",
        "States": "*i64",
        "Offsets": "*i32",
        "Lengths": "*i32",
        "Counts": "*i32",
        "HK_SR": "i64",
        "HK_SP": "i64",
        "HK_SH": "i64",
        "HV_SR": "i64",
        "HV_SP": "i64",
        "HV_SH": "i64",
        "K_ST": "i64",
        "K_SH": "i64",
        "V_ST": "i64",
        "V_SH": "i64",
        "OK_SR": "i64",
        "OK_SP": "i64",
        "OK_SH": "i64",
        "OV_SR": "i64",
        "OV_SP": "i64",
        "OV_SH": "i64",
        "HIST_ROWS": "i32",
        "KEY_ROWS": "i32",
    }
    constexprs = {
        "CAPACITY": 1088,
        "WINDOW": 1024,
        "FIRST_POS": 0,
        "HEADS": 8,
        "DIM": 256,
        "DIM_BLOCK": 256,
        "BLOCK_P": 16,
        "HIST_IS_FP8": hist_is_fp8,
        "ZERO_PAD": zero_pad,
        "OUT_IS_FP8": out_is_fp8,
        "ROWS": 4 if mixed else 1,
        "SHORT_CAPACITY": 1040 if mixed else 0,
    }
    if mixed:
        signature["PromptRow"] = "*i64"
    else:
        constexprs["PromptRow"] = None

    compiled = triton.compiler.compile(
        ASTSource(fn=_window_stage_kernel, signature=signature, constexprs=constexprs),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4},
    )
    ptx = compiled.asm["ptx"]
    assert "L2::evict_first" in ptx
    evict_loads = [line for line in ptx.splitlines() if "ld.global" in line and "evict_first" in line]
    evict_stores = [line for line in ptx.splitlines() if "st.global" in line and "evict_first" in line]
    normal_stores = [line for line in ptx.splitlines() if "st.global" in line and "evict_first" not in line]
    meta_loads = [line for line in ptx.splitlines() if "ld.global" in line and "evict_first" not in line]

    # Data loads (pure history + boundary history + candidate) always stream with evict_first.
    assert len(evict_loads) >= 3, f"expected >=3 evict_first ld.global ops, got {len(evict_loads)}"
    # Scalar per-row metadata loads (Lengths, Starts, Counts, States, Offsets, plus PromptRow when mixed)
    # stay unhinted.
    expected_meta = 6 if mixed else 5
    assert len(meta_loads) == expected_meta, (
        f"expected exactly {expected_meta} unhinted metadata ld.global ops, got {len(meta_loads)}"
    )
    # Live staged OK/OV stores stay write-back so immediately following attention hits L2.
    assert len(normal_stores) >= 2, f"expected >=2 unhinted live OK/OV st.global ops, got {len(normal_stores)}"
    if zero_pad:
        # Dead zero-padding tail store streams with evict_first.
        assert len(evict_stores) >= 1, f"expected >=1 evict_first zero-pad st.global op, got {len(evict_stores)}"
    else:
        assert len(evict_stores) == 0, f"expected 0 evict_first st.global ops when ZERO_PAD=False, got {len(evict_stores)}"
