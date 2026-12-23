# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 PTX contract tests for GLM-5.4 loop_gate streaming input loads."""

from __future__ import annotations

import os

import pytest
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

from hyperflare_recipes.components import loop_gate as lg


def test_loop_gate_kernels_sm120_ptx_emit_evict_first_on_streaming_loads():
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    target = GPUTarget("cuda", 120, 32)
    compile_opts = {
        "enable_fp_fusion": False,
        "num_warps": lg._LAUNCH_OPTIONS["num_warps"],
        "num_ctas": lg._LAUNCH_OPTIONS["num_ctas"],
        "num_stages": lg._LAUNCH_OPTIONS["num_stages"],
    }

    beta_compiled = triton_compile(
        ASTSource(
            fn=lg._loop_gate_beta_kernel,
            signature={
                "cycle_input_ptr": "*bf16",
                "weight_ptr": "*bf16",
                "bias_ptr": "*bf16",
                "out_beta_ptr": "*fp32",
                "stride_in_row": "i64",
                "stride_out_row": "i64",
                "hidden_size": "i32",
                "eps": "fp32",
            },
            constexprs={"BLOCK_D": lg._BLOCK_D},
        ),
        target=target,
        options=compile_opts,
    )
    beta_lines = beta_compiled.asm["ptx"].splitlines()
    assert any("evict_first" in line and "ld.global" in line for line in beta_lines)
    assert not any("evict_first" in line and "st.global" in line for line in beta_lines)

    damp_compiled = triton_compile(
        ASTSource(
            fn=lg._loop_damp_residual_kernel,
            signature={
                "cycle_input_ptr": "*bf16",
                "cycle_output_ptr": "*bf16",
                "beta_ptr": "*fp32",
                "out_ptr": "*bf16",
                "stride_in_row": "i64",
                "stride_out_in_row": "i64",
                "stride_beta_row": "i64",
                "stride_dst_row": "i64",
                "hidden_size": "i32",
            },
            constexprs={"BLOCK_D": lg._BLOCK_D},
        ),
        target=target,
        options=compile_opts,
    )
    damp_lines = damp_compiled.asm["ptx"].splitlines()
    assert any("evict_first" in line and "ld.global" in line for line in damp_lines)
    assert not any("evict_first" in line and "st.global" in line for line in damp_lines)
