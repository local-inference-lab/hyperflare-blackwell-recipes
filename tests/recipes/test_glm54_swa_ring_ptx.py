# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 PTX contract tests for GLM-5.4 SWA ring staging and commit kernels."""

from __future__ import annotations

import os

import pytest
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

from hyperflare_recipes.recipes.glm54 import stack as glm54_stack


def test_glm54_swa_ring_kernels_sm120_ptx_eviction_policy():
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    target = GPUTarget("cuda", 120, 32)
    consts = {"RECORD_U64": glm54_stack._RECORD_U64, "BLOCK_U64": glm54_stack._BLOCK_U64}
    opts = dict(glm54_stack._SWA_STAGE_LAUNCH_OPTIONS)

    # _stage_swa_prior_kernel: cold ring load is evict_first; chunk store stays write-back.
    stage_c = triton_compile(
        ASTSource(
            fn=glm54_stack._stage_swa_prior_kernel,
            signature={
                "ring_cache_u64_ptr": "*i64",
                "chunk_cache_u64_ptr": "*i64",
                "positions_ptr": "*i64",
                "query_start_loc_ptr": "*i32",
                "state_slots_ptr": "*i64",
                "memory_capacity_ptr": "*i64",
                "total_tokens": "i32",
                "window_size": "i32",
                "ring_row_stride_u64": "i64",
            },
            constexprs=consts,
        ),
        target=target,
        options=opts,
    )
    stage_lines = stage_c.asm["ptx"].splitlines()
    assert any("evict_first" in line and "ld.global" in line for line in stage_lines)
    assert not any("evict_first" in line and "st.global" in line for line in stage_lines)

    # _commit_swa_ring_kernel: dead chunk load and cold ring store are both evict_first.
    commit_c = triton_compile(
        ASTSource(
            fn=glm54_stack._commit_swa_ring_kernel,
            signature={
                "chunk_cache_u64_ptr": "*i64",
                "ring_cache_u64_ptr": "*i64",
                "positions_ptr": "*i64",
                "query_start_loc_ptr": "*i32",
                "state_slots_ptr": "*i64",
                "memory_capacity_ptr": "*i64",
                "num_seqs": "i32",
                "total_tokens": "i32",
                "window_size": "i32",
                "ring_row_stride_u64": "i64",
            },
            constexprs=consts,
        ),
        target=target,
        options=opts,
    )
    commit_lines = commit_c.asm["ptx"].splitlines()
    assert any("evict_first" in line and "ld.global" in line for line in commit_lines)
    assert any("evict_first" in line and "st.global" in line for line in commit_lines)

    # Speculative records and ring destinations are cold for both commit layouts.
    for kernel, ring_args in (
        (glm54_stack._commit_spec_swa_ring_kernel, {"ring_cache_u64_ptr": "*i64"}),
        (
            glm54_stack._commit_spec_swa_ring_batched_kernel,
            {"ring_base_u64_ptr": "*i64", "ring_layer_offsets_u64_ptr": "*i64"},
        ),
    ):
        signature = {
            "records_u64_ptr": "*i64",
            **ring_args,
            "positions_ptr": "*i64",
            "query_start_loc_ptr": "*i32",
            "state_slots_ptr": "*i64",
            "emitted_counts_ptr": "*i32",
            "memory_capacity_ptr": "*i64",
            "total_tokens": "i32",
            "window_size": "i32",
            "ring_row_stride_u64": "i64",
        }
        spec_c = triton_compile(
            ASTSource(fn=kernel, signature=signature, constexprs=consts), target=target, options=opts
        )
        spec_lines = spec_c.asm["ptx"].splitlines()
        assert any("evict_first" in line and "ld.global" in line for line in spec_lines), kernel.__name__
        assert any("evict_first" in line and "st.global" in line for line in spec_lines), kernel.__name__
