# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 PTX contract tests for ergo_qk_norm_rope streaming input loads."""

import os

import pytest
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

from hyperflare_recipes.components import ergo_qk_norm_rope as eq


def test_ergo_qk_norm_rope_kernels_sm120_ptx_emit_evict_first():
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    target = GPUTarget("cuda", 120, 32)
    specs = [
        (
            eq._ergo_qk_norm_rope_kernel,
            {
                "qkv_ptr": "*bf16", "qkv_stride": "i64", "positions_ptr": "*i64",
                "q_weight_ptr": "*fp32", "k_weight_ptr": "*fp32",
                "cos_sin_ptr": "*fp32", "cos_sin_stride": "i64",
                "q_out_ptr": "*bf16", "q_out_stride": "i64",
                "k_out_ptr": "*bf16", "k_out_stride": "i64",
                "v_out_ptr": "*bf16", "v_out_stride": "i64", "num_tokens": "i32",
            },
            {"eps": 1e-6, "NUM_Q_HEADS": 32, "NUM_KV_HEADS": 4, "HEAD_DIM": 128,
             "APPLY_ROPE": True, "USE_INV_FREQ": False, "BLOCK_T": 4},
        ),
        (
            eq._ergo_qk_norm_rope_scatter_kernel,
            {
                "qkv_ptr": "*bf16", "qkv_stride": "i64", "positions_ptr": "*i64",
                "q_weight_ptr": "*fp32", "k_weight_ptr": "*fp32",
                "cos_sin_ptr": "*fp32", "cos_sin_stride": "i64",
                "q_out_ptr": "*bf16", "q_out_stride": "i64",
                "k_cache_ptr": "*bf16", "k_cache_s0": "i64", "k_cache_s1": "i64", "k_cache_s2": "i64",
                "v_cache_ptr": "*bf16", "v_cache_s0": "i64", "v_cache_s1": "i64", "v_cache_s2": "i64",
                "cache_slots_ptr": "*i64", "cache_capacity": "i64", "num_tokens": "i32",
            },
            {"eps": 1e-6, "NUM_Q_HEADS": 32, "NUM_KV_HEADS": 4, "HEAD_DIM": 128,
             "APPLY_ROPE": True, "USE_INV_FREQ": False, "CACHE_PAGE_SIZE": 64, "BLOCK_T": 4},
        ),
        (
            eq._ergo_qk_norm_rope_scatter_out_kernel,
            {
                "qkv_ptr": "*bf16", "qkv_stride": "i64", "positions_ptr": "*i64",
                "q_weight_ptr": "*fp32", "k_weight_ptr": "*fp32",
                "cos_sin_ptr": "*fp32", "cos_sin_stride": "i64",
                "q_out_ptr": "*bf16", "q_out_stride": "i64",
                "k_out_ptr": "*bf16", "k_out_stride": "i64",
                "v_out_ptr": "*bf16", "v_out_stride": "i64",
                "k_cache_ptr": "*bf16", "k_cache_s0": "i64", "k_cache_s1": "i64", "k_cache_s2": "i64",
                "v_cache_ptr": "*bf16", "v_cache_s0": "i64", "v_cache_s1": "i64", "v_cache_s2": "i64",
                "cache_slots_ptr": "*i64", "cache_capacity": "i64", "num_tokens": "i32",
            },
            {"eps": 1e-6, "NUM_Q_HEADS": 32, "NUM_KV_HEADS": 4, "HEAD_DIM": 128,
             "APPLY_ROPE": True, "USE_INV_FREQ": False, "CACHE_PAGE_SIZE": 64,
             "WRITE_K_OUT": True, "WRITE_V_OUT": True, "BLOCK_T": 4},
        ),
        (
            eq._dspark_qk_norm_neox_rope_kernel,
            {
                "qkv_ptr": "*bf16", "qkv_stride": "i64", "positions_ptr": "*i64",
                "q_weight_ptr": "*fp32", "k_weight_ptr": "*fp32", "inv_freq_ptr": "*fp64",
                "q_out_ptr": "*bf16", "q_out_stride": "i64",
                "k_out_ptr": "*bf16", "k_out_stride": "i64",
                "v_out_ptr": "*bf16", "v_out_stride": "i64", "num_tokens": "i32",
            },
            {"eps": 1e-6, "NUM_Q_HEADS": 32, "NUM_KV_HEADS": 4, "HEAD_DIM": 128, "BLOCK_T": 4},
        ),
        (
            eq._dspark_context_kv_norm_rope_write_5l_kernel,
            {
                "kv_ptr": "*bf16", "kv_tok_stride": "i64", "kv_layer_stride": "i64",
                "key_norms_ptr": "*fp32", "key_norms_stride": "i64", "inv_freq_ptr": "*fp64",
                "positions_ptr": "*i64", "slots_ptr": "*i64",
                "k0_ptr": "*bf16", "v0_ptr": "*bf16", "k1_ptr": "*bf16", "v1_ptr": "*bf16",
                "k2_ptr": "*bf16", "v2_ptr": "*bf16", "k3_ptr": "*bf16", "v3_ptr": "*bf16",
                "k4_ptr": "*bf16", "v4_ptr": "*bf16",
                "cache_slot_stride": "i64", "cache_capacity": "i64", "num_tokens": "i32",
            },
            {"eps": 1e-6, "NUM_KV_HEADS": 4, "HEAD_DIM": 128, "BLOCK_T": 4},
        ),
    ]
    for fn, sig, consts in specs:
        compiled = triton_compile(
            ASTSource(fn=fn, signature=sig, constexprs=consts),
            target=target,
            options={"num_warps": 4},
        )
        ptx = compiled.asm["ptx"]
        assert any("evict_first" in line and "ld.global" in line for line in ptx.splitlines()), fn.__name__
