# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 PTX contract tests for head_norm_rope streaming input loads."""

import os

import pytest
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

from hyperflare_recipes.components import head_norm_rope as hnr


def test_head_norm_rope_kernels_sm120_ptx_emit_evict_first():
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    target = GPUTarget("cuda", 120, 32)
    specs = [
        (
            hnr._norm_rope,
            {"source": "*bf16", "weight": "*bf16", "cosine": "*bf16", "sine": "*bf16", "output": "*bf16"},
            {"ROWS": 1024, "HEADS": 16, "WIDTH": 256, "TOKEN_STRIDE": 4096, "HEAD_STRIDE": 256,
             "ROTARY": 64, "COS_STRIDE": 64, "SIN_STRIDE": 64, "EPS": 1e-6, "BLOCK_ROWS": 4},
            4,
        ),
        (
            hnr._qk_head_norm_mrope,
            {
                "QKV": "*bf16", "QW": "*bf16", "KW": "*bf16", "POSITIONS": "*i64",
                "ROPE_COS": "*bf16", "ROPE_SIN": "*bf16", "Q_OUT": "*bf16", "K_OUT": "*bf16",
                "QKV_ROW_STRIDE": "i64", "POS_ROW_STRIDE": "i64", "COS_ROW_STRIDE": "i64",
                "SIN_ROW_STRIDE": "i64", "ROPE_CAPACITY": "i64",
            },
            {"Q_HEADS": 16, "KV_HEADS": 2, "HEAD_DIM": 256, "ROTARY_DIM": 64,
             "MROPE_SECTION_0": 11, "MROPE_SECTION_1": 11, "EPS": 1e-6, "ZERO_CENTERED": True},
            4,
        ),
        (
            hnr._k_head_norm_mrope,
            {
                "KV": "*bf16", "KW": "*bf16", "POSITIONS": "*i64",
                "ROPE_COS": "*bf16", "ROPE_SIN": "*bf16", "K_OUT": "*bf16",
                "KV_ROW_STRIDE": "i64", "POS_ROW_STRIDE": "i64", "COS_ROW_STRIDE": "i64",
                "SIN_ROW_STRIDE": "i64", "ROPE_CAPACITY": "i64",
            },
            {"KV_HEADS": 2, "HEAD_DIM": 256, "ROTARY_DIM": 64,
             "MROPE_SECTION_0": 11, "MROPE_SECTION_1": 11, "EPS": 1e-6, "ZERO_CENTERED": True},
            4,
        ),
        (
            hnr._qk_head_norm_mrope_kv_write,
            {
                "QKV": "*bf16", "QW": "*bf16", "KW": "*bf16", "POSITIONS": "*i64",
                "ROPE_COS": "*bf16", "ROPE_SIN": "*bf16", "SLOTS": "*i64",
                "Q_OUT": "*bf16", "K_CACHE": "*bf16", "V_CACHE": "*bf16",
                "K_SCALE": "*fp32", "V_SCALE": "*fp32",
                "QKV_ROW_STRIDE": "i64", "POS_ROW_STRIDE": "i64", "COS_ROW_STRIDE": "i64", "SIN_ROW_STRIDE": "i64",
                "CACHE_PAGE_STRIDE": "i64", "CACHE_TOK_STRIDE": "i64", "CACHE_HEAD_STRIDE": "i64",
                "V_CACHE_PAGE_STRIDE": "i64", "V_CACHE_TOK_STRIDE": "i64", "V_CACHE_HEAD_STRIDE": "i64",
                "SLOT_CAPACITY": "i64", "ROPE_CAPACITY": "i64",
            },
            {"Q_HEADS": 16, "KV_HEADS": 2, "HEAD_DIM": 256, "ROTARY_DIM": 64,
             "MROPE_SECTION_0": 11, "MROPE_SECTION_1": 11, "PAGE_SIZE": 64,
             "EPS": 1e-6, "ZERO_CENTERED": True, "KV_FP8": False},
            4,
        ),
        (
            hnr._k_head_norm_mrope_kv_write,
            {
                "KV": "*bf16", "KW": "*bf16", "POSITIONS": "*i64",
                "ROPE_COS": "*bf16", "ROPE_SIN": "*bf16", "SLOTS": "*i64",
                "K_CACHE": "*bf16", "V_CACHE": "*bf16",
                "K_SCALE": "*fp32", "V_SCALE": "*fp32",
                "KV_ROW_STRIDE": "i64", "POS_ROW_STRIDE": "i64", "COS_ROW_STRIDE": "i64", "SIN_ROW_STRIDE": "i64",
                "CACHE_PAGE_STRIDE": "i64", "CACHE_TOK_STRIDE": "i64", "CACHE_HEAD_STRIDE": "i64",
                "V_CACHE_PAGE_STRIDE": "i64", "V_CACHE_TOK_STRIDE": "i64", "V_CACHE_HEAD_STRIDE": "i64",
                "SLOT_CAPACITY": "i64", "ROPE_CAPACITY": "i64",
            },
            {"KV_HEADS": 2, "HEAD_DIM": 256, "ROTARY_DIM": 64,
             "MROPE_SECTION_0": 11, "MROPE_SECTION_1": 11, "PAGE_SIZE": 64,
             "EPS": 1e-6, "ZERO_CENTERED": True, "KV_FP8": False},
            4,
        ),
        (
            hnr._qk_head_norm_rope_kv_write,
            {
                "Q_SRC": "*bf16", "K_SRC": "*bf16", "V_SRC": "*bf16", "QW": "*bf16", "KW": "*bf16",
                "COS": "*bf16", "SIN": "*bf16", "SLOTS": "*i64",
                "Q_OUT": "*bf16", "K_CACHE": "*bf16", "V_CACHE": "*bf16",
                "Q_TOK_STRIDE": "i64", "Q_HEAD_STRIDE": "i64",
                "K_TOK_STRIDE": "i64", "K_HEAD_STRIDE": "i64",
                "V_TOK_STRIDE": "i64", "V_HEAD_STRIDE": "i64",
                "COS_STRIDE": "i64", "SIN_STRIDE": "i64",
                "CACHE_PAGE_STRIDE": "i64", "CACHE_TOK_STRIDE": "i64", "CACHE_HEAD_STRIDE": "i64",
                "SLOT_CAPACITY": "i64",
            },
            {"Q_ROWS": 1024, "K_ROWS": 128, "Q_BLOCKS": 256, "Q_HEADS": 16, "KV_HEADS": 2,
             "WIDTH": 256, "ROTARY": 64, "PAGE_SIZE": 64, "EPS": 1e-6, "ZERO_CENTERED": True, "BLOCK_ROWS": 4},
            4,
        ),
        (
            hnr._k_head_norm_rope_kv_write,
            {
                "K_SRC": "*bf16", "V_SRC": "*bf16", "KW": "*bf16",
                "COS": "*bf16", "SIN": "*bf16", "SLOTS": "*i64",
                "K_CACHE": "*bf16", "V_CACHE": "*bf16",
                "K_TOK_STRIDE": "i64", "K_HEAD_STRIDE": "i64",
                "V_TOK_STRIDE": "i64", "V_HEAD_STRIDE": "i64",
                "COS_STRIDE": "i64", "SIN_STRIDE": "i64",
                "CACHE_PAGE_STRIDE": "i64", "CACHE_TOK_STRIDE": "i64", "CACHE_HEAD_STRIDE": "i64",
                "SLOT_CAPACITY": "i64",
            },
            {"K_ROWS": 128, "KV_HEADS": 2, "WIDTH": 256, "ROTARY": 64,
             "PAGE_SIZE": 64, "EPS": 1e-6, "ZERO_CENTERED": True, "BLOCK_ROWS": 4},
            4,
        ),
        (
            hnr._qkv_qwen3_norm_rope,
            {
                "QKV": "*bf16", "QW": "*bf16", "KW": "*bf16", "CosSin": "*bf16",
                "QOut": "*bf16", "KOut": "*bf16", "VOut": "*bf16",
            },
            {"QKV_STRIDE": 4608, "CS_STRIDE": 128, "Q_HEADS": 32, "KV_HEADS": 2,
             "HEAD_DIM": 128, "HALF": 64, "HALF_BLOCK": 64, "EPS": 1e-6, "H_PER_CTA": 2},
            4,
        ),
        (
            hnr._context_kv_qwen3_norm_rope_scatter,
            {
                "KV": "*bf16", "KWeights": "*bf16", "CosSin": "*bf16", "Slots": "*i64",
                "CacheBase": "*u8", "KVOffsets": "*i64",
                "CACHE_ROW_STRIDE": "i64", "CACHE_TOK_STRIDE": "i64", "CACHE_HEAD_STRIDE": "i64",
                "SLOT_CAPACITY": "i64",
            },
            {"KV_STRIDE": 2048, "CS_STRIDE": 128, "WINDOW": 64, "KV_HEADS": 2,
             "HEAD_DIM": 128, "HALF": 64, "HALF_BLOCK": 64, "EPS": 1e-6, "H_PER_CTA": 2, "CACHE_BF16": False},
            4,
        ),
        (
            hnr._context_kv_qwen3_norm_rope_scatter,
            {
                "KV": "*bf16", "KWeights": "*bf16", "CosSin": "*bf16", "Slots": "*i64",
                "CacheBase": "*u8", "KVOffsets": "*i64",
                "CACHE_ROW_STRIDE": "i64", "CACHE_TOK_STRIDE": "i64", "CACHE_HEAD_STRIDE": "i64",
                "SLOT_CAPACITY": "i64",
            },
            {"KV_STRIDE": 2048, "CS_STRIDE": 128, "WINDOW": 64, "KV_HEADS": 2,
             "HEAD_DIM": 128, "HALF": 64, "HALF_BLOCK": 64, "EPS": 1e-6, "H_PER_CTA": 2, "CACHE_BF16": True},
            4,
        ),
    ]
    for fn, sig, consts, warps in specs:
        compiled = triton_compile(
            ASTSource(fn=fn, signature=sig, constexprs=consts),
            target=target,
            options={"num_warps": warps},
        )
        ptx = compiled.asm["ptx"]
        assert any("evict_first" in line and "ld.global" in line for line in ptx.splitlines()), fn.__name__
