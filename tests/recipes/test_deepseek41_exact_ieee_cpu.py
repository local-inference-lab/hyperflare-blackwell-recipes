# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120 PTX verification for exact IEEE FP32 math in DeepSeek-V4.1 Triton kernels."""

from __future__ import annotations

import os

import pytest
import triton
from triton.backends.compiler import GPUTarget


def _require_triton_jit() -> None:
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")


def test_engram_both_triton_fallbacks_sm120_ptx_use_libdevice_exp_cpu() -> None:
    """Both Engram Triton fallback kernels must lower to libdevice __nv_expf and IEEE div_rn/sqrt_rn."""
    _require_triton_jit()
    from hyperflare_recipes.recipes.deepseek41 import engram

    target = GPUTarget("cuda", 120, 32)
    for has_mask in (False, True):
        src_b4 = triton.compiler.ASTSource(
            fn=engram._engram_mix_blocks4_kernel,
            signature={
                "STATE": "*bf16",
                "B0": "*bf16",
                "B1": "*bf16",
                "B2": "*bf16",
                "B3": "*bf16",
                "NORM_W": "*fp32",
                "MASK": "*i1" if has_mask else "*bf16",
                "OUT": "*bf16",
                "EPS": "fp32",
            },
            constexprs={
                "HIDDEN": 5120,
                "BLOCK_OUT": 6400,
                "STREAMS": 4,
                "TILE": 256,
                "HAS_MASK": has_mask,
            },
        )
        compiled_b4 = triton.compile(src_b4, target=target, options={"num_warps": 8})
        ttir_b4 = compiled_b4.asm["ttir"]
        ptx_b4 = compiled_b4.asm["ptx"]
        assert "__nv_expf" in ttir_b4
        assert "0f3FB8AA3B" in ptx_b4 and "0f32A57060" in ptx_b4
        assert "sqrt.rn.f32" in ptx_b4 and "div.rn.f32" in ptx_b4
        assert "sqrt.approx" not in ptx_b4 and "rsqrt.approx" not in ptx_b4 and "div.full.f32" not in ptx_b4

        src_flat = triton.compiler.ASTSource(
            fn=engram._engram_mix_flat_inplace_kernel,
            signature={
                "STATE": "*bf16",
                "PROJ": "*bf16",
                "NORM_W": "*fp32",
                "MASK": "*i1" if has_mask else "*bf16",
                "EPS": "fp32",
            },
            constexprs={"HIDDEN": 5120, "STREAMS": 4, "TILE": 256, "HAS_MASK": has_mask},
        )
        compiled_flat = triton.compile(src_flat, target=target, options={"num_warps": 8})
        ttir_flat = compiled_flat.asm["ttir"]
        ptx_flat = compiled_flat.asm["ptx"]
        assert "__nv_expf" in ttir_flat
        assert "0f3FB8AA3B" in ptx_flat and "0f32A57060" in ptx_flat
        assert "sqrt.rn.f32" in ptx_flat and "div.rn.f32" in ptx_flat
        assert "sqrt.approx" not in ptx_flat and "rsqrt.approx" not in ptx_flat and "div.full.f32" not in ptx_flat


def test_dspark_and_markov_sm120_ptx_precision_cpu() -> None:
    """All modified DSpark and Markov sampling kernels avoid div.full.f32 and rsqrt.approx."""
    _require_triton_jit()
    from hyperflare_recipes.components import dspark, markov_sampling

    target = GPUTarget("cuda", 120, 32)

    # 1. DSpark context KV norm + RoPE
    src_ctx = triton.compiler.ASTSource(
        fn=dspark._context_kv_norm_rope_kernel,
        signature={
            "KV": "*bf16",
            "Weights": "*bf16",
            "Positions": "*i32",
            "Frequencies": "*fp32",
            "Out": "*bf16",
            "kv_row_stride": "i64",
            "out_stage_stride": "i64",
            "out_row_stride": "i64",
        },
        constexprs={"EPS": 1e-6},
    )
    ptx_ctx = triton.compile(src_ctx, target=target).asm["ptx"]
    assert "div.full.f32" not in ptx_ctx and "rsqrt.approx" not in ptx_ctx and "sqrt.approx" not in ptx_ctx
    assert "div.rn.f32" in ptx_ctx and "sqrt.rn.f32" in ptx_ctx

    # 2. DSpark 3-layer draft KV write
    src_wr = triton.compiler.ASTSource(
        fn=dspark._draft_kv_write_3l_kernel,
        signature={
            "NormalizedAll": "*bf16",
            "Slots": "*i32",
            "Cache0": "*u8",
            "Cache1": "*u8",
            "Cache2": "*u8",
            "NORM_STAGE_STRIDE": "i64",
            "NORM_ROW_STRIDE": "i64",
        },
        constexprs={
            "CACHE_STRIDE0": 65536,
            "CACHE_STRIDE1": 65536,
            "CACHE_STRIDE2": 65536,
            "SLOT_CAP0": 1024,
            "SLOT_CAP1": 1024,
            "SLOT_CAP2": 1024,
        },
    )
    ptx_wr = triton.compile(src_wr, target=target).asm["ptx"]
    assert "div.full.f32" not in ptx_wr and "rsqrt.approx" not in ptx_wr
    assert "div.rn.f32" in ptx_wr

    # 3. DSpark 3-layer draft KV commit
    src_ds = triton.compiler.ASTSource(
        fn=dspark._draft_kv_commit_3l_kernel,
        signature={
            "KV": "*bf16",
            "Weights": "*bf16",
            "Angles": "*fp32",
            "Slots": "*i32",
            "Positions": "*i32",
            "Requests": "*i32",
            "Starts": "*i32",
            "Counts": "*i32",
            "StateRows": "*i32",
            "Cache0": "*u8",
            "Cache1": "*u8",
            "Cache2": "*u8",
            "KV_STRIDE": "i64",
        },
        constexprs={
            "CACHE_STRIDE0": 65536,
            "CACHE_STRIDE1": 65536,
            "CACHE_STRIDE2": 65536,
            "SLOT_CAP0": 1024,
            "SLOT_CAP1": 1024,
            "SLOT_CAP2": 1024,
            "EPS": 1e-6,
            "COMPUTE_SLOT": True,
        },
    )
    ptx_ds = triton.compile(src_ds, target=target).asm["ptx"]
    assert "div.full.f32" not in ptx_ds and "rsqrt.approx" not in ptx_ds and "sqrt.approx" not in ptx_ds
    assert "div.rn.f32" in ptx_ds and "sqrt.rn.f32" in ptx_ds

    # 4. Markov sampling _normalize_fast and _normalize
    src_nf = triton.compiler.ASTSource(
        fn=markov_sampling._normalize_fast,
        signature={
            "Scores": "*fp32",
            "OutMax": "*fp32",
            "OutTotal": "*fp32",
            "Valid": "*i1",
            "TileMass": "*fp32",
        },
        constexprs={
            "V": 129280,
            "DEPTH": 4,
            "ACTIVE_DEPTH": 4,
            "BLOCK": 128,
            "BLOCKS": 1010,
            "HAS_MASSES": True,
        },
    )
    ptx_nf = triton.compile(src_nf, target=target).asm["ptx"]
    assert "div.full.f32" not in ptx_nf and "div.rn.f32" in ptx_nf

    src_n = triton.compiler.ASTSource(
        fn=markov_sampling._normalize,
        signature={
            "Scores": "*fp32",
            "LseMax": "*fp32",
            "LseSum": "*fp32",
            "Bad": "*i8",
            "Maximum": "*fp32",
            "Arg": "*i32",
            "Tokens": "*i32",
            "Valid": "*i1",
            "Slots": "*i32",
            "Generations": "*i32",
            "LiveRows": "*i32",
            "Generation": "*i32",
            "Status": "*i32",
        },
        constexprs={
            "V": 129280,
            "DEPTH": 4,
            "ACTIVE_DEPTH": 4,
            "BLOCKS": 1010,
            "PAD": 1024,
            "CAPACITY": 64,
            "BATCH": 8,
            "RUNNING": 1,
            "BLOCK": 128,
        },
    )
    ptx_n = triton.compile(src_n, target=target).asm["ptx"]
    assert "div.full.f32" not in ptx_n and "div.rn.f32" in ptx_n


def test_attention_all_modified_kernels_sm120_ptx_precision_cpu() -> None:
    """All 7 modified DeepSeek-V4.1 attention kernels use exact IEEE div_rn/sqrt_rn and zero-stack RoPE."""
    _require_triton_jit()
    from hyperflare_recipes.recipes.deepseek41 import attention

    target = GPUTarget("cuda", 120, 32)

    # 1. _rms_norm_kernel: both WIDTH <= BLOCK and WIDTH > BLOCK loop branches
    for width, block in ((1280, 2048), (5120, 1024)):
        src_rms = triton.compiler.ASTSource(
            fn=attention._rms_norm_kernel,
            signature={"X": "*bf16", "W": "*bf16", "Out": "*bf16", "STRIDE_X": "i64", "STRIDE_OUT": "i64"},
            constexprs={"WIDTH": width, "BLOCK": block, "EPS": 1e-6},
        )
        ptx_rms = triton.compile(src_rms, target=target).asm["ptx"]
        assert "div.full.f32" not in ptx_rms and "rsqrt.approx" not in ptx_rms and "sqrt.approx" not in ptx_rms
        assert "div.rn.f32" in ptx_rms and "sqrt.rn.f32" in ptx_rms

    # 2. _collapse_rmsnorm_kernel
    src_col = triton.compiler.ASTSource(
        fn=attention._collapse_rmsnorm_kernel,
        signature={
            "RESIDUAL": "*bf16",
            "PRE_MIX": "*fp32",
            "INDICES": "*i32",
            "WEIGHT": "*bf16",
            "HEAD_HIDDEN": "*bf16",
            "OUT": "*bf16",
        },
        constexprs={
            "EPS": 1e-6,
            "HIDDEN": 5120,
            "BLOCK": 8192,
            "SLICE_START": 0,
            "SLICE_STOP": 4,
            "BLOCK_WIDTH": 4,
            "WRITE_UNNORMED": True,
            "HAS_INDICES": False,
        },
    )
    ptx_col = triton.compile(src_col, target=target).asm["ptx"]
    assert "div.full.f32" not in ptx_col and "rsqrt.approx" not in ptx_col and "sqrt.approx" not in ptx_col
    assert "div.rn.f32" in ptx_col and "sqrt.rn.f32" in ptx_col

    # 3. _q_kv_norm_rope_kernel
    src_qkv = triton.compiler.ASTSource(
        fn=attention._q_kv_norm_rope_kernel,
        signature={
            "X": "*bf16",
            "QW": "*bf16",
            "KW": "*bf16",
            "ANGLES": "*fp32",
            "Q_OUT": "*bf16",
            "KV_OUT": "*bf16",
        },
        constexprs={"EPS": 1e-6},
    )
    ptx_qkv = triton.compile(src_qkv, target=target).asm["ptx"]
    assert "div.full.f32" not in ptx_qkv and "rsqrt.approx" not in ptx_qkv and "sqrt.approx" not in ptx_qkv
    assert "div.rn.f32" in ptx_qkv and "sqrt.rn.f32" in ptx_qkv

    # 4. _index_norm_and_rotate_kernel
    src_idx = triton.compiler.ASTSource(
        fn=attention._index_norm_and_rotate_kernel,
        signature={
            "KEYS_IN": "*bf16",
            "KW": "*bf16",
            "ANGLES": "*fp32",
            "KEYS_OUT": "*bf16",
            "LATENT": "*bf16",
        },
        constexprs={"EPS": 1e-6},
    )
    ptx_idx = triton.compile(src_idx, target=target).asm["ptx"]
    assert "div.full.f32" not in ptx_idx and "rsqrt.approx" not in ptx_idx and "sqrt.approx" not in ptx_idx
    assert "div.rn.f32" in ptx_idx and "sqrt.rn.f32" in ptx_idx

    # 5. _index_norm_rotate_quant_kernel
    src_idx_q = triton.compiler.ASTSource(
        fn=attention._index_norm_rotate_quant_kernel,
        signature={
            "KEYS_IN": "*bf16",
            "KW": "*bf16",
            "ANGLES": "*fp32",
            "LATENT": "*bf16",
            "CACHE": "*u8",
            "SLOTS": "*i64",
            "pool_pages": "i32",
            "page_stride": "i64",
        },
        constexprs={"EPS": 1e-6, "PAGE_SIZE": 64},
    )
    ptx_idx_q = triton.compile(src_idx_q, target=target).asm["ptx"]
    assert "div.full.f32" not in ptx_idx_q and "rsqrt.approx" not in ptx_idx_q and "sqrt.approx" not in ptx_idx_q
    assert "div.rn.f32" in ptx_idx_q and "sqrt.rn.f32" in ptx_idx_q

    # 6. _index_norm_rotate_quant_cache_kernel
    src_idx_qc = triton.compiler.ASTSource(
        fn=attention._index_norm_rotate_quant_cache_kernel,
        signature={
            "KEYS_IN": "*bf16",
            "KW": "*bf16",
            "ANGLES": "*fp32",
            "LATENT": "*bf16",
            "CACHE": "*u8",
            "LATENT_CACHE": "*u8",
            "SLOTS": "*i64",
            "pool_pages": "i32",
            "page_stride": "i64",
            "latent_stride": "i64",
            "latent_pages": "i32",
            "latent_page_stride": "i64",
        },
        constexprs={"EPS": 1e-6, "PAGE_SIZE": 64, "LATENT_PAGE_SIZE": 64},
    )
    ptx_idx_qc = triton.compile(src_idx_qc, target=target).asm["ptx"]
    assert "div.full.f32" not in ptx_idx_qc and "rsqrt.approx" not in ptx_idx_qc and "sqrt.approx" not in ptx_idx_qc
    assert "div.rn.f32" in ptx_idx_qc and "sqrt.rn.f32" in ptx_idx_qc

    # 7. _decode_prologue_fused_all_kernel: zero .local stack spill in FP64 RoPE angle generation
    src_dp = triton.compiler.ASTSource(
        fn=attention._decode_prologue_fused_all_kernel,
        signature={
            "Positions": "*i32",
            "Requests": "*i32",
            "StateRows": "*i32",
            "Starts": "*i32",
            "ReqLengths": "*i32",
            "PageTable": "*i32",
            "TokenIds": "*i32",
            "WindowSlots": "*i32",
            "WindowLengths": "*i32",
            "WindowIndicesOut": "*i32",
            "PositionOut": "*i32",
            "R1Lengths": "*i32",
            "R1IndexLengths": "*i32",
            "R1ActiveWidth": "*i32",
            "R1Slots": "*i32",
            "R1Position": "*i32",
            "R2Lengths": "*i32",
            "R2IndexLengths": "*i32",
            "R2ActiveWidth": "*i32",
            "R2Slots": "*i32",
            "R2Position": "*i32",
            "ImageMaskOut": "*i1",
            "PreMixOut": "*i1",
            "RawPosOut": "*i32",
            "FreqUncomp": "*fp32",
            "FreqComp": "*fp32",
            "OutUncomp": "*fp32",
            "OutComp0": "*fp32",
            "OutComp2": "*fp32",
            "DcpRank": "*i32",
            "R1ForceNewest": "*i32",
            "page_table_stride": "i64",
        },
        constexprs={
            "N": 8,
            "N_PAD": 8,
            "MODE": 0,
            "IS_DRAFT": False,
            "WIDTH": 128,
            "W_PAD": 128,
            "WINDOW_PAGE_SIZE": 256,
            "PAGE_TABLE_COLS": 64,
            "HAS_R1": True,
            "HAS_R2": True,
            "EMIT_IMAGE_MASK": False,
            "EMIT_PRE_MIX": False,
            "EMIT_RAW_POS": False,
            "ANGLE_MODE": 2,
            "DCP_DEGREE": 1,
            "DCP_LOCAL_PAGE_TOKENS": 128,
            "DCP_GROUP_TOKENS": 16,
        },
    )
    ptx_dp = triton.compile(src_dp, target=target).asm["ptx"]
    assert ".local" not in ptx_dp, "decode prologue RoPE should have 0 B .local stack"
    assert "fma.rn.f64" in ptx_dp or "mul.f64" in ptx_dp
