# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Persistent SM120 CuTe-DSL 24-layer cooperative decode megakernel for OvisOCR3 (Qwen3.5-0.8B).

Single-launch cooperative SM120 megakernel covering all 24 hybrid layers:
  - 18 GatedDeltaNet layers (16K/16V, D=128, ShortConv1D k=4, FP32 state, Qwen3_5RMSNormGated).
  - 6 Full GQA layers (layers 3, 7, 11, 15, 19, 23: 8Q/2KV, D=256, zero-centered QK-RMSNorm,
    partial 64/256 RoPE with 3D mRoPE rotary_offset, Split-KV paged GQA, fused sigmoid output gate).
  - 24 SwiGLU MLP blocks (D=1024, FFN=3584, paired gate+up MMA with in-register SwiGLU, split_k=7 down).

Supports BF16 and MXFP8 W8A8 weights, BF16 and FP8 E4M3 paged KV caches, and batch sizes
``B = 1..8`` (``MEGAKERNEL_MAX_BATCH = 8``) with packed-token (``query_start_loc``) vs
request-row (``state_rows``, ``lengths``, ``page_table``) indexing.

Cooperative grid portability:
  - Launched with ``CU_LAUNCH_ATTRIBUTE_COOPERATIVE`` and registered under
    ``COOPERATIVE_GRID_POLICY_CLAMP_LARGEST_AXIS`` with ``min_compute_sms = 1``.
  - All barriers and grid-stride work loops read ``gridDim.x`` at runtime via
    ``cute.arch.grid_dim()[0]`` so a single compiled cubin executes accurately under any
    clamped CTA count from 1 up to resident cooperative capacity.
"""

from __future__ import annotations

import math
import threading
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.atomics import red_add_global_release_i32
from b12x._lib.intrinsics.conversion import cvt_f32_to_e4m3
from b12x._lib.intrinsics.math import fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_cg_f32,
    ld_global_cg_v4_u32,
    ld_global_nc_evict_v8_u32,
    ld_global_nc_f32,
    ld_global_nc_u8,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_global_v2_u32,
    ld_global_v4_f32,
    st_global_f32,
    st_global_u8,
    st_global_u16,
    st_global_v2_u32,
    st_global_v4_f32,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.intrinsics.sync import spin_wait_global_ge_i32, st_global_release_i32
from b12x.preparation import current_cuda_stream, get_active_sm_count
from b12x._lib.utils.pointers import make_ptr
from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
    _e4m3x4_scaled_to_bf16x2x2_sm120,
    _f8_128x4_offset,
    _ue8m0_to_bf16x2_sm120,
)
from b12x.quantization.mxfp8._fused_act_mxfp8 import (
    _pack_f32x2_to_bf16x2_exact,
    _shfl_xor_f32,
    _unpack_bf16x2_to_f32x2,
)

# Fixed OvisOCR3 (Qwen3.5-0.8B) architecture constants
NUM_LAYERS = 24
NUM_GDN_LAYERS = 18
NUM_FULL_LAYERS = 6
HIDDEN = 1024
INTER = 3584

# Full GQA geometry (layers 3, 7, 11, 15, 19, 23)
Q_HEADS = 8
KV_HEADS = 2
HEAD_DIM = 256
QGKV_OUT = 5120  # Q(2048) + G(2048) + K(512) + V(512)
Q_OUT = 2048
PAGE_TOKENS = 128
RMS_EPS = 1e-6
ATTN_SCALE = 1.0 / math.sqrt(HEAD_DIM)
GDN_SCALE = 1.0 / math.sqrt(128.0)
LOG2E = 1.4426950408889634

# GDN geometry (18 layers)
GDN_HEADS = 16
GDN_HEAD_DIM = 128
GDN_CONV_DIM = 6144
GDN_V_DIM = 2048
GDN_QKVZ_OUT = 8192
GDN_BA_OUT = 32
GDN_V_SPLITS = 16  # 16 CTAs per (seq, head) -> V_TILE = 8 rows/CTA -> 256 CTAs @ B=1!
O_SPLIT_K = 4  # 2048 / 4 = 512 = 4 warps * 128 -> 64 * 4 = 256 tiles
DOWN_SPLIT_K = 7  # 3584 / 7 = 512 = 4 warps * 128 -> 64 * 7 = 448 tiles

# Per-layer byte strides (MXFP8 & BF16)
NORM_LAYER_BYTES = HIDDEN * 2
W_GU_LAYER_BYTES_F8 = (2 * INTER) * HIDDEN
W_GU_LAYER_BYTES_BF16 = (2 * INTER) * HIDDEN * 2
S_GU_LAYER_BYTES = (2 * INTER // 128) * (HIDDEN // 128) * 512  # 229,376
W_DOWN_LAYER_BYTES_F8 = HIDDEN * INTER
W_DOWN_LAYER_BYTES_BF16 = HIDDEN * INTER * 2
S_DOWN_LAYER_BYTES = (HIDDEN // 128) * (INTER // 128) * 512  # 114,688

W_GDN_QKVZ_BYTES_F8 = GDN_QKVZ_OUT * HIDDEN
W_GDN_QKVZ_BYTES_BF16 = GDN_QKVZ_OUT * HIDDEN * 2
S_GDN_QKVZ_BYTES = (GDN_QKVZ_OUT // 128) * (HIDDEN // 128) * 512  # 262,144
W_GDN_BA_BYTES_BF16 = GDN_BA_OUT * HIDDEN * 2  # 65,536 (always lossless BF16)
GDN_CONV_W_BYTES = GDN_CONV_DIM * 4 * 2  # 49,152
GDN_ALOG_BYTES = GDN_HEADS * 4  # 64
GDN_DT_BYTES = GDN_HEADS * 4  # 64
GDN_NORM_BYTES = GDN_HEAD_DIM * 2  # 256
W_GDN_OUT_BYTES_F8 = HIDDEN * GDN_V_DIM
W_GDN_OUT_BYTES_BF16 = HIDDEN * GDN_V_DIM * 2
S_GDN_OUT_BYTES = (HIDDEN // 128) * (GDN_V_DIM // 128) * 512  # 65,536

W_FULL_QGKV_BYTES_F8 = QGKV_OUT * HIDDEN
W_FULL_QGKV_BYTES_BF16 = QGKV_OUT * HIDDEN * 2
S_FULL_QGKV_BYTES = (QGKV_OUT // 128) * (HIDDEN // 128) * 512  # 163,840
W_FULL_O_BYTES_F8 = HIDDEN * Q_OUT
W_FULL_O_BYTES_BF16 = HIDDEN * Q_OUT * 2
S_FULL_O_BYTES = (HIDDEN // 128) * (Q_OUT // 128) * 512  # 65,536
FULL_QKNORM_BYTES = HEAD_DIM * 2  # 512

# Persistent single-launch decode megakernel supports B=1..8 (both MXFP8 and BF16).
# For serving, B=1 routes to the persistent 24L megakernel, while B>=2 routes to
# Tensor-Core b12x GEMM + single-launch cute_gdn_decode_fused.
MEGAKERNEL_MAX_BATCH = 8
MEGAKERNEL_SERVE_MAX_BATCH = 1
MEGAKERNEL_MIN_COMPUTE_SMS = 1
COOPERATIVE_GRID_POLICY = "clamp_largest_axis"

_LOCK = threading.RLock()
_CACHE: dict[tuple[Any, ...], object] = {}


@dsl_user_op
def _ld_global_acquire_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.acquire.gpu.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_cg_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_cg_u16_to_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 v; .reg .b32 w; ld.global.cg.u16 v, [$1]; cvt.u32.u16 w, v; shl.b32 w, w, 16; mov.b32 $0, w; }",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s64 $0, [$1];",
            "=l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_u8_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .u8 v; ld.global.nc.u8 v, [$1]; cvt.u32.u8 $0, v; }",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32_to_bf16_bits(val: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 b; cvt.rn.bf16.f32 b, $1; cvt.u32.u16 $0, b; }",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _e4m3x4_to_bf16x2x2(packed4: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(packed4).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b16 e01, e23;
            mov.b32 {e01, e23}, $2;
            cvt.rn.bf16x2.e4m3x2 $0, e01;
            cvt.rn.bf16x2.e4m3x2 $1, e23;
        }""",
        "=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _fast_exp2_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fast_rcp_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "rcp.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _align256(n: int) -> int:
    return ((n + 255) // 256) * 256


def _compiled_cu_function_handle(compiled: object) -> int:
    from b12x._lib.utils.dsmem import _resolve_cu_function

    func = _resolve_cu_function(compiled)
    return int(func) if func is not None else 0


def _compiled_blocks_per_sm(compiled: object, *, block_threads: int = 128) -> int:
    fn_handle = _compiled_cu_function_handle(compiled)
    if fn_handle <= 0:
        return 0
    err, blocks_per_sm = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        cuda.CUfunction(fn_handle),
        int(block_threads),
        0,
    )
    if err != cuda.CUresult.CUDA_SUCCESS or int(blocks_per_sm) <= 0:
        return 0
    return int(blocks_per_sm)


def _record_megakernel_cooperative_capture(
    compiled: object,
    total_ctas: int,
    *,
    min_compute_sms: int = MEGAKERNEL_MIN_COMPUTE_SMS,
    blocks_per_sm: int | None = None,
) -> None:
    """Record cooperative grid-clamping policy and minimum SM floor during CUDA graph capture."""
    from b12x._lib.utils import device as b12x_device
    from ignition.runtime_patches import static_triton

    if getattr(b12x_device, "_compile_only_launches_active", lambda: False)():
        return
    policy_active = static_triton._has_active_cooperative_policy_tracker()
    min_sms_active = static_triton._has_active_min_compute_sms_tracker()
    if not policy_active and not min_sms_active:
        return
    fn_handle = _compiled_cu_function_handle(compiled)
    if policy_active:
        static_triton.record_cooperative_kernel_capture(
            fn_handle,
            policy=COOPERATIVE_GRID_POLICY,
            min_compute_sms=int(min_compute_sms),
            total_ctas=int(total_ctas),
            blocks_per_sm=blocks_per_sm,
        )
    else:
        bps = blocks_per_sm if blocks_per_sm is not None else _compiled_blocks_per_sm(compiled)
        static_triton.record_cooperative_kernel_capture(
            fn_handle,
            policy="fixed",
            min_compute_sms=None,
            total_ctas=int(total_ctas),
            blocks_per_sm=bps,
        )


def attention_splits_for_batch(batch_size: int) -> int:
    """Device-independent split-KV partition count for full-attention layers."""
    if batch_size <= 2:
        return 64
    if batch_size <= 4:
        return 32
    return 16


def compute_splits(batch_size: int, num_ctas: int | None = None) -> int:
    del num_ctas
    return attention_splits_for_batch(batch_size)


def optimal_num_ctas(
    device: torch.device,
    batch_size: int = 1,
    compiled: object | None = None,
) -> int:
    """Size the cooperative grid to resident capacity on the active SM partition (up to 2 CTAs/SM)."""
    del batch_size
    active_sms = max(1, int(get_active_sm_count(device)))
    bps = 2
    if compiled is not None:
        queried = _compiled_blocks_per_sm(compiled, block_threads=128)
        if queried > 0:
            bps = min(2, queried)
    return max(1, active_sms * bps)


def megakernel_scratch_layout(batch_size: int, num_ctas: int | None = None) -> dict[str, int]:
    """Per-batch dedicated scratch buffer layout (256-byte aligned, SM-count independent)."""
    del num_ctas
    splits = attention_splits_for_batch(batch_size)
    off = 0
    layout: dict[str, int] = {"splits": splits}

    def alloc(name: str, nbytes: int):
        nonlocal off
        layout[name] = off
        off = _align256(off + nbytes)

    alloc("barrier", 256)
    alloc("res_tmp", batch_size * HIDDEN * 2)
    # Shared projection staging buffer: max(GDN qkvz [B, 8192], Full qgkv [B, 5120])
    alloc("proj_buf", batch_size * GDN_QKVZ_OUT * 2)
    alloc("ba_buf", batch_size * GDN_BA_OUT * 2)
    # Shared post-recurrence / Q buffer: [B, 2048] BF16 (GDN rec_out OR Full Q)
    alloc("mid_2048", batch_size * Q_OUT * 2)
    # Shared output-projection input: [B, 2048] BF16 (GDN gated_out OR Full attn_out)
    alloc("out_in_2048", batch_size * Q_OUT * 2)
    alloc("act_buf", batch_size * INTER * 2)
    alloc("o_fp32", batch_size * O_SPLIT_K * HIDDEN * 4)
    alloc("down_fp32", batch_size * DOWN_SPLIT_K * HIDDEN * 4)
    alloc("split_o", batch_size * Q_HEADS * splits * HEAD_DIM * 4)
    alloc("split_ml", batch_size * Q_HEADS * splits * 2 * 4)
    layout["total_bytes"] = off
    return layout


class _PersistentOvis3DecodeMegakernel24L:
    """Single-launch SM120 cooperative megakernel for all 24 OvisOCR3 layers (MXFP8 & BF16)."""

    def __init__(
        self,
        batch_size: int,
        is_mxfp8: bool,
        kv_fp8: bool,
        page_table_stride: int,
    ):
        if not 1 <= batch_size <= MEGAKERNEL_MAX_BATCH:
            raise ValueError(f"OvisOCR3 decode megakernel requires 1 <= batch_size <= {MEGAKERNEL_MAX_BATCH}")
        self.batch_size = int(batch_size)
        self.is_mxfp8 = bool(is_mxfp8)
        self.kv_fp8 = bool(kv_fp8)
        self.page_table_stride = int(page_table_stride)
        self.layout = megakernel_scratch_layout(self.batch_size)
        self.splits = int(self.layout["splits"])
        self.o_split_k = O_SPLIT_K
        self.down_split_k = DOWN_SPLIT_K

    @cute.jit
    def _grid_barrier(self, bar_addr: Int64, bar_slot: Int32, bid: Int32, tid: Int32, gdim: Int32) -> Int32:
        """Race-free 3-slot ring cooperative grid barrier sized from runtime gridDim.x."""
        cute.arch.sync_threads()
        if tid == Int32(0):
            cur_ptr = bar_addr + Int64(bar_slot) * Int64(4)
            red_add_global_release_i32(cur_ptr, Int32(1))
            spin_wait_global_ge_i32(cur_ptr, gdim)
            if bid == Int32(0):
                prev_slot = bar_slot + Int32(2)
                if prev_slot >= Int32(3):
                    prev_slot = prev_slot - Int32(3)
                st_global_release_i32(bar_addr + Int64(prev_slot) * Int64(4), Int32(0))
        cute.arch.sync_threads()
        next_slot = bar_slot + Int32(1)
        if next_slot >= Int32(3):
            next_slot = Int32(0)
        return next_slot

    @cute.jit
    def _rmsnorm_1024_into_smem(
        self,
        res_base: Int64,
        res_tmp_base: Int64,
        upd_fp32_base: Int64,
        has_upd: Int32,
        upd_splits: cutlass.Constexpr[int],
        norm_w_ptr: Int64,
        xn_smem,
        warp_smem,
        bid: Int32,
        tid: Int32,
        warp: Int32,
        lane: Int32,
    ):
        """Zero-centered RMSNorm(1024, 1e-6) directly into SMEM for all B <= 8 (0 grid barriers)."""
        w0, w1, w2, w3 = ld_global_nc_v4_u32(norm_w_ptr + Int64(tid * 16))
        w_p = (w0, w1, w2, w3)
        for b in cutlass.range_constexpr(self.batch_size):
            row_bf16 = res_base + Int64(b * HIDDEN * 2) + Int64(tid * 16)
            r0, r1, r2, r3 = ld_global_cg_v4_u32(row_bf16)
            r_p = (r0, r1, r2, r3)
            vals = cute.make_rmem_tensor((8,), Float32)
            ss = Float32(0.0)
            if has_upd != Int32(0):
                u_tok_base = upd_fp32_base + Int64(b * upd_splits * HIDDEN * 4) + Int64(tid * 32)
                d0 = Float32(0.0)
                d1 = Float32(0.0)
                d2 = Float32(0.0)
                d3 = Float32(0.0)
                d4 = Float32(0.0)
                d5 = Float32(0.0)
                d6 = Float32(0.0)
                d7 = Float32(0.0)
                for ks in cutlass.range_constexpr(upd_splits):
                    u_ks = u_tok_base + Int64(ks * HIDDEN * 4)
                    p0, p1, p2, p3 = _ld_global_cg_v4_f32(u_ks)
                    p4, p5, p6, p7 = _ld_global_cg_v4_f32(u_ks + Int64(16))
                    d0 = d0 + p0
                    d1 = d1 + p1
                    d2 = d2 + p2
                    d3 = d3 + p3
                    d4 = d4 + p4
                    d5 = d5 + p5
                    d6 = d6 + p6
                    d7 = d7 + p7
                d_vals = (d0, d1, d2, d3, d4, d5, d6, d7)
                h_out = cute.make_rmem_tensor((4,), Uint32)
                for i in cutlass.range_constexpr(4):
                    a0, a1 = _unpack_bf16x2_to_f32x2(r_p[i])
                    hp = _pack_f32x2_to_bf16x2_exact(
                        a0 + Float32(BFloat16(d_vals[2 * i])),
                        a1 + Float32(BFloat16(d_vals[2 * i + 1])),
                    )
                    h_out[i] = hp
                    h0, h1 = _unpack_bf16x2_to_f32x2(hp)
                    vals[2 * i] = h0
                    vals[2 * i + 1] = h1
                    ss = ss + h0 * h0 + h1 * h1
                if bid == Int32(0):
                    st_global_v4_u32(
                        res_tmp_base + Int64(b * HIDDEN * 2) + Int64(tid * 16),
                        h_out[0], h_out[1], h_out[2], h_out[3],
                    )
            else:
                for i in cutlass.range_constexpr(4):
                    h0, h1 = _unpack_bf16x2_to_f32x2(r_p[i])
                    vals[2 * i] = h0
                    vals[2 * i + 1] = h1
                    ss = ss + h0 * h0 + h1 * h1

            for off in (16, 8, 4, 2, 1):
                ss = ss + _shfl_xor_f32(ss, Int32(off))
            if lane == Int32(0):
                warp_smem[warp] = ss
            cute.arch.sync_threads()
            tot_ss = warp_smem[0] + warp_smem[1] + warp_smem[2] + warp_smem[3]
            inv_rms = cute.math.rsqrt(tot_ss * Float32(1.0 / 1024.0) + Float32(RMS_EPS), fastmath=False)

            sm_row = Int32(b * 512) + tid * Int32(4)
            for i in cutlass.range_constexpr(4):
                g0, g1 = _unpack_bf16x2_to_f32x2(w_p[i])
                xn_smem[sm_row + Int32(i)] = _pack_f32x2_to_bf16x2_exact(
                    vals[2 * i] * inv_rms * (Float32(1.0) + g0),
                    vals[2 * i + 1] * inv_rms * (Float32(1.0) + g1),
                )
            cute.arch.sync_threads()

    @cute.jit
    def _commit_res(
        self, res_base: Int64, res_tmp_base: Int64, bid: Int32, tid: Int32, gdim: Int32
    ):
        b_c = bid
        while b_c < Int32(self.batch_size):
            r_off = Int64(b_c) * Int64(HIDDEN * 2) + Int64(tid * 16)
            v0, v1, v2, v3 = ld_global_cg_v4_u32(res_tmp_base + r_off)
            st_global_v4_u32(res_base + r_off, v0, v1, v2, v3)
            b_c = b_c + gdim

    @cute.jit
    def _mma_k1024_smem(
        self,
        xn_smem,
        w_base: Int64,
        s_base: Int64,
        row_a: Int32,
        row_b: Int32,
        warp: Int32,
        group: Int32,
        quad: Int32,
        acc,
        force_bf16: cutlass.Constexpr[bool],
    ):
        """Accumulate 2 chunks of 128 (= 256 K/warp x 4 warps = 1024) reading x from SMEM."""
        tok = cutlass.min(group, Int32(self.batch_size - 1))
        sm_tok_base = tok * Int32(512)
        for step in cutlass.range_constexpr(2):
            chunk128 = warp * Int32(2) + Int32(step)
            k_col = chunk128 * Int32(128) + quad * Int32(32)
            sm_k = sm_tok_base + (k_col >> Int32(1))

            if cutlass.const_expr(self.is_mxfp8 and not force_bf16):
                g = chunk128 * Int32(4) + quad
                w_off = Int64(k_col)
                pa0, pa1, pa2, pa3, pa4, pa5, pa6, pa7 = ld_global_nc_evict_v8_u32(
                    w_base + Int64(row_a) * Int64(HIDDEN) + w_off
                )
                pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7 = ld_global_nc_evict_v8_u32(
                    w_base + Int64(row_b) * Int64(HIDDEN) + w_off
                )
                sa = _ue8m0_to_bf16x2_sm120(Uint32(ld_global_nc_u8(s_base + _f8_128x4_offset(row_a, g, 8))))
                sb = _ue8m0_to_bf16x2_sm120(Uint32(ld_global_nc_u8(s_base + _f8_128x4_offset(row_b, g, 8))))
                pa_w = (pa0, pa1, pa2, pa3, pa4, pa5, pa6, pa7)
                pb_w = (pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7)
                for qtr in cutlass.range_constexpr(4):
                    wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa_w[qtr * 2], sa)
                    wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa_w[qtr * 2 + 1], sa)
                    wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb_w[qtr * 2], sb)
                    wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb_w[qtr * 2 + 1], sb)
                    s_idx = sm_k + Int32(qtr * 4)
                    x0 = xn_smem[s_idx]
                    x1 = xn_smem[s_idx + Int32(1)]
                    x2 = xn_smem[s_idx + Int32(2)]
                    x3 = xn_smem[s_idx + Int32(3)]
                    c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                        acc[0], acc[1], acc[2], acc[3], wa0, wb0, wa1, wb1, x0, x1
                    )
                    c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                        c0, c1, c2, c3, wa2, wb2, wa3, wb3, x2, x3
                    )
                    acc[0], acc[1], acc[2], acc[3] = c0, c1, c2, c3
            else:
                ra_base = w_base + (Int64(row_a) * Int64(HIDDEN) + Int64(k_col)) * Int64(2)
                rb_base = w_base + (Int64(row_b) * Int64(HIDDEN) + Int64(k_col)) * Int64(2)
                for qtr in cutlass.range_constexpr(4):
                    q_bytes = Int64(qtr * 16)
                    wa0, wa1, wa2, wa3 = ld_global_nc_v4_u32(ra_base + q_bytes)
                    wb0, wb1, wb2, wb3 = ld_global_nc_v4_u32(rb_base + q_bytes)
                    s_idx = sm_k + Int32(qtr * 4)
                    x0 = xn_smem[s_idx]
                    x1 = xn_smem[s_idx + Int32(1)]
                    x2 = xn_smem[s_idx + Int32(2)]
                    x3 = xn_smem[s_idx + Int32(3)]
                    c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                        acc[0], acc[1], acc[2], acc[3], wa0, wb0, wa1, wb1, x0, x1
                    )
                    c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                        c0, c1, c2, c3, wa2, wb2, wa3, wb3, x2, x3
                    )
                    acc[0], acc[1], acc[2], acc[3] = c0, c1, c2, c3

    @cute.jit
    def _mma_k128_gmem(
        self,
        x_base: Int64,
        w_base: Int64,
        s_base: Int64,
        row_a: Int32,
        row_b: Int32,
        chunk128: Int32,
        group: Int32,
        quad: Int32,
        acc,
        k_dim: cutlass.Constexpr[int],
        k_tiles: cutlass.Constexpr[int],
    ):
        """Accumulate 1 chunk of 128 K-elements reading x from L2/GMEM (used for split-K out/o/down)."""
        k_col = chunk128 * Int32(128) + quad * Int32(32)
        tok = cutlass.min(group, Int32(self.batch_size - 1))
        x_tok_base = x_base + (Int64(tok) * Int64(k_dim) + Int64(k_col)) * Int64(2)

        if cutlass.const_expr(self.is_mxfp8):
            g = chunk128 * Int32(4) + quad
            w_off = Int64(k_col)
            pa0, pa1, pa2, pa3, pa4, pa5, pa6, pa7 = ld_global_nc_evict_v8_u32(
                w_base + Int64(row_a) * Int64(k_dim) + w_off
            )
            pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7 = ld_global_nc_evict_v8_u32(
                w_base + Int64(row_b) * Int64(k_dim) + w_off
            )
            sa = _ue8m0_to_bf16x2_sm120(Uint32(ld_global_nc_u8(s_base + _f8_128x4_offset(row_a, g, k_tiles))))
            sb = _ue8m0_to_bf16x2_sm120(Uint32(ld_global_nc_u8(s_base + _f8_128x4_offset(row_b, g, k_tiles))))
            pa_w = (pa0, pa1, pa2, pa3, pa4, pa5, pa6, pa7)
            pb_w = (pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7)
            for qtr in cutlass.range_constexpr(4):
                wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa_w[qtr * 2], sa)
                wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa_w[qtr * 2 + 1], sa)
                wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb_w[qtr * 2], sb)
                wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb_w[qtr * 2 + 1], sb)
                x0, x1, x2, x3 = ld_global_cg_v4_u32(x_tok_base + Int64(qtr * 16))
                c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                    acc[0], acc[1], acc[2], acc[3], wa0, wb0, wa1, wb1, x0, x1
                )
                c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                    c0, c1, c2, c3, wa2, wb2, wa3, wb3, x2, x3
                )
                acc[0], acc[1], acc[2], acc[3] = c0, c1, c2, c3
        else:
            ra_base = w_base + (Int64(row_a) * Int64(k_dim) + Int64(k_col)) * Int64(2)
            rb_base = w_base + (Int64(row_b) * Int64(k_dim) + Int64(k_col)) * Int64(2)
            for qtr in cutlass.range_constexpr(4):
                q_bytes = Int64(qtr * 16)
                wa0, wa1, wa2, wa3 = ld_global_nc_v4_u32(ra_base + q_bytes)
                wb0, wb1, wb2, wb3 = ld_global_nc_v4_u32(rb_base + q_bytes)
                x0, x1, x2, x3 = ld_global_cg_v4_u32(x_tok_base + q_bytes)
                c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                    acc[0], acc[1], acc[2], acc[3], wa0, wb0, wa1, wb1, x0, x1
                )
                c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                    c0, c1, c2, c3, wa2, wb2, wa3, wb3, x2, x3
                )
                acc[0], acc[1], acc[2], acc[3] = c0, c1, c2, c3

    @cute.jit
    def _reduce_4warps_smem(self, acc, warp: Int32, lane: Int32, red_smem):
        if warp > Int32(0):
            base = (warp - Int32(1)) * Int32(128) + lane * Int32(4)
            red_smem[base] = acc[0]
            red_smem[base + Int32(1)] = acc[1]
            red_smem[base + Int32(2)] = acc[2]
            red_smem[base + Int32(3)] = acc[3]
        cute.arch.sync_threads()
        v0, v1, v2, v3 = acc[0], acc[1], acc[2], acc[3]
        if warp == Int32(0):
            for w in cutlass.range_constexpr(3):
                base = Int32(w * 128) + lane * Int32(4)
                v0 = v0 + red_smem[base]
                v1 = v1 + red_smem[base + Int32(1)]
                v2 = v2 + red_smem[base + Int32(2)]
                v3 = v3 + red_smem[base + Int32(3)]
        cute.arch.sync_threads()
        return v0, v1, v2, v3

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        rope_pos: cute.Pointer,
        slots: cute.Pointer,
        page_table: cute.Pointer,
        lengths: cute.Pointer,
        query_start_loc: cute.Pointer,
        state_rows: cute.Pointer,
        is_fresh: cute.Pointer,
        live_counts: cute.Pointer,
        inv_freq: cute.Pointer,
        state_pool: cute.Pointer,
        gdn_offsets: cute.Pointer,
        state_row_bytes: Int64,
        norm1_all: cute.Pointer,
        norm2_all: cute.Pointer,
        w_gu_all: cute.Pointer,
        s_gu_all: cute.Pointer,
        w_down_all: cute.Pointer,
        s_down_all: cute.Pointer,
        w_gdn_qkvz_all: cute.Pointer,
        s_gdn_qkvz_all: cute.Pointer,
        w_gdn_ba_all: cute.Pointer,
        gdn_conv_w_all: cute.Pointer,
        gdn_a_log_all: cute.Pointer,
        gdn_dt_bias_all: cute.Pointer,
        gdn_norm_w_all: cute.Pointer,
        w_gdn_out_all: cute.Pointer,
        s_gdn_out_all: cute.Pointer,
        w_full_qgkv_all: cute.Pointer,
        s_full_qgkv_all: cute.Pointer,
        w_full_o_all: cute.Pointer,
        s_full_o_all: cute.Pointer,
        full_q_norm_all: cute.Pointer,
        full_k_norm_all: cute.Pointer,
        scratch: cute.Pointer,
        k0: cute.Pointer, k1: cute.Pointer, k2: cute.Pointer, k3: cute.Pointer, k4: cute.Pointer, k5: cute.Pointer,
        v0: cute.Pointer, v1: cute.Pointer, v2: cute.Pointer, v3: cute.Pointer, v4: cute.Pointer, v5: cute.Pointer,
        page_table_cols: Int32,
        num_pages: Int32,
        num_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            residual, rope_pos, slots, page_table, lengths, query_start_loc, state_rows, is_fresh, live_counts,
            inv_freq, state_pool, gdn_offsets, state_row_bytes,
            norm1_all, norm2_all, w_gu_all, s_gu_all, w_down_all, s_down_all,
            w_gdn_qkvz_all, s_gdn_qkvz_all, w_gdn_ba_all, gdn_conv_w_all, gdn_a_log_all, gdn_dt_bias_all,
            gdn_norm_w_all, w_gdn_out_all, s_gdn_out_all,
            w_full_qgkv_all, s_full_qgkv_all, w_full_o_all, s_full_o_all, full_q_norm_all, full_k_norm_all,
            scratch,
            k0, k1, k2, k3, k4, k5, v0, v1, v2, v3, v4, v5,
            page_table_cols,
            num_pages,
        ).launch(grid=(num_ctas, 1, 1), block=(128, 1, 1), stream=stream, cooperative=True, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        residual: cute.Pointer,
        rope_pos: cute.Pointer,
        slots: cute.Pointer,
        page_table: cute.Pointer,
        lengths: cute.Pointer,
        query_start_loc: cute.Pointer,
        state_rows: cute.Pointer,
        is_fresh: cute.Pointer,
        live_counts: cute.Pointer,
        inv_freq: cute.Pointer,
        state_pool: cute.Pointer,
        gdn_offsets: cute.Pointer,
        state_row_bytes: Int64,
        norm1_all: cute.Pointer,
        norm2_all: cute.Pointer,
        w_gu_all: cute.Pointer,
        s_gu_all: cute.Pointer,
        w_down_all: cute.Pointer,
        s_down_all: cute.Pointer,
        w_gdn_qkvz_all: cute.Pointer,
        s_gdn_qkvz_all: cute.Pointer,
        w_gdn_ba_all: cute.Pointer,
        gdn_conv_w_all: cute.Pointer,
        gdn_a_log_all: cute.Pointer,
        gdn_dt_bias_all: cute.Pointer,
        gdn_norm_w_all: cute.Pointer,
        w_gdn_out_all: cute.Pointer,
        s_gdn_out_all: cute.Pointer,
        w_full_qgkv_all: cute.Pointer,
        s_full_qgkv_all: cute.Pointer,
        w_full_o_all: cute.Pointer,
        s_full_o_all: cute.Pointer,
        full_q_norm_all: cute.Pointer,
        full_k_norm_all: cute.Pointer,
        scratch: cute.Pointer,
        k0: cute.Pointer, k1: cute.Pointer, k2: cute.Pointer, k3: cute.Pointer, k4: cute.Pointer, k5: cute.Pointer,
        v0: cute.Pointer, v1: cute.Pointer, v2: cute.Pointer, v3: cute.Pointer, v4: cute.Pointer, v5: cute.Pointer,
        page_table_cols: Int32,
        num_pages: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        bid, _, _ = cute.arch.block_idx()
        gdim_x, _, _ = cute.arch.grid_dim()
        gdim = Int32(gdim_x)
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        group = lane >> Int32(2)
        quad = lane & Int32(3)

        smem = cutlass.utils.SmemAllocator()
        kv_ptrs = smem.allocate_tensor(Int64, cute.make_layout((12,)), byte_alignment=16)
        gdn_off_s = smem.allocate_tensor(Int64, cute.make_layout((36,)), byte_alignment=16)
        warp_smem = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
        red_smem = smem.allocate_tensor(Float32, cute.make_layout((384,)), byte_alignment=16)
        k_smem = smem.allocate_tensor(Uint32, cute.make_layout((1024,)), byte_alignment=16)
        v_smem = smem.allocate_tensor(Uint32, cute.make_layout((1024,)), byte_alignment=16)
        gdn_q_s = smem.allocate_tensor(Float32, cute.make_layout((128,)), byte_alignment=16)
        gdn_k_s = smem.allocate_tensor(Float32, cute.make_layout((128,)), byte_alignment=16)
        gdn_v_s = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        gdn_p_s = smem.allocate_tensor(Float32, cute.make_layout((2,)), byte_alignment=16)
        xn_smem = smem.allocate_tensor(Uint32, cute.make_layout((self.batch_size * 512,)), byte_alignment=16)

        if tid == Int32(0):
            k_tuple = (k0, k1, k2, k3, k4, k5)
            v_tuple = (v0, v1, v2, v3, v4, v5)
            for fi in cutlass.range_constexpr(6):
                kv_ptrs[fi] = Int64(k_tuple[fi].toint())
                kv_ptrs[6 + fi] = Int64(v_tuple[fi].toint())
        if tid < Int32(36):
            gdn_off_s[tid] = _ld_global_nc_i64(Int64(gdn_offsets.toint()) + Int64(tid * 8))
        cute.arch.sync_threads()

        res_base = Int64(residual.toint())
        pt_base = Int64(page_table.toint())
        pool_base = Int64(state_pool.toint())
        qsl_base = Int64(query_start_loc.toint())
        srow_base = Int64(state_rows.toint())
        fresh_base = Int64(is_fresh.toint())
        inv_base = Int64(inv_freq.toint())

        live_tokens = _ld_global_nc_i32(Int64(live_counts.toint()))
        live_seqs = _ld_global_nc_i32(Int64(live_counts.toint()) + Int64(4))
        total_kv_slots = Int64(num_pages) * Int64(PAGE_TOKENS)

        scr_base = Int64(scratch.toint())
        bar_addr = scr_base + Int64(self.layout["barrier"])
        res_tmp_base = scr_base + Int64(self.layout["res_tmp"])
        proj_base = scr_base + Int64(self.layout["proj_buf"])
        ba_base = scr_base + Int64(self.layout["ba_buf"])
        mid_base = scr_base + Int64(self.layout["mid_2048"])
        out_in_base = scr_base + Int64(self.layout["out_in_2048"])
        act_base = scr_base + Int64(self.layout["act_buf"])
        ofp32_base = scr_base + Int64(self.layout["o_fp32"])
        down_base = scr_base + Int64(self.layout["down_fp32"])
        so_base = scr_base + Int64(self.layout["split_o"])
        sml_base = scr_base + Int64(self.layout["split_ml"])

        bar_slot = _ld_global_acquire_i32(bar_addr + Int64(12))
        acc = cute.make_rmem_tensor((4,), Float32)

        w_gu_stride = W_GU_LAYER_BYTES_F8 if self.is_mxfp8 else W_GU_LAYER_BYTES_BF16
        w_down_stride = W_DOWN_LAYER_BYTES_F8 if self.is_mxfp8 else W_DOWN_LAYER_BYTES_BF16
        w_qkvz_stride = W_GDN_QKVZ_BYTES_F8 if self.is_mxfp8 else W_GDN_QKVZ_BYTES_BF16
        w_gdn_o_stride = W_GDN_OUT_BYTES_F8 if self.is_mxfp8 else W_GDN_OUT_BYTES_BF16
        w_qgkv_stride = W_FULL_QGKV_BYTES_F8 if self.is_mxfp8 else W_FULL_QGKV_BYTES_BF16
        w_full_o_stride = W_FULL_O_BYTES_F8 if self.is_mxfp8 else W_FULL_O_BYTES_BF16

        for layer in range(NUM_LAYERS):
            li = Int64(layer)
            n1_ptr = Int64(norm1_all.toint()) + li * Int64(NORM_LAYER_BYTES)
            n2_ptr = Int64(norm2_all.toint()) + li * Int64(NORM_LAYER_BYTES)

            # Prologue: In-SMEM zero-centered input_layernorm(residual + prev_down_fp32) (0 barriers!)
            self._rmsnorm_1024_into_smem(
                res_base, res_tmp_base, down_base,
                Int32(1) if layer > Int32(0) else Int32(0),
                DOWN_SPLIT_K,
                n1_ptr, xn_smem, warp_smem, bid, tid, warp, lane,
            )

            if (layer & Int32(3)) != Int32(3):
                # ==============================================================
                # GDN LINEAR ATTENTION LAYER (18 layers: gdn_idx = layer - layer//4)
                # ==============================================================
                gi = Int64(layer - (layer >> Int32(2)))
                wqkvz_ptr = Int64(w_gdn_qkvz_all.toint()) + gi * Int64(w_qkvz_stride)
                sqkvz_ptr = Int64(s_gdn_qkvz_all.toint()) + gi * Int64(S_GDN_QKVZ_BYTES)
                wba_ptr = Int64(w_gdn_ba_all.toint()) + gi * Int64(W_GDN_BA_BYTES_BF16)
                conv_w_ptr = Int64(gdn_conv_w_all.toint()) + gi * Int64(GDN_CONV_W_BYTES)
                alog_ptr = Int64(gdn_a_log_all.toint()) + gi * Int64(GDN_ALOG_BYTES)
                dt_ptr = Int64(gdn_dt_bias_all.toint()) + gi * Int64(GDN_DT_BYTES)
                gnorm_ptr = Int64(gdn_norm_w_all.toint()) + gi * Int64(GDN_NORM_BYTES)
                wgo_ptr = Int64(w_gdn_out_all.toint()) + gi * Int64(w_gdn_o_stride)
                sgo_ptr = Int64(s_gdn_out_all.toint()) + gi * Int64(S_GDN_OUT_BYTES)
                conv_off = gdn_off_s[Int32(gi)]
                rec_off = gdn_off_s[Int32(gi) + Int32(18)]

                # GDN Stage 1: in_proj_qkvz [8192, 1024] (512 tiles) + BF16 in_proj_ba [32, 1024] (2 tiles)
                t_g = bid
                while t_g < Int32(514):
                    acc[0] = Float32(0.0)
                    acc[1] = Float32(0.0)
                    acc[2] = Float32(0.0)
                    acc[3] = Float32(0.0)
                    if t_g < Int32(512):
                        row_a = t_g * Int32(16) + group
                        row_b = row_a + Int32(8)
                        self._mma_k1024_smem(
                            xn_smem, wqkvz_ptr, sqkvz_ptr, row_a, row_b, warp, group, quad, acc, False
                        )
                        v0_s, v1_s, v2_s, v3_s = self._reduce_4warps_smem(acc, warp, lane, red_smem)
                        if warp == Int32(0):
                            for sub_t in cutlass.range_constexpr(2):
                                tok = quad * Int32(2) + Int32(sub_t)
                                if tok < Int32(self.batch_size):
                                    va = v0_s if cutlass.const_expr(sub_t == 0) else v1_s
                                    vb = v2_s if cutlass.const_expr(sub_t == 0) else v3_s
                                    dst = proj_base + Int64(tok) * Int64(GDN_QKVZ_OUT * 2)
                                    st_global_u16(dst + Int64(row_a * 2), _f32_to_bf16_bits(va))
                                    st_global_u16(dst + Int64(row_b * 2), _f32_to_bf16_bits(vb))
                    else:
                        ba_tile = t_g - Int32(512)
                        row_a = ba_tile * Int32(16) + group
                        row_b = row_a + Int32(8)
                        self._mma_k1024_smem(
                            xn_smem, wba_ptr, sqkvz_ptr, row_a, row_b, warp, group, quad, acc, True
                        )
                        v0_s, v1_s, v2_s, v3_s = self._reduce_4warps_smem(acc, warp, lane, red_smem)
                        if warp == Int32(0):
                            for sub_t in cutlass.range_constexpr(2):
                                tok = quad * Int32(2) + Int32(sub_t)
                                if tok < Int32(self.batch_size):
                                    va = v0_s if cutlass.const_expr(sub_t == 0) else v1_s
                                    vb = v2_s if cutlass.const_expr(sub_t == 0) else v3_s
                                    dst = ba_base + Int64(tok) * Int64(GDN_BA_OUT * 2)
                                    st_global_u16(dst + Int64(row_a * 2), _f32_to_bf16_bits(va))
                                    st_global_u16(dst + Int64(row_b * 2), _f32_to_bf16_bits(vb))
                    t_g = t_g + gdim
                bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

                if layer > Int32(0):
                    self._commit_res(res_base, res_tmp_base, bid, tid, gdim)

                # GDN Stage 2: Split-V=16 Fused Conv1D + SiLU + L2-Norm + FP32 GDN Recurrence!
                # Total tasks = B * 16 heads * 16 V-splits (256 CTAs @ B=1 -> 1 wave!).
                # Q/K conv_state is READ-ONLY here (shifted race-free in Stage 3!);
                # each v_tile owns 8 DISJOINT V conv_state channels and shifts them in place.
                total_gdn_tasks = Int32(self.batch_size * GDN_HEADS * GDN_V_SPLITS)
                g_task = bid
                while g_task < total_gdn_tasks:
                    v_tile = g_task & Int32(15)
                    sh = g_task >> Int32(4)
                    head = sh & Int32(15)
                    seq = sh >> Int32(4)

                    tok_start = _ld_global_nc_i32(qsl_base + Int64(seq * 4))
                    tok_end = _ld_global_nc_i32(qsl_base + Int64((seq + Int32(1)) * 4))
                    slot = _ld_global_nc_i64(srow_base + Int64(seq * 8))
                    fresh = _ld_global_nc_u8_i32(fresh_base + Int64(seq))

                    if (seq < live_seqs) & (tok_end > tok_start) & (slot > Int64(0)):
                        tok = tok_start
                        qkvz_row = proj_base + Int64(tok) * Int64(GDN_QKVZ_OUT * 2)
                        cs_slot_base = pool_base + slot * state_row_bytes + conv_off
                        rs_head_base = (
                            pool_base + slot * state_row_bytes + rec_off + Int64(head * 128 * 128 * 4)
                        )

                        # Compute Q[tid] and K[tid] conv1d + SiLU (128 threads = 1 elem/thread)
                        q_ch = head * Int32(128) + tid
                        k_ch = Int32(2048) + q_ch
                        qx = _ld_global_cg_u16_to_f32(qkvz_row + Int64(q_ch * 2))
                        kx = _ld_global_cg_u16_to_f32(qkvz_row + Int64(k_ch * 2))
                        qs0 = Float32(0.0)
                        qs1 = Float32(0.0)
                        qs2 = Float32(0.0)
                        ks0 = Float32(0.0)
                        ks1 = Float32(0.0)
                        ks2 = Float32(0.0)
                        if fresh == Int32(0):
                            qcs = cs_slot_base + Int64(q_ch * 3 * 2)
                            kcs = cs_slot_base + Int64(k_ch * 3 * 2)
                            qs0 = _ld_global_cg_u16_to_f32(qcs)
                            qs1 = _ld_global_cg_u16_to_f32(qcs + Int64(2))
                            qs2 = _ld_global_cg_u16_to_f32(qcs + Int64(4))
                            ks0 = _ld_global_cg_u16_to_f32(kcs)
                            ks1 = _ld_global_cg_u16_to_f32(kcs + Int64(2))
                            ks2 = _ld_global_cg_u16_to_f32(kcs + Int64(4))
                        qw_lo, qw_hi = ld_global_nc_v2_u32(conv_w_ptr + Int64(q_ch * 4 * 2))
                        qw0, qw1 = _unpack_bf16x2_to_f32x2(qw_lo)
                        qw2, qw3 = _unpack_bf16x2_to_f32x2(qw_hi)
                        q_conv = Float32(BFloat16(qs0 * qw0 + qs1 * qw1 + qs2 * qw2 + qx * qw3))
                        q_act = Float32(
                            BFloat16(
                                q_conv * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-q_conv, fastmath=False))
                            )
                        )
                        gdn_q_s[tid] = q_act

                        kw_lo, kw_hi = ld_global_nc_v2_u32(conv_w_ptr + Int64(k_ch * 4 * 2))
                        kw0, kw1 = _unpack_bf16x2_to_f32x2(kw_lo)
                        kw2, kw3 = _unpack_bf16x2_to_f32x2(kw_hi)
                        k_conv = Float32(BFloat16(ks0 * kw0 + ks1 * kw1 + ks2 * kw2 + kx * kw3))
                        k_act = Float32(
                            BFloat16(
                                k_conv * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-k_conv, fastmath=False))
                            )
                        )
                        gdn_k_s[tid] = k_act

                        # Compute 8 disjoint V channels for this v_tile + shift V conv_state in place
                        if tid < Int32(8):
                            v_row = v_tile * Int32(8) + tid
                            v_ch = Int32(4096) + head * Int32(128) + v_row
                            vx = _ld_global_cg_u16_to_f32(qkvz_row + Int64(v_ch * 2))
                            vcs = cs_slot_base + Int64(v_ch * 3 * 2)
                            vs0 = Float32(0.0)
                            vs1 = Float32(0.0)
                            vs2 = Float32(0.0)
                            if fresh == Int32(0):
                                vs0 = _ld_global_cg_u16_to_f32(vcs)
                                vs1 = _ld_global_cg_u16_to_f32(vcs + Int64(2))
                                vs2 = _ld_global_cg_u16_to_f32(vcs + Int64(4))
                            vw_lo, vw_hi = ld_global_nc_v2_u32(conv_w_ptr + Int64(v_ch * 4 * 2))
                            vw0, vw1 = _unpack_bf16x2_to_f32x2(vw_lo)
                            vw2, vw3 = _unpack_bf16x2_to_f32x2(vw_hi)
                            v_conv = Float32(BFloat16(vs0 * vw0 + vs1 * vw1 + vs2 * vw2 + vx * vw3))
                            v_act = Float32(
                                BFloat16(
                                    v_conv * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-v_conv, fastmath=False))
                                )
                            )
                            gdn_v_s[tid] = v_act
                            st_global_u16(vcs, _f32_to_bf16_bits(vs1))
                            st_global_u16(vcs + Int64(2), _f32_to_bf16_bits(vs2))
                            st_global_u16(vcs + Int64(4), _f32_to_bf16_bits(vx))
                        cute.arch.sync_threads()

                        # Warp 0: Q L2-norm; Warp 1: K L2-norm; Thread 64: scalar decay & beta
                        if warp == Int32(0):
                            qs = Float32(0.0)
                            for j in cutlass.range_constexpr(4):
                                qv = Float32(gdn_q_s[lane + Int32(j * 32)])
                                qs = qs + qv * qv
                            for off in (16, 8, 4, 2, 1):
                                qs = qs + _shfl_xor_f32(qs, Int32(off))
                            q_sc = cute.math.rsqrt(qs + Float32(1e-6), fastmath=False) * Float32(GDN_SCALE)
                            for j in cutlass.range_constexpr(4):
                                idx_c = lane + Int32(j * 32)
                                gdn_q_s[idx_c] = Float32(gdn_q_s[idx_c]) * q_sc
                        elif warp == Int32(1):
                            ks = Float32(0.0)
                            for j in cutlass.range_constexpr(4):
                                kv = Float32(gdn_k_s[lane + Int32(j * 32)])
                                ks = ks + kv * kv
                            for off in (16, 8, 4, 2, 1):
                                ks = ks + _shfl_xor_f32(ks, Int32(off))
                            k_sc = cute.math.rsqrt(ks + Float32(1e-6), fastmath=False)
                            for j in cutlass.range_constexpr(4):
                                idx_c = lane + Int32(j * 32)
                                gdn_k_s[idx_c] = Float32(gdn_k_s[idx_c]) * k_sc
                        elif tid == Int32(64):
                            ba_row = ba_base + Int64(tok) * Int64(GDN_BA_OUT * 2)
                            b_val = _ld_global_cg_u16_to_f32(ba_row + Int64(head * 2))
                            a_val = _ld_global_cg_u16_to_f32(ba_row + Int64((16 + head) * 2))
                            a_log_v = ld_global_nc_f32(alog_ptr + Int64(head * 4))
                            dt_v = ld_global_nc_f32(dt_ptr + Int64(head * 4))
                            sp_in = a_val + dt_v
                            sp = sp_in
                            if sp_in <= Float32(20.0):
                                sp = cute.math.log1p(cute.math.exp(sp_in, fastmath=False), fastmath=False)
                            gdn_p_s[0] = cute.math.exp(-cute.math.exp(a_log_v, fastmath=False) * sp, fastmath=False)
                            gdn_p_s[1] = Float32(
                                BFloat16(cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-b_val, fastmath=False)))
                            )
                        cute.arch.sync_threads()

                        # FP32 GDN state update: 128 threads = 8 V-rows x 16 K-lanes (8 K-elems/thread!)
                        decay = Float32(gdn_p_s[0])
                        beta = Float32(gdn_p_s[1])
                        v_local = tid >> Int32(4)  # 0..7
                        k_lane = tid & Int32(15)   # 0..15
                        v_row = v_tile * Int32(8) + v_local
                        v_val = Float32(gdn_v_s[v_local])
                        st_row_ptr = rs_head_base + Int64(v_row * 128 * 4)

                        c0 = k_lane * Int32(4)
                        c1 = Int32(64) + c0
                        s0, s1, s2, s3 = ld_global_v4_f32(st_row_ptr + Int64(c0 * 4))
                        s4, s5, s6, s7 = ld_global_v4_f32(st_row_ptr + Int64(c1 * 4))
                        s0, s1, s2, s3 = s0 * decay, s1 * decay, s2 * decay, s3 * decay
                        s4, s5, s6, s7 = s4 * decay, s5 * decay, s6 * decay, s7 * decay

                        dot = (
                            s0 * Float32(gdn_k_s[c0]) + s1 * Float32(gdn_k_s[c0 + Int32(1)])
                            + s2 * Float32(gdn_k_s[c0 + Int32(2)]) + s3 * Float32(gdn_k_s[c0 + Int32(3)])
                            + s4 * Float32(gdn_k_s[c1]) + s5 * Float32(gdn_k_s[c1 + Int32(1)])
                            + s6 * Float32(gdn_k_s[c1 + Int32(2)]) + s7 * Float32(gdn_k_s[c1 + Int32(3)])
                        )
                        dot = dot + _shfl_xor_f32(dot, Int32(8))
                        dot = dot + _shfl_xor_f32(dot, Int32(4))
                        dot = dot + _shfl_xor_f32(dot, Int32(2))
                        dot = dot + _shfl_xor_f32(dot, Int32(1))
                        delta = (v_val - dot) * beta

                        ns0 = s0 + delta * Float32(gdn_k_s[c0])
                        ns1 = s1 + delta * Float32(gdn_k_s[c0 + Int32(1)])
                        ns2 = s2 + delta * Float32(gdn_k_s[c0 + Int32(2)])
                        ns3 = s3 + delta * Float32(gdn_k_s[c0 + Int32(3)])
                        ns4 = s4 + delta * Float32(gdn_k_s[c1])
                        ns5 = s5 + delta * Float32(gdn_k_s[c1 + Int32(1)])
                        ns6 = s6 + delta * Float32(gdn_k_s[c1 + Int32(2)])
                        ns7 = s7 + delta * Float32(gdn_k_s[c1 + Int32(3)])
                        st_global_v4_f32(st_row_ptr + Int64(c0 * 4), ns0, ns1, ns2, ns3)
                        st_global_v4_f32(st_row_ptr + Int64(c1 * 4), ns4, ns5, ns6, ns7)

                        o_acc = (
                            ns0 * Float32(gdn_q_s[c0]) + ns1 * Float32(gdn_q_s[c0 + Int32(1)])
                            + ns2 * Float32(gdn_q_s[c0 + Int32(2)]) + ns3 * Float32(gdn_q_s[c0 + Int32(3)])
                            + ns4 * Float32(gdn_q_s[c1]) + ns5 * Float32(gdn_q_s[c1 + Int32(1)])
                            + ns6 * Float32(gdn_q_s[c1 + Int32(2)]) + ns7 * Float32(gdn_q_s[c1 + Int32(3)])
                        )
                        o_acc = o_acc + _shfl_xor_f32(o_acc, Int32(8))
                        o_acc = o_acc + _shfl_xor_f32(o_acc, Int32(4))
                        o_acc = o_acc + _shfl_xor_f32(o_acc, Int32(2))
                        o_acc = o_acc + _shfl_xor_f32(o_acc, Int32(1))
                        if k_lane == Int32(0):
                            rec_dst = mid_base + (Int64(tok) * Int64(GDN_V_DIM) + Int64(head * 128 + v_row)) * Int64(2)
                            st_global_u16(rec_dst, _f32_to_bf16_bits(o_acc))
                    cute.arch.sync_threads()
                    g_task = g_task + gdim
                bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

                # GDN Stage 3: Qwen3_5RMSNormGated(silu) + race-free Q/K conv_state shift + tail zeroing
                sh_task = bid
                while sh_task < Int32(self.batch_size * GDN_HEADS):
                    seq = sh_task >> Int32(4)
                    head = sh_task & Int32(15)
                    tok_start = _ld_global_nc_i32(qsl_base + Int64(seq * 4))
                    tok_end = _ld_global_nc_i32(qsl_base + Int64((seq + Int32(1)) * 4))
                    slot = _ld_global_nc_i64(srow_base + Int64(seq * 8))
                    fresh = _ld_global_nc_u8_i32(fresh_base + Int64(seq))

                    has_tok = (seq < live_seqs) & (tok_end > tok_start)
                    active = has_tok & (slot > Int64(0))
                    if has_tok and not active:
                        if warp == Int32(0):
                            z_dst = out_in_base + (Int64(tok_start) * Int64(GDN_V_DIM) + Int64(head * 128 + lane * 4)) * Int64(2)
                            st_global_v2_u32(z_dst, Uint32(0), Uint32(0))
                    if active:
                        tok = tok_start
                        # 1) All 128 threads shift Q[128] and K[128] conv_state channels (race-free after barrier!)
                        qkvz_row = proj_base + Int64(tok) * Int64(GDN_QKVZ_OUT * 2)
                        cs_slot_base = pool_base + slot * state_row_bytes + conv_off
                        for seg in cutlass.range_constexpr(2):
                            ch = Int32(seg * 2048) + head * Int32(128) + tid
                            x_raw = _ld_global_cg_u16_to_f32(qkvz_row + Int64(ch * 2))
                            cs_addr = cs_slot_base + Int64(ch * 3 * 2)
                            s1 = Float32(0.0)
                            s2 = Float32(0.0)
                            if fresh == Int32(0):
                                s1 = _ld_global_cg_u16_to_f32(cs_addr + Int64(2))
                                s2 = _ld_global_cg_u16_to_f32(cs_addr + Int64(4))
                            st_global_u16(cs_addr, _f32_to_bf16_bits(s1))
                            st_global_u16(cs_addr + Int64(2), _f32_to_bf16_bits(s2))
                            st_global_u16(cs_addr + Int64(4), _f32_to_bf16_bits(x_raw))

                        # 2) Warp 0 applies Qwen3_5RMSNormGated(rec_out, z, norm_w, silu) -> out_in_base
                        if warp == Int32(0):
                            col0 = lane * Int32(4)
                            o_addr = mid_base + (Int64(tok) * Int64(GDN_V_DIM) + Int64(head * 128 + col0)) * Int64(2)
                            ol, oh = ld_global_v2_u32(o_addr)
                            ov0, ov1 = _unpack_bf16x2_to_f32x2(ol)
                            ov2, ov3 = _unpack_bf16x2_to_f32x2(oh)
                            ss = ov0 * ov0 + ov1 * ov1 + ov2 * ov2 + ov3 * ov3
                            for off in (16, 8, 4, 2, 1):
                                ss = ss + _shfl_xor_f32(ss, Int32(off))
                            inv_r = cute.math.rsqrt(ss * Float32(1.0 / 128.0) + Float32(RMS_EPS), fastmath=False)

                            nwl, nwh = ld_global_nc_v2_u32(gnorm_ptr + Int64(col0 * 2))
                            nw0, nw1 = _unpack_bf16x2_to_f32x2(nwl)
                            nw2, nw3 = _unpack_bf16x2_to_f32x2(nwh)

                            z_addr = qkvz_row + Int64((6144 + head * 128 + col0) * 2)
                            zl, zh = ld_global_v2_u32(z_addr)
                            z0, z1 = _unpack_bf16x2_to_f32x2(zl)
                            z2, z3 = _unpack_bf16x2_to_f32x2(zh)

                            y0 = Float32(BFloat16(BFloat16(ov0 * inv_r) * BFloat16(nw0))) * (
                                z0 * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-z0, fastmath=False))
                            )
                            y1 = Float32(BFloat16(BFloat16(ov1 * inv_r) * BFloat16(nw1))) * (
                                z1 * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-z1, fastmath=False))
                            )
                            y2 = Float32(BFloat16(BFloat16(ov2 * inv_r) * BFloat16(nw2))) * (
                                z2 * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-z2, fastmath=False))
                            )
                            y3 = Float32(BFloat16(BFloat16(ov3 * inv_r) * BFloat16(nw3))) * (
                                z3 * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-z3, fastmath=False))
                            )
                            dst_g = out_in_base + (Int64(tok) * Int64(GDN_V_DIM) + Int64(head * 128 + col0)) * Int64(2)
                            st_global_v2_u32(
                                dst_g,
                                _pack_f32x2_to_bf16x2_exact(y0, y1),
                                _pack_f32x2_to_bf16x2_exact(y2, y3),
                            )

                    if seq >= live_tokens and seq < Int32(self.batch_size) and warp == Int32(0):
                        t_dst = out_in_base + (Int64(seq) * Int64(GDN_V_DIM) + Int64(head * 128 + lane * 4)) * Int64(2)
                        st_global_v2_u32(t_dst, Uint32(0), Uint32(0))
                    sh_task = sh_task + gdim
                bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

                # GDN Stage 4: out_proj [1024, 2048] (split_k=4 -> 256 tiles)
                ot = bid
                while ot < Int32(64 * self.o_split_k):
                    n_tile = ot >> Int32(2)
                    ks = ot & Int32(3)
                    row_a = n_tile * Int32(16) + group
                    row_b = row_a + Int32(8)
                    acc[0] = Float32(0.0)
                    acc[1] = Float32(0.0)
                    acc[2] = Float32(0.0)
                    acc[3] = Float32(0.0)
                    chunk128 = ks * Int32(4) + warp
                    self._mma_k128_gmem(
                        out_in_base, wgo_ptr, sgo_ptr, row_a, row_b, chunk128, group, quad, acc, GDN_V_DIM, 16
                    )
                    v0_s, v1_s, v2_s, v3_s = self._reduce_4warps_smem(acc, warp, lane, red_smem)
                    if warp == Int32(0):
                        for sub_t in cutlass.range_constexpr(2):
                            tok = quad * Int32(2) + Int32(sub_t)
                            if tok < Int32(self.batch_size):
                                oa = v0_s if cutlass.const_expr(sub_t == 0) else v1_s
                                ob = v2_s if cutlass.const_expr(sub_t == 0) else v3_s
                                dst_o = ofp32_base + (
                                    Int64(tok) * Int64(self.o_split_k) + Int64(ks)
                                ) * Int64(HIDDEN * 4)
                                st_global_f32(dst_o + Int64(row_a * 4), oa)
                                st_global_f32(dst_o + Int64(row_b * 4), ob)
                    ot = ot + gdim
                bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

            else:
                # ==============================================================
                # FULL GQA ATTENTION LAYER (6 layers: full_idx = layer >> 2)
                # ==============================================================
                fi = Int64(layer >> Int32(2))
                wqgkv_ptr = Int64(w_full_qgkv_all.toint()) + fi * Int64(w_qgkv_stride)
                sqgkv_ptr = Int64(s_full_qgkv_all.toint()) + fi * Int64(S_FULL_QGKV_BYTES)
                wfo_ptr = Int64(w_full_o_all.toint()) + fi * Int64(w_full_o_stride)
                sfo_ptr = Int64(s_full_o_all.toint()) + fi * Int64(S_FULL_O_BYTES)
                qn_ptr = Int64(full_q_norm_all.toint()) + fi * Int64(FULL_QKNORM_BYTES)
                kn_ptr = Int64(full_k_norm_all.toint()) + fi * Int64(FULL_QKNORM_BYTES)
                k_cache_ptr = kv_ptrs[Int32(fi)]
                v_cache_ptr = kv_ptrs[Int32(fi) + Int32(6)]

                # Full Stage 1: qgkv_proj [5120, 1024] (320 tiles)
                tf = bid
                while tf < Int32(320):
                    row_a = tf * Int32(16) + group
                    row_b = row_a + Int32(8)
                    acc[0] = Float32(0.0)
                    acc[1] = Float32(0.0)
                    acc[2] = Float32(0.0)
                    acc[3] = Float32(0.0)
                    self._mma_k1024_smem(
                        xn_smem, wqgkv_ptr, sqgkv_ptr, row_a, row_b, warp, group, quad, acc, False
                    )
                    v0_s, v1_s, v2_s, v3_s = self._reduce_4warps_smem(acc, warp, lane, red_smem)
                    if warp == Int32(0):
                        for sub_t in cutlass.range_constexpr(2):
                            tok = quad * Int32(2) + Int32(sub_t)
                            if tok < Int32(self.batch_size):
                                va = v0_s if cutlass.const_expr(sub_t == 0) else v1_s
                                vb = v2_s if cutlass.const_expr(sub_t == 0) else v3_s
                                dst = proj_base + Int64(tok) * Int64(QGKV_OUT * 2)
                                st_global_u16(dst + Int64(row_a * 2), _f32_to_bf16_bits(va))
                                st_global_u16(dst + Int64(row_b * 2), _f32_to_bf16_bits(vb))
                    tf = tf + gdim
                bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

                if layer > Int32(0):
                    self._commit_res(res_base, res_tmp_base, bid, tid, gdim)

                # Full Stage 2: 0-SMEM Zero-Centered Q/K RMSNorm(256) + 1D Partial RoPE(64/256) + KV Scatter
                # 1 warp = 1 (tok, head_in_0..9); 4 warps/CTA -> total tasks = B * 10 warps.
                w_task = bid * Int32(4) + warp
                total_w_tasks = Int32(self.batch_size * 10)
                while w_task < total_w_tasks:
                    tok = w_task // Int32(10)
                    wh = w_task % Int32(10)
                    qgkv_row = proj_base + Int64(tok) * Int64(QGKV_OUT * 2)
                    p_val = _ld_global_nc_i64(Int64(rope_pos.toint()) + Int64(tok * 8))
                    if p_val < Int64(0):
                        p_val = Int64(0)
                    sl = _ld_global_nc_i64(Int64(slots.toint()) + Int64(tok * 8))

                    is_q = wh < Int32(8)
                    src_a = Int64(0)
                    nw_a = Int64(0)
                    if is_q:
                        src_a = qgkv_row + Int64(wh * 256 * 2 + lane * 16)
                        nw_a = qn_ptr + Int64(lane * 16)
                    else:
                        kh = wh - Int32(8)
                        src_a = qgkv_row + Int64((4096 + kh * 256) * 2 + lane * 16)
                        nw_a = kn_ptr + Int64(lane * 16)

                    x0, x1, x2, x3 = ld_global_cg_v4_u32(src_a)
                    xp = (x0, x1, x2, x3)
                    w0, w1, w2, w3 = ld_global_nc_v4_u32(nw_a)
                    wp = (w0, w1, w2, w3)

                    vals = cute.make_rmem_tensor((8,), Float32)
                    ss = Float32(0.0)
                    for i in cutlass.range_constexpr(4):
                        a0, a1 = _unpack_bf16x2_to_f32x2(xp[i])
                        vals[2 * i] = a0
                        vals[2 * i + 1] = a1
                        ss = ss + a0 * a0 + a1 * a1
                    for off in (16, 8, 4, 2, 1):
                        ss = ss + _shfl_xor_f32(ss, Int32(off))
                    inv_r = cute.math.rsqrt(ss * Float32(1.0 / 256.0) + Float32(RMS_EPS), fastmath=False)
                    for i in cutlass.range_constexpr(4):
                        g0, g1 = _unpack_bf16x2_to_f32x2(wp[i])
                        np_p = _pack_f32x2_to_bf16x2_exact(
                            vals[2 * i] * inv_r * (Float32(1.0) + g0),
                            vals[2 * i + 1] * inv_r * (Float32(1.0) + g1),
                        )
                        vals[2 * i], vals[2 * i + 1] = _unpack_bf16x2_to_f32x2(np_p)

                    # Partial RoPE on dims 0..63 (lanes 0..7) via single shfl_xor(4)
                    partners = cute.make_rmem_tensor((8,), Float32)
                    for i in cutlass.range_constexpr(8):
                        partners[i] = _shfl_xor_f32(vals[i], Int32(4))
                    if lane < Int32(8):
                        pair_base = (lane & Int32(3)) * Int32(8)
                        in_first_half = lane < Int32(4)
                        for i in cutlass.range_constexpr(8):
                            freq = ld_global_nc_f32(inv_base + Int64((pair_base + Int32(i)) * 4))
                            ang = Float32(p_val) * freq
                            cv = Float32(BFloat16(cute.math.cos(ang)))
                            sv = Float32(BFloat16(cute.math.sin(ang)))
                            part = -partners[i] if in_first_half else partners[i]
                            vals[i] = Float32(BFloat16(Float32(BFloat16(vals[i] * cv)) + Float32(BFloat16(part * sv))))

                    if is_q:
                        dst_q = mid_base + (Int64(tok) * Int64(Q_HEADS) + Int64(wh)) * Int64(HEAD_DIM * 2) + Int64(lane * 16)
                        st_global_v4_u32(
                            dst_q,
                            _pack_f32x2_to_bf16x2_exact(vals[0], vals[1]),
                            _pack_f32x2_to_bf16x2_exact(vals[2], vals[3]),
                            _pack_f32x2_to_bf16x2_exact(vals[4], vals[5]),
                            _pack_f32x2_to_bf16x2_exact(vals[6], vals[7]),
                        )
                    elif (sl >= Int64(0)) & (sl < total_kv_slots):
                        kh = wh - Int32(8)
                        v_src = qgkv_row + Int64((4608 + kh * 256) * 2 + lane * 16)
                        v0_u, v1_u, v2_u, v3_u = ld_global_cg_v4_u32(v_src)
                        if cutlass.const_expr(self.kv_fp8):
                            kv_off = (sl * Int64(KV_HEADS) + Int64(kh)) * Int64(HEAD_DIM) + Int64(lane * 8)
                            for i in cutlass.range_constexpr(8):
                                st_global_u8(k_cache_ptr + kv_off + Int64(i), Uint8(cvt_f32_to_e4m3(vals[i])))
                            vp_u = (v0_u, v1_u, v2_u, v3_u)
                            for i in cutlass.range_constexpr(4):
                                vv0, vv1 = _unpack_bf16x2_to_f32x2(vp_u[i])
                                st_global_u8(v_cache_ptr + kv_off + Int64(2 * i), Uint8(cvt_f32_to_e4m3(vv0)))
                                st_global_u8(v_cache_ptr + kv_off + Int64(2 * i + 1), Uint8(cvt_f32_to_e4m3(vv1)))
                        else:
                            kv_off = (sl * Int64(KV_HEADS) + Int64(kh)) * Int64(HEAD_DIM * 2) + Int64(lane * 16)
                            st_global_v4_u32(
                                k_cache_ptr + kv_off,
                                _pack_f32x2_to_bf16x2_exact(vals[0], vals[1]),
                                _pack_f32x2_to_bf16x2_exact(vals[2], vals[3]),
                                _pack_f32x2_to_bf16x2_exact(vals[4], vals[5]),
                                _pack_f32x2_to_bf16x2_exact(vals[6], vals[7]),
                            )
                            st_global_v4_u32(v_cache_ptr + kv_off, v0_u, v1_u, v2_u, v3_u)
                    w_task = w_task + gdim * Int32(4)
                bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

                # Full Stage 3: Dynamic 4-Warp Split-KV Paged GQA Attention (4 Q heads/KV head = exact 4 warps!)
                total_attn_tasks = Int32(self.batch_size * KV_HEADS * self.splits)
                a_task = bid
                while a_task < total_attn_tasks:
                    s_id = a_task % Int32(self.splits)
                    grp_id = a_task // Int32(self.splits)
                    kv_h = grp_id % Int32(KV_HEADS)
                    seq = grp_id // Int32(KV_HEADS)

                    tok_start = _ld_global_nc_i32(qsl_base + Int64(seq * 4))
                    tok_end = _ld_global_nc_i32(qsl_base + Int64((seq + Int32(1)) * 4))
                    seq_len = _ld_global_nc_i32(Int64(lengths.toint()) + Int64(seq * 4))
                    act_splits = cutlass.min(Int32(self.splits), cutlass.max(Int32(1), (seq_len + Int32(31)) // Int32(32)))

                    if (seq < live_seqs) & (tok_end > tok_start) & (s_id < act_splits):
                        q_h = kv_h * Int32(4) + warp
                        q_addr = mid_base + (Int64(tok_start) * Int64(Q_HEADS) + Int64(q_h)) * Int64(HEAD_DIM * 2) + Int64(lane * 16)
                        qu0, qu1, qu2, qu3 = ld_global_cg_v4_u32(q_addr)
                        q0, q1 = _unpack_bf16x2_to_f32x2(qu0)
                        q2, q3 = _unpack_bf16x2_to_f32x2(qu1)
                        q4, q5 = _unpack_bf16x2_to_f32x2(qu2)
                        q6, q7 = _unpack_bf16x2_to_f32x2(qu3)
                        sc_a = Float32(ATTN_SCALE)
                        q0, q1, q2, q3 = q0 * sc_a, q1 * sc_a, q2 * sc_a, q3 * sc_a
                        q4, q5, q6, q7 = q4 * sc_a, q5 * sc_a, q6 * sc_a, q7 * sc_a

                        m_val = Float32(-1e30)
                        l_val = Float32(0.0)
                        o0, o1, o2, o3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                        o4, o5, o6, o7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

                        if seq_len > Int32(0):
                            tps = (seq_len + act_splits - Int32(1)) // act_splits
                            t_start = s_id * tps
                            t_end = cutlass.min(seq_len, t_start + tps)
                            pt_row = pt_base + Int64(seq) * Int64(self.page_table_stride) * Int64(4)

                            t_cur = t_start
                            while t_cur < t_end:
                                tile_n = cutlass.min(Int32(8), t_end - t_cur)
                                ti = tid >> Int32(4)   # 0..7
                                ch = tid & Int32(15)   # 0..15 (16 elems/thread)
                                if ti < tile_n:
                                    t_pos = t_cur + ti
                                    pg_idx = t_pos // Int32(PAGE_TOKENS)
                                    pg_off = t_pos % Int32(PAGE_TOKENS)
                                    sm_off = ti * Int32(128) + ch * Int32(8)
                                    phys_pg = Int64(-1)
                                    if (pg_idx >= Int32(0)) & (pg_idx < page_table_cols):
                                        phys_pg = Int64(_ld_global_i32(pt_row + Int64(pg_idx) * Int64(4)))
                                    if (phys_pg >= Int64(0)) & (phys_pg < Int64(num_pages)):
                                        sl_idx = phys_pg * Int64(PAGE_TOKENS) + Int64(pg_off)
                                        if cutlass.const_expr(self.kv_fp8):
                                            kv_b = (sl_idx * Int64(KV_HEADS) + Int64(kv_h)) * Int64(HEAD_DIM) + Int64(ch * 16)
                                            kp0, kp1, kp2, kp3 = ld_global_cg_v4_u32(k_cache_ptr + kv_b)
                                            vp0, vp1, vp2, vp3 = ld_global_cg_v4_u32(v_cache_ptr + kv_b)
                                            k_smem[sm_off + Int32(0)], k_smem[sm_off + Int32(1)] = _e4m3x4_to_bf16x2x2(kp0)
                                            k_smem[sm_off + Int32(2)], k_smem[sm_off + Int32(3)] = _e4m3x4_to_bf16x2x2(kp1)
                                            k_smem[sm_off + Int32(4)], k_smem[sm_off + Int32(5)] = _e4m3x4_to_bf16x2x2(kp2)
                                            k_smem[sm_off + Int32(6)], k_smem[sm_off + Int32(7)] = _e4m3x4_to_bf16x2x2(kp3)
                                            v_smem[sm_off + Int32(0)], v_smem[sm_off + Int32(1)] = _e4m3x4_to_bf16x2x2(vp0)
                                            v_smem[sm_off + Int32(2)], v_smem[sm_off + Int32(3)] = _e4m3x4_to_bf16x2x2(vp1)
                                            v_smem[sm_off + Int32(4)], v_smem[sm_off + Int32(5)] = _e4m3x4_to_bf16x2x2(vp2)
                                            v_smem[sm_off + Int32(6)], v_smem[sm_off + Int32(7)] = _e4m3x4_to_bf16x2x2(vp3)
                                        else:
                                            kv_b = (sl_idx * Int64(KV_HEADS) + Int64(kv_h)) * Int64(HEAD_DIM * 2) + Int64(ch * 32)
                                            ka0, ka1, ka2, ka3 = ld_global_cg_v4_u32(k_cache_ptr + kv_b)
                                            kb0, kb1, kb2, kb3 = ld_global_cg_v4_u32(k_cache_ptr + kv_b + Int64(16))
                                            va0, va1, va2, va3 = ld_global_cg_v4_u32(v_cache_ptr + kv_b)
                                            vb0, vb1, vb2, vb3 = ld_global_cg_v4_u32(v_cache_ptr + kv_b + Int64(16))
                                            k_smem[sm_off + Int32(0)] = ka0
                                            k_smem[sm_off + Int32(1)] = ka1
                                            k_smem[sm_off + Int32(2)] = ka2
                                            k_smem[sm_off + Int32(3)] = ka3
                                            k_smem[sm_off + Int32(4)] = kb0
                                            k_smem[sm_off + Int32(5)] = kb1
                                            k_smem[sm_off + Int32(6)] = kb2
                                            k_smem[sm_off + Int32(7)] = kb3
                                            v_smem[sm_off + Int32(0)] = va0
                                            v_smem[sm_off + Int32(1)] = va1
                                            v_smem[sm_off + Int32(2)] = va2
                                            v_smem[sm_off + Int32(3)] = va3
                                            v_smem[sm_off + Int32(4)] = vb0
                                            v_smem[sm_off + Int32(5)] = vb1
                                            v_smem[sm_off + Int32(6)] = vb2
                                            v_smem[sm_off + Int32(7)] = vb3
                                    else:
                                        for z_i in cutlass.range_constexpr(8):
                                            k_smem[sm_off + Int32(z_i)] = Uint32(0)
                                            v_smem[sm_off + Int32(z_i)] = Uint32(0)
                                cute.arch.sync_threads()

                                if tile_n == Int32(8):
                                    for grp4 in cutlass.range_constexpr(2):
                                        t0_i = Int32(grp4 * 4)
                                        s_dots = cute.make_rmem_tensor((4,), Float32)
                                        for j in cutlass.range_constexpr(4):
                                            sm_idx = (t0_i + Int32(j)) * Int32(128) + lane * Int32(4)
                                            kk0, kk1 = _unpack_bf16x2_to_f32x2(k_smem[sm_idx])
                                            kk2, kk3 = _unpack_bf16x2_to_f32x2(k_smem[sm_idx + Int32(1)])
                                            kk4, kk5 = _unpack_bf16x2_to_f32x2(k_smem[sm_idx + Int32(2)])
                                            kk6, kk7 = _unpack_bf16x2_to_f32x2(k_smem[sm_idx + Int32(3)])
                                            d_v = (
                                                q0 * kk0 + q1 * kk1 + q2 * kk2 + q3 * kk3
                                                + q4 * kk4 + q5 * kk5 + q6 * kk6 + q7 * kk7
                                            )
                                            for off in (16, 8, 4, 2, 1):
                                                d_v = d_v + _shfl_xor_f32(d_v, Int32(off))
                                            s_dots[j] = d_v
                                        m4 = fmax_f32(fmax_f32(s_dots[0], s_dots[1]), fmax_f32(s_dots[2], s_dots[3]))
                                        m_new = fmax_f32(m_val, m4)
                                        alpha = _fast_exp2_f32((m_val - m_new) * Float32(LOG2E))
                                        o0, o1, o2, o3 = o0 * alpha, o1 * alpha, o2 * alpha, o3 * alpha
                                        o4, o5, o6, o7 = o4 * alpha, o5 * alpha, o6 * alpha, o7 * alpha
                                        l_val = l_val * alpha
                                        m_val = m_new
                                        for j in cutlass.range_constexpr(4):
                                            p_w = _fast_exp2_f32((s_dots[j] - m_new) * Float32(LOG2E))
                                            l_val = l_val + p_w
                                            sm_idx = (t0_i + Int32(j)) * Int32(128) + lane * Int32(4)
                                            vv0, vv1 = _unpack_bf16x2_to_f32x2(v_smem[sm_idx])
                                            vv2, vv3 = _unpack_bf16x2_to_f32x2(v_smem[sm_idx + Int32(1)])
                                            vv4, vv5 = _unpack_bf16x2_to_f32x2(v_smem[sm_idx + Int32(2)])
                                            vv6, vv7 = _unpack_bf16x2_to_f32x2(v_smem[sm_idx + Int32(3)])
                                            o0 = o0 + p_w * vv0
                                            o1 = o1 + p_w * vv1
                                            o2 = o2 + p_w * vv2
                                            o3 = o3 + p_w * vv3
                                            o4 = o4 + p_w * vv4
                                            o5 = o5 + p_w * vv5
                                            o6 = o6 + p_w * vv6
                                            o7 = o7 + p_w * vv7
                                else:
                                    ti_l = Int32(0)
                                    while ti_l < tile_n:
                                        sm_idx = ti_l * Int32(128) + lane * Int32(4)
                                        kk0, kk1 = _unpack_bf16x2_to_f32x2(k_smem[sm_idx])
                                        kk2, kk3 = _unpack_bf16x2_to_f32x2(k_smem[sm_idx + Int32(1)])
                                        kk4, kk5 = _unpack_bf16x2_to_f32x2(k_smem[sm_idx + Int32(2)])
                                        kk6, kk7 = _unpack_bf16x2_to_f32x2(k_smem[sm_idx + Int32(3)])
                                        dot = (
                                            q0 * kk0 + q1 * kk1 + q2 * kk2 + q3 * kk3
                                            + q4 * kk4 + q5 * kk5 + q6 * kk6 + q7 * kk7
                                        )
                                        for off in (16, 8, 4, 2, 1):
                                            dot = dot + _shfl_xor_f32(dot, Int32(off))
                                        m_new = fmax_f32(m_val, dot)
                                        alpha = _fast_exp2_f32((m_val - m_new) * Float32(LOG2E))
                                        p_w = _fast_exp2_f32((dot - m_new) * Float32(LOG2E))
                                        l_val = l_val * alpha + p_w
                                        vv0, vv1 = _unpack_bf16x2_to_f32x2(v_smem[sm_idx])
                                        vv2, vv3 = _unpack_bf16x2_to_f32x2(v_smem[sm_idx + Int32(1)])
                                        vv4, vv5 = _unpack_bf16x2_to_f32x2(v_smem[sm_idx + Int32(2)])
                                        vv6, vv7 = _unpack_bf16x2_to_f32x2(v_smem[sm_idx + Int32(3)])
                                        o0 = o0 * alpha + p_w * vv0
                                        o1 = o1 * alpha + p_w * vv1
                                        o2 = o2 * alpha + p_w * vv2
                                        o3 = o3 * alpha + p_w * vv3
                                        o4 = o4 * alpha + p_w * vv4
                                        o5 = o5 * alpha + p_w * vv5
                                        o6 = o6 * alpha + p_w * vv6
                                        o7 = o7 * alpha + p_w * vv7
                                        m_val = m_new
                                        ti_l = ti_l + Int32(1)
                                cute.arch.sync_threads()
                                t_cur = t_cur + Int32(8)

                        if act_splits == Int32(1):
                            inv_l = _fast_rcp_f32(l_val) if l_val > Float32(0.0) else Float32(0.0)
                            g_addr = (
                                proj_base
                                + Int64(tok_start) * Int64(QGKV_OUT * 2)
                                + Int64((2048 + q_h * HEAD_DIM) * 2)
                                + Int64(lane * 16)
                            )
                            gu0, gu1, gu2, gu3 = ld_global_cg_v4_u32(g_addr)
                            gv0, gv1 = _unpack_bf16x2_to_f32x2(gu0)
                            gv2, gv3 = _unpack_bf16x2_to_f32x2(gu1)
                            gv4, gv5 = _unpack_bf16x2_to_f32x2(gu2)
                            gv6, gv7 = _unpack_bf16x2_to_f32x2(gu3)
                            sg0 = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv0, fastmath=False))
                            sg1 = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv1, fastmath=False))
                            sg2 = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv2, fastmath=False))
                            sg3 = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv3, fastmath=False))
                            sg4 = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv4, fastmath=False))
                            sg5 = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv5, fastmath=False))
                            sg6 = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv6, fastmath=False))
                            sg7 = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv7, fastmath=False))
                            dst_a = (
                                out_in_base
                                + (Int64(tok_start) * Int64(Q_HEADS) + Int64(q_h)) * Int64(HEAD_DIM * 2)
                                + Int64(lane * 16)
                            )
                            st_global_v4_u32(
                                dst_a,
                                _pack_f32x2_to_bf16x2_exact(o0 * inv_l * sg0, o1 * inv_l * sg1),
                                _pack_f32x2_to_bf16x2_exact(o2 * inv_l * sg2, o3 * inv_l * sg3),
                                _pack_f32x2_to_bf16x2_exact(o4 * inv_l * sg4, o5 * inv_l * sg5),
                                _pack_f32x2_to_bf16x2_exact(o6 * inv_l * sg6, o7 * inv_l * sg7),
                            )
                        else:
                            so_off = (
                                (Int64(tok_start) * Int64(Q_HEADS) + Int64(q_h)) * Int64(self.splits) + Int64(s_id)
                            ) * Int64(HEAD_DIM * 4) + Int64(lane * 32)
                            st_global_v4_f32(so_base + so_off, o0, o1, o2, o3)
                            st_global_v4_f32(so_base + so_off + Int64(16), o4, o5, o6, o7)
                            if lane == Int32(0):
                                ml_off = (
                                    (Int64(tok_start) * Int64(Q_HEADS) + Int64(q_h)) * Int64(self.splits) + Int64(s_id)
                                ) * Int64(8)
                                st_global_f32(sml_base + ml_off, m_val)
                                st_global_f32(sml_base + ml_off + Int64(4), l_val)
                    cute.arch.sync_threads()
                    a_task = a_task + gdim
                bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

                # Full Stage 3b: Split-KV Combine + Fused Output Gate + Padded Tail Zeroing
                c_task = bid * Int32(4) + warp
                total_c_tasks = Int32(self.batch_size * Q_HEADS)
                while c_task < total_c_tasks:
                    seq = c_task >> Int32(3)
                    q_h = c_task & Int32(7)
                    tok_start = _ld_global_nc_i32(qsl_base + Int64(seq * 4))
                    tok_end = _ld_global_nc_i32(qsl_base + Int64((seq + Int32(1)) * 4))
                    seq_len = _ld_global_nc_i32(Int64(lengths.toint()) + Int64(seq * 4))
                    act_splits = cutlass.min(Int32(self.splits), cutlass.max(Int32(1), (seq_len + Int32(31)) // Int32(32)))

                    if (seq < live_seqs) & (tok_end > tok_start) & (act_splits > Int32(1)):
                        bh_idx = Int64(tok_start) * Int64(Q_HEADS) + Int64(q_h)
                        m_glob = Float32(-1e30)
                        s_i = Int32(0)
                        while s_i < act_splits:
                            ml_off = (bh_idx * Int64(self.splits) + Int64(s_i)) * Int64(8)
                            m_s = ld_global_cg_f32(sml_base + ml_off)
                            m_glob = fmax_f32(m_glob, m_s)
                            s_i = s_i + Int32(1)
                        l_tot = Float32(0.0)
                        c0, c1, c2, c3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                        c4, c5, c6, c7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                        s_i = Int32(0)
                        while s_i < act_splits:
                            ml_off = (bh_idx * Int64(self.splits) + Int64(s_i)) * Int64(8)
                            m_s = ld_global_cg_f32(sml_base + ml_off)
                            l_s = ld_global_cg_f32(sml_base + ml_off + Int64(4))
                            w_s = _fast_exp2_f32((m_s - m_glob) * Float32(LOG2E)) if l_s > Float32(0.0) else Float32(0.0)
                            l_tot = l_tot + l_s * w_s
                            so_off = (bh_idx * Int64(self.splits) + Int64(s_i)) * Int64(HEAD_DIM * 4) + Int64(lane * 32)
                            p0, p1, p2, p3 = ld_global_v4_f32(so_base + so_off)
                            p4, p5, p6, p7 = ld_global_v4_f32(so_base + so_off + Int64(16))
                            c0 = c0 + p0 * w_s
                            c1 = c1 + p1 * w_s
                            c2 = c2 + p2 * w_s
                            c3 = c3 + p3 * w_s
                            c4 = c4 + p4 * w_s
                            c5 = c5 + p5 * w_s
                            c6 = c6 + p6 * w_s
                            c7 = c7 + p7 * w_s
                            s_i = s_i + Int32(1)
                        inv_l = _fast_rcp_f32(l_tot) if l_tot > Float32(0.0) else Float32(0.0)
                        g_addr = (
                            proj_base
                            + Int64(tok_start) * Int64(QGKV_OUT * 2)
                            + Int64((2048 + q_h * HEAD_DIM) * 2)
                            + Int64(lane * 16)
                        )
                        gu0, gu1, gu2, gu3 = ld_global_cg_v4_u32(g_addr)
                        gv0, gv1 = _unpack_bf16x2_to_f32x2(gu0)
                        gv2, gv3 = _unpack_bf16x2_to_f32x2(gu1)
                        gv4, gv5 = _unpack_bf16x2_to_f32x2(gu2)
                        gv6, gv7 = _unpack_bf16x2_to_f32x2(gu3)
                        sg0 = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv0, fastmath=False))
                        sg1 = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv1, fastmath=False))
                        sg2 = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv2, fastmath=False))
                        sg3 = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv3, fastmath=False))
                        sg4 = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv4, fastmath=False))
                        sg5 = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv5, fastmath=False))
                        sg6 = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv6, fastmath=False))
                        sg7 = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv7, fastmath=False))
                        dst_a = out_in_base + bh_idx * Int64(HEAD_DIM * 2) + Int64(lane * 16)
                        st_global_v4_u32(
                            dst_a,
                            _pack_f32x2_to_bf16x2_exact(c0 * inv_l * sg0, c1 * inv_l * sg1),
                            _pack_f32x2_to_bf16x2_exact(c2 * inv_l * sg2, c3 * inv_l * sg3),
                            _pack_f32x2_to_bf16x2_exact(c4 * inv_l * sg4, c5 * inv_l * sg5),
                            _pack_f32x2_to_bf16x2_exact(c6 * inv_l * sg6, c7 * inv_l * sg7),
                        )

                    if seq >= live_tokens and seq < Int32(self.batch_size):
                        t_dst = (
                            out_in_base
                            + (Int64(seq) * Int64(Q_HEADS) + Int64(q_h)) * Int64(HEAD_DIM * 2)
                            + Int64(lane * 16)
                        )
                        st_global_v4_u32(t_dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                    c_task = c_task + gdim * Int32(4)
                bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

                # Full Stage 4: o_proj [1024, 2048] (split_k=4 -> 256 tiles)
                ot = bid
                while ot < Int32(64 * self.o_split_k):
                    n_tile = ot >> Int32(2)
                    ks = ot & Int32(3)
                    row_a = n_tile * Int32(16) + group
                    row_b = row_a + Int32(8)
                    acc[0] = Float32(0.0)
                    acc[1] = Float32(0.0)
                    acc[2] = Float32(0.0)
                    acc[3] = Float32(0.0)
                    chunk128 = ks * Int32(4) + warp
                    self._mma_k128_gmem(
                        out_in_base, wfo_ptr, sfo_ptr, row_a, row_b, chunk128, group, quad, acc, Q_OUT, 16
                    )
                    v0_s, v1_s, v2_s, v3_s = self._reduce_4warps_smem(acc, warp, lane, red_smem)
                    if warp == Int32(0):
                        for sub_t in cutlass.range_constexpr(2):
                            tok = quad * Int32(2) + Int32(sub_t)
                            if tok < Int32(self.batch_size):
                                oa = v0_s if cutlass.const_expr(sub_t == 0) else v1_s
                                ob = v2_s if cutlass.const_expr(sub_t == 0) else v3_s
                                dst_o = ofp32_base + (
                                    Int64(tok) * Int64(self.o_split_k) + Int64(ks)
                                ) * Int64(HIDDEN * 4)
                                st_global_f32(dst_o + Int64(row_a * 4), oa)
                                st_global_f32(dst_o + Int64(row_b * 4), ob)
                    ot = ot + gdim
                bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

            # ==================================================================
            # SHARED MLP BLOCK (all 24 layers: D=1024, INTER=3584)
            # ==================================================================
            wgu_ptr = Int64(w_gu_all.toint()) + li * Int64(w_gu_stride)
            sgu_ptr = Int64(s_gu_all.toint()) + li * Int64(S_GU_LAYER_BYTES)
            wd_ptr = Int64(w_down_all.toint()) + li * Int64(w_down_stride)
            sd_ptr = Int64(s_down_all.toint()) + li * Int64(S_DOWN_LAYER_BYTES)

            # MLP Prologue: In-SMEM zero-centered post_attention_layernorm(residual + o_fp32)
            self._rmsnorm_1024_into_smem(
                res_base, res_tmp_base, ofp32_base, Int32(1), O_SPLIT_K,
                n2_ptr, xn_smem, warp_smem, bid, tid, warp, lane,
            )

            # MLP Stage 5: Paired gate_up [7168, 1024] (448 tiles) + in-register silu(gate)*up
            tile_g = bid
            while tile_g < Int32(INTER // 8):
                row_a = tile_g * Int32(8) + group
                row_b = Int32(INTER) + row_a
                acc[0] = Float32(0.0)
                acc[1] = Float32(0.0)
                acc[2] = Float32(0.0)
                acc[3] = Float32(0.0)
                self._mma_k1024_smem(
                    xn_smem, wgu_ptr, sgu_ptr, row_a, row_b, warp, group, quad, acc, False
                )
                v0_s, v1_s, v2_s, v3_s = self._reduce_4warps_smem(acc, warp, lane, red_smem)
                if warp == Int32(0):
                    for sub_t in cutlass.range_constexpr(2):
                        tok = quad * Int32(2) + Int32(sub_t)
                        if tok < Int32(self.batch_size):
                            g_val = v0_s if cutlass.const_expr(sub_t == 0) else v1_s
                            u_val = v2_s if cutlass.const_expr(sub_t == 0) else v3_s
                            g_r = Float32(BFloat16(g_val))
                            u_r = Float32(BFloat16(u_val))
                            silu_g = Float32(
                                BFloat16(g_r * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-g_r, fastmath=False)))
                            )
                            act_val = silu_g * u_r
                            dst_act = act_base + Int64(tok) * Int64(INTER * 2)
                            st_global_u16(dst_act + Int64(row_a * 2), _f32_to_bf16_bits(act_val))
                tile_g = tile_g + gdim
            bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

            self._commit_res(res_base, res_tmp_base, bid, tid, gdim)

            # MLP Stage 6: down_proj [1024, 3584] (split_k=7 -> 448 tiles, 4 warps x 128 = 512 K/split)
            dt = bid
            while dt < Int32(64 * self.down_split_k):
                n_tile = dt // Int32(self.down_split_k)
                ks = dt % Int32(self.down_split_k)
                row_a = n_tile * Int32(16) + group
                row_b = row_a + Int32(8)
                acc[0] = Float32(0.0)
                acc[1] = Float32(0.0)
                acc[2] = Float32(0.0)
                acc[3] = Float32(0.0)
                chunk128 = ks * Int32(4) + warp
                self._mma_k128_gmem(
                    act_base, wd_ptr, sd_ptr, row_a, row_b, chunk128, group, quad, acc, INTER, 28
                )
                v0_s, v1_s, v2_s, v3_s = self._reduce_4warps_smem(acc, warp, lane, red_smem)
                if warp == Int32(0):
                    for sub_t in cutlass.range_constexpr(2):
                        tok = quad * Int32(2) + Int32(sub_t)
                        if tok < Int32(self.batch_size):
                            da = v0_s if cutlass.const_expr(sub_t == 0) else v1_s
                            db = v2_s if cutlass.const_expr(sub_t == 0) else v3_s
                            dst_d = down_base + (
                                Int64(tok) * Int64(self.down_split_k) + Int64(ks)
                            ) * Int64(HIDDEN * 4)
                            st_global_f32(dst_d + Int64(row_a * 4), da)
                            st_global_f32(dst_d + Int64(row_b * 4), db)
                dt = dt + gdim
            bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

        # Epilogue: commit final layer-23 down_fp32 splits into residual, persist next bar_slot.
        b_e = bid
        while b_e < Int32(self.batch_size):
            r_off = Int64(b_e) * Int64(HIDDEN * 2) + Int64(tid * 16)
            u_tok_base = down_base + Int64(b_e) * Int64(self.down_split_k * HIDDEN * 4) + Int64(tid * 32)
            d0 = Float32(0.0)
            d1 = Float32(0.0)
            d2 = Float32(0.0)
            d3 = Float32(0.0)
            d4 = Float32(0.0)
            d5 = Float32(0.0)
            d6 = Float32(0.0)
            d7 = Float32(0.0)
            for ks in cutlass.range_constexpr(DOWN_SPLIT_K):
                u_ks = u_tok_base + Int64(ks * HIDDEN * 4)
                p0, p1, p2, p3 = _ld_global_cg_v4_f32(u_ks)
                p4, p5, p6, p7 = _ld_global_cg_v4_f32(u_ks + Int64(16))
                d0 = d0 + p0
                d1 = d1 + p1
                d2 = d2 + p2
                d3 = d3 + p3
                d4 = d4 + p4
                d5 = d5 + p5
                d6 = d6 + p6
                d7 = d7 + p7
            d_vals = (d0, d1, d2, d3, d4, d5, d6, d7)
            r0, r1, r2, r3 = ld_global_cg_v4_u32(res_base + r_off)
            r_p = (r0, r1, r2, r3)
            out_p = cute.make_rmem_tensor((4,), Uint32)
            for i in cutlass.range_constexpr(4):
                a0, a1 = _unpack_bf16x2_to_f32x2(r_p[i])
                out_p[i] = _pack_f32x2_to_bf16x2_exact(
                    a0 + Float32(BFloat16(d_vals[2 * i])),
                    a1 + Float32(BFloat16(d_vals[2 * i + 1])),
                )
            st_global_v4_u32(res_base + r_off, out_p[0], out_p[1], out_p[2], out_p[3])
            b_e = b_e + gdim
        if bid == Int32(0) and tid == Int32(0):
            st_global_release_i32(bar_addr + Int64(12), bar_slot)

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _ptr(t: torch.Tensor, ctype, align: int = 16):
    return make_ptr(ctype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def _dummy_ptr(ctype, align: int = 16):
    return make_ptr(ctype, 256, cute.AddressSpace.gmem, assumed_align=align)


def get_compiled_megakernel(
    device: torch.device,
    batch_size: int,
    is_mxfp8: bool,
    kv_fp8: bool,
    page_table_stride: int,
):
    key = (
        "ovis3_decode_megakernel_24l_clampable",
        torch.cuda.get_device_capability(device),
        int(batch_size),
        bool(is_mxfp8),
        bool(kv_fp8),
        int(page_table_stride),
    )
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            w_t = Uint8 if is_mxfp8 else BFloat16
            kv_t = Uint8 if kv_fp8 else BFloat16
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _PersistentOvis3DecodeMegakernel24L(
                        batch_size, is_mxfp8, kv_fp8, page_table_stride
                    ),
                    _dummy_ptr(BFloat16, 16),  # residual
                    _dummy_ptr(Int64, 8),      # rope_pos
                    _dummy_ptr(Int64, 8),      # slots
                    _dummy_ptr(Int32, 4),      # page_table
                    _dummy_ptr(Int32, 4),      # lengths
                    _dummy_ptr(Int32, 4),      # query_start_loc
                    _dummy_ptr(Int64, 8),      # state_rows
                    _dummy_ptr(Uint8, 1),      # is_fresh
                    _dummy_ptr(Int32, 4),      # live_counts
                    _dummy_ptr(Float32, 16),   # inv_freq
                    _dummy_ptr(Uint8, 16),     # state_pool
                    _dummy_ptr(Int64, 16),     # gdn_offsets
                    Int64(1),                  # state_row_bytes
                    _dummy_ptr(BFloat16, 16),  # norm1_all
                    _dummy_ptr(BFloat16, 16),  # norm2_all
                    _dummy_ptr(w_t, 16),       # w_gu_all
                    _dummy_ptr(Uint8, 16),     # s_gu_all
                    _dummy_ptr(w_t, 16),       # w_down_all
                    _dummy_ptr(Uint8, 16),     # s_down_all
                    _dummy_ptr(w_t, 16),       # w_gdn_qkvz_all
                    _dummy_ptr(Uint8, 16),     # s_gdn_qkvz_all
                    _dummy_ptr(BFloat16, 16),  # w_gdn_ba_all
                    _dummy_ptr(BFloat16, 16),  # gdn_conv_w_all
                    _dummy_ptr(Float32, 16),   # gdn_a_log_all
                    _dummy_ptr(Float32, 16),   # gdn_dt_bias_all
                    _dummy_ptr(BFloat16, 16),  # gdn_norm_w_all
                    _dummy_ptr(w_t, 16),       # w_gdn_out_all
                    _dummy_ptr(Uint8, 16),     # s_gdn_out_all
                    _dummy_ptr(w_t, 16),       # w_full_qgkv_all
                    _dummy_ptr(Uint8, 16),     # s_full_qgkv_all
                    _dummy_ptr(w_t, 16),       # w_full_o_all
                    _dummy_ptr(Uint8, 16),     # s_full_o_all
                    _dummy_ptr(BFloat16, 16),  # full_q_norm_all
                    _dummy_ptr(BFloat16, 16),  # full_k_norm_all
                    _dummy_ptr(Uint8, 16),     # scratch
                    *[_dummy_ptr(kv_t, 16) for _ in range(12)],
                    Int32(page_table_stride),  # page_table_cols
                    Int32(1),                  # num_pages
                    Int32(1),                  # runtime cooperative grid_x
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("ovis3.decode_megakernel_24l", 3, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op(
    "flare_ovis3::decode_megakernel_24l",
    mutates_args=(
        "residual",
        "state_pool",
        "scratch",
        "k0", "k1", "k2", "k3", "k4", "k5",
        "v0", "v1", "v2", "v3", "v4", "v5",
    ),
)
def _op_decode_megakernel_24l(
    residual: torch.Tensor,
    rope_pos: torch.Tensor,
    slots: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_rows: torch.Tensor,
    is_fresh: torch.Tensor,
    live_counts: torch.Tensor,
    inv_freq: torch.Tensor,
    state_pool: torch.Tensor,
    gdn_offsets: torch.Tensor,
    state_row_bytes: int,
    norm1_all: torch.Tensor,
    norm2_all: torch.Tensor,
    w_gu_all: torch.Tensor,
    s_gu_all: torch.Tensor,
    w_down_all: torch.Tensor,
    s_down_all: torch.Tensor,
    w_gdn_qkvz_all: torch.Tensor,
    s_gdn_qkvz_all: torch.Tensor,
    w_gdn_ba_all: torch.Tensor,
    gdn_conv_w_all: torch.Tensor,
    gdn_a_log_all: torch.Tensor,
    gdn_dt_bias_all: torch.Tensor,
    gdn_norm_w_all: torch.Tensor,
    w_gdn_out_all: torch.Tensor,
    s_gdn_out_all: torch.Tensor,
    w_full_qgkv_all: torch.Tensor,
    s_full_qgkv_all: torch.Tensor,
    w_full_o_all: torch.Tensor,
    s_full_o_all: torch.Tensor,
    full_q_norm_all: torch.Tensor,
    full_k_norm_all: torch.Tensor,
    scratch: torch.Tensor,
    k0: torch.Tensor, k1: torch.Tensor, k2: torch.Tensor, k3: torch.Tensor, k4: torch.Tensor, k5: torch.Tensor,
    v0: torch.Tensor, v1: torch.Tensor, v2: torch.Tensor, v3: torch.Tensor, v4: torch.Tensor, v5: torch.Tensor,
    is_mxfp8: bool,
    kv_fp8: bool,
    num_ctas: int = 0,
) -> None:
    if num_ctas < 0:
        raise ValueError(f"num_ctas must be nonnegative (0 = auto), got {num_ctas}")
    batch_size = int(residual.shape[0])
    if (
        page_table.ndim != 2
        or page_table.dtype != torch.int32
        or page_table.shape[0] != batch_size
        or page_table.stride(1) != 1
        or page_table.stride(0) != page_table.shape[1]
    ):
        raise ValueError(
            "OvisOCR3 decode megakernel requires contiguous int32 2D page_table with "
            f"shape ({batch_size}, cols) and stride (cols, 1), "
            f"got shape={tuple(page_table.shape)} dtype={page_table.dtype} stride={tuple(page_table.stride())}"
        )
    pt_stride = int(page_table.stride(0))
    pt_cols = int(page_table.shape[1])
    num_pages = min(
        int(t.shape[0]) for t in (k0, k1, k2, k3, k4, k5, v0, v1, v2, v3, v4, v5)
    )
    compiled = get_compiled_megakernel(residual.device, batch_size, is_mxfp8, kv_fp8, pt_stride)
    launch_ctas = optimal_num_ctas(residual.device, batch_size, compiled) if num_ctas == 0 else int(num_ctas)
    _record_megakernel_cooperative_capture(
        compiled,
        launch_ctas,
        min_compute_sms=MEGAKERNEL_MIN_COMPUTE_SMS,
    )
    w_t = Uint8 if is_mxfp8 else BFloat16
    kv_t = Uint8 if kv_fp8 else BFloat16
    with torch.cuda.device(residual.device):
        run_compiled(
            compiled,
            (
                _ptr(residual, BFloat16, 16),
                _ptr(rope_pos, Int64, 8),
                _ptr(slots, Int64, 8),
                _ptr(page_table, Int32, 4),
                _ptr(lengths, Int32, 4),
                _ptr(query_start_loc, Int32, 4),
                _ptr(state_rows, Int64, 8),
                _ptr(is_fresh, Uint8, 1),
                _ptr(live_counts, Int32, 4),
                _ptr(inv_freq, Float32, 16),
                _ptr(state_pool, Uint8, 16),
                _ptr(gdn_offsets, Int64, 16),
                Int64(state_row_bytes),
                _ptr(norm1_all, BFloat16, 16),
                _ptr(norm2_all, BFloat16, 16),
                _ptr(w_gu_all, w_t, 16),
                _ptr(s_gu_all, Uint8, 16),
                _ptr(w_down_all, w_t, 16),
                _ptr(s_down_all, Uint8, 16),
                _ptr(w_gdn_qkvz_all, w_t, 16),
                _ptr(s_gdn_qkvz_all, Uint8, 16),
                _ptr(w_gdn_ba_all, BFloat16, 16),
                _ptr(gdn_conv_w_all, BFloat16, 16),
                _ptr(gdn_a_log_all, Float32, 16),
                _ptr(gdn_dt_bias_all, Float32, 16),
                _ptr(gdn_norm_w_all, BFloat16, 16),
                _ptr(w_gdn_out_all, w_t, 16),
                _ptr(s_gdn_out_all, Uint8, 16),
                _ptr(w_full_qgkv_all, w_t, 16),
                _ptr(s_full_qgkv_all, Uint8, 16),
                _ptr(w_full_o_all, w_t, 16),
                _ptr(s_full_o_all, Uint8, 16),
                _ptr(full_q_norm_all, BFloat16, 16),
                _ptr(full_k_norm_all, BFloat16, 16),
                _ptr(scratch, Uint8, 16),
                _ptr(k0, kv_t, 16), _ptr(k1, kv_t, 16), _ptr(k2, kv_t, 16),
                _ptr(k3, kv_t, 16), _ptr(k4, kv_t, 16), _ptr(k5, kv_t, 16),
                _ptr(v0, kv_t, 16), _ptr(v1, kv_t, 16), _ptr(v2, kv_t, 16),
                _ptr(v3, kv_t, 16), _ptr(v4, kv_t, 16), _ptr(v5, kv_t, 16),
                Int32(pt_cols),
                Int32(num_pages),
                Int32(launch_ctas),
                current_cuda_stream(),
            ),
        )


@_op_decode_megakernel_24l.register_fake
def _fake_decode_megakernel_24l(
    residual,
    rope_pos,
    slots,
    page_table,
    lengths,
    query_start_loc,
    state_rows,
    is_fresh,
    live_counts,
    inv_freq,
    state_pool,
    gdn_offsets,
    state_row_bytes,
    norm1_all,
    norm2_all,
    w_gu_all,
    s_gu_all,
    w_down_all,
    s_down_all,
    w_gdn_qkvz_all,
    s_gdn_qkvz_all,
    w_gdn_ba_all,
    gdn_conv_w_all,
    gdn_a_log_all,
    gdn_dt_bias_all,
    gdn_norm_w_all,
    w_gdn_out_all,
    s_gdn_out_all,
    w_full_qgkv_all,
    s_full_qgkv_all,
    w_full_o_all,
    s_full_o_all,
    full_q_norm_all,
    full_k_norm_all,
    scratch,
    k0, k1, k2, k3, k4, k5,
    v0, v1, v2, v3, v4, v5,
    is_mxfp8,
    kv_fp8,
    num_ctas=0,
) -> None:
    pass


def cute_decode_megakernel_24l(
    residual: torch.Tensor,
    rope_pos: torch.Tensor,
    slots: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_rows: torch.Tensor,
    is_fresh: torch.Tensor,
    live_counts: torch.Tensor,
    inv_freq: torch.Tensor,
    state_pool: torch.Tensor,
    gdn_offsets: torch.Tensor,
    state_row_bytes: int,
    stacked,
    scratch: torch.Tensor,
    k_caches: list[torch.Tensor] | tuple[torch.Tensor, ...],
    v_caches: list[torch.Tensor] | tuple[torch.Tensor, ...],
    *,
    num_ctas: int = 0,
) -> None:
    """Invoke the single-launch persistent 24-layer SM120 cooperative decode megakernel (MXFP8 or BF16)."""
    is_mxfp8 = bool(stacked.is_mxfp8)
    kv_fp8 = k_caches[0].dtype == torch.float8_e4m3fn
    # In BF16 mode, pass read-only `norm1_all` as harmless non-aliasing placeholder for unused scale pointers.
    dummy_s = stacked.norm1_all
    s_gu = stacked.s_gu_all if is_mxfp8 else dummy_s
    s_down = stacked.s_down_all if is_mxfp8 else dummy_s
    s_qkvz = stacked.s_gdn_qkvz_all if is_mxfp8 else dummy_s
    s_gdn_o = stacked.s_gdn_out_all if is_mxfp8 else dummy_s
    s_qgkv = stacked.s_full_qgkv_all if is_mxfp8 else dummy_s
    s_full_o = stacked.s_full_o_all if is_mxfp8 else dummy_s
    fresh_u8 = is_fresh.to(torch.uint8)
    _op_decode_megakernel_24l(
        residual,
        rope_pos.reshape(-1).contiguous(),
        slots,
        page_table,
        lengths,
        query_start_loc,
        state_rows,
        fresh_u8,
        live_counts,
        inv_freq,
        state_pool,
        gdn_offsets,
        int(state_row_bytes),
        stacked.norm1_all,
        stacked.norm2_all,
        stacked.w_gu_all,
        s_gu,
        stacked.w_down_all,
        s_down,
        stacked.w_gdn_qkvz_all,
        s_qkvz,
        stacked.w_gdn_ba_all,
        stacked.gdn_conv_w_all,
        stacked.gdn_a_log_all,
        stacked.gdn_dt_bias_all,
        stacked.gdn_norm_w_all,
        stacked.w_gdn_out_all,
        s_gdn_o,
        stacked.w_full_qgkv_all,
        s_qgkv,
        stacked.w_full_o_all,
        s_full_o,
        stacked.full_q_norm_all,
        stacked.full_k_norm_all,
        scratch,
        k_caches[0], k_caches[1], k_caches[2], k_caches[3], k_caches[4], k_caches[5],
        v_caches[0], v_caches[1], v_caches[2], v_caches[3], v_caches[4], v_caches[5],
        is_mxfp8,
        kv_fp8,
        int(num_ctas),
    )
