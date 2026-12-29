# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Persistent SM120 CuTe-DSL 28-layer cooperative decode megakernel for Dots.OCR.

Executes all 28 dense MXFP8 Qwen2.5-1.5B decoder layers in one cooperative launch:
  1. Single-accumulator 192-thread (6-warp) design supporting up to 2 co-resident CTAs/SM.
  2. Runtime grid-stride scheduling and 3-slot ring cooperative grid barriers parameterized by
     `cute.arch.grid_dim()[0]`, allowing Helios runtime cooperative grid clamping down to
     `MEGAKERNEL_MIN_CTAS` without recompilation or deadlock.
  3. Paired Gate+Up MXFP8 MMA (`row_a` from W_gate, `row_b = INTER + row_a` from W_up)
     sharing normalized activation loads and fusing SwiGLU in registers before writing BF16
     intermediate activations.
  4. Split-K `o_proj` (`o_split_k = 2`) and `down_proj` (`down_split_k = 3`) over BF16
     activations with FP32 global atomic accumulation.
  5. Shared-memory fused RMSNorm for `batch_size <= 2` with staged `res_tmp` residual commit.
  6. Fused QKV + bias + 1D NeoX RoPE + direct paged BF16/FP8 KV cache write.
  7. Dynamic 6-warp split-KV paged GQA attention with 4-token unrolled online softmax.
  8. Zero-copy views into stacked `[28, ...]` persistent weights.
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
from b12x._lib.intrinsics.atomics import red_add_global_f32, red_add_global_release_i32
from b12x._lib.intrinsics.conversion import cvt_f32_to_e4m3
from b12x._lib.intrinsics.math import fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_cg_f32,
    ld_global_cg_v4_u32,
    ld_global_nc_bf16,
    ld_global_nc_evict_v8_u32,
    ld_global_nc_f32,
    ld_global_nc_u8,
    ld_global_nc_v4_u32,
    st_global_f32,
    st_global_u8,
    st_global_u16,
    st_global_v2_u32,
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
from hyperflare_recipes.components import sm103_projection

# Fixed Dots.OCR Qwen2.5-1.5B architecture constants.
NUM_LAYERS = 28
HIDDEN = 1536
QKV_OUT = 2048
Q_HEADS = 12
KV_HEADS = 2
HEAD_DIM = 128
HALF_DIM = 64
INTER = 8960
PAGE_TOKENS = 128
RMS_EPS = 1e-6
ATTN_SCALE = 1.0 / math.sqrt(HEAD_DIM)
LOG2E = 1.4426950408889634

# Exact per-layer MXFP8 byte strides (all dimensions are exact multiples of 128).
W_QKV_LAYER_BYTES = QKV_OUT * HIDDEN
S_QKV_LAYER_BYTES = (QKV_OUT // 128) * (HIDDEN // 128) * 512  # 98,304
B_QKV_LAYER_BYTES = QKV_OUT * 2
W_O_LAYER_BYTES = HIDDEN * HIDDEN
S_O_LAYER_BYTES = (HIDDEN // 128) * (HIDDEN // 128) * 512  # 73,728
W_GU_LAYER_BYTES = (2 * INTER) * HIDDEN
S_GU_LAYER_BYTES = (2 * INTER // 128) * (HIDDEN // 128) * 512  # 860,160
W_DOWN_LAYER_BYTES = HIDDEN * INTER
S_DOWN_LAYER_BYTES = (HIDDEN // 128) * (INTER // 128) * 512  # 430,080
NORM_LAYER_BYTES = HIDDEN * 2

# Cooperative launch parameters and portable SM floor.
MEGAKERNEL_THREADS = 192
# Single-request decode uses the persistent 28-layer cooperative megakernel;
# B >= 2 routes through layer-by-layer b12x MXFP8 GEMV/GEMM and paged attention.
MEGAKERNEL_MAX_BATCH = 1
MEGAKERNEL_MIN_CTAS = 2
# Recording min_compute_sms = 2 guarantees blocks_per_sm * avail_sms >= MEGAKERNEL_MIN_CTAS
# even at 1 block/SM, so Helios can clamp exported graphs across smaller-SM SKUs and Green
# Context partitions down to 2 SMs.
MEGAKERNEL_MIN_COMPUTE_SMS = 2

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
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_cg_v2_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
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
def _f32_to_bf16_bits(val: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b16 b;
                cvt.rn.bf16.f32 b, $1;
                cvt.u32.u16 $0, b;
            }""",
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


def compute_splits(batch_size: int, num_ctas: int | None = None) -> int:
    """Return fixed split-KV partition capacity per KV head independent of launch grid size."""
    del num_ctas
    groups = int(batch_size) * KV_HEADS
    return min(64, max(1, 128 // groups))


def megakernel_scratch_layout(batch_size: int, num_ctas: int | None = None) -> dict[str, int]:
    """Compute 256-byte-aligned scratch offsets independent of runtime CTA count."""
    splits = compute_splits(batch_size, num_ctas)
    off = 0
    layout: dict[str, int] = {"splits": splits}

    def alloc(name: str, nbytes: int):
        nonlocal off
        layout[name] = off
        off = _align256(off + nbytes)

    alloc("barrier", 256)
    alloc("x_norm", batch_size * HIDDEN * 2)
    alloc("res_tmp", batch_size * HIDDEN * 2)
    alloc("q_buf", batch_size * Q_HEADS * HEAD_DIM * 2)
    alloc("attn_out", batch_size * HIDDEN * 2)
    alloc("act_buf", batch_size * INTER * 2)
    alloc("down_fp32", batch_size * HIDDEN * 4)
    alloc("o_fp32", batch_size * HIDDEN * 4)
    alloc("split_o", batch_size * Q_HEADS * splits * HEAD_DIM * 4)
    alloc("split_ml", batch_size * Q_HEADS * splits * 2 * 4)
    layout["total_bytes"] = off
    return layout


class _PersistentDotsDecodeMegakernel:
    """Single-launch SM120 cooperative megakernel for all 28 dense MXFP8 decoder layers.

    All barriers and grid-stride task loops read the runtime CTA count from
    ``cute.arch.grid_dim()[0]`` so one compiled specialization runs safely at any
    grid size down to ``MEGAKERNEL_MIN_CTAS``.
    """

    def __init__(
        self,
        batch_size: int,
        kv_fp8: bool,
        max_pos: int,
        page_table_stride: int,
    ):
        self.batch_size = int(batch_size)
        self.max_m_tiles = (self.batch_size + 7) // 8
        self.kv_fp8 = bool(kv_fp8)
        self.max_pos = int(max_pos)
        self.page_table_stride = int(page_table_stride)
        self.layout = megakernel_scratch_layout(self.batch_size)
        self.splits = int(self.layout["splits"])
        self.smem_xnorm = self.batch_size <= 2
        self.o_split_k = 2
        self.down_split_k = 3

    @cute.jit
    def _grid_barrier(
        self,
        bar_addr: Int64,
        bar_slot: Int32,
        bid: Int32,
        tid: Int32,
        gdim: Int32,
    ) -> Int32:
        """Race-free 3-slot ring cooperative grid barrier keyed to runtime gridDim.x."""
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
    def _rmsnorm_into_smem(
        self,
        res_base: Int64,
        res_tmp_base: Int64,
        upd_fp32_base: Int64,
        has_upd: Int32,
        norm_w_ptr: Int64,
        xn_smem,
        warp_smem,
        bid: Int32,
        tid: Int32,
        warp: Int32,
        lane: Int32,
    ):
        w0, w1, w2, w3 = ld_global_nc_v4_u32(norm_w_ptr + Int64(tid * 16))
        w_p = (w0, w1, w2, w3)
        for b in cutlass.range_constexpr(self.batch_size):
            row_bf16 = res_base + Int64(b * HIDDEN * 2) + Int64(tid * 16)
            r0, r1, r2, r3 = ld_global_cg_v4_u32(row_bf16)
            r_p = (r0, r1, r2, r3)
            vals = cute.make_rmem_tensor((8,), Float32)
            ss = Float32(0.0)
            if has_upd != Int32(0):
                u_off = upd_fp32_base + Int64(b * HIDDEN * 4) + Int64(tid * 32)
                h_out = cute.make_rmem_tensor((4,), Uint32)
                for i in cutlass.range_constexpr(4):
                    a0, a1 = _unpack_bf16x2_to_f32x2(r_p[i])
                    d0 = ld_global_cg_f32(u_off + Int64(i * 8))
                    d1 = ld_global_cg_f32(u_off + Int64(i * 8 + 4))
                    hp = _pack_f32x2_to_bf16x2_exact(a0 + Float32(BFloat16(d0)), a1 + Float32(BFloat16(d1)))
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
            tot_ss = Float32(0.0)
            for wi in cutlass.range_constexpr(6):
                tot_ss = tot_ss + warp_smem[wi]
            inv_rms = cute.math.rsqrt(tot_ss * Float32(1.0 / 1536.0) + Float32(RMS_EPS))

            sm_row = Int32(b * 768) + tid * Int32(4)
            for i in cutlass.range_constexpr(4):
                g0, g1 = _unpack_bf16x2_to_f32x2(w_p[i])
                xn_smem[sm_row + Int32(i)] = _pack_f32x2_to_bf16x2_exact(
                    vals[2 * i] * inv_rms * g0, vals[2 * i + 1] * inv_rms * g1
                )
            cute.arch.sync_threads()

    @cute.jit
    def _commit_res_and_zero_upd(
        self,
        res_base: Int64,
        res_tmp_base: Int64,
        upd_fp32_base: Int64,
        bid: Int32,
        tid: Int32,
        gdim: Int32,
    ):
        b_row = bid
        while b_row < Int32(self.batch_size):
            r_off = Int64(b_row) * Int64(HIDDEN * 2) + Int64(tid * 16)
            v0, v1, v2, v3 = ld_global_cg_v4_u32(res_tmp_base + r_off)
            st_global_v4_u32(res_base + r_off, v0, v1, v2, v3)
            u_off = upd_fp32_base + Int64(b_row) * Int64(HIDDEN * 4) + Int64(tid * 32)
            for i in cutlass.range_constexpr(8):
                st_global_f32(u_off + Int64(i * 4), Float32(0.0))
            b_row = b_row + gdim

    @cute.jit
    def _mxfp8_mma_tile_k1536_gmem(
        self,
        x_base: Int64,
        w_base: Int64,
        s_base: Int64,
        row_a: Int32,
        row_b: Int32,
        warp: Int32,
        group: Int32,
        quad: Int32,
        acc,
        k_chunk_start: Int32,
        k_steps: cutlass.Constexpr[int],
    ):
        for step in cutlass.range_constexpr(k_steps):
            chunk128 = k_chunk_start + Int32(step)
            k_col = chunk128 * Int32(128) + quad * Int32(32)
            g = chunk128 * Int32(4) + quad
            w_off = Int64(k_col)
            x_off = Int64(k_col) * Int64(2)

            pa0, pa1, pa2, pa3, pa4, pa5, pa6, pa7 = ld_global_nc_evict_v8_u32(
                w_base + Int64(row_a) * Int64(HIDDEN) + w_off
            )
            pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7 = ld_global_nc_evict_v8_u32(
                w_base + Int64(row_b) * Int64(HIDDEN) + w_off
            )
            sa = _ue8m0_to_bf16x2_sm120(Uint32(ld_global_nc_u8(s_base + _f8_128x4_offset(row_a, g, 12))))
            sb = _ue8m0_to_bf16x2_sm120(Uint32(ld_global_nc_u8(s_base + _f8_128x4_offset(row_b, g, 12))))
            pa_w = (pa0, pa1, pa2, pa3, pa4, pa5, pa6, pa7)
            pb_w = (pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7)
            for qtr in cutlass.range_constexpr(4):
                wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa_w[qtr * 2], sa)
                wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa_w[qtr * 2 + 1], sa)
                wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb_w[qtr * 2], sb)
                wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb_w[qtr * 2 + 1], sb)
                h_off = x_off + Int64(qtr * 16)
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    tok = cutlass.min(Int32(mt * 8) + group, Int32(self.batch_size - 1))
                    px = x_base + Int64(tok) * Int64(HIDDEN * 2) + h_off
                    x0, x1, x2, x3 = ld_global_cg_v4_u32(px)
                    c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                        acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3],
                        wa0, wb0, wa1, wb1, x0, x1,
                    )
                    c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                        c0, c1, c2, c3, wa2, wb2, wa3, wb3, x2, x3,
                    )
                    acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = c0, c1, c2, c3

    @cute.jit
    def _mxfp8_mma_tile_k1536_smem(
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
    ):
        tok = cutlass.min(group, Int32(self.batch_size - 1))
        sm_tok_base = tok * Int32(768)
        for step in cutlass.range_constexpr(2):
            chunk128 = warp * Int32(2) + Int32(step)
            k_col = chunk128 * Int32(128) + quad * Int32(32)
            g = chunk128 * Int32(4) + quad
            w_off = Int64(k_col)
            sm_k = sm_tok_base + (k_col >> Int32(1))

            pa0, pa1, pa2, pa3, pa4, pa5, pa6, pa7 = ld_global_nc_evict_v8_u32(
                w_base + Int64(row_a) * Int64(HIDDEN) + w_off
            )
            pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7 = ld_global_nc_evict_v8_u32(
                w_base + Int64(row_b) * Int64(HIDDEN) + w_off
            )
            sa = _ue8m0_to_bf16x2_sm120(Uint32(ld_global_nc_u8(s_base + _f8_128x4_offset(row_a, g, 12))))
            sb = _ue8m0_to_bf16x2_sm120(Uint32(ld_global_nc_u8(s_base + _f8_128x4_offset(row_b, g, 12))))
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
                    acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
                    wa0, wb0, wa1, wb1, x0, x1,
                )
                c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                    c0, c1, c2, c3, wa2, wb2, wa3, wb3, x2, x3,
                )
                acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = c0, c1, c2, c3

    @cute.jit
    def _reduce_6warps_smem(self, acc, mt: Int32, warp: Int32, lane: Int32, red_smem):
        if warp > Int32(0):
            base = (warp - Int32(1)) * Int32(128) + lane * Int32(4)
            red_smem[base] = acc[mt, 0]
            red_smem[base + Int32(1)] = acc[mt, 1]
            red_smem[base + Int32(2)] = acc[mt, 2]
            red_smem[base + Int32(3)] = acc[mt, 3]
        cute.arch.sync_threads()
        v0 = acc[mt, 0]
        v1 = acc[mt, 1]
        v2 = acc[mt, 2]
        v3 = acc[mt, 3]
        if warp == Int32(0):
            for w in cutlass.range_constexpr(5):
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
        positions: cute.Pointer,
        slots: cute.Pointer,
        page_table: cute.Pointer,
        lengths: cute.Pointer,
        cos_table: cute.Pointer,
        sin_table: cute.Pointer,
        norm1_all: cute.Pointer,
        norm2_all: cute.Pointer,
        w_qkv_all: cute.Pointer,
        s_qkv_all: cute.Pointer,
        b_qkv_all: cute.Pointer,
        w_o_all: cute.Pointer,
        s_o_all: cute.Pointer,
        w_gu_all: cute.Pointer,
        s_gu_all: cute.Pointer,
        w_down_all: cute.Pointer,
        s_down_all: cute.Pointer,
        scratch: cute.Pointer,
        k0: cute.Pointer, k1: cute.Pointer, k2: cute.Pointer, k3: cute.Pointer,
        k4: cute.Pointer, k5: cute.Pointer, k6: cute.Pointer, k7: cute.Pointer,
        k8: cute.Pointer, k9: cute.Pointer, k10: cute.Pointer, k11: cute.Pointer,
        k12: cute.Pointer, k13: cute.Pointer, k14: cute.Pointer, k15: cute.Pointer,
        k16: cute.Pointer, k17: cute.Pointer, k18: cute.Pointer, k19: cute.Pointer,
        k20: cute.Pointer, k21: cute.Pointer, k22: cute.Pointer, k23: cute.Pointer,
        k24: cute.Pointer, k25: cute.Pointer, k26: cute.Pointer, k27: cute.Pointer,
        v0: cute.Pointer, v1: cute.Pointer, v2: cute.Pointer, v3: cute.Pointer,
        v4: cute.Pointer, v5: cute.Pointer, v6: cute.Pointer, v7: cute.Pointer,
        v8: cute.Pointer, v9: cute.Pointer, v10: cute.Pointer, v11: cute.Pointer,
        v12: cute.Pointer, v13: cute.Pointer, v14: cute.Pointer, v15: cute.Pointer,
        v16: cute.Pointer, v17: cute.Pointer, v18: cute.Pointer, v19: cute.Pointer,
        v20: cute.Pointer, v21: cute.Pointer, v22: cute.Pointer, v23: cute.Pointer,
        v24: cute.Pointer, v25: cute.Pointer, v26: cute.Pointer, v27: cute.Pointer,
        live_counts: cute.Pointer,
        use_live_counts: Int32,
        page_table_cols: Int32,
        num_pages: Int32,
        num_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            residual, positions, slots, page_table, lengths, cos_table, sin_table,
            norm1_all, norm2_all, w_qkv_all, s_qkv_all, b_qkv_all, w_o_all, s_o_all,
            w_gu_all, s_gu_all, w_down_all, s_down_all, scratch,
            k0, k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, k11, k12, k13,
            k14, k15, k16, k17, k18, k19, k20, k21, k22, k23, k24, k25, k26, k27,
            v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13,
            v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27,
            live_counts,
            use_live_counts,
            page_table_cols,
            num_pages,
        ).launch(
            grid=(num_ctas, 1, 1),
            block=(MEGAKERNEL_THREADS, 1, 1),
            cooperative=True,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        residual: cute.Pointer,
        positions: cute.Pointer,
        slots: cute.Pointer,
        page_table: cute.Pointer,
        lengths: cute.Pointer,
        cos_table: cute.Pointer,
        sin_table: cute.Pointer,
        norm1_all: cute.Pointer,
        norm2_all: cute.Pointer,
        w_qkv_all: cute.Pointer,
        s_qkv_all: cute.Pointer,
        b_qkv_all: cute.Pointer,
        w_o_all: cute.Pointer,
        s_o_all: cute.Pointer,
        w_gu_all: cute.Pointer,
        s_gu_all: cute.Pointer,
        w_down_all: cute.Pointer,
        s_down_all: cute.Pointer,
        scratch: cute.Pointer,
        k0: cute.Pointer, k1: cute.Pointer, k2: cute.Pointer, k3: cute.Pointer,
        k4: cute.Pointer, k5: cute.Pointer, k6: cute.Pointer, k7: cute.Pointer,
        k8: cute.Pointer, k9: cute.Pointer, k10: cute.Pointer, k11: cute.Pointer,
        k12: cute.Pointer, k13: cute.Pointer, k14: cute.Pointer, k15: cute.Pointer,
        k16: cute.Pointer, k17: cute.Pointer, k18: cute.Pointer, k19: cute.Pointer,
        k20: cute.Pointer, k21: cute.Pointer, k22: cute.Pointer, k23: cute.Pointer,
        k24: cute.Pointer, k25: cute.Pointer, k26: cute.Pointer, k27: cute.Pointer,
        v0: cute.Pointer, v1: cute.Pointer, v2: cute.Pointer, v3: cute.Pointer,
        v4: cute.Pointer, v5: cute.Pointer, v6: cute.Pointer, v7: cute.Pointer,
        v8: cute.Pointer, v9: cute.Pointer, v10: cute.Pointer, v11: cute.Pointer,
        v12: cute.Pointer, v13: cute.Pointer, v14: cute.Pointer, v15: cute.Pointer,
        v16: cute.Pointer, v17: cute.Pointer, v18: cute.Pointer, v19: cute.Pointer,
        v20: cute.Pointer, v21: cute.Pointer, v22: cute.Pointer, v23: cute.Pointer,
        v24: cute.Pointer, v25: cute.Pointer, v26: cute.Pointer, v27: cute.Pointer,
        live_counts: cute.Pointer,
        use_live_counts: Int32,
        page_table_cols: Int32,
        num_pages: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        bid_x, _, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        bid = Int32(bid_x)
        tid = Int32(tid_x)
        gdim = Int32(cute.arch.grid_dim()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        group = lane >> Int32(2)
        quad = lane & Int32(3)

        smem = cutlass.utils.SmemAllocator()
        kv_ptrs = smem.allocate_tensor(Int64, cute.make_layout((56,)), byte_alignment=16)
        warp_smem = smem.allocate_tensor(Float32, cute.make_layout((6,)), byte_alignment=16)
        red_smem = smem.allocate_tensor(Float32, cute.make_layout((640,)), byte_alignment=16)
        k_smem = smem.allocate_tensor(Uint32, cute.make_layout((1024,)), byte_alignment=16)
        v_smem = smem.allocate_tensor(Uint32, cute.make_layout((1024,)), byte_alignment=16)
        xn_smem_elems = (self.batch_size * 768) if self.smem_xnorm else 16
        xn_smem = smem.allocate_tensor(Uint32, cute.make_layout((xn_smem_elems,)), byte_alignment=16)

        if tid == Int32(0):
            k_tuple = (
                k0, k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, k11, k12, k13,
                k14, k15, k16, k17, k18, k19, k20, k21, k22, k23, k24, k25, k26, k27,
            )
            v_tuple = (
                v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13,
                v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27,
            )
            for li in cutlass.range_constexpr(28):
                kv_ptrs[li] = Int64(k_tuple[li].toint())
                kv_ptrs[28 + li] = Int64(v_tuple[li].toint())
        cute.arch.sync_threads()

        res_base = Int64(residual.toint())
        cos_base = Int64(cos_table.toint())
        sin_base = Int64(sin_table.toint())
        pt_base = Int64(page_table.toint())
        live_seqs = Int32(self.batch_size)
        if use_live_counts != Int32(0):
            live_seqs = _ld_global_nc_i32(Int64(live_counts.toint()) + Int64(4))
        total_kv_slots = Int64(num_pages) * Int64(PAGE_TOKENS)

        scr_base = Int64(scratch.toint())
        xnorm_base = scr_base + Int64(self.layout["x_norm"])
        res_tmp_base = scr_base + Int64(self.layout["res_tmp"])
        qbuf_base = scr_base + Int64(self.layout["q_buf"])
        attn_base = scr_base + Int64(self.layout["attn_out"])
        act_base = scr_base + Int64(self.layout["act_buf"])
        down_base = scr_base + Int64(self.layout["down_fp32"])
        ofp32_base = scr_base + Int64(self.layout["o_fp32"])
        so_base = scr_base + Int64(self.layout["split_o"])
        sml_base = scr_base + Int64(self.layout["split_ml"])
        bar_addr = scr_base + Int64(self.layout["barrier"])

        # Read starting 3-slot ring phase via GPU-acquire load (0 initially; updated by bid==0 after final barrier).
        bar_slot = _ld_global_acquire_i32(bar_addr + Int64(12))
        acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)

        for layer in range(NUM_LAYERS):
            li = Int64(layer)
            n1_ptr = Int64(norm1_all.toint()) + li * Int64(NORM_LAYER_BYTES)
            n2_ptr = Int64(norm2_all.toint()) + li * Int64(NORM_LAYER_BYTES)
            wqkv_ptr = Int64(w_qkv_all.toint()) + li * Int64(W_QKV_LAYER_BYTES)
            sqkv_ptr = Int64(s_qkv_all.toint()) + li * Int64(S_QKV_LAYER_BYTES)
            bqkv_ptr = Int64(b_qkv_all.toint()) + li * Int64(B_QKV_LAYER_BYTES)
            wo_ptr = Int64(w_o_all.toint()) + li * Int64(W_O_LAYER_BYTES)
            so_w_ptr = Int64(s_o_all.toint()) + li * Int64(S_O_LAYER_BYTES)
            wgu_ptr = Int64(w_gu_all.toint()) + li * Int64(W_GU_LAYER_BYTES)
            sgu_ptr = Int64(s_gu_all.toint()) + li * Int64(S_GU_LAYER_BYTES)
            wd_ptr = Int64(w_down_all.toint()) + li * Int64(W_DOWN_LAYER_BYTES)
            sd_ptr = Int64(s_down_all.toint()) + li * Int64(S_DOWN_LAYER_BYTES)
            k_cache_ptr = kv_ptrs[layer]
            v_cache_ptr = kv_ptrs[28 + layer]

            # ------------------------------------------------------------------
            # STAGE 1+2: RMSNorm(1536) + QKV + Bias + In-Register 1D RoPE + KV Write
            # ------------------------------------------------------------------
            if cutlass.const_expr(self.smem_xnorm):
                if bid < Int32(128):
                    self._rmsnorm_into_smem(
                        res_base, res_tmp_base, down_base, Int32(layer), n1_ptr, xn_smem, warp_smem, bid, tid, warp, lane
                    )
            else:
                b_row = bid
                while b_row < Int32(self.batch_size):
                    row_bf16 = res_base + Int64(b_row) * Int64(HIDDEN * 2) + Int64(tid * 16)
                    r0, r1, r2, r3 = ld_global_cg_v4_u32(row_bf16)
                    r_p = (r0, r1, r2, r3)
                    vals = cute.make_rmem_tensor((8,), Float32)
                    ss = Float32(0.0)
                    if layer > Int32(0):
                        d_off = down_base + Int64(b_row) * Int64(HIDDEN * 4) + Int64(tid * 32)
                        h_out = cute.make_rmem_tensor((4,), Uint32)
                        for i in cutlass.range_constexpr(4):
                            a0, a1 = _unpack_bf16x2_to_f32x2(r_p[i])
                            d0 = ld_global_cg_f32(d_off + Int64(i * 8))
                            d1 = ld_global_cg_f32(d_off + Int64(i * 8 + 4))
                            st_global_f32(d_off + Int64(i * 8), Float32(0.0))
                            st_global_f32(d_off + Int64(i * 8 + 4), Float32(0.0))
                            hp = _pack_f32x2_to_bf16x2_exact(a0 + Float32(BFloat16(d0)), a1 + Float32(BFloat16(d1)))
                            h_out[i] = hp
                            h0, h1 = _unpack_bf16x2_to_f32x2(hp)
                            vals[2 * i] = h0
                            vals[2 * i + 1] = h1
                            ss = ss + h0 * h0 + h1 * h1
                        st_global_v4_u32(row_bf16, h_out[0], h_out[1], h_out[2], h_out[3])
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
                    tot_ss = Float32(0.0)
                    for wi in cutlass.range_constexpr(6):
                        tot_ss = tot_ss + warp_smem[wi]
                    inv_rms = cute.math.rsqrt(tot_ss * Float32(1.0 / 1536.0) + Float32(RMS_EPS))
                    w0, w1, w2, w3 = ld_global_nc_v4_u32(n1_ptr + Int64(tid * 16))
                    w_p = (w0, w1, w2, w3)
                    xn_out = cute.make_rmem_tensor((4,), Uint32)
                    for i in cutlass.range_constexpr(4):
                        g0, g1 = _unpack_bf16x2_to_f32x2(w_p[i])
                        xn_out[i] = _pack_f32x2_to_bf16x2_exact(vals[2 * i] * inv_rms * g0, vals[2 * i + 1] * inv_rms * g1)
                    st_global_v4_u32(
                        xnorm_base + Int64(b_row) * Int64(HIDDEN * 2) + Int64(tid * 16),
                        xn_out[0], xn_out[1], xn_out[2], xn_out[3],
                    )
                    b_row = b_row + gdim
                bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

            qkv_tile = bid
            while qkv_tile < Int32(128):
                head = qkv_tile >> Int32(3)
                sub = qkv_tile & Int32(7)
                d_lo = sub * Int32(8) + group
                row_a = head * Int32(128) + d_lo
                row_b = row_a + Int32(64)

                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    acc[mt, 0] = Float32(0.0)
                    acc[mt, 1] = Float32(0.0)
                    acc[mt, 2] = Float32(0.0)
                    acc[mt, 3] = Float32(0.0)

                if cutlass.const_expr(self.smem_xnorm):
                    self._mxfp8_mma_tile_k1536_smem(
                        xn_smem, wqkv_ptr, sqkv_ptr, row_a, row_b, warp, group, quad, acc
                    )
                else:
                    self._mxfp8_mma_tile_k1536_gmem(
                        xnorm_base, wqkv_ptr, sqkv_ptr, row_a, row_b, warp, group, quad, acc, warp * Int32(2), 2
                    )

                ba = Float32(ld_global_nc_bf16(bqkv_ptr + Int64(row_a) * Int64(2)))
                bb = Float32(ld_global_nc_bf16(bqkv_ptr + Int64(row_b) * Int64(2)))

                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    v0_s, v1_s, v2_s, v3_s = self._reduce_6warps_smem(acc, Int32(mt), warp, lane, red_smem)
                    if warp == Int32(0):
                        for sub_t in cutlass.range_constexpr(2):
                            tok = Int32(mt * 8) + quad * Int32(2) + Int32(sub_t)
                            if tok < Int32(self.batch_size):
                                raw_a = v0_s if cutlass.const_expr(sub_t == 0) else v1_s
                                raw_b = v2_s if cutlass.const_expr(sub_t == 0) else v3_s
                                xa = Float32(BFloat16(Float32(BFloat16(raw_a)) + ba))
                                xb = Float32(BFloat16(Float32(BFloat16(raw_b)) + bb))

                                if head < Int32(14):
                                    raw_p = positions[Int64(tok)]
                                    p_clamped = raw_p
                                    if p_clamped < Int64(0):
                                        p_clamped = Int64(0)
                                    if p_clamped >= Int64(self.max_pos):
                                        p_clamped = Int64(self.max_pos - 1)
                                    cs_off = p_clamped * Int64(HALF_DIM * 4) + Int64(d_lo * 4)
                                    c_val = ld_global_nc_f32(cos_base + cs_off)
                                    s_val = ld_global_nc_f32(sin_base + cs_off)
                                    rot_a = xa * c_val - xb * s_val
                                    rot_b = xb * c_val + xa * s_val

                                    if head < Int32(12):
                                        dst_q = qbuf_base + (Int64(tok) * Int64(Q_HEADS) + Int64(head)) * Int64(HEAD_DIM * 2)
                                        st_global_u16(dst_q + Int64(d_lo * 2), _f32_to_bf16_bits(rot_a))
                                        st_global_u16(dst_q + Int64((d_lo + Int32(64)) * 2), _f32_to_bf16_bits(rot_b))
                                    else:
                                        sl = slots[Int64(tok)]
                                        if (sl >= Int64(0)) & (sl < total_kv_slots):
                                            kv_h = head - Int32(12)
                                            if cutlass.const_expr(self.kv_fp8):
                                                dst_k = k_cache_ptr + (sl * Int64(KV_HEADS) + Int64(kv_h)) * Int64(HEAD_DIM)
                                                st_global_u8(dst_k + Int64(d_lo), Uint8(cvt_f32_to_e4m3(rot_a)))
                                                st_global_u8(dst_k + Int64(d_lo + Int32(64)), Uint8(cvt_f32_to_e4m3(rot_b)))
                                            else:
                                                dst_k = k_cache_ptr + (sl * Int64(KV_HEADS) + Int64(kv_h)) * Int64(HEAD_DIM * 2)
                                                st_global_u16(dst_k + Int64(d_lo * 2), _f32_to_bf16_bits(rot_a))
                                                st_global_u16(dst_k + Int64((d_lo + Int32(64)) * 2), _f32_to_bf16_bits(rot_b))
                                else:
                                    sl = slots[Int64(tok)]
                                    if (sl >= Int64(0)) & (sl < total_kv_slots):
                                        kv_h = head - Int32(14)
                                        if cutlass.const_expr(self.kv_fp8):
                                            dst_v = v_cache_ptr + (sl * Int64(KV_HEADS) + Int64(kv_h)) * Int64(HEAD_DIM)
                                            st_global_u8(dst_v + Int64(d_lo), Uint8(cvt_f32_to_e4m3(xa)))
                                            st_global_u8(dst_v + Int64(d_lo + Int32(64)), Uint8(cvt_f32_to_e4m3(xb)))
                                        else:
                                            dst_v = v_cache_ptr + (sl * Int64(KV_HEADS) + Int64(kv_h)) * Int64(HEAD_DIM * 2)
                                            st_global_u16(dst_v + Int64(d_lo * 2), _f32_to_bf16_bits(xa))
                                            st_global_u16(dst_v + Int64((d_lo + Int32(64)) * 2), _f32_to_bf16_bits(xb))
                qkv_tile = qkv_tile + gdim
            bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

            if cutlass.const_expr(self.smem_xnorm):
                if layer > Int32(0):
                    self._commit_res_and_zero_upd(res_base, res_tmp_base, down_base, bid, tid, gdim)

            # ------------------------------------------------------------------
            # STAGE 3: Dynamic 6-Warp Split-KV Paged GQA Attention
            # ------------------------------------------------------------------
            total_attn_tasks = Int32(self.batch_size * KV_HEADS * self.splits)
            task_id = bid
            while task_id < total_attn_tasks:
                s_id = task_id % Int32(self.splits)
                grp_id = task_id // Int32(self.splits)
                kv_h = grp_id % Int32(KV_HEADS)
                b_idx = grp_id // Int32(KV_HEADS)

                seq_len = Int32(0)
                if b_idx < live_seqs:
                    seq_len = Int32(lengths[Int64(b_idx)])
                act_splits = cutlass.min(Int32(self.splits), cutlass.max(Int32(1), (seq_len + Int32(31)) // Int32(32)))

                if (b_idx < live_seqs) & (s_id < act_splits):
                    q_h = kv_h * Int32(6) + warp
                    q_addr = qbuf_base + (Int64(b_idx) * Int64(Q_HEADS) + Int64(q_h)) * Int64(HEAD_DIM * 2) + Int64(lane * 8)
                    q_u0, q_u1 = _ld_global_cg_v2_u32(q_addr)
                    q0, q1 = _unpack_bf16x2_to_f32x2(q_u0)
                    q2, q3 = _unpack_bf16x2_to_f32x2(q_u1)
                    q0 = q0 * Float32(ATTN_SCALE)
                    q1 = q1 * Float32(ATTN_SCALE)
                    q2 = q2 * Float32(ATTN_SCALE)
                    q3 = q3 * Float32(ATTN_SCALE)

                    m_val = Float32(-1e30)
                    l_val = Float32(0.0)
                    o0 = Float32(0.0)
                    o1 = Float32(0.0)
                    o2 = Float32(0.0)
                    o3 = Float32(0.0)

                    if seq_len > Int32(0):
                        tps = (seq_len + act_splits - Int32(1)) // act_splits
                        t_start = s_id * tps
                        t_end = cutlass.min(seq_len, t_start + tps)
                        pt_row = pt_base + Int64(b_idx) * Int64(self.page_table_stride) * Int64(4)

                        t_cur = t_start
                        while t_cur < t_end:
                            tile_n = cutlass.min(Int32(16), t_end - t_cur)
                            if tid < Int32(128):
                                ti = tid >> Int32(3)
                                ch = tid & Int32(7)
                                if ti < tile_n:
                                    t_pos = t_cur + ti
                                    pg_idx = t_pos // Int32(PAGE_TOKENS)
                                    pg_off = t_pos % Int32(PAGE_TOKENS)
                                    sm_off = ti * Int32(64) + ch * Int32(8)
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

                            if tile_n == Int32(16):
                                for grp4 in cutlass.range_constexpr(4):
                                    t0_i = Int32(grp4 * 4)
                                    s_dots = cute.make_rmem_tensor((4,), Float32)
                                    for j in cutlass.range_constexpr(4):
                                        sm_idx = (t0_i + Int32(j)) * Int32(64) + lane * Int32(2)
                                        kk0, kk1 = _unpack_bf16x2_to_f32x2(k_smem[sm_idx])
                                        kk2, kk3 = _unpack_bf16x2_to_f32x2(k_smem[sm_idx + Int32(1)])
                                        d_val = q0 * kk0 + q1 * kk1 + q2 * kk2 + q3 * kk3
                                        for off in (16, 8, 4, 2, 1):
                                            d_val = d_val + _shfl_xor_f32(d_val, Int32(off))
                                        s_dots[j] = d_val
                                    m4 = fmax_f32(fmax_f32(s_dots[0], s_dots[1]), fmax_f32(s_dots[2], s_dots[3]))
                                    m_new = fmax_f32(m_val, m4)
                                    alpha = _fast_exp2_f32((m_val - m_new) * Float32(LOG2E))
                                    o0 = o0 * alpha
                                    o1 = o1 * alpha
                                    o2 = o2 * alpha
                                    o3 = o3 * alpha
                                    l_val = l_val * alpha
                                    m_val = m_new
                                    for j in cutlass.range_constexpr(4):
                                        p_w = _fast_exp2_f32((s_dots[j] - m_new) * Float32(LOG2E))
                                        l_val = l_val + p_w
                                        sm_idx = (t0_i + Int32(j)) * Int32(64) + lane * Int32(2)
                                        vv0, vv1 = _unpack_bf16x2_to_f32x2(v_smem[sm_idx])
                                        vv2, vv3 = _unpack_bf16x2_to_f32x2(v_smem[sm_idx + Int32(1)])
                                        o0 = o0 + p_w * vv0
                                        o1 = o1 + p_w * vv1
                                        o2 = o2 + p_w * vv2
                                        o3 = o3 + p_w * vv3
                            else:
                                ti_l = Int32(0)
                                while ti_l < tile_n:
                                    sm_idx = ti_l * Int32(64) + lane * Int32(2)
                                    kk0, kk1 = _unpack_bf16x2_to_f32x2(k_smem[sm_idx])
                                    kk2, kk3 = _unpack_bf16x2_to_f32x2(k_smem[sm_idx + Int32(1)])
                                    dot = q0 * kk0 + q1 * kk1 + q2 * kk2 + q3 * kk3
                                    for off in (16, 8, 4, 2, 1):
                                        dot = dot + _shfl_xor_f32(dot, Int32(off))
                                    m_new = fmax_f32(m_val, dot)
                                    alpha = _fast_exp2_f32((m_val - m_new) * Float32(LOG2E))
                                    p_w = _fast_exp2_f32((dot - m_new) * Float32(LOG2E))
                                    l_val = l_val * alpha + p_w
                                    vv0, vv1 = _unpack_bf16x2_to_f32x2(v_smem[sm_idx])
                                    vv2, vv3 = _unpack_bf16x2_to_f32x2(v_smem[sm_idx + Int32(1)])
                                    o0 = o0 * alpha + p_w * vv0
                                    o1 = o1 * alpha + p_w * vv1
                                    o2 = o2 * alpha + p_w * vv2
                                    o3 = o3 * alpha + p_w * vv3
                                    m_val = m_new
                                    ti_l = ti_l + Int32(1)
                            cute.arch.sync_threads()
                            t_cur = t_cur + Int32(16)

                    if act_splits == Int32(1):
                        inv_l = _fast_rcp_f32(l_val) if l_val > Float32(0.0) else Float32(0.0)
                        dst_a = attn_base + (Int64(b_idx) * Int64(Q_HEADS) + Int64(q_h)) * Int64(HEAD_DIM * 2) + Int64(lane * 8)
                        st_global_v2_u32(
                            dst_a,
                            _pack_f32x2_to_bf16x2_exact(o0 * inv_l, o1 * inv_l),
                            _pack_f32x2_to_bf16x2_exact(o2 * inv_l, o3 * inv_l),
                        )
                    else:
                        s_idx = (Int64(b_idx) * Int64(Q_HEADS) + Int64(q_h)) * Int64(self.splits) + Int64(s_id)
                        so_dst = so_base + s_idx * Int64(HEAD_DIM * 4) + Int64(lane * 16)
                        st_global_f32(so_dst, o0)
                        st_global_f32(so_dst + Int64(4), o1)
                        st_global_f32(so_dst + Int64(8), o2)
                        st_global_f32(so_dst + Int64(12), o3)
                        if lane == Int32(0):
                            sml_dst = sml_base + s_idx * Int64(8)
                            st_global_f32(sml_dst, m_val)
                            st_global_f32(sml_dst + Int64(4), l_val)
                elif (b_idx >= live_seqs) & (s_id == Int32(0)):
                    q_h = kv_h * Int32(6) + warp
                    dst_a = attn_base + (Int64(b_idx) * Int64(Q_HEADS) + Int64(q_h)) * Int64(HEAD_DIM * 2) + Int64(lane * 8)
                    st_global_v2_u32(dst_a, Uint32(0), Uint32(0))
                task_id = task_id + gdim

            bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

            if cutlass.const_expr(self.splits > 1):
                red_id = bid
                while red_id < Int32(self.batch_size * KV_HEADS):
                    b_idx = red_id // Int32(KV_HEADS)
                    kv_h = red_id % Int32(KV_HEADS)
                    seq_len = Int32(0)
                    if b_idx < live_seqs:
                        seq_len = Int32(lengths[Int64(b_idx)])
                    act_splits = cutlass.min(Int32(self.splits), cutlass.max(Int32(1), (seq_len + Int32(31)) // Int32(32)))
                    if act_splits > Int32(1):
                        q_h = kv_h * Int32(6) + warp
                        head_base = (Int64(b_idx) * Int64(Q_HEADS) + Int64(q_h)) * Int64(self.splits)
                        m_max = Float32(-1e30)
                        si = Int32(0)
                        while si < act_splits:
                            ms = ld_global_cg_f32(sml_base + (head_base + Int64(si)) * Int64(8))
                            m_max = fmax_f32(m_max, ms)
                            si = si + Int32(1)
                        l_tot = Float32(0.0)
                        c0 = Float32(0.0)
                        c1 = Float32(0.0)
                        c2 = Float32(0.0)
                        c3 = Float32(0.0)
                        si = Int32(0)
                        while si < act_splits:
                            s_i64 = head_base + Int64(si)
                            ls = ld_global_cg_f32(sml_base + s_i64 * Int64(8) + Int64(4))
                            if ls > Float32(0.0):
                                ms = ld_global_cg_f32(sml_base + s_i64 * Int64(8))
                                w_s = _fast_exp2_f32((ms - m_max) * Float32(LOG2E))
                                l_tot = l_tot + ls * w_s
                                so_p = so_base + s_i64 * Int64(HEAD_DIM * 4) + Int64(lane * 16)
                                c0 = c0 + ld_global_cg_f32(so_p) * w_s
                                c1 = c1 + ld_global_cg_f32(so_p + Int64(4)) * w_s
                                c2 = c2 + ld_global_cg_f32(so_p + Int64(8)) * w_s
                                c3 = c3 + ld_global_cg_f32(so_p + Int64(12)) * w_s
                            si = si + Int32(1)
                        inv_l = _fast_rcp_f32(l_tot) if l_tot > Float32(0.0) else Float32(0.0)
                        dst_a = attn_base + (Int64(b_idx) * Int64(Q_HEADS) + Int64(q_h)) * Int64(HEAD_DIM * 2) + Int64(lane * 8)
                        st_global_v2_u32(
                            dst_a,
                            _pack_f32x2_to_bf16x2_exact(c0 * inv_l, c1 * inv_l),
                            _pack_f32x2_to_bf16x2_exact(c2 * inv_l, c3 * inv_l),
                        )
                    red_id = red_id + gdim
                bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

            # ------------------------------------------------------------------
            # STAGE 4: O_proj MXFP8 TC-GEMV [1536, 1536] (o_split_k=2 -> 192 tiles)
            # ------------------------------------------------------------------
            ot = bid
            while ot < Int32(96 * self.o_split_k):
                n_tile = ot // Int32(self.o_split_k)
                ks = ot % Int32(self.o_split_k)
                row_a = n_tile * Int32(16) + group
                row_b = row_a + Int32(8)
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    acc[mt, 0] = Float32(0.0)
                    acc[mt, 1] = Float32(0.0)
                    acc[mt, 2] = Float32(0.0)
                    acc[mt, 3] = Float32(0.0)
                self._mxfp8_mma_tile_k1536_gmem(
                    attn_base, wo_ptr, so_w_ptr, row_a, row_b, warp, group, quad, acc, ks * Int32(6) + warp, 1
                )
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    v0_s, v1_s, v2_s, v3_s = self._reduce_6warps_smem(acc, Int32(mt), warp, lane, red_smem)
                    if warp == Int32(0):
                        for sub_t in cutlass.range_constexpr(2):
                            tok = Int32(mt * 8) + quad * Int32(2) + Int32(sub_t)
                            if tok < Int32(self.batch_size):
                                oa = v0_s if cutlass.const_expr(sub_t == 0) else v1_s
                                ob = v2_s if cutlass.const_expr(sub_t == 0) else v3_s
                                dst_o = ofp32_base + Int64(tok) * Int64(HIDDEN * 4)
                                red_add_global_f32(dst_o + Int64(row_a * 4), oa)
                                red_add_global_f32(dst_o + Int64(row_b * 4), ob)
                ot = ot + gdim
            bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

            # ------------------------------------------------------------------
            # STAGE 5: Fused Post-RMSNorm + Gate_Up [17920, 1536] (1,120 tiles)
            # ------------------------------------------------------------------
            if cutlass.const_expr(self.smem_xnorm):
                self._rmsnorm_into_smem(
                    res_base, res_tmp_base, ofp32_base, Int32(1), n2_ptr, xn_smem, warp_smem, bid, tid, warp, lane
                )
            else:
                b_row = bid
                while b_row < Int32(self.batch_size):
                    row_bf16 = res_base + Int64(b_row) * Int64(HIDDEN * 2) + Int64(tid * 16)
                    r0, r1, r2, r3 = ld_global_cg_v4_u32(row_bf16)
                    r_p = (r0, r1, r2, r3)
                    o_off = ofp32_base + Int64(b_row) * Int64(HIDDEN * 4) + Int64(tid * 32)
                    vals = cute.make_rmem_tensor((8,), Float32)
                    h_out = cute.make_rmem_tensor((4,), Uint32)
                    ss = Float32(0.0)
                    for i in cutlass.range_constexpr(4):
                        a0, a1 = _unpack_bf16x2_to_f32x2(r_p[i])
                        d0 = ld_global_cg_f32(o_off + Int64(i * 8))
                        d1 = ld_global_cg_f32(o_off + Int64(i * 8 + 4))
                        st_global_f32(o_off + Int64(i * 8), Float32(0.0))
                        st_global_f32(o_off + Int64(i * 8 + 4), Float32(0.0))
                        hp = _pack_f32x2_to_bf16x2_exact(a0 + Float32(BFloat16(d0)), a1 + Float32(BFloat16(d1)))
                        h_out[i] = hp
                        h0, h1 = _unpack_bf16x2_to_f32x2(hp)
                        vals[2 * i] = h0
                        vals[2 * i + 1] = h1
                        ss = ss + h0 * h0 + h1 * h1
                    st_global_v4_u32(row_bf16, h_out[0], h_out[1], h_out[2], h_out[3])
                    for off in (16, 8, 4, 2, 1):
                        ss = ss + _shfl_xor_f32(ss, Int32(off))
                    if lane == Int32(0):
                        warp_smem[warp] = ss
                    cute.arch.sync_threads()
                    tot_ss = Float32(0.0)
                    for wi in cutlass.range_constexpr(6):
                        tot_ss = tot_ss + warp_smem[wi]
                    inv_rms = cute.math.rsqrt(tot_ss * Float32(1.0 / 1536.0) + Float32(RMS_EPS))
                    w0, w1, w2, w3 = ld_global_nc_v4_u32(n2_ptr + Int64(tid * 16))
                    w_p = (w0, w1, w2, w3)
                    xn_out = cute.make_rmem_tensor((4,), Uint32)
                    for i in cutlass.range_constexpr(4):
                        g0, g1 = _unpack_bf16x2_to_f32x2(w_p[i])
                        xn_out[i] = _pack_f32x2_to_bf16x2_exact(vals[2 * i] * inv_rms * g0, vals[2 * i + 1] * inv_rms * g1)
                    st_global_v4_u32(
                        xnorm_base + Int64(b_row) * Int64(HIDDEN * 2) + Int64(tid * 16),
                        xn_out[0], xn_out[1], xn_out[2], xn_out[3],
                    )
                    b_row = b_row + gdim
                bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

            # Paired Gate+Up in one MMA: row_a from W_gate, row_b from W_up, fusing SwiGLU in registers.
            tile_g = bid
            while tile_g < Int32(INTER // 8):
                row_a = tile_g * Int32(8) + group
                row_b = Int32(INTER) + row_a

                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    acc[mt, 0] = Float32(0.0)
                    acc[mt, 1] = Float32(0.0)
                    acc[mt, 2] = Float32(0.0)
                    acc[mt, 3] = Float32(0.0)

                if cutlass.const_expr(self.smem_xnorm):
                    self._mxfp8_mma_tile_k1536_smem(
                        xn_smem, wgu_ptr, sgu_ptr, row_a, row_b, warp, group, quad, acc
                    )
                else:
                    self._mxfp8_mma_tile_k1536_gmem(
                        xnorm_base, wgu_ptr, sgu_ptr, row_a, row_b, warp, group, quad, acc, warp * Int32(2), 2
                    )

                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    v0_s, v1_s, v2_s, v3_s = self._reduce_6warps_smem(acc, Int32(mt), warp, lane, red_smem)
                    if warp == Int32(0):
                        for sub_t in cutlass.range_constexpr(2):
                            tok = Int32(mt * 8) + quad * Int32(2) + Int32(sub_t)
                            if tok < Int32(self.batch_size):
                                g_val = v0_s if cutlass.const_expr(sub_t == 0) else v1_s
                                u_val = v2_s if cutlass.const_expr(sub_t == 0) else v3_s
                                act_val = (
                                    g_val * _fast_rcp_f32(Float32(1.0) + _fast_exp2_f32(-g_val * Float32(LOG2E)))
                                ) * u_val
                                dst_act = act_base + Int64(tok) * Int64(INTER * 2)
                                st_global_u16(dst_act + Int64(row_a * 2), _f32_to_bf16_bits(act_val))
                tile_g = tile_g + gdim
            bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

            if cutlass.const_expr(self.smem_xnorm):
                self._commit_res_and_zero_upd(res_base, res_tmp_base, ofp32_base, bid, tid, gdim)

            # ------------------------------------------------------------------
            # STAGE 6: Down_proj [1536, 8960] (down_split_k=3 -> 288 tiles)
            # ------------------------------------------------------------------
            dt = bid
            while dt < Int32(96 * self.down_split_k):
                n_tile = dt // Int32(self.down_split_k)
                ks = dt % Int32(self.down_split_k)
                row_a = n_tile * Int32(16) + group
                row_b = row_a + Int32(8)

                c_start = (ks * Int32(70)) // Int32(self.down_split_k)
                c_end = ((ks + Int32(1)) * Int32(70)) // Int32(self.down_split_k)

                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    acc[mt, 0] = Float32(0.0)
                    acc[mt, 1] = Float32(0.0)
                    acc[mt, 2] = Float32(0.0)
                    acc[mt, 3] = Float32(0.0)

                ch = c_start + warp
                while ch < c_end:
                    k_col = ch * Int32(128) + quad * Int32(32)
                    g = ch * Int32(4) + quad
                    w_off = Int64(k_col)
                    x_off = Int64(k_col) * Int64(2)

                    pa0, pa1, pa2, pa3, pa4, pa5, pa6, pa7 = ld_global_nc_evict_v8_u32(
                        wd_ptr + Int64(row_a) * Int64(INTER) + w_off
                    )
                    pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7 = ld_global_nc_evict_v8_u32(
                        wd_ptr + Int64(row_b) * Int64(INTER) + w_off
                    )
                    sa = _ue8m0_to_bf16x2_sm120(Uint32(ld_global_nc_u8(sd_ptr + _f8_128x4_offset(row_a, g, 70))))
                    sb = _ue8m0_to_bf16x2_sm120(Uint32(ld_global_nc_u8(sd_ptr + _f8_128x4_offset(row_b, g, 70))))
                    pa_w = (pa0, pa1, pa2, pa3, pa4, pa5, pa6, pa7)
                    pb_w = (pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7)
                    for qtr in cutlass.range_constexpr(4):
                        wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa_w[qtr * 2], sa)
                        wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa_w[qtr * 2 + 1], sa)
                        wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb_w[qtr * 2], sb)
                        wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb_w[qtr * 2 + 1], sb)
                        h_off = x_off + Int64(qtr * 16)
                        for mt in cutlass.range_constexpr(self.max_m_tiles):
                            tok = cutlass.min(Int32(mt * 8) + group, Int32(self.batch_size - 1))
                            p_row = act_base + Int64(tok) * Int64(INTER * 2) + h_off
                            x0, x1, x2, x3 = ld_global_cg_v4_u32(p_row)
                            c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                                acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3],
                                wa0, wb0, wa1, wb1, x0, x1,
                            )
                            c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                                c0, c1, c2, c3, wa2, wb2, wa3, wb3, x2, x3,
                            )
                            acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = c0, c1, c2, c3
                    ch = ch + Int32(6)

                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    v0_s, v1_s, v2_s, v3_s = self._reduce_6warps_smem(acc, Int32(mt), warp, lane, red_smem)
                    if warp == Int32(0):
                        for sub_t in cutlass.range_constexpr(2):
                            tok = Int32(mt * 8) + quad * Int32(2) + Int32(sub_t)
                            if tok < Int32(self.batch_size):
                                da = v0_s if cutlass.const_expr(sub_t == 0) else v1_s
                                db = v2_s if cutlass.const_expr(sub_t == 0) else v3_s
                                dst_d = down_base + Int64(tok) * Int64(HIDDEN * 4)
                                red_add_global_f32(dst_d + Int64(row_a * 4), da)
                                red_add_global_f32(dst_d + Int64(row_b * 4), db)
                dt = dt + gdim
            bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

        # Final epilogue after Layer 27: residual += down_fp32; down_fp32 = 0.
        b_row = bid
        while b_row < Int32(self.batch_size):
            row_bf16 = res_base + Int64(b_row) * Int64(HIDDEN * 2) + Int64(tid * 16)
            r0, r1, r2, r3 = ld_global_cg_v4_u32(row_bf16)
            r_p = (r0, r1, r2, r3)
            d_off = down_base + Int64(b_row) * Int64(HIDDEN * 4) + Int64(tid * 32)
            h_out = cute.make_rmem_tensor((4,), Uint32)
            for i in cutlass.range_constexpr(4):
                a0, a1 = _unpack_bf16x2_to_f32x2(r_p[i])
                d0 = ld_global_cg_f32(d_off + Int64(i * 8))
                d1 = ld_global_cg_f32(d_off + Int64(i * 8 + 4))
                st_global_f32(d_off + Int64(i * 8), Float32(0.0))
                st_global_f32(d_off + Int64(i * 8 + 4), Float32(0.0))
                h_out[i] = _pack_f32x2_to_bf16x2_exact(a0 + Float32(BFloat16(d0)), a1 + Float32(BFloat16(d1)))
            st_global_v4_u32(row_bf16, h_out[0], h_out[1], h_out[2], h_out[3])
            b_row = b_row + gdim

        bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)
        if bid == Int32(0) and tid == Int32(0):
            # All CTAs read initial bar_slot before the first barrier, so storing next phase is race-free.
            st_global_release_i32(bar_addr + Int64(12), bar_slot)
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _ptr(t: torch.Tensor, ctype, align: int = 16):
    return make_ptr(ctype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def _dummy_ptr(ctype, align: int = 16):
    return make_ptr(ctype, 256, cute.AddressSpace.gmem, assumed_align=align)


def _compiled_cu_function(compiled: object) -> int:
    """Resolve the loaded CUDA driver CUfunction handle for a compiled CuTe-DSL program."""
    direct = getattr(compiled, "function", None)
    if isinstance(direct, int) and direct > 0:
        return int(direct)
    try:
        executable = getattr(compiled, "_executable", compiled)
        raw_lib = getattr(executable, "library", None)
        if raw_lib is None:
            jit_module = getattr(executable, "jit_module", None)
            libraries = getattr(jit_module, "cuda_library", None) if jit_module is not None else None
            raw_lib = libraries[0] if libraries else None
        if raw_lib is None:
            return 0
        lib = cuda.CUlibrary(int(raw_lib))
        err, count = cuda.cuLibraryGetKernelCount(lib)
        if err != cuda.CUresult.CUDA_SUCCESS or int(count) <= 0:
            return 0
        err, kernels = cuda.cuLibraryEnumerateKernels(int(count), lib)
        if err != cuda.CUresult.CUDA_SUCCESS or not kernels:
            return 0
        err, fn = cuda.cuKernelGetFunction(kernels[0])
        if err != cuda.CUresult.CUDA_SUCCESS:
            return 0
        return int(fn)
    except Exception:
        return 0


def _captured_cooperative_function(stream: cuda.CUstream | None) -> int:
    """Extract the CUfunction handle of the cooperative kernel node just captured on ``stream``."""
    if stream is None:
        return 0
    try:
        info = cuda.cuStreamGetCaptureInfo(stream)
        err, status = info[0], info[1]
        if (
            err != cuda.CUresult.CUDA_SUCCESS
            or status != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE
        ):
            return 0
        deps = info[4] if len(info) > 4 else ()
        for node in deps:
            err_t, ntype = cuda.cuGraphNodeGetType(node)
            if (
                err_t != cuda.CUresult.CUDA_SUCCESS
                or ntype != cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
            ):
                continue
            err_a, attr = cuda.cuGraphKernelNodeGetAttribute(
                node, cuda.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_COOPERATIVE
            )
            if err_a == cuda.CUresult.CUDA_SUCCESS and int(attr.cooperative) == 1:
                err_p, params = cuda.cuGraphKernelNodeGetParams(node)
                if err_p == cuda.CUresult.CUDA_SUCCESS:
                    return int(params.func)
    except Exception:
        return 0
    return 0


def _compiled_blocks_per_sm(
    compiled: object,
    *,
    function: int | None = None,
    dynamic_smem_bytes: int = 0,
) -> int | None:
    """Query resident CTAs/SM for the compiled megakernel without launching it.

    Returns ``None`` if the CUfunction handle is not yet loaded, ``0`` if occupancy
    query reports zero or fails on a loaded handle, or the positive blocks/SM count.
    """
    fn = int(function) if function is not None and int(function) > 0 else _compiled_cu_function(compiled)
    if fn <= 0:
        return None
    try:
        err, blocks_per_sm = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            cuda.CUfunction(fn),
            MEGAKERNEL_THREADS,
            int(dynamic_smem_bytes),
        )
    except (RuntimeError, AttributeError):
        return 0
    if err != cuda.CUresult.CUDA_SUCCESS or int(blocks_per_sm) <= 0:
        return 0
    return int(blocks_per_sm)


def _record_megakernel_cooperative_capture(
    compiled: object,
    total_ctas: int,
    *,
    stream: cuda.CUstream | None = None,
    blocks_per_sm: int | None = None,
) -> None:
    """Record cooperative grid policy and minimum SM floor during graph capture."""
    from b12x._lib.utils import device as b12x_device

    min_sms_local = getattr(b12x_device, "_CAPTURE_MIN_COMPUTE_SMS_LOCAL", None)
    min_sms_active = bool(getattr(min_sms_local, "stack", None))
    record_policy = None
    policy_active = False
    try:
        from ignition.runtime_patches import static_triton as _static_triton

        policy_local = getattr(_static_triton, "_CAPTURE_COOPERATIVE_POLICIES_LOCAL", None)
        policy_active = bool(getattr(policy_local, "stack", None))
        record_policy = getattr(_static_triton, "record_cooperative_grid_policy", None)
    except ImportError:
        pass
    can_record_policy = policy_active and callable(record_policy)
    if not min_sms_active and not can_record_policy:
        return
    function = _captured_cooperative_function(stream)
    if function <= 0:
        function = _compiled_cu_function(compiled)
    if can_record_policy:
        if function <= 0:
            raise ValueError(f"cooperative function handle must be a positive integer, got {function!r}")
        record_policy(function, "clamp_largest_axis")
        if min_sms_active:
            b12x_device.record_min_compute_sms(MEGAKERNEL_MIN_COMPUTE_SMS)
    elif min_sms_active:
        # Without cooperative policy tracking, keep the conservative grid-derived SM floor so
        # consumers that do not clamp unannotated cooperative grids cannot understate SM needs.
        resolved_bps = blocks_per_sm
        if resolved_bps is None:
            resolved_bps = _compiled_blocks_per_sm(compiled, function=function)
        if resolved_bps is None or resolved_bps <= 0:
            raise RuntimeError(
                f"cooperative decode megakernel has invalid occupancy blocks_per_sm={resolved_bps}"
            )
        required_sms = (int(total_ctas) + int(resolved_bps) - 1) // int(resolved_bps)
        b12x_device.record_min_compute_sms(required_sms)


@torch._dynamo.disable
def optimal_num_ctas(
    device: torch.device,
    batch_size: int,
    *,
    compiled: object | None = None,
    blocks_per_sm: int | None = None,
) -> int:
    """Size cooperative grid from active SM count and verified resident CTA occupancy."""
    sms = int(get_active_sm_count(device))
    if sms <= 0:
        return 0
    target_bps = 2 if int(batch_size) <= 8 else 1
    resolved_bps = blocks_per_sm
    if resolved_bps is None and compiled is not None:
        resolved_bps = _compiled_blocks_per_sm(compiled)
    if resolved_bps is None:
        # Cap to 1 CTA/SM unless occupancy confirms >= 2 resident cooperative CTAs/SM.
        target_bps = 1
    elif int(resolved_bps) <= 0:
        return 0
    else:
        target_bps = min(target_bps, int(resolved_bps))
    return sms * target_bps


@torch._dynamo.disable
def supports_decode_megakernel(
    device: torch.device,
    batch_size: int,
    *,
    compiled: object | None = None,
    blocks_per_sm: int | None = None,
) -> bool:
    """Return True on SM120/SM121 when active SM residency and occupancy satisfy the cooperative floor."""
    resolved = torch.device(device)
    if resolved.type != "cuda":
        return False
    if sm103_projection.is_sm103(resolved) or torch.cuda.get_device_capability(resolved)[0] != 12:
        return False
    if not (1 <= int(batch_size) <= MEGAKERNEL_MAX_BATCH):
        return False
    active_sms = int(get_active_sm_count(resolved))
    if active_sms < MEGAKERNEL_MIN_COMPUTE_SMS:
        return False
    resolved_bps = blocks_per_sm
    if resolved_bps is None and compiled is not None:
        resolved_bps = _compiled_blocks_per_sm(compiled)
    if resolved_bps is not None:
        return int(resolved_bps) > 0 and active_sms * int(resolved_bps) >= MEGAKERNEL_MIN_CTAS
    return True


def get_compiled_megakernel(
    device: torch.device,
    batch_size: int,
    kv_fp8: bool,
    max_pos: int,
    page_table_stride: int,
    num_ctas: int | None = None,
):
    """Compile the cooperative megakernel once per shape/dtype contract independent of grid size."""
    key = (
        "dots_decode_megakernel",
        torch.cuda.get_device_capability(device),
        int(batch_size),
        bool(kv_fp8),
        int(max_pos),
        int(page_table_stride),
    )
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            entry = _PersistentDotsDecodeMegakernel(
                batch_size=batch_size,
                kv_fp8=kv_fp8,
                max_pos=max_pos,
                page_table_stride=page_table_stride,
            )
            kv_ctype = Uint8 if kv_fp8 else BFloat16
            dummy_args = [
                _dummy_ptr(BFloat16, 16),
                _dummy_ptr(Int64, 16),
                _dummy_ptr(Int64, 16),
                _dummy_ptr(Int32, 16),
                _dummy_ptr(Int32, 16),
                _dummy_ptr(Float32, 16),
                _dummy_ptr(Float32, 16),
                _dummy_ptr(BFloat16, 16),
                _dummy_ptr(BFloat16, 16),
                _dummy_ptr(Uint8, 32),
                _dummy_ptr(Uint8, 16),
                _dummy_ptr(BFloat16, 16),
                _dummy_ptr(Uint8, 32),
                _dummy_ptr(Uint8, 16),
                _dummy_ptr(Uint8, 32),
                _dummy_ptr(Uint8, 16),
                _dummy_ptr(Uint8, 32),
                _dummy_ptr(Uint8, 16),
                _dummy_ptr(Uint8, 256),
            ]
            dummy_args.extend(_dummy_ptr(kv_ctype, 16) for _ in range(56))
            dummy_args.append(_dummy_ptr(Int32, 4))
            dummy_args.append(Int32(0))
            dummy_args.append(Int32(page_table_stride))
            dummy_args.append(Int32(1))
            dummy_args.append(Int32(MEGAKERNEL_MIN_CTAS))
            dummy_args.append(current_cuda_stream())
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    entry,
                    *dummy_args,
                    compile_spec=KernelCompileSpec.from_key("dots.decode_megakernel", 2, key),
                )
            _CACHE[key] = compiled
    resolved_ctas = (
        optimal_num_ctas(device, batch_size, compiled=compiled)
        if num_ctas is None
        else int(num_ctas)
    )
    return compiled, resolved_ctas


@torch.library.custom_op(
    "flare_dots::decode_megakernel_28l",
    mutates_args=("residual", "scratch", "k_caches", "v_caches"),
)
def _op_decode_megakernel(
    residual: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    norm1_all: torch.Tensor,
    norm2_all: torch.Tensor,
    w_qkv_all: torch.Tensor,
    s_qkv_all: torch.Tensor,
    b_qkv_all: torch.Tensor,
    w_o_all: torch.Tensor,
    s_o_all: torch.Tensor,
    w_gu_all: torch.Tensor,
    s_gu_all: torch.Tensor,
    w_down_all: torch.Tensor,
    s_down_all: torch.Tensor,
    scratch: torch.Tensor,
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
    kv_fp8: bool,
    num_ctas: int,
    live_counts: torch.Tensor | None = None,
) -> None:
    requested_ctas = None if int(num_ctas) == 0 else int(num_ctas)
    if requested_ctas is not None and requested_ctas < MEGAKERNEL_MIN_CTAS:
        raise ValueError(
            f"dots_ocr decode megakernel requires at least {MEGAKERNEL_MIN_CTAS} CTAs, got {requested_ctas}"
        )
    batch_size = int(residual.shape[0])
    if (
        page_table.ndim != 2
        or page_table.dtype != torch.int32
        or page_table.shape[0] < batch_size
        or page_table.stride(1) != 1
    ):
        raise ValueError(
            "dots_ocr decode megakernel requires 2D int32 page_table with contiguous columns "
            f"and at least {batch_size} rows, got shape={tuple(page_table.shape)} "
            f"dtype={page_table.dtype} stride={tuple(page_table.stride())}"
        )
    max_pos = int(cos_table.shape[0])
    pt_stride = int(page_table.stride(0))
    pt_cols = int(page_table.shape[1])
    num_pages = min(int(t.shape[0]) for t in (*k_caches, *v_caches))
    compiled, resolved_ctas = get_compiled_megakernel(
        residual.device, batch_size, kv_fp8, max_pos, pt_stride, num_ctas=requested_ctas
    )
    if resolved_ctas < MEGAKERNEL_MIN_CTAS:
        raise ValueError(
            f"dots_ocr decode megakernel requires at least {MEGAKERNEL_MIN_CTAS} CTAs, got {resolved_ctas}"
        )
    kv_ctype = Uint8 if kv_fp8 else BFloat16
    stream = current_cuda_stream()
    args = [
        _ptr(residual, BFloat16, 16),
        _ptr(positions, Int64, 16),
        _ptr(slots, Int64, 16),
        _ptr(page_table, Int32, 16),
        _ptr(lengths, Int32, 16),
        _ptr(cos_table, Float32, 16),
        _ptr(sin_table, Float32, 16),
        _ptr(norm1_all, BFloat16, 16),
        _ptr(norm2_all, BFloat16, 16),
        _ptr(w_qkv_all, Uint8, 32),
        _ptr(s_qkv_all, Uint8, 16),
        _ptr(b_qkv_all, BFloat16, 16),
        _ptr(w_o_all, Uint8, 32),
        _ptr(s_o_all, Uint8, 16),
        _ptr(w_gu_all, Uint8, 32),
        _ptr(s_gu_all, Uint8, 16),
        _ptr(w_down_all, Uint8, 32),
        _ptr(s_down_all, Uint8, 16),
        _ptr(scratch, Uint8, 256),
    ]
    args.extend(_ptr(t, kv_ctype, 16) for t in k_caches)
    args.extend(_ptr(t, kv_ctype, 16) for t in v_caches)
    if live_counts is not None:
        args.append(_ptr(live_counts, Int32, 4))
        args.append(Int32(1))
    else:
        args.append(_ptr(lengths, Int32, 4))
        args.append(Int32(0))
    args.append(Int32(pt_cols))
    args.append(Int32(num_pages))
    args.append(Int32(resolved_ctas))
    args.append(stream)
    with torch.cuda.device(residual.device):
        run_compiled(compiled, tuple(args))
        _record_megakernel_cooperative_capture(compiled, int(resolved_ctas), stream=stream)


@_op_decode_megakernel.register_fake
def _fake_decode_megakernel(
    residual, positions, slots, page_table, lengths, cos_table, sin_table,
    norm1_all, norm2_all, w_qkv_all, s_qkv_all, b_qkv_all, w_o_all, s_o_all,
    w_gu_all, s_gu_all, w_down_all, s_down_all, scratch, k_caches, v_caches,
    kv_fp8, num_ctas, live_counts=None,
) -> None:
    pass


def cute_decode_megakernel_28l(
    residual: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    stacked_weights,
    scratch: torch.Tensor,
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
    *,
    num_ctas: int | None = None,
    live_counts: torch.Tensor | None = None,
) -> None:
    kv_fp8 = k_caches[0].dtype == torch.float8_e4m3fn
    if num_ctas is None:
        launch_ctas = 0
    else:
        launch_ctas = int(num_ctas)
        if launch_ctas < MEGAKERNEL_MIN_CTAS:
            raise ValueError(
                f"dots_ocr decode megakernel requires at least {MEGAKERNEL_MIN_CTAS} CTAs, got {launch_ctas}"
            )
    _op_decode_megakernel(
        residual,
        positions,
        slots,
        page_table,
        lengths,
        cos_table,
        sin_table,
        stacked_weights.norm1_all,
        stacked_weights.norm2_all,
        stacked_weights.w_qkv_all,
        stacked_weights.s_qkv_all,
        stacked_weights.b_qkv_all,
        stacked_weights.w_o_all,
        stacked_weights.s_o_all,
        stacked_weights.w_gu_all,
        stacked_weights.s_gu_all,
        stacked_weights.w_down_all,
        stacked_weights.s_down_all,
        scratch,
        list(k_caches),
        list(v_caches),
        kv_fp8,
        launch_ctas,
        live_counts,
    )
