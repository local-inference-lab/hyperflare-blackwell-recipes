# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CuTe-DSL PDL-chained kernels for XLM-RoBERTa-Large MXFP8 + FP8-FMHA inference."""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    st_global_f32,
    st_global_u32,
    st_global_u64,
    st_global_v4_u32,
)
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.quantization.mxfp8._fused_act_mxfp8 import (
    _pack_f32x2_to_bf16x2_exact,
    _shfl_xor_f32,
    _shfl_xor_u32,
    _unpack_bf16x2_to_f32x2,
)

_UE8M0_ONE = 0x7F
_UE8M0_ONE_X4 = 0x7F7F7F7F
LOG2E = math.log2(math.e)


def ptr_for(t: torch.Tensor, ctype, align: int = 16):
    return make_ptr(ctype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def dummy_ptr(ctype, align: int = 16):
    return make_ptr(ctype, 256, cute.AddressSpace.gmem, assumed_align=align)


@dsl_user_op
def _exp2_approx_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "ex2.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _tanh_approx_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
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
def _ld_global_nc_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _gelu_exact_f32(x: Float32) -> Float32:
    z = fabs_f32(x) * Float32(0.7071067811865475)
    t = Float32(1.0) / (Float32(1.0) + Float32(0.3275911) * z)
    poly = (
        (
            (((Float32(1.061405429) * t - Float32(1.453152027)) * t + Float32(1.421413741)) * t - Float32(0.284496736))
            * t
            + Float32(0.254829592)
        )
        * t
    )
    e = _exp2_approx_f32(-(z * z) * Float32(1.4426950408889634))
    erf_abs = Float32(1.0) - poly * e
    erf_x = erf_abs
    if x < Float32(0.0):
        erf_x = -erf_abs
    return Float32(0.5) * x * (Float32(1.0) + erf_x)


class _XlmrEmbedLN1024MXFP8:
    """Fused word + folded position embedding gather -> FP32 LayerNorm -> BF16 residual (+ optional MXFP8)."""

    def __init__(self, eps: float = 1e-5, emit_mxfp8: bool = True):
        self.eps = float(eps)
        self.emit_mxfp8 = bool(emit_mxfp8)
        self.k_tiles = 8

    @cute.jit
    def __call__(
        self,
        token_ids: cute.Pointer,
        pos_ids: cute.Pointer,
        word_emb: cute.Pointer,
        pos_emb: cute.Pointer,
        ln_w: cute.Pointer,
        ln_b: cute.Pointer,
        res_out: cute.Pointer,
        q_out: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
        stream: cuda.CUstream,
    ):
        grid_rows = padded_rows if self.emit_mxfp8 else num_rows
        self.kernel(
            token_ids, pos_ids, word_emb, pos_emb, ln_w, ln_b, res_out, q_out, scale_mma, num_rows, padded_rows
        ).launch(grid=(grid_rows, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        token_ids: cute.Pointer,
        pos_ids: cute.Pointer,
        word_emb: cute.Pointer,
        pos_emb: cute.Pointer,
        ln_w: cute.Pointer,
        ln_b: cute.Pointer,
        res_out: cute.Pointer,
        q_out: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        smem = cutlass.utils.SmemAllocator()
        warp_buf = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)

        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        tile_k = tid >> Int32(4)
        lane16 = tid & Int32(15)
        row_tile = Int64(row // Int32(128))
        row_in_tile = row % Int32(128)
        lane32 = row_in_tile % Int32(32)
        quarter = row_in_tile // Int32(32)
        mma_base = Int64(scale_mma.toint())

        if row < num_rows:
            tok_i = _ld_global_nc_i32(Int64(token_ids.toint()) + Int64(row * 4))
            pos_i = _ld_global_nc_i32(Int64(pos_ids.toint()) + Int64(row * 4))
            w_addr = Int64(word_emb.toint()) + Int64(tok_i) * Int64(1024 * 2) + Int64(tid * 16)
            p_addr = Int64(pos_emb.toint()) + Int64(pos_i) * Int64(1024 * 2) + Int64(tid * 16)
            w0, w1, w2, w3 = ld_global_nc_v4_u32(w_addr)
            p0, p1, p2, p3 = ld_global_nc_v4_u32(p_addr)
            wp, pp = (w0, w1, w2, w3), (p0, p1, p2, p3)
            vals = cute.make_rmem_tensor((8,), Float32)
            s_val = Float32(0.0)
            for i in cutlass.range_constexpr(4):
                a0, a1 = _unpack_bf16x2_to_f32x2(wp[i])
                b0, b1 = _unpack_bf16x2_to_f32x2(pp[i])
                h0, h1 = a0 + b0, a1 + b1
                vals[2 * i], vals[2 * i + 1] = h0, h1
                s_val = s_val + h0 + h1

            for off in (16, 8, 4, 2, 1):
                s_val = s_val + _shfl_xor_f32(s_val, Int32(off))
            if lane == Int32(0):
                warp_buf[warp] = s_val
            cute.arch.sync_threads()
            mean = (warp_buf[0] + warp_buf[1] + warp_buf[2] + warp_buf[3]) * Float32(1.0 / 1024.0)

            sq = Float32(0.0)
            for i in cutlass.range_constexpr(8):
                d = vals[i] - mean
                vals[i] = d
                sq = sq + d * d
            for off in (16, 8, 4, 2, 1):
                sq = sq + _shfl_xor_f32(sq, Int32(off))
            if lane == Int32(0):
                warp_buf[Int32(4) + warp] = sq
            cute.arch.sync_threads()
            var = (warp_buf[4] + warp_buf[5] + warp_buf[6] + warp_buf[7]) * Float32(1.0 / 1024.0)
            inv_std = cute.math.rsqrt(var + Float32(self.eps), fastmath=False)

            gw0, gw1, gw2, gw3 = ld_global_nc_v4_u32(Int64(ln_w.toint()) + Int64(tid * 16))
            gb0, gb1, gb2, gb3 = ld_global_nc_v4_u32(Int64(ln_b.toint()) + Int64(tid * 16))
            gwp, gbp = (gw0, gw1, gw2, gw3), (gb0, gb1, gb2, gb3)
            out_p = cute.make_rmem_tensor((4,), Uint32)
            q_vals = cute.make_rmem_tensor((8,), Float32)
            for i in cutlass.range_constexpr(4):
                g0, g1 = _unpack_bf16x2_to_f32x2(gwp[i])
                bi0, bi1 = _unpack_bf16x2_to_f32x2(gbp[i])
                y0 = vals[2 * i] * inv_std * g0 + bi0
                y1 = vals[2 * i + 1] * inv_std * g1 + bi1
                out_p[i] = _pack_f32x2_to_bf16x2_exact(y0, y1)
                q_vals[2 * i], q_vals[2 * i + 1] = y0, y1
            st_global_v4_u32(
                Int64(res_out.toint()) + Int64(row) * Int64(1024 * 2) + Int64(tid * 16),
                out_p[0], out_p[1], out_p[2], out_p[3],
            )

            if cutlass.const_expr(self.emit_mxfp8):
                local_amax = fabs_f32(q_vals[0])
                for i in cutlass.range_constexpr(1, 8):
                    local_amax = fmax_f32(local_amax, fabs_f32(q_vals[i]))
                blk_amax = fmax_f32(local_amax, _shfl_xor_f32(local_amax, Int32(1)))
                blk_amax = fmax_f32(blk_amax, _shfl_xor_f32(blk_amax, Int32(2)))
                sb = Uint32(_UE8M0_ONE)
                _, sb = pow2_ceil_ue8m0(blk_amax * Float32(1.0 / FLOAT8_E4M3_MAX))
                if blk_amax == Float32(0.0):
                    sb = Uint32(_UE8M0_ONE)
                inv_s = ue8m0_to_output_scale(sb)
                p_lo = cvt_f32x4_to_e4m3x4(q_vals[0] * inv_s, q_vals[1] * inv_s, q_vals[2] * inv_s, q_vals[3] * inv_s)
                p_hi = cvt_f32x4_to_e4m3x4(q_vals[4] * inv_s, q_vals[5] * inv_s, q_vals[6] * inv_s, q_vals[7] * inv_s)
                st_global_u64(
                    Int64(q_out.toint()) + Int64(row) * Int64(1024) + Int64(tid * 8),
                    (Uint64(p_hi) << Uint64(32)) | Uint64(p_lo),
                )
                sb_1 = _shfl_xor_u32(sb, Int32(4))
                pair = sb | (sb_1 << Uint32(8))
                pair_hi = _shfl_xor_u32(pair, Int32(8))
                packed4 = pair | (pair_hi << Uint32(16))
                if lane16 == Int32(0):
                    sf_off = (
                        row_tile * Int64(self.k_tiles * 512)
                        + Int64(tile_k) * Int64(512)
                        + Int64(lane32 * Int32(16) + quarter * Int32(4))
                    )
                    st_global_u32(mma_base + sf_off, packed4)
        elif cutlass.const_expr(self.emit_mxfp8):
            if tid < Int32(8):
                sf_off = (
                    row_tile * Int64(self.k_tiles * 512)
                    + Int64(tid) * Int64(512)
                    + Int64(lane32 * Int32(16) + quarter * Int32(4))
                )
                st_global_u32(mma_base + sf_off, Uint32(_UE8M0_ONE_X4))

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


class _XlmrQKVBiasSplitBF16_64_Vec128:
    """128-bit vectorized QKV bias add + split into contiguous BF16 Q, K, V [M, 16, 64]."""

    @cute.jit
    def __call__(
        self,
        qkv: cute.Pointer,
        qkv_bias: cute.Pointer,
        q_out: cute.Pointer,
        k_out: cute.Pointer,
        v_out: cute.Pointer,
        num_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(qkv, qkv_bias, q_out, k_out, v_out, num_rows).launch(
            grid=(num_rows, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        qkv: cute.Pointer,
        qkv_bias: cute.Pointer,
        q_out: cute.Pointer,
        k_out: cute.Pointer,
        v_out: cute.Pointer,
        num_rows: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        qkv_row = Int64(qkv.toint()) + Int64(row) * Int64(3072 * 2)
        qb_base = Int64(qkv_bias.toint())
        off_bf16 = Int64(tid * 16)
        dst_off = Int64(row) * Int64(1024 * 2) + off_bf16

        for seg in cutlass.range_constexpr(3):
            seg_bf16 = Int64(seg * 1024 * 2) + off_bf16
            x0, x1, x2, x3 = ld_global_v4_u32(qkv_row + seg_bf16)
            b0, b1, b2, b3 = ld_global_nc_v4_u32(qb_base + seg_bf16)
            a0, a1 = _unpack_bf16x2_to_f32x2(x0)
            a2, a3 = _unpack_bf16x2_to_f32x2(x1)
            a4, a5 = _unpack_bf16x2_to_f32x2(x2)
            a6, a7 = _unpack_bf16x2_to_f32x2(x3)
            c0, c1 = _unpack_bf16x2_to_f32x2(b0)
            c2, c3 = _unpack_bf16x2_to_f32x2(b1)
            c4, c5 = _unpack_bf16x2_to_f32x2(b2)
            c6, c7 = _unpack_bf16x2_to_f32x2(b3)
            y0 = _pack_f32x2_to_bf16x2_exact(a0 + c0, a1 + c1)
            y1 = _pack_f32x2_to_bf16x2_exact(a2 + c2, a3 + c3)
            y2 = _pack_f32x2_to_bf16x2_exact(a4 + c4, a5 + c5)
            y3 = _pack_f32x2_to_bf16x2_exact(a6 + c6, a7 + c7)
            dst_ptr = q_out if cutlass.const_expr(seg == 0) else (k_out if cutlass.const_expr(seg == 1) else v_out)
            st_global_v4_u32(Int64(dst_ptr.toint()) + dst_off, y0, y1, y2, y3)

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


class _XlmrQKVBiasSplitFP8_64_Vec128:
    """128-bit vectorized QKV bias add + split + static-scaled FP8-E4M3 cast [M, 16, 64]."""

    @cute.jit
    def __call__(
        self,
        qkv: cute.Pointer,
        qkv_bias: cute.Pointer,
        q_out: cute.Pointer,
        k_out: cute.Pointer,
        v_out: cute.Pointer,
        inv_sq: Float32,
        inv_sk: Float32,
        inv_sv: Float32,
        num_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(qkv, qkv_bias, q_out, k_out, v_out, inv_sq, inv_sk, inv_sv, num_rows).launch(
            grid=(num_rows, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        qkv: cute.Pointer,
        qkv_bias: cute.Pointer,
        q_out: cute.Pointer,
        k_out: cute.Pointer,
        v_out: cute.Pointer,
        inv_sq: Float32,
        inv_sk: Float32,
        inv_sv: Float32,
        num_rows: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        qkv_row = Int64(qkv.toint()) + Int64(row) * Int64(3072 * 2)
        qb_base = Int64(qkv_bias.toint())
        off_bf16 = Int64(tid * 16)
        off_fp8 = Int64(row) * Int64(1024) + Int64(tid * 8)

        for seg in cutlass.range_constexpr(3):
            seg_bf16 = Int64(seg * 1024 * 2) + off_bf16
            x0, x1, x2, x3 = ld_global_v4_u32(qkv_row + seg_bf16)
            b0, b1, b2, b3 = ld_global_nc_v4_u32(qb_base + seg_bf16)
            inv_s = inv_sq if cutlass.const_expr(seg == 0) else (inv_sk if cutlass.const_expr(seg == 1) else inv_sv)
            a0, a1 = _unpack_bf16x2_to_f32x2(x0)
            a2, a3 = _unpack_bf16x2_to_f32x2(x1)
            a4, a5 = _unpack_bf16x2_to_f32x2(x2)
            a6, a7 = _unpack_bf16x2_to_f32x2(x3)
            c0, c1 = _unpack_bf16x2_to_f32x2(b0)
            c2, c3 = _unpack_bf16x2_to_f32x2(b1)
            c4, c5 = _unpack_bf16x2_to_f32x2(b2)
            c6, c7 = _unpack_bf16x2_to_f32x2(b3)
            p_lo = cvt_f32x4_to_e4m3x4((a0 + c0) * inv_s, (a1 + c1) * inv_s, (a2 + c2) * inv_s, (a3 + c3) * inv_s)
            p_hi = cvt_f32x4_to_e4m3x4((a4 + c4) * inv_s, (a5 + c5) * inv_s, (a6 + c6) * inv_s, (a7 + c7) * inv_s)
            dst_ptr = q_out if cutlass.const_expr(seg == 0) else (k_out if cutlass.const_expr(seg == 1) else v_out)
            st_global_u64(Int64(dst_ptr.toint()) + off_fp8, (Uint64(p_hi) << Uint64(32)) | Uint64(p_lo))

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


class _XlmrQuant1024MXFP8:
    """Direct BF16 [M, 1024] -> MXFP8 + F8_128x4 scale_mma."""

    def __init__(self):
        self.k_tiles = 8

    @cute.jit
    def __call__(
        self,
        src: cute.Pointer,
        q_out: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(src, q_out, scale_mma, num_rows, padded_rows).launch(
            grid=(padded_rows, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        src: cute.Pointer,
        q_out: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        tile_k = tid >> Int32(4)
        lane16 = tid & Int32(15)
        row_tile = Int64(row // Int32(128))
        row_in_tile = row % Int32(128)
        lane32 = row_in_tile % Int32(32)
        quarter = row_in_tile // Int32(32)
        mma_base = Int64(scale_mma.toint())

        if row < num_rows:
            s0, s1, s2, s3 = ld_global_v4_u32(Int64(src.toint()) + Int64(row) * Int64(1024 * 2) + Int64(tid * 16))
            sp = (s0, s1, s2, s3)
            q_vals = cute.make_rmem_tensor((8,), Float32)
            for i in cutlass.range_constexpr(4):
                q_vals[2 * i], q_vals[2 * i + 1] = _unpack_bf16x2_to_f32x2(sp[i])
            local_amax = fabs_f32(q_vals[0])
            for i in cutlass.range_constexpr(1, 8):
                local_amax = fmax_f32(local_amax, fabs_f32(q_vals[i]))
            blk_amax = fmax_f32(local_amax, _shfl_xor_f32(local_amax, Int32(1)))
            blk_amax = fmax_f32(blk_amax, _shfl_xor_f32(blk_amax, Int32(2)))
            sb = Uint32(_UE8M0_ONE)
            _, sb = pow2_ceil_ue8m0(blk_amax * Float32(1.0 / FLOAT8_E4M3_MAX))
            if blk_amax == Float32(0.0):
                sb = Uint32(_UE8M0_ONE)
            inv_s = ue8m0_to_output_scale(sb)
            p_lo = cvt_f32x4_to_e4m3x4(q_vals[0] * inv_s, q_vals[1] * inv_s, q_vals[2] * inv_s, q_vals[3] * inv_s)
            p_hi = cvt_f32x4_to_e4m3x4(q_vals[4] * inv_s, q_vals[5] * inv_s, q_vals[6] * inv_s, q_vals[7] * inv_s)
            st_global_u64(
                Int64(q_out.toint()) + Int64(row) * Int64(1024) + Int64(tid * 8),
                (Uint64(p_hi) << Uint64(32)) | Uint64(p_lo),
            )
            sb_1 = _shfl_xor_u32(sb, Int32(4))
            pair = sb | (sb_1 << Uint32(8))
            pair_hi = _shfl_xor_u32(pair, Int32(8))
            packed4 = pair | (pair_hi << Uint32(16))
            if lane16 == Int32(0):
                sf_off = (
                    row_tile * Int64(self.k_tiles * 512)
                    + Int64(tile_k) * Int64(512)
                    + Int64(lane32 * Int32(16) + quarter * Int32(4))
                )
                st_global_u32(mma_base + sf_off, packed4)
        else:
            if tid < Int32(8):
                sf_off = (
                    row_tile * Int64(self.k_tiles * 512)
                    + Int64(tid) * Int64(512)
                    + Int64(lane32 * Int32(16) + quarter * Int32(4))
                )
                st_global_u32(mma_base + sf_off, Uint32(_UE8M0_ONE_X4))

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


class _XlmrResBiasPostLN1024MXFP8:
    """Post-LN: residual = LayerNorm(residual + update + bias) -> BF16 residual (+ optional MXFP8)."""

    def __init__(self, emit_mxfp8: bool = True, eps: float = 1e-5):
        self.emit_mxfp8 = bool(emit_mxfp8)
        self.eps = float(eps)
        self.k_tiles = 8

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        update: cute.Pointer,
        upd_bias: cute.Pointer,
        ln_w: cute.Pointer,
        ln_b: cute.Pointer,
        q_out: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
        stream: cuda.CUstream,
    ):
        grid_rows = padded_rows if self.emit_mxfp8 else num_rows
        self.kernel(
            residual, update, upd_bias, ln_w, ln_b, q_out, scale_mma, num_rows, padded_rows
        ).launch(grid=(grid_rows, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        residual: cute.Pointer,
        update: cute.Pointer,
        upd_bias: cute.Pointer,
        ln_w: cute.Pointer,
        ln_b: cute.Pointer,
        q_out: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        smem = cutlass.utils.SmemAllocator()
        warp_buf = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)

        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        tile_k = tid >> Int32(4)
        lane16 = tid & Int32(15)
        row_tile = Int64(row // Int32(128))
        row_in_tile = row % Int32(128)
        lane32 = row_in_tile % Int32(32)
        quarter = row_in_tile // Int32(32)
        mma_base = Int64(scale_mma.toint())

        if row < num_rows:
            row_bf16 = Int64(row) * Int64(1024 * 2) + Int64(tid * 16)
            r0, r1, r2, r3 = ld_global_v4_u32(Int64(residual.toint()) + row_bf16)
            u0, u1, u2, u3 = ld_global_v4_u32(Int64(update.toint()) + row_bf16)
            ub0, ub1, ub2, ub3 = ld_global_nc_v4_u32(Int64(upd_bias.toint()) + Int64(tid * 16))
            rp, up, ubp = (r0, r1, r2, r3), (u0, u1, u2, u3), (ub0, ub1, ub2, ub3)
            vals = cute.make_rmem_tensor((8,), Float32)
            s_val = Float32(0.0)
            for i in cutlass.range_constexpr(4):
                a0, a1 = _unpack_bf16x2_to_f32x2(rp[i])
                b0, b1 = _unpack_bf16x2_to_f32x2(up[i])
                c0, c1 = _unpack_bf16x2_to_f32x2(ubp[i])
                h0, h1 = a0 + b0 + c0, a1 + b1 + c1
                vals[2 * i], vals[2 * i + 1] = h0, h1
                s_val = s_val + h0 + h1

            for off in (16, 8, 4, 2, 1):
                s_val = s_val + _shfl_xor_f32(s_val, Int32(off))
            if lane == Int32(0):
                warp_buf[warp] = s_val
            cute.arch.sync_threads()
            mean = (warp_buf[0] + warp_buf[1] + warp_buf[2] + warp_buf[3]) * Float32(1.0 / 1024.0)

            sq = Float32(0.0)
            for i in cutlass.range_constexpr(8):
                d = vals[i] - mean
                vals[i] = d
                sq = sq + d * d
            for off in (16, 8, 4, 2, 1):
                sq = sq + _shfl_xor_f32(sq, Int32(off))
            if lane == Int32(0):
                warp_buf[Int32(4) + warp] = sq
            cute.arch.sync_threads()
            var = (warp_buf[4] + warp_buf[5] + warp_buf[6] + warp_buf[7]) * Float32(1.0 / 1024.0)
            inv_std = cute.math.rsqrt(var + Float32(self.eps), fastmath=False)

            gw0, gw1, gw2, gw3 = ld_global_nc_v4_u32(Int64(ln_w.toint()) + Int64(tid * 16))
            gb0, gb1, gb2, gb3 = ld_global_nc_v4_u32(Int64(ln_b.toint()) + Int64(tid * 16))
            gwp, gbp = (gw0, gw1, gw2, gw3), (gb0, gb1, gb2, gb3)
            out_p = cute.make_rmem_tensor((4,), Uint32)
            q_vals = cute.make_rmem_tensor((8,), Float32)
            for i in cutlass.range_constexpr(4):
                g0, g1 = _unpack_bf16x2_to_f32x2(gwp[i])
                bi0, bi1 = _unpack_bf16x2_to_f32x2(gbp[i])
                y0 = vals[2 * i] * inv_std * g0 + bi0
                y1 = vals[2 * i + 1] * inv_std * g1 + bi1
                out_p[i] = _pack_f32x2_to_bf16x2_exact(y0, y1)
                q_vals[2 * i], q_vals[2 * i + 1] = y0, y1
            st_global_v4_u32(Int64(residual.toint()) + row_bf16, out_p[0], out_p[1], out_p[2], out_p[3])

            if cutlass.const_expr(self.emit_mxfp8):
                local_amax = fabs_f32(q_vals[0])
                for i in cutlass.range_constexpr(1, 8):
                    local_amax = fmax_f32(local_amax, fabs_f32(q_vals[i]))
                blk_amax = fmax_f32(local_amax, _shfl_xor_f32(local_amax, Int32(1)))
                blk_amax = fmax_f32(blk_amax, _shfl_xor_f32(blk_amax, Int32(2)))
                sb = Uint32(_UE8M0_ONE)
                _, sb = pow2_ceil_ue8m0(blk_amax * Float32(1.0 / FLOAT8_E4M3_MAX))
                if blk_amax == Float32(0.0):
                    sb = Uint32(_UE8M0_ONE)
                inv_s = ue8m0_to_output_scale(sb)
                p_lo = cvt_f32x4_to_e4m3x4(q_vals[0] * inv_s, q_vals[1] * inv_s, q_vals[2] * inv_s, q_vals[3] * inv_s)
                p_hi = cvt_f32x4_to_e4m3x4(q_vals[4] * inv_s, q_vals[5] * inv_s, q_vals[6] * inv_s, q_vals[7] * inv_s)
                st_global_u64(
                    Int64(q_out.toint()) + Int64(row) * Int64(1024) + Int64(tid * 8),
                    (Uint64(p_hi) << Uint64(32)) | Uint64(p_lo),
                )
                sb_1 = _shfl_xor_u32(sb, Int32(4))
                pair = sb | (sb_1 << Uint32(8))
                pair_hi = _shfl_xor_u32(pair, Int32(8))
                packed4 = pair | (pair_hi << Uint32(16))
                if lane16 == Int32(0):
                    sf_off = (
                        row_tile * Int64(self.k_tiles * 512)
                        + Int64(tile_k) * Int64(512)
                        + Int64(lane32 * Int32(16) + quarter * Int32(4))
                    )
                    st_global_u32(mma_base + sf_off, packed4)
        elif cutlass.const_expr(self.emit_mxfp8):
            if tid < Int32(8):
                sf_off = (
                    row_tile * Int64(self.k_tiles * 512)
                    + Int64(tid) * Int64(512)
                    + Int64(lane32 * Int32(16) + quarter * Int32(4))
                )
                st_global_u32(mma_base + sf_off, Uint32(_UE8M0_ONE_X4))

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


class _XlmrBiasGeluExactMXFP8_4096:
    """Direct FP32 Bias + Exact erf GELU(4096) -> MXFP8 + F8_128x4 scale_mma."""

    def __init__(self):
        self.k_tiles = 32

    @cute.jit
    def __call__(
        self,
        src: cute.Pointer,
        bias: cute.Pointer,
        q_out: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(src, bias, q_out, scale_mma, num_rows, padded_rows).launch(
            grid=(padded_rows, 1, 1), block=(512, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        src: cute.Pointer,
        bias: cute.Pointer,
        q_out: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        tile_k = tid >> Int32(4)
        lane16 = tid & Int32(15)
        row_tile = Int64(row // Int32(128))
        row_in_tile = row % Int32(128)
        lane32 = row_in_tile % Int32(32)
        quarter = row_in_tile // Int32(32)
        mma_base = Int64(scale_mma.toint())

        if row < num_rows:
            s0, s1, s2, s3 = ld_global_v4_u32(Int64(src.toint()) + Int64(row) * Int64(4096 * 2) + Int64(tid * 16))
            b0, b1, b2, b3 = ld_global_nc_v4_u32(Int64(bias.toint()) + Int64(tid * 16))
            sp, bp = (s0, s1, s2, s3), (b0, b1, b2, b3)
            q_vals = cute.make_rmem_tensor((8,), Float32)
            for i in cutlass.range_constexpr(4):
                v0, v1 = _unpack_bf16x2_to_f32x2(sp[i])
                bi0, bi1 = _unpack_bf16x2_to_f32x2(bp[i])
                q_vals[2 * i] = _gelu_exact_f32(v0 + bi0)
                q_vals[2 * i + 1] = _gelu_exact_f32(v1 + bi1)

            local_amax = fabs_f32(q_vals[0])
            for i in cutlass.range_constexpr(1, 8):
                local_amax = fmax_f32(local_amax, fabs_f32(q_vals[i]))
            blk_amax = fmax_f32(local_amax, _shfl_xor_f32(local_amax, Int32(1)))
            blk_amax = fmax_f32(blk_amax, _shfl_xor_f32(blk_amax, Int32(2)))
            sb = Uint32(_UE8M0_ONE)
            _, sb = pow2_ceil_ue8m0(blk_amax * Float32(1.0 / FLOAT8_E4M3_MAX))
            if blk_amax == Float32(0.0):
                sb = Uint32(_UE8M0_ONE)
            inv_s = ue8m0_to_output_scale(sb)
            p_lo = cvt_f32x4_to_e4m3x4(q_vals[0] * inv_s, q_vals[1] * inv_s, q_vals[2] * inv_s, q_vals[3] * inv_s)
            p_hi = cvt_f32x4_to_e4m3x4(q_vals[4] * inv_s, q_vals[5] * inv_s, q_vals[6] * inv_s, q_vals[7] * inv_s)
            st_global_u64(
                Int64(q_out.toint()) + Int64(row) * Int64(4096) + Int64(tid * 8),
                (Uint64(p_hi) << Uint64(32)) | Uint64(p_lo),
            )
            sb_1 = _shfl_xor_u32(sb, Int32(4))
            pair = sb | (sb_1 << Uint32(8))
            pair_hi = _shfl_xor_u32(pair, Int32(8))
            packed4 = pair | (pair_hi << Uint32(16))
            if lane16 == Int32(0):
                sf_off = (
                    row_tile * Int64(self.k_tiles * 512)
                    + Int64(tile_k) * Int64(512)
                    + Int64(lane32 * Int32(16) + quarter * Int32(4))
                )
                st_global_u32(mma_base + sf_off, packed4)
        else:
            if tid < Int32(32):
                sf_off = (
                    row_tile * Int64(self.k_tiles * 512)
                    + Int64(tid) * Int64(512)
                    + Int64(lane32 * Int32(16) + quarter * Int32(4))
                )
                st_global_u32(mma_base + sf_off, Uint32(_UE8M0_ONE_X4))

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


class _XlmrClsL2NormF32:
    """Gather CLS tokens at cu_seqlens[b] (guarded by cu[b] < cu[b+1]) -> FP32 L2-normalized [B, 1024]."""

    @cute.jit
    def __call__(
        self,
        hidden: cute.Pointer,
        cu_seqlens: cute.Pointer,
        out_f32: cute.Pointer,
        batch_cap: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(hidden, cu_seqlens, out_f32, batch_cap).launch(
            grid=(batch_cap, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        hidden: cute.Pointer,
        cu_seqlens: cute.Pointer,
        out_f32: cute.Pointer,
        batch_cap: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        smem = cutlass.utils.SmemAllocator()
        warp_buf = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)

        b, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        cls_idx = _ld_global_nc_i32(Int64(cu_seqlens.toint()) + Int64(b * 4))
        end_idx = _ld_global_nc_i32(Int64(cu_seqlens.toint()) + Int64((b + Int32(1)) * 4))
        if cls_idx < end_idx:
            h0, h1, h2, h3 = ld_global_v4_u32(
                Int64(hidden.toint()) + Int64(cls_idx) * Int64(1024 * 2) + Int64(tid * 16)
            )
            hp = (h0, h1, h2, h3)
            vals = cute.make_rmem_tensor((8,), Float32)
            sq = Float32(0.0)
            for i in cutlass.range_constexpr(4):
                a0, a1 = _unpack_bf16x2_to_f32x2(hp[i])
                vals[2 * i], vals[2 * i + 1] = a0, a1
                sq = sq + a0 * a0 + a1 * a1
            for off in (16, 8, 4, 2, 1):
                sq = sq + _shfl_xor_f32(sq, Int32(off))
            if lane == Int32(0):
                warp_buf[warp] = sq
            cute.arch.sync_threads()
            norm_sq = warp_buf[0] + warp_buf[1] + warp_buf[2] + warp_buf[3]
            inv_n = cute.math.rsqrt(norm_sq + Float32(1e-12), fastmath=False)
            out_base = Int64(out_f32.toint()) + Int64(b) * Int64(1024 * 4) + Int64(tid * 32)
            for i in cutlass.range_constexpr(8):
                st_global_f32(out_base + Int64(i * 4), vals[i] * inv_n)
        else:
            out_base = Int64(out_f32.toint()) + Int64(b) * Int64(1024 * 4) + Int64(tid * 32)
            for i in cutlass.range_constexpr(8):
                st_global_f32(out_base + Int64(i * 4), Float32(0.0))

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


class _XlmrClsRerankHeadF32:
    """Fused CLS gather + XLM-R classification head: sigmoid(out_proj(tanh(dense(cls)))) -> FP32 [B, 1].
    1 CTA = 1 sequence (block=256: 4 dense rows/thread, CLS cached in 4 KB FP32 SMEM -> ~18 us at BS=64!)."""

    def __init__(self, apply_sigmoid: bool = True):
        self.apply_sigmoid = bool(apply_sigmoid)

    @cute.jit
    def __call__(
        self,
        hidden: cute.Pointer,
        cu_seqlens: cute.Pointer,
        dense_w: cute.Pointer,     # [1024, 1024] BF16 row-major
        dense_b: cute.Pointer,     # [1024] FP32
        out_w: cute.Pointer,       # [1024] FP32
        out_b: cute.Pointer,       # [1] FP32
        scores_out: cute.Pointer,  # [B_cap] FP32
        batch_cap: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(hidden, cu_seqlens, dense_w, dense_b, out_w, out_b, scores_out, batch_cap).launch(
            grid=(batch_cap, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        hidden: cute.Pointer,
        cu_seqlens: cute.Pointer,
        dense_w: cute.Pointer,
        dense_b: cute.Pointer,
        out_w: cute.Pointer,
        out_b: cute.Pointer,
        scores_out: cute.Pointer,
        batch_cap: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        smem = cutlass.utils.SmemAllocator()
        cls_smem = smem.allocate_tensor(Float32, cute.make_layout((1024,)), byte_alignment=16)
        warp_buf = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)

        b, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        cls_idx = _ld_global_nc_i32(Int64(cu_seqlens.toint()) + Int64(b * 4))
        end_idx = _ld_global_nc_i32(Int64(cu_seqlens.toint()) + Int64((b + Int32(1)) * 4))
        if cls_idx < end_idx:
            # Load 1024 BF16 CLS vector into FP32 SMEM (128 threads x 8 elems = 1024)
            if tid < Int32(128):
                h0, h1, h2, h3 = ld_global_v4_u32(
                    Int64(hidden.toint()) + Int64(cls_idx) * Int64(1024 * 2) + Int64(tid * 16)
                )
                hp = (h0, h1, h2, h3)
                base_c = tid * Int32(8)
                for i in cutlass.range_constexpr(4):
                    a0, a1 = _unpack_bf16x2_to_f32x2(hp[i])
                    cls_smem[base_c + Int32(2 * i)] = a0
                    cls_smem[base_c + Int32(2 * i + 1)] = a1
            cute.arch.sync_threads()

            # Each thread computes 4 output neurons j = tid + r*256 (r = 0..3)
            dw_base = Int64(dense_w.toint())
            db_base = Int64(dense_b.toint())
            ow_base = Int64(out_w.toint())
            partial = Float32(0.0)
            for r in cutlass.range_constexpr(4):
                j = tid + Int32(r * 256)
                row_ptr = dw_base + Int64(j) * Int64(1024 * 2)
                acc = _ld_global_nc_f32(db_base + Int64(j * 4))
                # 128 x 8 BF16 = 1024 dot product
                for k_blk in cutlass.range(128):
                    w0, w1, w2, w3 = ld_global_nc_v4_u32(row_ptr + Int64(k_blk * 16))
                    wp = (w0, w1, w2, w3)
                    k0 = k_blk * Int32(8)
                    for m in cutlass.range_constexpr(4):
                        v0, v1 = _unpack_bf16x2_to_f32x2(wp[m])
                        acc = acc + v0 * cls_smem[k0 + Int32(2 * m)] + v1 * cls_smem[k0 + Int32(2 * m + 1)]
                act = _tanh_approx_f32(acc)
                ow = _ld_global_nc_f32(ow_base + Int64(j * 4))
                partial = partial + act * ow

            for off in (16, 8, 4, 2, 1):
                partial = partial + _shfl_xor_f32(partial, Int32(off))
            if lane == Int32(0):
                warp_buf[warp] = partial
            cute.arch.sync_threads()
            if tid == Int32(0):
                logit = (
                    warp_buf[0] + warp_buf[1] + warp_buf[2] + warp_buf[3]
                    + warp_buf[4] + warp_buf[5] + warp_buf[6] + warp_buf[7]
                    + _ld_global_nc_f32(Int64(out_b.toint()))
                )
                out_val = logit
                if cutlass.const_expr(self.apply_sigmoid):
                    # Numerically stable sigmoid via ex2.approx
                    neg = -logit
                    if neg > Float32(88.0):
                        out_val = Float32(0.0)
                    elif neg < Float32(-88.0):
                        out_val = Float32(1.0)
                    else:
                        out_val = Float32(1.0) / (Float32(1.0) + _exp2_approx_f32(neg * Float32(1.4426950408889634)))
                st_global_f32(Int64(scores_out.toint()) + Int64(b * 4), out_val)
        else:
            if tid == Int32(0):
                st_global_f32(Int64(scores_out.toint()) + Int64(b * 4), Float32(0.0))

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


@dsl_user_op
def _st_global_i32(addr: Int64, val: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.global.s32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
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
def _st_global_i64(addr: Int64, val: Int64, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int64(val).ir_value(loc=loc, ip=ip)],
        "st.global.s64 [$0], $1;",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _XlmrPublishCompletionRecords:
    """Publish Helios CompletionRecord[frame_index, slot, 0..17] for all active/inactive encode lanes."""

    @cute.jit
    def __call__(
        self,
        frame_index: cute.Pointer,
        submission_sequence: cute.Pointer,
        live_rows: cute.Pointer,
        row_generations: cute.Pointer,
        query_lengths: cute.Pointer,
        completion_records: cute.Pointer,
        batch_cap: Int32,
        max_active: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            frame_index, submission_sequence, live_rows, row_generations, query_lengths,
            completion_records, batch_cap, max_active,
        ).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        frame_index: cute.Pointer,
        submission_sequence: cute.Pointer,
        live_rows: cute.Pointer,
        row_generations: cute.Pointer,
        query_lengths: cute.Pointer,
        completion_records: cute.Pointer,
        batch_cap: Int32,
        max_active: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        tid, _, _ = cute.arch.thread_idx()
        if tid < max_active:
            frame = _ld_global_nc_i32(Int64(frame_index.toint())) & Int32(1)
            live = _ld_global_nc_i32(Int64(live_rows.toint()))
            seq = _ld_global_nc_i64(Int64(submission_sequence.toint()))
            rec_base = (
                Int64(completion_records.toint())
                + (Int64(frame) * Int64(max_active) + Int64(tid)) * Int64(17 * 8)
            )
            if tid < live:
                gen = _ld_global_nc_i64(Int64(row_generations.toint()) + Int64(tid * 8))
                qlen = Int64(_ld_global_nc_i32(Int64(query_lengths.toint()) + Int64(tid * 4)))
                _st_global_i64(rec_base + Int64(0 * 8), gen)
                _st_global_i64(rec_base + Int64(1 * 8), seq)
                _st_global_i64(rec_base + Int64(2 * 8), qlen)
                _st_global_i64(rec_base + Int64(3 * 8), Int64(0))
                _st_global_i64(rec_base + Int64(4 * 8), Int64(-1))
                _st_global_i64(rec_base + Int64(5 * 8), Int64(2))
                for f in cutlass.range_constexpr(6, 15):
                    _st_global_i64(rec_base + Int64(f * 8), Int64(0))
                _st_global_i64(rec_base + Int64(15 * 8), Int64(1))
                _st_global_i64(rec_base + Int64(16 * 8), Int64(-1))
            else:
                for f in cutlass.range_constexpr(17):
                    _st_global_i64(rec_base + Int64(f * 8), Int64(0))
        cute.arch.griddepcontrol_launch_dependents()


class _XlmrLengthsToCuSeqlens:
    """Single-CTA exclusive prefix sum: query_lengths[0..B] -> cu_seqlens[0..B+1] (B <= 256, ~2 us)."""

    @cute.jit
    def __call__(
        self,
        query_lengths: cute.Pointer,
        cu_seqlens: cute.Pointer,
        batch_cap: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(query_lengths, cu_seqlens, batch_cap).launch(
            grid=(1, 1, 1), block=(1, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        query_lengths: cute.Pointer,
        cu_seqlens: cute.Pointer,
        batch_cap: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        ql_base = Int64(query_lengths.toint())
        cu_base = Int64(cu_seqlens.toint())
        acc = Int32(0)
        _st_global_i32(cu_base, acc)
        for i in cutlass.range(batch_cap):
            acc = acc + _ld_global_nc_i32(ql_base + Int64(i * 4))
            _st_global_i32(cu_base + Int64((i + Int32(1)) * 4), acc)
        cute.arch.griddepcontrol_launch_dependents()


class _XlmrBiasGeluExactBF16_4096:
    """In-place FP32 Bias + Exact erf GELU(4096) writing BF16."""

    @cute.jit
    def __call__(
        self,
        src: cute.Pointer,
        bias: cute.Pointer,
        num_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(src, bias, num_rows).launch(
            grid=(num_rows, 1, 1), block=(512, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        src: cute.Pointer,
        bias: cute.Pointer,
        num_rows: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        row_off = Int64(row) * Int64(4096 * 2) + Int64(tid * 16)
        s0, s1, s2, s3 = ld_global_v4_u32(Int64(src.toint()) + row_off)
        b0, b1, b2, b3 = ld_global_nc_v4_u32(Int64(bias.toint()) + Int64(tid * 16))
        sp, bp = (s0, s1, s2, s3), (b0, b1, b2, b3)
        out_p = cute.make_rmem_tensor((4,), Uint32)
        for i in cutlass.range_constexpr(4):
            v0, v1 = _unpack_bf16x2_to_f32x2(sp[i])
            bi0, bi1 = _unpack_bf16x2_to_f32x2(bp[i])
            out_p[i] = _pack_f32x2_to_bf16x2_exact(_gelu_exact_f32(v0 + bi0), _gelu_exact_f32(v1 + bi1))
        st_global_v4_u32(Int64(src.toint()) + row_off, out_p[0], out_p[1], out_p[2], out_p[3])
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def compile_xlmr_kernels(
    *,
    eps: float = 1e-5,
    mode: str = "embed",
    online_mxfp8: bool = False,
    fp8_attn: bool = False,
) -> dict[str, object]:
    """Compile and cache SM120 CuTe-DSL kernels for the selected XLM-RoBERTa-Large precision."""
    st = current_cuda_stream()
    out: dict[str, object] = {
        "lengths_to_cu": b12x_compile(
            _XlmrLengthsToCuSeqlens(),
            dummy_ptr(Int32, 4), dummy_ptr(Int32, 4), Int32(1), st,
            compile_spec=KernelCompileSpec.from_key("xlmr_enc.lengths_to_cu", 1, (12, 0)),
        ),
        "publish_completion": b12x_compile(
            _XlmrPublishCompletionRecords(),
            dummy_ptr(Int32, 4), dummy_ptr(Int64, 8), dummy_ptr(Int32, 4),
            dummy_ptr(Int64, 8), dummy_ptr(Int32, 4), dummy_ptr(Int64, 8),
            Int32(1), Int32(64), st,
            compile_spec=KernelCompileSpec.from_key("xlmr_enc.publish_completion_v2", 1, (12, 0)),
        ),
        "res_ln_bf16": b12x_compile(
            _XlmrResBiasPostLN1024MXFP8(False, eps),
            dummy_ptr(BFloat16, 16), dummy_ptr(BFloat16, 16), dummy_ptr(BFloat16, 16),
            dummy_ptr(BFloat16, 16), dummy_ptr(BFloat16, 16),
            dummy_ptr(Uint8, 16), dummy_ptr(Uint8, 16), Int32(1), Int32(128), st,
            compile_spec=KernelCompileSpec.from_key("xlmr_enc.res_ln_1024_bf16", 1, (12, 0)),
        ),
    }
    if online_mxfp8:
        out["embed_ln"] = b12x_compile(
            _XlmrEmbedLN1024MXFP8(eps, emit_mxfp8=True),
            dummy_ptr(Int32, 4), dummy_ptr(Int32, 4), dummy_ptr(BFloat16, 16), dummy_ptr(BFloat16, 16),
            dummy_ptr(BFloat16, 16), dummy_ptr(BFloat16, 16), dummy_ptr(BFloat16, 16),
            dummy_ptr(Uint8, 16), dummy_ptr(Uint8, 16), Int32(1), Int32(128), st,
            compile_spec=KernelCompileSpec.from_key("xlmr_enc.embed_ln_1024_mxfp8", 1, (12, 0)),
        )
        out["quant_1024"] = b12x_compile(
            _XlmrQuant1024MXFP8(),
            dummy_ptr(BFloat16, 16), dummy_ptr(Uint8, 16), dummy_ptr(Uint8, 16), Int32(1), Int32(128), st,
            compile_spec=KernelCompileSpec.from_key("xlmr_enc.quant_1024_mxfp8", 1, (12, 0)),
        )
        out["res_ln_mxfp8"] = b12x_compile(
            _XlmrResBiasPostLN1024MXFP8(True, eps),
            dummy_ptr(BFloat16, 16), dummy_ptr(BFloat16, 16), dummy_ptr(BFloat16, 16),
            dummy_ptr(BFloat16, 16), dummy_ptr(BFloat16, 16),
            dummy_ptr(Uint8, 16), dummy_ptr(Uint8, 16), Int32(1), Int32(128), st,
            compile_spec=KernelCompileSpec.from_key("xlmr_enc.res_ln_1024_mxfp8", 1, (12, 0)),
        )
        out["bias_gelu_4096"] = b12x_compile(
            _XlmrBiasGeluExactMXFP8_4096(),
            dummy_ptr(BFloat16, 16), dummy_ptr(BFloat16, 16), dummy_ptr(Uint8, 16), dummy_ptr(Uint8, 16),
            Int32(1), Int32(128), st,
            compile_spec=KernelCompileSpec.from_key("xlmr_enc.bias_gelu_4096_mxfp8", 1, (12, 0)),
        )
    else:
        out["embed_ln_bf16"] = b12x_compile(
            _XlmrEmbedLN1024MXFP8(eps, emit_mxfp8=False),
            dummy_ptr(Int32, 4), dummy_ptr(Int32, 4), dummy_ptr(BFloat16, 16), dummy_ptr(BFloat16, 16),
            dummy_ptr(BFloat16, 16), dummy_ptr(BFloat16, 16), dummy_ptr(BFloat16, 16),
            dummy_ptr(Uint8, 16), dummy_ptr(Uint8, 16), Int32(1), Int32(128), st,
            compile_spec=KernelCompileSpec.from_key("xlmr_enc.embed_ln_1024_bf16", 1, (12, 0)),
        )
        out["bias_gelu_4096_bf16"] = b12x_compile(
            _XlmrBiasGeluExactBF16_4096(),
            dummy_ptr(BFloat16, 16), dummy_ptr(BFloat16, 16), Int32(1), st,
            compile_spec=KernelCompileSpec.from_key("xlmr_enc.bias_gelu_4096_bf16", 1, (12, 0)),
        )

    if fp8_attn:
        out["qkv_split_fp8"] = b12x_compile(
            _XlmrQKVBiasSplitFP8_64_Vec128(),
            dummy_ptr(BFloat16, 16), dummy_ptr(BFloat16, 16),
            dummy_ptr(Uint8, 16), dummy_ptr(Uint8, 16), dummy_ptr(Uint8, 16),
            Float32(1.0), Float32(1.0), Float32(1.0), Int32(1), st,
            compile_spec=KernelCompileSpec.from_key("xlmr_enc.qkv_split_fp8_vec128", 1, (12, 0)),
        )
    else:
        out["qkv_split_bf16"] = b12x_compile(
            _XlmrQKVBiasSplitBF16_64_Vec128(),
            dummy_ptr(BFloat16, 16), dummy_ptr(BFloat16, 16),
            dummy_ptr(BFloat16, 16), dummy_ptr(BFloat16, 16), dummy_ptr(BFloat16, 16),
            Int32(1), st,
            compile_spec=KernelCompileSpec.from_key("xlmr_enc.qkv_split_bf16_vec128", 1, (12, 0)),
        )
    if mode == "embed":
        out["cls_l2"] = b12x_compile(
            _XlmrClsL2NormF32(),
            dummy_ptr(BFloat16, 16), dummy_ptr(Int32, 4), dummy_ptr(Float32, 16), Int32(1), st,
            compile_spec=KernelCompileSpec.from_key("xlmr_enc.cls_l2norm_f32", 1, (12, 0)),
        )
    else:
        out["cls_rerank"] = b12x_compile(
            _XlmrClsRerankHeadF32(apply_sigmoid=True),
            dummy_ptr(BFloat16, 16), dummy_ptr(Int32, 4),
            dummy_ptr(BFloat16, 16), dummy_ptr(Float32, 16), dummy_ptr(Float32, 16), dummy_ptr(Float32, 4),
            dummy_ptr(Float32, 16), Int32(1), st,
            compile_spec=KernelCompileSpec.from_key("xlmr_enc.cls_rerank_f32", 1, (12, 0)),
        )
    return out
