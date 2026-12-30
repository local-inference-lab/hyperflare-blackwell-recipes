# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native SM120 CuTe-DSL fused kernels for OvisOCR3 / Qwen3.5-0.8B (PDL + 128-bit + FP8 PTX).

Replaces all unfused PyTorch/Triton glue across the 12L ViT, 18L GatedDeltaNet, and 6L Full GQA:
1. `cute_vision_pos_and_rope2d`: Fuses 4-corner bilinear `pos_embed` gather/add + 2D RoPE cos/sin (head_dim=64).
2. `cute_vision_res_layernorm` / `_mxfp8`: Fuses optional residual add + LayerNorm(768, 1e-6) (+ direct MXFP8 quant).
3. `cute_vision_qkv_rope_split` / `_fp8` + `cute_vision_sm120_fp8_attn`: 0-SMEM 2D RoPE split + SM120 FP8 TMA FMHA (D=64).
4. `cute_vision_gelu_tanh_mxfp8`: Fuses `gelu_pytorch_tanh(3072)` + direct MXFP8 quant into swizzled 128x4 scales.
5. `cute_residual_rmsnorm_mxfp8_1024`: Fuses residual add + zero-centered RMSNorm(1024) + direct MXFP8 quant.
6. `cute_gdn_decode_fused`: Single-launch SM120 fused ShortConv1D(k=4, 6144ch) + SiLU + L2-norm + FP32 GDN recurrence
   + Qwen3_5RMSNormGated(silu) for ANY decode batch B=1..128 (both BF16 and MXFP8!).
7. `cute_qk_norm_mrope_kv_write`: 0-SMEM zero-centered Q/K RMSNorm(256) + 3-axis interleaved partial mRoPE (64/256,
   [11,11,10]) + paged BF16/FP8 KV cache scatter + optional FP8 Q output.
8. `cute_attn_output_gate` / `_mxfp8`: Fuses `attended * sigmoid(gate)` (reading strided gate from qgkv) + optional MXFP8.
"""

from __future__ import annotations

import math
import threading
from typing import Any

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
    ld_global_nc_f32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_global_v2_u32,
    ld_global_v4_f32,
    ld_global_v4_u32,
    st_global_u16,
    st_global_u32,
    st_global_u64,
    st_global_v2_u32,
    st_global_v4_f32,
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
_SQRT_2_OVER_PI = 0.7978845608028654
_GELU_COEFF = 0.044715
_GDN_SCALE = 1.0 / math.sqrt(128.0)

VISION_FP8_QK_SCALE = 8.0
VISION_FP8_V_SCALE = 8.0

_LOCK = threading.RLock()
_CACHE: dict[tuple[Any, ...], object] = {}


def _ptr(t: torch.Tensor, ctype, align: int = 16):
    return make_ptr(ctype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def _dummy_ptr(ctype, align: int = 16):
    return make_ptr(ctype, 256, cute.AddressSpace.gmem, assumed_align=align)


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
def _f32_to_bf16_u16(x: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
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
def _ld_global_nc_u16_to_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 v; .reg .b32 w; ld.global.nc.u16 v, [$1]; cvt.u32.u16 w, v; shl.b32 w, w, 16; mov.b32 $0, w; }",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_u16_to_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 v; .reg .b32 w; ld.global.u16 v, [$1]; cvt.u32.u16 w, v; shl.b32 w, w, 16; mov.b32 $0, w; }",
            "=f,l",
            has_side_effects=False,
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


# ---------------------------------------------------------------------------
# 1. Vision 4-Corner Bilinear PosEmbed Add + 2D Axial RoPE Precompute (D=64)
# ---------------------------------------------------------------------------
class _VisionPosAndRope2D:
    """1 CTA = 1 patch (96 threads = 3 warps -> 8 BF16/thread covers hidden=768).

    Part A: hidden[row] += bf16(sum_{j=0..3} pos_embed[idx[row, j]] * w[row, j]).
    Part B: warp 0 computes 2D axial RoPE cos/sin [row, 32] FP32 (16 H + 16 W freqs).
    """

    @cute.jit
    def __call__(
        self,
        hidden: cute.Pointer,
        pos_embed: cute.Pointer,
        interp_idx: cute.Pointer,
        interp_w: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        cos_out: cute.Pointer,
        sin_out: cute.Pointer,
        num_patches: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            hidden, pos_embed, interp_idx, interp_w, positions, inv_freq, cos_out, sin_out, num_patches
        ).launch(grid=(num_patches, 1, 1), block=(96, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        hidden: cute.Pointer,
        pos_embed: cute.Pointer,
        interp_idx: cute.Pointer,
        interp_w: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        cos_out: cute.Pointer,
        sin_out: cute.Pointer,
        num_patches: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()

        idx_base = Int64(interp_idx.toint()) + Int64(row) * Int64(4 * 8)
        w_base = Int64(interp_w.toint()) + Int64(row) * Int64(4 * 4)
        pe_base = Int64(pos_embed.toint())
        col_bytes = Int64(tid * 16)

        acc = cute.make_rmem_tensor((8,), Float32)
        for i in cutlass.range_constexpr(8):
            acc[i] = Float32(0.0)

        for corner in cutlass.range_constexpr(4):
            pi = _ld_global_nc_i64(idx_base + Int64(corner * 8))
            pw = ld_global_nc_f32(w_base + Int64(corner * 4))
            p0, p1, p2, p3 = ld_global_nc_v4_u32(pe_base + pi * Int64(768 * 2) + col_bytes)
            pp = (p0, p1, p2, p3)
            for i in cutlass.range_constexpr(4):
                v0, v1 = _unpack_bf16x2_to_f32x2(pp[i])
                acc[2 * i] = acc[2 * i] + v0 * pw
                acc[2 * i + 1] = acc[2 * i + 1] + v1 * pw

        h_addr = Int64(hidden.toint()) + Int64(row) * Int64(768 * 2) + col_bytes
        h0, h1, h2, h3 = ld_global_v4_u32(h_addr)
        hp = (h0, h1, h2, h3)
        out_p = cute.make_rmem_tensor((4,), Uint32)
        for i in cutlass.range_constexpr(4):
            a0, a1 = _unpack_bf16x2_to_f32x2(hp[i])
            pe_bf16 = _pack_f32x2_to_bf16x2_exact(acc[2 * i], acc[2 * i + 1])
            b0, b1 = _unpack_bf16x2_to_f32x2(pe_bf16)
            out_p[i] = _pack_f32x2_to_bf16x2_exact(a0 + b0, a1 + b1)
        st_global_v4_u32(h_addr, out_p[0], out_p[1], out_p[2], out_p[3])

        # Part B: 2D RoPE cos/sin [row, 32] FP32 (lanes 0..15 = H, lanes 16..31 = W).
        if tid < Int32(32):
            axis = tid >> Int32(4)
            freq_idx = tid & Int32(15)
            pos_val = Float32(_ld_global_nc_i64(Int64(positions.toint()) + (Int64(row) * Int64(2) + Int64(axis)) * Int64(8)))
            freq = ld_global_nc_f32(Int64(inv_freq.toint()) + Int64(freq_idx * 4))
            angle = pos_val * freq
            dst = Int64(row) * Int64(32) + Int64(tid)
            cos_out[dst] = cute.math.cos(angle)
            sin_out[dst] = cute.math.sin(angle)

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_vision_pos_rope(device: torch.device):
    key = ("ovis3_vision_pos_rope2d", torch.cuda.get_device_capability(device))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _VisionPosAndRope2D(),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Int64, 16),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(Int64, 16),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(Float32, 16),
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("ovis3.vision_pos_rope2d", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_ovis3::vision_pos_rope2d", mutates_args=("hidden", "cos_out", "sin_out"))
def _op_vision_pos_rope2d(
    hidden: torch.Tensor,
    pos_embed: torch.Tensor,
    interp_idx: torch.Tensor,
    interp_w: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    cos_out: torch.Tensor,
    sin_out: torch.Tensor,
) -> None:
    compiled = _get_vision_pos_rope(hidden.device)
    with torch.cuda.device(hidden.device):
        run_compiled(
            compiled,
            (
                _ptr(hidden, BFloat16, 16),
                _ptr(pos_embed, BFloat16, 16),
                _ptr(interp_idx, Int64, 16),
                _ptr(interp_w, Float32, 16),
                _ptr(positions, Int64, 16),
                _ptr(inv_freq, Float32, 16),
                _ptr(cos_out, Float32, 16),
                _ptr(sin_out, Float32, 16),
                Int32(hidden.shape[0]),
                current_cuda_stream(),
            ),
        )


@_op_vision_pos_rope2d.register_fake
def _fake_vision_pos_rope2d(hidden, pos_embed, interp_idx, interp_w, positions, inv_freq, cos_out, sin_out) -> None:
    pass


def cute_vision_pos_and_rope2d(
    hidden: torch.Tensor,
    pos_embed: torch.Tensor,
    interp_idx: torch.Tensor,
    interp_w: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    cos_out: torch.Tensor,
    sin_out: torch.Tensor,
) -> None:
    _op_vision_pos_rope2d(hidden, pos_embed, interp_idx, interp_w, positions, inv_freq, cos_out, sin_out)


# ---------------------------------------------------------------------------
# 2. Vision Residual Add + LayerNorm(768, 1e-6) -> BF16 OR Direct MXFP8
# ---------------------------------------------------------------------------
class _VisionResLayerNorm:
    """1 CTA = 1 patch (96 threads = 3 warps, 8 elems/thread = 768).

    Two-pass variance in registers (zero cancellation). When `emit_mxfp8=True`, quantizes
    directly into E4M3 + scale_rows + canonical SM120 swizzled 128x4 scale_mma (0 BF16 write!).
    """

    def __init__(self, add_residual: bool, emit_mxfp8: bool, eps: float = 1e-6):
        self.add_residual = bool(add_residual)
        self.emit_mxfp8 = bool(emit_mxfp8)
        self.eps = float(eps)
        self.k_tiles = 6  # 768 // 128

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        update: cute.Pointer,
        weight: cute.Pointer,
        bias: cute.Pointer,
        out_main: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
        stream: cuda.CUstream,
    ):
        grid_rows = padded_rows if self.emit_mxfp8 else num_rows
        self.kernel(
            residual, update, weight, bias, out_main, scale_rows, scale_mma, num_rows, padded_rows
        ).launch(grid=(grid_rows, 1, 1), block=(96, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        residual: cute.Pointer,
        update: cute.Pointer,
        weight: cute.Pointer,
        bias: cute.Pointer,
        out_main: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        smem = cutlass.utils.SmemAllocator()
        warp_buf = smem.allocate_tensor(Float32, cute.make_layout((6,)), byte_alignment=16)

        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        tile_k = tid >> Int32(4)  # 0..5 (16 threads per 128-elem k_tile, never crosses warp!)
        lane16 = tid & Int32(15)

        row_tile = Int64(row // Int32(128))
        row_in_tile = row % Int32(128)
        lane32 = row_in_tile % Int32(32)
        quarter = row_in_tile // Int32(32)
        mma_base = Int64(scale_mma.toint())

        if row < num_rows:
            row_bf16 = Int64(row) * Int64(768 * 2) + Int64(tid * 16)
            r0, r1, r2, r3 = ld_global_v4_u32(Int64(residual.toint()) + row_bf16)
            r_pairs = (r0, r1, r2, r3)

            vals = cute.make_rmem_tensor((8,), Float32)
            s_val = Float32(0.0)
            if cutlass.const_expr(self.add_residual):
                u0, u1, u2, u3 = ld_global_v4_u32(Int64(update.toint()) + row_bf16)
                u_pairs = (u0, u1, u2, u3)
                h_out = cute.make_rmem_tensor((4,), Uint32)
                for i in cutlass.range_constexpr(4):
                    a0, a1 = _unpack_bf16x2_to_f32x2(r_pairs[i])
                    b0, b1 = _unpack_bf16x2_to_f32x2(u_pairs[i])
                    hp = _pack_f32x2_to_bf16x2_exact(a0 + b0, a1 + b1)
                    h_out[i] = hp
                    h0, h1 = _unpack_bf16x2_to_f32x2(hp)
                    vals[2 * i] = h0
                    vals[2 * i + 1] = h1
                    s_val = s_val + h0 + h1
                st_global_v4_u32(Int64(residual.toint()) + row_bf16, h_out[0], h_out[1], h_out[2], h_out[3])
            else:
                for i in cutlass.range_constexpr(4):
                    h0, h1 = _unpack_bf16x2_to_f32x2(r_pairs[i])
                    vals[2 * i] = h0
                    vals[2 * i + 1] = h1
                    s_val = s_val + h0 + h1

            for off in (16, 8, 4, 2, 1):
                s_val = s_val + _shfl_xor_f32(s_val, Int32(off))
            if lane == Int32(0):
                warp_buf[warp] = s_val
            cute.arch.sync_threads()

            mean = (warp_buf[0] + warp_buf[1] + warp_buf[2]) * Float32(1.0 / 768.0)
            sq = Float32(0.0)
            for i in cutlass.range_constexpr(8):
                d = vals[i] - mean
                vals[i] = d
                sq = sq + d * d
            for off in (16, 8, 4, 2, 1):
                sq = sq + _shfl_xor_f32(sq, Int32(off))
            if lane == Int32(0):
                warp_buf[Int32(3) + warp] = sq
            cute.arch.sync_threads()

            var = (warp_buf[3] + warp_buf[4] + warp_buf[5]) * Float32(1.0 / 768.0)
            inv_std = cute.math.rsqrt(var + Float32(self.eps))

            w_off = Int64(tid * 16)
            w0, w1, w2, w3 = ld_global_nc_v4_u32(Int64(weight.toint()) + w_off)
            b0, b1, b2, b3 = ld_global_nc_v4_u32(Int64(bias.toint()) + w_off)
            w_p = (w0, w1, w2, w3)
            b_p = (b0, b1, b2, b3)

            if cutlass.const_expr(self.emit_mxfp8):
                q_vals = cute.make_rmem_tensor((8,), Float32)
                for i in cutlass.range_constexpr(4):
                    g0, g1 = _unpack_bf16x2_to_f32x2(w_p[i])
                    bi0, bi1 = _unpack_bf16x2_to_f32x2(b_p[i])
                    yp = _pack_f32x2_to_bf16x2_exact(
                        vals[2 * i] * inv_std * g0 + bi0, vals[2 * i + 1] * inv_std * g1 + bi1
                    )
                    q_vals[2 * i], q_vals[2 * i + 1] = _unpack_bf16x2_to_f32x2(yp)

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

                p_lo = cvt_f32x4_to_e4m3x4(
                    q_vals[0] * inv_s, q_vals[1] * inv_s, q_vals[2] * inv_s, q_vals[3] * inv_s
                )
                p_hi = cvt_f32x4_to_e4m3x4(
                    q_vals[4] * inv_s, q_vals[5] * inv_s, q_vals[6] * inv_s, q_vals[7] * inv_s
                )
                packed64 = (Uint64(p_hi) << Uint64(32)) | Uint64(p_lo)
                st_global_u64(Int64(out_main.toint()) + Int64(row) * Int64(768) + Int64(tid * 8), packed64)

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
                    st_global_u32(Int64(scale_rows.toint()) + Int64(row) * Int64(24) + Int64(tile_k * 4), packed4)
            else:
                out_p = cute.make_rmem_tensor((4,), Uint32)
                for i in cutlass.range_constexpr(4):
                    g0, g1 = _unpack_bf16x2_to_f32x2(w_p[i])
                    bi0, bi1 = _unpack_bf16x2_to_f32x2(b_p[i])
                    out_p[i] = _pack_f32x2_to_bf16x2_exact(
                        vals[2 * i] * inv_std * g0 + bi0, vals[2 * i + 1] * inv_std * g1 + bi1
                    )
                st_global_v4_u32(Int64(out_main.toint()) + row_bf16, out_p[0], out_p[1], out_p[2], out_p[3])
        elif cutlass.const_expr(self.emit_mxfp8):
            if tid < Int32(6):
                sf_off = (
                    row_tile * Int64(self.k_tiles * 512)
                    + Int64(tid) * Int64(512)
                    + Int64(lane32 * Int32(16) + quarter * Int32(4))
                )
                st_global_u32(mma_base + sf_off, Uint32(_UE8M0_ONE_X4))

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_vision_res_ln(device: torch.device, add_residual: bool, emit_mxfp8: bool, eps: float):
    key = ("ovis3_vision_res_ln_768", torch.cuda.get_device_capability(device), bool(add_residual), bool(emit_mxfp8), float(eps))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            out_t = Uint8 if emit_mxfp8 else BFloat16
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _VisionResLayerNorm(add_residual, emit_mxfp8, eps),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(out_t, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 16),
                    Int32(1),
                    Int32(128),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("ovis3.vision_res_ln", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_ovis3::vision_res_layernorm", mutates_args=("residual", "out"))
def _op_vision_res_ln(
    residual: torch.Tensor,
    update: torch.Tensor | None,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out: torch.Tensor,
    eps: float,
) -> None:
    add_res = update is not None
    compiled = _get_vision_res_ln(residual.device, add_res, False, eps)
    upd = update if add_res else residual
    with torch.cuda.device(residual.device):
        run_compiled(
            compiled,
            (
                _ptr(residual, BFloat16, 16),
                _ptr(upd, BFloat16, 16),
                _ptr(weight, BFloat16, 16),
                _ptr(bias, BFloat16, 16),
                _ptr(out, BFloat16, 16),
                _dummy_ptr(Uint8, 16),
                _dummy_ptr(Uint8, 16),
                Int32(residual.shape[0]),
                Int32(residual.shape[0]),
                current_cuda_stream(),
            ),
        )


@_op_vision_res_ln.register_fake
def _fake_vision_res_ln(residual, update, weight, bias, out, eps) -> None:
    pass


def cute_vision_res_layernorm(
    residual: torch.Tensor,
    update: torch.Tensor | None,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> None:
    _op_vision_res_ln(residual, update, weight, bias, out, float(eps))


@torch.library.custom_op(
    "flare_ovis3::vision_res_layernorm_mxfp8",
    mutates_args=("residual", "q_out", "scale_rows", "scale_mma"),
)
def _op_vision_res_ln_mxfp8(
    residual: torch.Tensor,
    update: torch.Tensor | None,
    weight: torch.Tensor,
    bias: torch.Tensor,
    q_out: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    eps: float,
) -> None:
    add_res = update is not None
    compiled = _get_vision_res_ln(residual.device, add_res, True, eps)
    num_rows = int(residual.shape[0])
    padded_rows = ((num_rows + 127) // 128) * 128
    upd = update if add_res else residual
    with torch.cuda.device(residual.device):
        run_compiled(
            compiled,
            (
                _ptr(residual, BFloat16, 16),
                _ptr(upd, BFloat16, 16),
                _ptr(weight, BFloat16, 16),
                _ptr(bias, BFloat16, 16),
                _ptr(q_out, Uint8, 16),
                _ptr(scale_rows, Uint8, 16),
                _ptr(scale_mma, Uint8, 16),
                Int32(num_rows),
                Int32(padded_rows),
                current_cuda_stream(),
            ),
        )


@_op_vision_res_ln_mxfp8.register_fake
def _fake_vision_res_ln_mxfp8(residual, update, weight, bias, q_out, scale_rows, scale_mma, eps) -> None:
    pass


def cute_vision_res_layernorm_mxfp8(
    residual: torch.Tensor,
    update: torch.Tensor | None,
    weight: torch.Tensor,
    bias: torch.Tensor,
    q_out: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> None:
    _op_vision_res_ln_mxfp8(residual, update, weight, bias, q_out, scale_rows, scale_mma, float(eps))


# ---------------------------------------------------------------------------
# 3. Vision QKV Split + 2D NeoX RoPE (12H x D=64 -> BF16 OR FP8 E4M3 + SM120 FMHA)
# ---------------------------------------------------------------------------
class _VisionQKVRopeSplit64:
    """1 CTA = 1 patch (128 threads = 4 warps, 3 heads/warp, 1 lane = (d, d+32) for D=64).

    Zero SMEM, zero CTA barriers, coalesced 32-bit stores, PDL-chained.
    """

    def __init__(self, emit_fp8: bool):
        self.emit_fp8 = bool(emit_fp8)

    @cute.jit
    def __call__(
        self,
        qkv: cute.Pointer,
        cos_ptr: cute.Pointer,
        sin_ptr: cute.Pointer,
        q_out: cute.Pointer,
        k_out: cute.Pointer,
        v_out: cute.Pointer,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(qkv, cos_ptr, sin_ptr, q_out, k_out, v_out, num_tokens).launch(
            grid=(num_tokens, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        qkv: cute.Pointer,
        cos_ptr: cute.Pointer,
        sin_ptr: cute.Pointer,
        q_out: cute.Pointer,
        k_out: cute.Pointer,
        v_out: cute.Pointer,
        num_tokens: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        tok, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        cs_off = Int64(tok) * Int64(32 * 4) + Int64(lane * 4)
        c = ld_global_nc_f32(Int64(cos_ptr.toint()) + cs_off)
        s = ld_global_nc_f32(Int64(sin_ptr.toint()) + cs_off)

        qkv_row = Int64(qkv.toint()) + Int64(tok) * Int64(2304 * 2)
        elem_bytes = 1 if self.emit_fp8 else 2
        q_row = Int64(q_out.toint()) + Int64(tok) * Int64(768 * elem_bytes)
        k_row = Int64(k_out.toint()) + Int64(tok) * Int64(768 * elem_bytes)
        v_row = Int64(v_out.toint()) + Int64(tok) * Int64(768 * elem_bytes)
        qk_sc = Float32(VISION_FP8_QK_SCALE)
        v_sc = Float32(VISION_FP8_V_SCALE)

        for hi in cutlass.range_constexpr(3):
            head = warp * Int32(3) + Int32(hi)
            h_in = Int64(head * 64 * 2)

            qa = _ld_global_u16_to_f32(qkv_row + h_in + Int64(lane * 2))
            qb = _ld_global_u16_to_f32(qkv_row + h_in + Int64((lane + 32) * 2))
            rq0 = qa * c - qb * s
            rq1 = qb * c + qa * s

            k_in = qkv_row + Int64(768 * 2) + h_in
            ka = _ld_global_u16_to_f32(k_in + Int64(lane * 2))
            kb = _ld_global_u16_to_f32(k_in + Int64((lane + 32) * 2))
            rk0 = ka * c - kb * s
            rk1 = kb * c + ka * s

            v_in = qkv_row + Int64(1536 * 2) + h_in
            va = _ld_global_u16_to_f32(v_in + Int64(lane * 2))
            vb = _ld_global_u16_to_f32(v_in + Int64((lane + 32) * 2))

            if cutlass.const_expr(self.emit_fp8):
                h_fp8 = Int64(head * 64)
                rq0_s, rq1_s = rq0 * qk_sc, rq1 * qk_sc
                rk0_s, rk1_s = rk0 * qk_sc, rk1 * qk_sc
                va_s, vb_s = va * v_sc, vb * v_sc
                # Gather 4 consecutive lanes into lane % 4 == 0 for coalesced 32-bit FP8 stores.
                q0_1 = _shfl_xor_f32(rq0_s, Int32(1))
                q0_2 = _shfl_xor_f32(rq0_s, Int32(2))
                q0_3 = _shfl_xor_f32(q0_1, Int32(2))
                q1_1 = _shfl_xor_f32(rq1_s, Int32(1))
                q1_2 = _shfl_xor_f32(rq1_s, Int32(2))
                q1_3 = _shfl_xor_f32(q1_1, Int32(2))

                k0_1 = _shfl_xor_f32(rk0_s, Int32(1))
                k0_2 = _shfl_xor_f32(rk0_s, Int32(2))
                k0_3 = _shfl_xor_f32(k0_1, Int32(2))
                k1_1 = _shfl_xor_f32(rk1_s, Int32(1))
                k1_2 = _shfl_xor_f32(rk1_s, Int32(2))
                k1_3 = _shfl_xor_f32(k1_1, Int32(2))

                v0_1 = _shfl_xor_f32(va_s, Int32(1))
                v0_2 = _shfl_xor_f32(va_s, Int32(2))
                v0_3 = _shfl_xor_f32(v0_1, Int32(2))
                v1_1 = _shfl_xor_f32(vb_s, Int32(1))
                v1_2 = _shfl_xor_f32(vb_s, Int32(2))
                v1_3 = _shfl_xor_f32(v1_1, Int32(2))

                if (lane & Int32(3)) == Int32(0):
                    st_global_u32(q_row + h_fp8 + Int64(lane), cvt_f32x4_to_e4m3x4(rq0_s, q0_1, q0_2, q0_3))
                    st_global_u32(q_row + h_fp8 + Int64(lane + 32), cvt_f32x4_to_e4m3x4(rq1_s, q1_1, q1_2, q1_3))
                    st_global_u32(k_row + h_fp8 + Int64(lane), cvt_f32x4_to_e4m3x4(rk0_s, k0_1, k0_2, k0_3))
                    st_global_u32(k_row + h_fp8 + Int64(lane + 32), cvt_f32x4_to_e4m3x4(rk1_s, k1_1, k1_2, k1_3))
                    st_global_u32(v_row + h_fp8 + Int64(lane), cvt_f32x4_to_e4m3x4(va_s, v0_1, v0_2, v0_3))
                    st_global_u32(v_row + h_fp8 + Int64(lane + 32), cvt_f32x4_to_e4m3x4(vb_s, v1_1, v1_2, v1_3))
            else:
                rq0_n = _shfl_xor_f32(rq0, Int32(1))
                rq1_n = _shfl_xor_f32(rq1, Int32(1))
                rk0_n = _shfl_xor_f32(rk0, Int32(1))
                rk1_n = _shfl_xor_f32(rk1, Int32(1))
                va_n = _shfl_xor_f32(va, Int32(1))
                vb_n = _shfl_xor_f32(vb, Int32(1))
                if (lane & Int32(1)) == Int32(0):
                    st_global_u32(q_row + h_in + Int64(lane * 2), _pack_f32x2_to_bf16x2_exact(rq0, rq0_n))
                    st_global_u32(q_row + h_in + Int64((lane + 32) * 2), _pack_f32x2_to_bf16x2_exact(rq1, rq1_n))
                    st_global_u32(k_row + h_in + Int64(lane * 2), _pack_f32x2_to_bf16x2_exact(rk0, rk0_n))
                    st_global_u32(k_row + h_in + Int64((lane + 32) * 2), _pack_f32x2_to_bf16x2_exact(rk1, rk1_n))
                    st_global_u32(v_row + h_in + Int64(lane * 2), _pack_f32x2_to_bf16x2_exact(va, va_n))
                    st_global_u32(v_row + h_in + Int64((lane + 32) * 2), _pack_f32x2_to_bf16x2_exact(vb, vb_n))

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_vision_qkv_rope(device: torch.device, emit_fp8: bool):
    key = ("ovis3_vision_qkv_rope64", torch.cuda.get_device_capability(device), bool(emit_fp8))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            out_t = Uint8 if emit_fp8 else BFloat16
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _VisionQKVRopeSplit64(emit_fp8),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(out_t, 16),
                    _dummy_ptr(out_t, 16),
                    _dummy_ptr(out_t, 16),
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("ovis3.vision_qkv_rope64", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


def _validate_vision_qkv_rope_inputs(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    emit_fp8: bool,
) -> None:
    if qkv.ndim != 2 or qkv.shape[1] != 2304 or qkv.dtype != torch.bfloat16 or not qkv.is_contiguous():
        raise ValueError(
            "vision_qkv_rope_split requires contiguous bfloat16 qkv with shape (seq, 2304), "
            f"got shape={tuple(qkv.shape)} dtype={qkv.dtype} contiguous={qkv.is_contiguous()}"
        )
    seq = qkv.shape[0]
    for name, tensor in (("cos", cos), ("sin", sin)):
        if (
            tensor.ndim != 2
            or tuple(tensor.shape) != (seq, 32)
            or tensor.dtype != torch.float32
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"vision_qkv_rope_split requires contiguous float32 {name} with shape ({seq}, 32), "
                f"got shape={tuple(tensor.shape)} dtype={tensor.dtype} contiguous={tensor.is_contiguous()}"
            )
    out_dtype = torch.float8_e4m3fn if emit_fp8 else torch.bfloat16
    for name, tensor in (("q_out", q_out), ("k_out", k_out), ("v_out", v_out)):
        if (
            tensor.ndim != 3
            or tuple(tensor.shape) != (seq, 12, 64)
            or tensor.dtype != out_dtype
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"vision_qkv_rope_split requires contiguous {out_dtype} {name} with shape ({seq}, 12, 64), "
                f"got shape={tuple(tensor.shape)} dtype={tensor.dtype} contiguous={tensor.is_contiguous()}"
            )


@torch.library.custom_op("flare_ovis3::vision_qkv_rope_split", mutates_args=("q_out", "k_out", "v_out"))
def _op_vision_qkv_rope_split(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    emit_fp8: bool,
) -> None:
    _validate_vision_qkv_rope_inputs(qkv, cos, sin, q_out, k_out, v_out, emit_fp8)
    compiled = _get_vision_qkv_rope(qkv.device, emit_fp8)
    out_t = Uint8 if emit_fp8 else BFloat16
    with torch.cuda.device(qkv.device):
        run_compiled(
            compiled,
            (
                _ptr(qkv, BFloat16, 16),
                _ptr(cos, Float32, 16),
                _ptr(sin, Float32, 16),
                _ptr(q_out, out_t, 16),
                _ptr(k_out, out_t, 16),
                _ptr(v_out, out_t, 16),
                Int32(qkv.shape[0]),
                current_cuda_stream(),
            ),
        )


@_op_vision_qkv_rope_split.register_fake
def _fake_vision_qkv_rope_split(qkv, cos, sin, q_out, k_out, v_out, emit_fp8) -> None:
    _validate_vision_qkv_rope_inputs(qkv, cos, sin, q_out, k_out, v_out, emit_fp8)


def cute_vision_qkv_rope_split(
    qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, q_out: torch.Tensor, k_out: torch.Tensor, v_out: torch.Tensor
) -> None:
    _op_vision_qkv_rope_split(qkv, cos, sin, q_out, k_out, v_out, False)


def cute_vision_qkv_rope_split_fp8(
    qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, q_out: torch.Tensor, k_out: torch.Tensor, v_out: torch.Tensor
) -> None:
    _op_vision_qkv_rope_split(qkv, cos, sin, q_out, k_out, v_out, True)


def validate_fp8_vision_attn_support(device: torch.device) -> None:
    """Fail closed when SM120/SM121 FP8 ragged vision FMHA is unavailable."""
    cap = torch.cuda.get_device_capability(device)
    if cap not in ((12, 0), (12, 1)):
        raise ValueError(
            f"OvisOCR3 FP8 vision attention (*-fp8vit scopes) requires SM120 or SM121 ((12, 0) or (12, 1)), "
            f"got SM{cap[0]}{cap[1]}; "
            "use a BF16-attention vision scope such as llm-bf16kv-bf16vit or llm-bf16kv-mxfp8vit"
        )
    try:
        from flashinfer.cute_dsl.attention.fmha.sm120 import compile_sm120_fmha_fp8_ragged_kernel
    except ImportError as exc:
        raise RuntimeError(
            "OvisOCR3 FP8 vision attention (*-fp8vit scopes) requires "
            "flashinfer.cute_dsl.attention.fmha.sm120.compile_sm120_fmha_fp8_ragged_kernel; "
            "use a BF16-attention vision scope such as llm-bf16kv-bf16vit or llm-bf16kv-mxfp8vit"
        ) from exc
    if not callable(compile_sm120_fmha_fp8_ragged_kernel):
        raise RuntimeError(
            "flashinfer.cute_dsl.attention.fmha.sm120.compile_sm120_fmha_fp8_ragged_kernel is not callable"
        )


@torch.library.custom_op("flare_ovis3::vision_sm120_fp8_attn", mutates_args=("out",))
def _op_vision_sm120_fp8_attn(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor,
    max_seqlen: int,
) -> None:
    validate_fp8_vision_attn_support(q_fp8.device)
    from flashinfer.cute_dsl.attention.fmha.sm120 import compile_sm120_fmha_fp8_ragged_kernel

    sm_scale = (1.0 / math.sqrt(64.0)) / (VISION_FP8_QK_SCALE * VISION_FP8_QK_SCALE)
    v_scale = 1.0 / VISION_FP8_V_SCALE
    out.zero_()
    cu_i32 = cu_seqlens.to(torch.int32)
    kernel_fn = compile_sm120_fmha_fp8_ragged_kernel(
        in_dtype=q_fp8.dtype,
        out_dtype=out.dtype,
        num_qo_heads=q_fp8.shape[1],
        num_kv_heads=k_fp8.shape[1],
        head_dim=q_fp8.shape[2],
        is_causal=False,
        kv_tile=128,
        q_tile=128,
        device=q_fp8.device,
        with_lse=False,
        balanced_scheduler=False,
        enable_skip_softmax=False,
    )
    kernel_fn(
        q_fp8,
        k_fp8,
        v_fp8,
        out,
        None,
        Float32(sm_scale * math.log2(math.e)),
        Float32(v_scale),
        None,
        None,
        cu_i32,
        None,
        cu_i32,
        Int32(max_seqlen),
        True,
        None,
    )


@_op_vision_sm120_fp8_attn.register_fake
def _fake_vision_sm120_fp8_attn(q_fp8, k_fp8, v_fp8, cu_seqlens, out, max_seqlen) -> None:
    pass


def cute_vision_sm120_fp8_attn(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor,
    max_seqlen: int,
) -> None:
    _op_vision_sm120_fp8_attn(q_fp8, k_fp8, v_fp8, cu_seqlens, out, int(max_seqlen))


# ---------------------------------------------------------------------------
# 4. Vision gelu_pytorch_tanh(3072) + Direct MXFP8 Quantize (0 BF16 write!)
# ---------------------------------------------------------------------------
class _VisionGeluTanhMXFP8:
    """1 CTA = 1 patch (384 threads = 12 warps, 8 elems/thread = 3072 = 24 k_tiles)."""

    def __init__(self):
        self.k_tiles = 24  # 3072 // 128

    @cute.jit
    def __call__(
        self,
        src: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(src, q_out, scale_rows, scale_mma, num_rows, padded_rows).launch(
            grid=(padded_rows, 1, 1), block=(384, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        src: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        tile_k = tid >> Int32(4)  # 0..23
        lane16 = tid & Int32(15)

        row_tile = Int64(row // Int32(128))
        row_in_tile = row % Int32(128)
        lane32 = row_in_tile % Int32(32)
        quarter = row_in_tile // Int32(32)
        mma_base = Int64(scale_mma.toint())

        if row < num_rows:
            x0, x1, x2, x3 = ld_global_v4_u32(Int64(src.toint()) + Int64(row) * Int64(3072 * 2) + Int64(tid * 16))
            xp = (x0, x1, x2, x3)
            q_vals = cute.make_rmem_tensor((8,), Float32)
            for i in cutlass.range_constexpr(4):
                a0, a1 = _unpack_bf16x2_to_f32x2(xp[i])
                u0 = Float32(_SQRT_2_OVER_PI) * (a0 + Float32(_GELU_COEFF) * a0 * a0 * a0)
                u1 = Float32(_SQRT_2_OVER_PI) * (a1 + Float32(_GELU_COEFF) * a1 * a1 * a1)
                y0 = Float32(0.5) * a0 * (Float32(1.0) + _tanh_approx_f32(u0))
                y1 = Float32(0.5) * a1 * (Float32(1.0) + _tanh_approx_f32(u1))
                yp = _pack_f32x2_to_bf16x2_exact(y0, y1)
                q_vals[2 * i], q_vals[2 * i + 1] = _unpack_bf16x2_to_f32x2(yp)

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

            p_lo = cvt_f32x4_to_e4m3x4(
                q_vals[0] * inv_s, q_vals[1] * inv_s, q_vals[2] * inv_s, q_vals[3] * inv_s
            )
            p_hi = cvt_f32x4_to_e4m3x4(
                q_vals[4] * inv_s, q_vals[5] * inv_s, q_vals[6] * inv_s, q_vals[7] * inv_s
            )
            packed64 = (Uint64(p_hi) << Uint64(32)) | Uint64(p_lo)
            st_global_u64(Int64(q_out.toint()) + Int64(row) * Int64(3072) + Int64(tid * 8), packed64)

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
                st_global_u32(Int64(scale_rows.toint()) + Int64(row) * Int64(96) + Int64(tile_k * 4), packed4)
        else:
            if tid < Int32(24):
                sf_off = (
                    row_tile * Int64(self.k_tiles * 512)
                    + Int64(tid) * Int64(512)
                    + Int64(lane32 * Int32(16) + quarter * Int32(4))
                )
                st_global_u32(mma_base + sf_off, Uint32(_UE8M0_ONE_X4))

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_vision_gelu_mxfp8(device: torch.device):
    key = ("ovis3_vision_gelu_tanh_mxfp8_3072", torch.cuda.get_device_capability(device))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _VisionGeluTanhMXFP8(),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 16),
                    Int32(1),
                    Int32(128),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("ovis3.vision_gelu_mxfp8", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op(
    "flare_ovis3::vision_gelu_tanh_mxfp8",
    mutates_args=("q_out", "scale_rows", "scale_mma"),
)
def _op_vision_gelu_mxfp8(
    src: torch.Tensor,
    q_out: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
) -> None:
    compiled = _get_vision_gelu_mxfp8(src.device)
    num_rows = int(src.shape[0])
    padded_rows = ((num_rows + 127) // 128) * 128
    with torch.cuda.device(src.device):
        run_compiled(
            compiled,
            (
                _ptr(src, BFloat16, 16),
                _ptr(q_out, Uint8, 16),
                _ptr(scale_rows, Uint8, 16),
                _ptr(scale_mma, Uint8, 16),
                Int32(num_rows),
                Int32(padded_rows),
                current_cuda_stream(),
            ),
        )


@_op_vision_gelu_mxfp8.register_fake
def _fake_vision_gelu_mxfp8(src, q_out, scale_rows, scale_mma) -> None:
    pass


def cute_vision_gelu_tanh_mxfp8(
    src: torch.Tensor, q_out: torch.Tensor, scale_rows: torch.Tensor, scale_mma: torch.Tensor
) -> None:
    _op_vision_gelu_mxfp8(src, q_out, scale_rows, scale_mma)


# ---------------------------------------------------------------------------
# 5. LLM Residual Add + Zero-Centered RMSNorm(1024, 1e-6) + Direct MXFP8 Quant
# ---------------------------------------------------------------------------
class _ResidualRMSNormMXFP8_1024:
    """1 CTA = 1 token (128 threads = 4 warps, 8 elems/thread = 1024 = 8 k_tiles).

    Zero-centered weight `(1.0 + weight)` matching `Qwen3_5RMSNorm`.
    """

    def __init__(self, add_residual: bool, emit_bf16: bool = False, eps: float = 1e-6):
        self.add_residual = bool(add_residual)
        self.emit_bf16 = bool(emit_bf16)
        self.eps = float(eps)
        self.k_tiles = 8  # 1024 // 128

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        update: cute.Pointer,
        weight: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        bf16_out: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            residual, update, weight, q_out, scale_rows, scale_mma, bf16_out, num_rows, padded_rows
        ).launch(grid=(padded_rows, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        residual: cute.Pointer,
        update: cute.Pointer,
        weight: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        bf16_out: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        smem = cutlass.utils.SmemAllocator()
        warp_buf = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)

        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        tile_k = tid >> Int32(4)  # 0..7
        lane16 = tid & Int32(15)

        row_tile = Int64(row // Int32(128))
        row_in_tile = row % Int32(128)
        lane32 = row_in_tile % Int32(32)
        quarter = row_in_tile // Int32(32)
        mma_base = Int64(scale_mma.toint())

        if row < num_rows:
            row_bf16 = Int64(row) * Int64(1024 * 2) + Int64(tid * 16)
            r0, r1, r2, r3 = ld_global_v4_u32(Int64(residual.toint()) + row_bf16)
            r_pairs = (r0, r1, r2, r3)

            vals = cute.make_rmem_tensor((8,), Float32)
            ss = Float32(0.0)
            if cutlass.const_expr(self.add_residual):
                u0, u1, u2, u3 = ld_global_v4_u32(Int64(update.toint()) + row_bf16)
                u_pairs = (u0, u1, u2, u3)
                h_out = cute.make_rmem_tensor((4,), Uint32)
                for i in cutlass.range_constexpr(4):
                    a0, a1 = _unpack_bf16x2_to_f32x2(r_pairs[i])
                    b0, b1 = _unpack_bf16x2_to_f32x2(u_pairs[i])
                    hp = _pack_f32x2_to_bf16x2_exact(a0 + b0, a1 + b1)
                    h_out[i] = hp
                    h0, h1 = _unpack_bf16x2_to_f32x2(hp)
                    vals[2 * i] = h0
                    vals[2 * i + 1] = h1
                    ss = ss + h0 * h0 + h1 * h1
                st_global_v4_u32(Int64(residual.toint()) + row_bf16, h_out[0], h_out[1], h_out[2], h_out[3])
            else:
                for i in cutlass.range_constexpr(4):
                    h0, h1 = _unpack_bf16x2_to_f32x2(r_pairs[i])
                    vals[2 * i] = h0
                    vals[2 * i + 1] = h1
                    ss = ss + h0 * h0 + h1 * h1

            for off in (16, 8, 4, 2, 1):
                ss = ss + _shfl_xor_f32(ss, Int32(off))
            if lane == Int32(0):
                warp_buf[warp] = ss
            cute.arch.sync_threads()

            tot_ss = warp_buf[0] + warp_buf[1] + warp_buf[2] + warp_buf[3]
            inv_rms = cute.math.rsqrt(tot_ss * Float32(1.0 / 1024.0) + Float32(self.eps))

            w0, w1, w2, w3 = ld_global_nc_v4_u32(Int64(weight.toint()) + Int64(tid * 16))
            w_pairs = (w0, w1, w2, w3)
            q_vals = cute.make_rmem_tensor((8,), Float32)
            y_out = cute.make_rmem_tensor((4,), Uint32)
            for i in cutlass.range_constexpr(4):
                g0, g1 = _unpack_bf16x2_to_f32x2(w_pairs[i])
                yp = _pack_f32x2_to_bf16x2_exact(
                    vals[2 * i] * inv_rms * (Float32(1.0) + g0),
                    vals[2 * i + 1] * inv_rms * (Float32(1.0) + g1),
                )
                y_out[i] = yp
                q_vals[2 * i], q_vals[2 * i + 1] = _unpack_bf16x2_to_f32x2(yp)
            if cutlass.const_expr(self.emit_bf16):
                st_global_v4_u32(Int64(bf16_out.toint()) + row_bf16, y_out[0], y_out[1], y_out[2], y_out[3])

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

            p_lo = cvt_f32x4_to_e4m3x4(
                q_vals[0] * inv_s, q_vals[1] * inv_s, q_vals[2] * inv_s, q_vals[3] * inv_s
            )
            p_hi = cvt_f32x4_to_e4m3x4(
                q_vals[4] * inv_s, q_vals[5] * inv_s, q_vals[6] * inv_s, q_vals[7] * inv_s
            )
            packed64 = (Uint64(p_hi) << Uint64(32)) | Uint64(p_lo)
            st_global_u64(Int64(q_out.toint()) + Int64(row) * Int64(1024) + Int64(tid * 8), packed64)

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
                st_global_u32(Int64(scale_rows.toint()) + Int64(row) * Int64(32) + Int64(tile_k * 4), packed4)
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


def _get_residual_rmsnorm_mxfp8_1024(device: torch.device, add_residual: bool, emit_bf16: bool, eps: float):
    key = (
        "ovis3_res_rmsnorm_mxfp8_1024",
        torch.cuda.get_device_capability(device),
        bool(add_residual),
        bool(emit_bf16),
        float(eps),
    )
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _ResidualRMSNormMXFP8_1024(add_residual, emit_bf16, eps),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(BFloat16, 16),
                    Int32(1),
                    Int32(128),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("ovis3.res_rmsnorm_mxfp8_1024", 2, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op(
    "flare_ovis3::residual_rmsnorm_mxfp8_1024",
    mutates_args=("residual", "q_out", "scale_rows", "scale_mma", "bf16_out"),
)
def _op_residual_rmsnorm_mxfp8_1024(
    residual: torch.Tensor,
    update: torch.Tensor | None,
    weight: torch.Tensor,
    q_out: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    bf16_out: torch.Tensor | None,
    eps: float,
) -> None:
    add_res = update is not None
    emit_bf16 = bf16_out is not None
    compiled = _get_residual_rmsnorm_mxfp8_1024(residual.device, add_res, emit_bf16, eps)
    num_rows = int(residual.shape[0])
    padded_rows = ((num_rows + 127) // 128) * 128
    upd_t = update if add_res else residual
    bf_t = bf16_out if emit_bf16 else residual
    with torch.cuda.device(residual.device):
        run_compiled(
            compiled,
            (
                _ptr(residual, BFloat16, 16),
                _ptr(upd_t, BFloat16, 16),
                _ptr(weight, BFloat16, 16),
                _ptr(q_out, Uint8, 16),
                _ptr(scale_rows, Uint8, 16),
                _ptr(scale_mma, Uint8, 16),
                _ptr(bf_t, BFloat16, 16),
                Int32(num_rows),
                Int32(padded_rows),
                current_cuda_stream(),
            ),
        )


@_op_residual_rmsnorm_mxfp8_1024.register_fake
def _fake_residual_rmsnorm_mxfp8_1024(residual, update, weight, q_out, scale_rows, scale_mma, bf16_out, eps) -> None:
    pass


def cute_residual_rmsnorm_mxfp8_1024(
    residual: torch.Tensor,
    update: torch.Tensor | None,
    weight: torch.Tensor,
    q_out: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    *,
    bf16_out: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> None:
    _op_residual_rmsnorm_mxfp8_1024(residual, update, weight, q_out, scale_rows, scale_mma, bf16_out, float(eps))


# ---------------------------------------------------------------------------
# 6. SINGLE-LAUNCH Fused GDN Decode (Conv1D+SiLU+L2Norm+FP32 State+GatedRMSNorm)
#    Supports ANY batch B=1..128 for 16K/16V heads (D=128, conv_k=4, 6144ch)!
# ---------------------------------------------------------------------------
class _GDNDecodeFused16H:
    """1 CTA = 1 (seq, head) pair; grid = (B * 16, 1, 1), block = (256, 1, 1).

    Reads directly from packed `qkvz [B, 8192]` and `ba [B, 32]`:
      - qkvz[:, 0:2048]    = Q (16 x 128)
      - qkvz[:, 2048:4096] = K (16 x 128)
      - qkvz[:, 4096:6144] = V (16 x 128)
      - qkvz[:, 6144:8192] = Z (16 x 128)
      - ba[:, 0:16]        = b (beta gate)
      - ba[:, 16:32]       = a (decay gate)
    In-place updates `conv_state [slots, 6144, 3]` BF16 and `rec_state [slots, 16, 128, 128]` FP32
    using exact pool row strides, and writes `[B, 2048]` BF16 gated output!
    """

    @cute.jit
    def __call__(
        self,
        qkvz: cute.Pointer,
        ba: cute.Pointer,
        conv_w: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        norm_w: cute.Pointer,
        conv_state: cute.Pointer,
        rec_state: cute.Pointer,
        query_start_loc: cute.Pointer,
        state_rows: cute.Pointer,
        is_fresh: cute.Pointer,
        num_seqs: cute.Pointer,
        num_tokens: cute.Pointer,
        gated_out: cute.Pointer,
        conv_slot_stride: Int64,
        rec_slot_stride: Int64,
        batch_cap: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            qkvz,
            ba,
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            conv_state,
            rec_state,
            query_start_loc,
            state_rows,
            is_fresh,
            num_seqs,
            num_tokens,
            gated_out,
            conv_slot_stride,
            rec_slot_stride,
            batch_cap,
        ).launch(grid=(batch_cap * Int32(16), 1, 1), block=(256, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        qkvz: cute.Pointer,
        ba: cute.Pointer,
        conv_w: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        norm_w: cute.Pointer,
        conv_state: cute.Pointer,
        rec_state: cute.Pointer,
        query_start_loc: cute.Pointer,
        state_rows: cute.Pointer,
        is_fresh: cute.Pointer,
        num_seqs: cute.Pointer,
        num_tokens: cute.Pointer,
        gated_out: cute.Pointer,
        conv_slot_stride: Int64,
        rec_slot_stride: Int64,
        batch_cap: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        smem = cutlass.utils.SmemAllocator()
        q_s = smem.allocate_tensor(Float32, cute.make_layout((128,)), byte_alignment=16)
        k_s = smem.allocate_tensor(Float32, cute.make_layout((128,)), byte_alignment=16)
        v_s = smem.allocate_tensor(Float32, cute.make_layout((128,)), byte_alignment=16)
        o_s = smem.allocate_tensor(Float32, cute.make_layout((128,)), byte_alignment=16)
        p_s = smem.allocate_tensor(Float32, cute.make_layout((2,)), byte_alignment=16)

        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        seq = bid >> Int32(4)
        head = bid & Int32(15)

        live_seqs = _ld_global_nc_i32(Int64(num_seqs.toint()))
        live_tokens = _ld_global_nc_i32(Int64(num_tokens.toint()))
        tok_start = _ld_global_nc_i32(Int64(query_start_loc.toint()) + Int64(seq * 4))
        tok_end = _ld_global_nc_i32(Int64(query_start_loc.toint()) + Int64((seq + Int32(1)) * 4))
        slot = _ld_global_nc_i64(Int64(state_rows.toint()) + Int64(seq * 8))
        fresh = _ld_global_nc_u8_i32(Int64(is_fresh.toint()) + Int64(seq))

        has_tok = (seq < live_seqs) & (tok_end > tok_start)
        active = has_tok & (slot > Int64(0))
        if has_tok and not active:
            if tid < Int32(32):
                z_dst = Int64(gated_out.toint()) + (Int64(tok_start) * Int64(2048) + Int64(head * 128) + Int64(tid * 4)) * Int64(2)
                st_global_v2_u32(z_dst, Uint32(0), Uint32(0))
        if active:
            tok = tok_start
            qkvz_row = Int64(qkvz.toint()) + Int64(tok) * Int64(8192 * 2)
            cs_slot_base = Int64(conv_state.toint()) + slot * conv_slot_stride * Int64(2)
            cw_base = Int64(conv_w.toint())

            # Depthwise ShortConv1D(k=4) + SiLU + conv_state shift for Q[128], K[128], V[128]
            # 384 channels -> 256 threads handle ch_local = tid (0..255) and tid+256 (256..383).
            for part in cutlass.range_constexpr(2):
                idx = tid + Int32(part * 256)
                if idx < Int32(384):
                    seg = idx >> Int32(7)  # 0=Q, 1=K, 2=V
                    d = idx & Int32(127)
                    ch = seg * Int32(2048) + head * Int32(128) + d
                    x_val = _ld_global_u16_to_f32(qkvz_row + Int64(ch * 2))
                    cs_addr = cs_slot_base + Int64(ch * 3 * 2)
                    s0 = Float32(0.0)
                    s1 = Float32(0.0)
                    s2 = Float32(0.0)
                    if fresh == Int32(0):
                        s0 = _ld_global_u16_to_f32(cs_addr)
                        s1 = _ld_global_u16_to_f32(cs_addr + Int64(2))
                        s2 = _ld_global_u16_to_f32(cs_addr + Int64(4))
                    w_lo, w_hi = ld_global_nc_v2_u32(cw_base + Int64(ch * 4 * 2))
                    w0, w1 = _unpack_bf16x2_to_f32x2(w_lo)
                    w2, w3 = _unpack_bf16x2_to_f32x2(w_hi)

                    acc = s0 * w0 + s1 * w1 + s2 * w2 + x_val * w3
                    # round_before_silu=True matching b12x short_conv & HF causal_conv1d_update
                    conv_r = Float32(BFloat16(acc))
                    sig = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-conv_r, fastmath=False))
                    act = Float32(BFloat16(conv_r * sig))

                    # Shift conv_state in place: [s1, s2, x_val]
                    st_global_u16(cs_addr, _f32_to_bf16_u16(s1))
                    st_global_u16(cs_addr + Int64(2), _f32_to_bf16_u16(s2))
                    st_global_u16(cs_addr + Int64(4), _f32_to_bf16_u16(x_val))

                    if seg == Int32(0):
                        q_s[d] = act
                    elif seg == Int32(1):
                        k_s[d] = act
                    else:
                        v_s[d] = act
            cute.arch.sync_threads()

            # Q/K L2-norm + GDN scalar decay/beta in warps 0, 1, 2
            lane = tid & Int32(31)
            if tid < Int32(32):
                qs = Float32(0.0)
                for j in cutlass.range_constexpr(4):
                    c = lane + Int32(j * 32)
                    qv = Float32(q_s[c])
                    qs = qs + qv * qv
                for off in (16, 8, 4, 2, 1):
                    qs = qs + _shfl_xor_f32(qs, Int32(off))
                q_scale = cute.math.rsqrt(qs + Float32(1e-6), fastmath=False) * Float32(_GDN_SCALE)
                for j in cutlass.range_constexpr(4):
                    c = lane + Int32(j * 32)
                    q_s[c] = Float32(q_s[c]) * q_scale
            elif tid < Int32(64):
                ks = Float32(0.0)
                for j in cutlass.range_constexpr(4):
                    c = lane + Int32(j * 32)
                    kv = Float32(k_s[c])
                    ks = ks + kv * kv
                for off in (16, 8, 4, 2, 1):
                    ks = ks + _shfl_xor_f32(ks, Int32(off))
                k_scale = cute.math.rsqrt(ks + Float32(1e-6), fastmath=False)
                for j in cutlass.range_constexpr(4):
                    c = lane + Int32(j * 32)
                    k_s[c] = Float32(k_s[c]) * k_scale
            elif tid == Int32(64):
                ba_row = Int64(ba.toint()) + Int64(tok) * Int64(32 * 2)
                b_val = _ld_global_u16_to_f32(ba_row + Int64(head * 2))
                a_val = _ld_global_u16_to_f32(ba_row + Int64((16 + head) * 2))
                a_log_v = ld_global_nc_f32(Int64(a_log.toint()) + Int64(head * 4))
                dt_v = ld_global_nc_f32(Int64(dt_bias.toint()) + Int64(head * 4))
                sp_in = a_val + dt_v
                sp = sp_in
                if sp_in <= Float32(20.0):
                    sp = cute.math.log1p(cute.math.exp(sp_in, fastmath=False), fastmath=False)
                decay = cute.math.exp(-cute.math.exp(a_log_v, fastmath=False) * sp, fastmath=False)
                beta = Float32(BFloat16(cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-b_val, fastmath=False))))
                p_s[0] = decay
                p_s[1] = beta
            cute.arch.sync_threads()

            # FP32 GatedDeltaNet state update across all 128 V-rows x 128 K-cols
            # 256 threads = 32 V-rows x 8 K-lanes; 4 passes cover all 128 V-rows with 128-bit coalesced loads/stores!
            decay = Float32(p_s[0])
            beta = Float32(p_s[1])
            row_in_pass = tid >> Int32(3)  # 0..31
            k_lane = tid & Int32(7)        # 0..7
            st_head_base = Int64(rec_state.toint()) + (slot * rec_slot_stride + Int64(head) * Int64(128 * 128)) * Int64(4)

            for vp in cutlass.range_constexpr(4):
                v_row = Int32(vp * 32) + row_in_pass
                v_val = Float32(v_s[v_row])
                st_row_ptr = st_head_base + Int64(v_row) * Int64(128 * 4)

                state_r = cute.make_rmem_tensor((16,), Float32)
                dot = Float32(0.0)
                for chunk in cutlass.range_constexpr(4):
                    col0 = Int32(chunk * 32) + k_lane * Int32(4)
                    s0, s1, s2, s3 = ld_global_v4_f32(st_row_ptr + Int64(col0 * 4))
                    s0 = s0 * decay
                    s1 = s1 * decay
                    s2 = s2 * decay
                    s3 = s3 * decay
                    state_r[chunk * 4 + 0] = s0
                    state_r[chunk * 4 + 1] = s1
                    state_r[chunk * 4 + 2] = s2
                    state_r[chunk * 4 + 3] = s3
                    dot = (
                        dot
                        + s0 * Float32(k_s[col0 + Int32(0)])
                        + s1 * Float32(k_s[col0 + Int32(1)])
                        + s2 * Float32(k_s[col0 + Int32(2)])
                        + s3 * Float32(k_s[col0 + Int32(3)])
                    )
                # Reduce across 8 K-lanes (xor 4, 2, 1)
                dot = dot + _shfl_xor_f32(dot, Int32(4))
                dot = dot + _shfl_xor_f32(dot, Int32(2))
                dot = dot + _shfl_xor_f32(dot, Int32(1))
                delta = (v_val - dot) * beta

                out_acc = Float32(0.0)
                for chunk in cutlass.range_constexpr(4):
                    col0 = Int32(chunk * 32) + k_lane * Int32(4)
                    ns0 = state_r[chunk * 4 + 0] + delta * Float32(k_s[col0 + Int32(0)])
                    ns1 = state_r[chunk * 4 + 1] + delta * Float32(k_s[col0 + Int32(1)])
                    ns2 = state_r[chunk * 4 + 2] + delta * Float32(k_s[col0 + Int32(2)])
                    ns3 = state_r[chunk * 4 + 3] + delta * Float32(k_s[col0 + Int32(3)])
                    st_global_v4_f32(st_row_ptr + Int64(col0 * 4), ns0, ns1, ns2, ns3)
                    out_acc = (
                        out_acc
                        + ns0 * Float32(q_s[col0 + Int32(0)])
                        + ns1 * Float32(q_s[col0 + Int32(1)])
                        + ns2 * Float32(q_s[col0 + Int32(2)])
                        + ns3 * Float32(q_s[col0 + Int32(3)])
                    )
                out_acc = out_acc + _shfl_xor_f32(out_acc, Int32(4))
                out_acc = out_acc + _shfl_xor_f32(out_acc, Int32(2))
                out_acc = out_acc + _shfl_xor_f32(out_acc, Int32(1))
                if k_lane == Int32(0):
                    o_s[v_row] = Float32(BFloat16(out_acc))
            cute.arch.sync_threads()

            # In-SMEM Qwen3_5RMSNormGated(o_s, z, norm_w, eps=1e-6, silu) in Warp 0
            if tid < Int32(32):
                col0 = tid * Int32(4)
                ov0 = Float32(o_s[col0 + Int32(0)])
                ov1 = Float32(o_s[col0 + Int32(1)])
                ov2 = Float32(o_s[col0 + Int32(2)])
                ov3 = Float32(o_s[col0 + Int32(3)])
                ss = ov0 * ov0 + ov1 * ov1 + ov2 * ov2 + ov3 * ov3
                for off in (16, 8, 4, 2, 1):
                    ss = ss + _shfl_xor_f32(ss, Int32(off))
                inv_rms = cute.math.rsqrt(ss * Float32(1.0 / 128.0) + Float32(1e-6), fastmath=False)

                nw_lo, nw_hi = ld_global_nc_v2_u32(Int64(norm_w.toint()) + Int64(col0 * 2))
                nw0, nw1 = _unpack_bf16x2_to_f32x2(nw_lo)
                nw2, nw3 = _unpack_bf16x2_to_f32x2(nw_hi)

                z_addr = qkvz_row + Int64((6144 + head * 128 + col0) * 2)
                zl, zh = ld_global_v2_u32(z_addr)
                z0, z1 = _unpack_bf16x2_to_f32x2(zl)
                z2, z3 = _unpack_bf16x2_to_f32x2(zh)

                # Match HF Qwen3_5RMSNormGated: bf16(bf16(o * inv_rms) * w) * silu(z_f32) -> bf16
                y0 = Float32(BFloat16(BFloat16(ov0 * inv_rms) * BFloat16(nw0))) * (
                    z0 * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-z0, fastmath=False))
                )
                y1 = Float32(BFloat16(BFloat16(ov1 * inv_rms) * BFloat16(nw1))) * (
                    z1 * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-z1, fastmath=False))
                )
                y2 = Float32(BFloat16(BFloat16(ov2 * inv_rms) * BFloat16(nw2))) * (
                    z2 * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-z2, fastmath=False))
                )
                y3 = Float32(BFloat16(BFloat16(ov3 * inv_rms) * BFloat16(nw3))) * (
                    z3 * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-z3, fastmath=False))
                )
                out_addr = Int64(gated_out.toint()) + (Int64(tok) * Int64(2048) + Int64(head * 128 + col0)) * Int64(2)
                st_global_v2_u32(
                    out_addr,
                    _pack_f32x2_to_bf16x2_exact(y0, y1),
                    _pack_f32x2_to_bf16x2_exact(y2, y3),
                )

        # Race-free zeroing of padded tail rows [live_tokens, batch_cap).
        if seq >= live_tokens and seq < batch_cap and tid < Int32(32):
            tail_dst = Int64(gated_out.toint()) + (Int64(seq) * Int64(2048) + Int64(head * 128) + Int64(tid * 4)) * Int64(2)
            st_global_v2_u32(tail_dst, Uint32(0), Uint32(0))

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_gdn_decode_fused(device: torch.device):
    key = ("ovis3_gdn_decode_fused_16h", torch.cuda.get_device_capability(device))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _GDNDecodeFused16H(),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(Int32, 16),
                    _dummy_ptr(Int64, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Int32, 4),
                    _dummy_ptr(Int32, 4),
                    _dummy_ptr(BFloat16, 16),
                    Int64(6144 * 3),
                    Int64(16 * 128 * 128),
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("ovis3.gdn_decode_fused_16h", 2, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op(
    "flare_ovis3::gdn_decode_fused",
    mutates_args=("conv_state", "rec_state", "gated_out"),
)
def _op_gdn_decode_fused(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_w: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    conv_state: torch.Tensor,
    rec_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_rows: torch.Tensor,
    is_fresh: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    gated_out: torch.Tensor,
) -> None:
    compiled = _get_gdn_decode_fused(qkvz.device)
    with torch.cuda.device(qkvz.device):
        run_compiled(
            compiled,
            (
                _ptr(qkvz, BFloat16, 16),
                _ptr(ba, BFloat16, 16),
                _ptr(conv_w, BFloat16, 16),
                _ptr(a_log, Float32, 16),
                _ptr(dt_bias, Float32, 16),
                _ptr(norm_w, BFloat16, 16),
                _ptr(conv_state, BFloat16, 16),
                _ptr(rec_state, Float32, 16),
                _ptr(query_start_loc, Int32, 4),
                _ptr(state_rows, Int64, 8),
                _ptr(is_fresh, Uint8, 1),
                _ptr(num_seqs, Int32, 4),
                _ptr(num_tokens, Int32, 4),
                _ptr(gated_out, BFloat16, 16),
                Int64(conv_state.stride(0)),
                Int64(rec_state.stride(0)),
                Int32(qkvz.shape[0]),
                current_cuda_stream(),
            ),
        )


@_op_gdn_decode_fused.register_fake
def _fake_gdn_decode_fused(
    qkvz, ba, conv_w, a_log, dt_bias, norm_w, conv_state, rec_state, query_start_loc, state_rows, is_fresh, num_seqs, num_tokens, gated_out
) -> None:
    pass


def cute_gdn_decode_fused(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_w: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    conv_state: torch.Tensor,
    rec_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_rows: torch.Tensor,
    is_fresh: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    gated_out: torch.Tensor,
) -> None:
    _op_gdn_decode_fused(
        qkvz, ba, conv_w, a_log, dt_bias, norm_w, conv_state, rec_state,
        query_start_loc, state_rows, is_fresh, num_seqs, num_tokens, gated_out,
    )


# ---------------------------------------------------------------------------
# 7. Zero-SMEM Q/K Zero-Centered RMSNorm(256) + 3-Axis Partial Interleaved mRoPE
#    + Paged BF16/FP8 KV Cache Scatter + Optional FP8 Q Output
# ---------------------------------------------------------------------------
class _QKNormMRoPEKVWrite:
    """1 CTA = 1 token (320 threads = 10 warps: warps 0..7 = 8 Q heads, warps 8..9 = 2 KV heads).

    Each warp covers 1 head of 256 dims -> 8 elements/lane (1 ld_global_v4_u32!).
    Partial rotary dim 64 lives in lanes 0..7: lanes 0..3 hold [0..31], lanes 4..7 hold [32..63].
    `rotate_half` is a single `_shfl_xor_f32(val, 4)` — ZERO SMEM, ZERO CTA barriers!
    """

    def __init__(self, kv_fp8: bool, q_fp8: bool, pos_cols: int, eps: float = 1e-6):
        self.kv_fp8 = bool(kv_fp8)
        self.q_fp8 = bool(q_fp8)
        self.pos_cols = int(pos_cols)  # 1 (decode) or 3 (prefill)
        self.eps = float(eps)

    @cute.jit
    def __call__(
        self,
        qgkv: cute.Pointer,
        q_norm_w: cute.Pointer,
        k_norm_w: cute.Pointer,
        rope_pos: cute.Pointer,
        inv_freq: cute.Pointer,
        slots: cute.Pointer,
        q_out: cute.Pointer,
        k_cache: cute.Pointer,
        v_cache: cute.Pointer,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            qgkv, q_norm_w, k_norm_w, rope_pos, inv_freq, slots, q_out, k_cache, v_cache, num_tokens
        ).launch(grid=(num_tokens, 1, 1), block=(320, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        qgkv: cute.Pointer,
        q_norm_w: cute.Pointer,
        k_norm_w: cute.Pointer,
        rope_pos: cute.Pointer,
        inv_freq: cute.Pointer,
        slots: cute.Pointer,
        q_out: cute.Pointer,
        k_cache: cute.Pointer,
        v_cache: cute.Pointer,
        num_tokens: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        tok, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> Int32(5)  # 0..7 = Q heads, 8..9 = KV heads
        lane = tid & Int32(31)

        qgkv_row = Int64(qgkv.toint()) + Int64(tok) * Int64(5120 * 2)
        slot = _ld_global_nc_i64(Int64(slots.toint()) + Int64(tok * 8))

        # Load 3-axis (or 1-axis broadcast) positions for this token
        pos_base = Int64(rope_pos.toint()) + Int64(tok * self.pos_cols * 8)
        p_t = _ld_global_nc_i64(pos_base)
        p_h = p_t
        p_w = p_t
        if cutlass.const_expr(self.pos_cols == 3):
            p_h = _ld_global_nc_i64(pos_base + Int64(8))
            p_w = _ld_global_nc_i64(pos_base + Int64(16))
        if p_t < Int64(0):
            p_t = Int64(0)
        if p_h < Int64(0):
            p_h = Int64(0)
        if p_w < Int64(0):
            p_w = Int64(0)

        is_q = warp < Int32(8)
        src_addr = Int64(0)
        nw_addr = Int64(0)
        if is_q:
            src_addr = qgkv_row + Int64(warp * 256 * 2) + Int64(lane * 16)
            nw_addr = Int64(q_norm_w.toint()) + Int64(lane * 16)
        else:
            k_head = warp - Int32(8)
            src_addr = qgkv_row + Int64((4096 + k_head * 256) * 2) + Int64(lane * 16)
            nw_addr = Int64(k_norm_w.toint()) + Int64(lane * 16)

        x0, x1, x2, x3 = ld_global_v4_u32(src_addr)
        xp = (x0, x1, x2, x3)
        w0, w1, w2, w3 = ld_global_nc_v4_u32(nw_addr)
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
        inv_rms = cute.math.rsqrt(ss * Float32(1.0 / 256.0) + Float32(self.eps), fastmath=False)

        # Apply zero-centered RMSNorm rounded to BF16 (matches HF Qwen3_5RMSNorm)
        for i in cutlass.range_constexpr(4):
            g0, g1 = _unpack_bf16x2_to_f32x2(wp[i])
            np_pack = _pack_f32x2_to_bf16x2_exact(
                vals[2 * i] * inv_rms * (Float32(1.0) + g0),
                vals[2 * i + 1] * inv_rms * (Float32(1.0) + g1),
            )
            vals[2 * i], vals[2 * i + 1] = _unpack_bf16x2_to_f32x2(np_pack)

        # Partial interleaved 3-axis mRoPE on lanes 0..7 (dims 0..63), zero SMEM via shfl_xor(4)!
        partners = cute.make_rmem_tensor((8,), Float32)
        for i in cutlass.range_constexpr(8):
            partners[i] = _shfl_xor_f32(vals[i], Int32(4))

        if lane < Int32(8):
            pair_base = (lane & Int32(3)) * Int32(8)
            in_first_half = lane < Int32(4)
            inv_base = Int64(inv_freq.toint())
            for i in cutlass.range_constexpr(8):
                pair_idx = pair_base + Int32(i)
                rem = pair_idx % Int32(3)
                pos_sel = p_t
                if rem == Int32(1):
                    pos_sel = p_h
                elif (rem == Int32(2)) & (pair_idx < Int32(30)):
                    pos_sel = p_w
                freq = ld_global_nc_f32(inv_base + Int64(pair_idx * 4))
                ang = Float32(pos_sel) * freq
                c = Float32(BFloat16(cute.math.cos(ang)))
                s = Float32(BFloat16(cute.math.sin(ang)))
                part = -partners[i] if in_first_half else partners[i]
                left = Float32(BFloat16(vals[i] * c))
                right = Float32(BFloat16(part * s))
                vals[i] = Float32(BFloat16(left + right))

        if is_q:
            if cutlass.const_expr(self.q_fp8):
                p_lo = cvt_f32x4_to_e4m3x4(vals[0], vals[1], vals[2], vals[3])
                p_hi = cvt_f32x4_to_e4m3x4(vals[4], vals[5], vals[6], vals[7])
                dst_q = Int64(q_out.toint()) + Int64(tok) * Int64(2048) + Int64(warp * 256 + lane * 8)
                st_global_u64(dst_q, (Uint64(p_hi) << Uint64(32)) | Uint64(p_lo))
            else:
                dst_q = Int64(q_out.toint()) + Int64(tok) * Int64(2048 * 2) + Int64(warp * 256 * 2 + lane * 16)
                st_global_v4_u32(
                    dst_q,
                    _pack_f32x2_to_bf16x2_exact(vals[0], vals[1]),
                    _pack_f32x2_to_bf16x2_exact(vals[2], vals[3]),
                    _pack_f32x2_to_bf16x2_exact(vals[4], vals[5]),
                    _pack_f32x2_to_bf16x2_exact(vals[6], vals[7]),
                )
        elif slot >= Int64(0):
            k_head = warp - Int32(8)
            v_src = qgkv_row + Int64((4608 + k_head * 256) * 2) + Int64(lane * 16)
            v0, v1, v2, v3 = ld_global_v4_u32(v_src)
            if cutlass.const_expr(self.kv_fp8):
                # K -> FP8 E4M3
                k_lo = cvt_f32x4_to_e4m3x4(vals[0], vals[1], vals[2], vals[3])
                k_hi = cvt_f32x4_to_e4m3x4(vals[4], vals[5], vals[6], vals[7])
                kv_off = slot * Int64(2 * 256) + Int64(k_head * 256 + lane * 8)
                st_global_u64(Int64(k_cache.toint()) + kv_off, (Uint64(k_hi) << Uint64(32)) | Uint64(k_lo))
                # V -> FP8 E4M3
                va0, va1 = _unpack_bf16x2_to_f32x2(v0)
                va2, va3 = _unpack_bf16x2_to_f32x2(v1)
                va4, va5 = _unpack_bf16x2_to_f32x2(v2)
                va6, va7 = _unpack_bf16x2_to_f32x2(v3)
                v_lo = cvt_f32x4_to_e4m3x4(va0, va1, va2, va3)
                v_hi = cvt_f32x4_to_e4m3x4(va4, va5, va6, va7)
                st_global_u64(Int64(v_cache.toint()) + kv_off, (Uint64(v_hi) << Uint64(32)) | Uint64(v_lo))
            else:
                kv_off = slot * Int64(2 * 256 * 2) + Int64(k_head * 256 * 2 + lane * 16)
                st_global_v4_u32(
                    Int64(k_cache.toint()) + kv_off,
                    _pack_f32x2_to_bf16x2_exact(vals[0], vals[1]),
                    _pack_f32x2_to_bf16x2_exact(vals[2], vals[3]),
                    _pack_f32x2_to_bf16x2_exact(vals[4], vals[5]),
                    _pack_f32x2_to_bf16x2_exact(vals[6], vals[7]),
                )
                st_global_v4_u32(Int64(v_cache.toint()) + kv_off, v0, v1, v2, v3)

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_qk_norm_mrope_kv(device: torch.device, kv_fp8: bool, q_fp8: bool, pos_cols: int, eps: float):
    key = ("ovis3_qk_norm_mrope_kv", torch.cuda.get_device_capability(device), bool(kv_fp8), bool(q_fp8), int(pos_cols), float(eps))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            q_t = Uint8 if q_fp8 else BFloat16
            kv_t = Uint8 if kv_fp8 else BFloat16
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _QKNormMRoPEKVWrite(kv_fp8, q_fp8, pos_cols, eps),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Int64, 8),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(Int64, 8),
                    _dummy_ptr(q_t, 16),
                    _dummy_ptr(kv_t, 16),
                    _dummy_ptr(kv_t, 16),
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("ovis3.qk_norm_mrope_kv", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_ovis3::qk_norm_mrope_kv_write", mutates_args=("q_out", "k_cache", "v_cache"))
def _op_qk_norm_mrope_kv_write(
    qgkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope_pos: torch.Tensor,
    inv_freq: torch.Tensor,
    slots: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_fp8: bool,
    q_fp8: bool,
    pos_cols: int,
    eps: float,
) -> None:
    compiled = _get_qk_norm_mrope_kv(qgkv.device, kv_fp8, q_fp8, pos_cols, eps)
    q_t = Uint8 if q_fp8 else BFloat16
    kv_t = Uint8 if kv_fp8 else BFloat16
    with torch.cuda.device(qgkv.device):
        run_compiled(
            compiled,
            (
                _ptr(qgkv, BFloat16, 16),
                _ptr(q_norm_w, BFloat16, 16),
                _ptr(k_norm_w, BFloat16, 16),
                _ptr(rope_pos, Int64, 8),
                _ptr(inv_freq, Float32, 16),
                _ptr(slots, Int64, 8),
                _ptr(q_out, q_t, 16),
                _ptr(k_cache, kv_t, 16),
                _ptr(v_cache, kv_t, 16),
                Int32(qgkv.shape[0]),
                current_cuda_stream(),
            ),
        )


@_op_qk_norm_mrope_kv_write.register_fake
def _fake_qk_norm_mrope_kv_write(
    qgkv, q_norm_w, k_norm_w, rope_pos, inv_freq, slots, q_out, k_cache, v_cache, kv_fp8, q_fp8, pos_cols, eps
) -> None:
    pass


def cute_qk_norm_mrope_kv_write(
    qgkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope_pos: torch.Tensor,
    inv_freq: torch.Tensor,
    slots: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> None:
    pos = rope_pos if rope_pos.ndim == 2 else rope_pos[:, None]
    pos_cols = int(pos.shape[1])
    kv_fp8 = k_cache.dtype == torch.float8_e4m3fn
    q_fp8 = q_out.dtype == torch.float8_e4m3fn
    _op_qk_norm_mrope_kv_write(
        qgkv, q_norm_w, k_norm_w, pos.contiguous(), inv_freq, slots, q_out, k_cache, v_cache,
        kv_fp8, q_fp8, pos_cols, float(eps),
    )


# ---------------------------------------------------------------------------
# 8. Fused Attention Output Gate (`attended * sigmoid(qgkv[:, 2048:4096])`)
#    BF16 in-place OR Direct MXFP8 Quantize for `o_proj` (0 BF16 write!)
# ---------------------------------------------------------------------------
class _AttnOutputGate2048:
    """1 CTA = 1 token (256 threads = 8 warps, 8 elems/thread = 2048 = 16 k_tiles)."""

    def __init__(self, emit_mxfp8: bool):
        self.emit_mxfp8 = bool(emit_mxfp8)
        self.k_tiles = 16  # 2048 // 128

    @cute.jit
    def __call__(
        self,
        attended: cute.Pointer,
        qgkv: cute.Pointer,
        out_main: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
        stream: cuda.CUstream,
    ):
        grid_rows = padded_rows if self.emit_mxfp8 else num_rows
        self.kernel(
            attended, qgkv, out_main, scale_rows, scale_mma, num_rows, padded_rows
        ).launch(grid=(grid_rows, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        attended: cute.Pointer,
        qgkv: cute.Pointer,
        out_main: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        tile_k = tid >> Int32(4)  # 0..15
        lane16 = tid & Int32(15)

        row_tile = Int64(row // Int32(128))
        row_in_tile = row % Int32(128)
        lane32 = row_in_tile % Int32(32)
        quarter = row_in_tile // Int32(32)
        mma_base = Int64(scale_mma.toint())

        if row < num_rows:
            a_addr = Int64(attended.toint()) + Int64(row) * Int64(2048 * 2) + Int64(tid * 16)
            g_addr = Int64(qgkv.toint()) + Int64(row) * Int64(5120 * 2) + Int64(2048 * 2) + Int64(tid * 16)
            a0, a1, a2, a3 = ld_global_v4_u32(a_addr)
            g0, g1, g2, g3 = ld_global_v4_u32(g_addr)
            ap = (a0, a1, a2, a3)
            gp = (g0, g1, g2, g3)

            if cutlass.const_expr(self.emit_mxfp8):
                q_vals = cute.make_rmem_tensor((8,), Float32)
                for i in cutlass.range_constexpr(4):
                    x0, x1 = _unpack_bf16x2_to_f32x2(ap[i])
                    gv0, gv1 = _unpack_bf16x2_to_f32x2(gp[i])
                    s0 = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv0, fastmath=False))
                    s1 = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv1, fastmath=False))
                    yp = _pack_f32x2_to_bf16x2_exact(x0 * s0, x1 * s1)
                    q_vals[2 * i], q_vals[2 * i + 1] = _unpack_bf16x2_to_f32x2(yp)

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

                p_lo = cvt_f32x4_to_e4m3x4(
                    q_vals[0] * inv_s, q_vals[1] * inv_s, q_vals[2] * inv_s, q_vals[3] * inv_s
                )
                p_hi = cvt_f32x4_to_e4m3x4(
                    q_vals[4] * inv_s, q_vals[5] * inv_s, q_vals[6] * inv_s, q_vals[7] * inv_s
                )
                st_global_u64(
                    Int64(out_main.toint()) + Int64(row) * Int64(2048) + Int64(tid * 8),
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
                    st_global_u32(Int64(scale_rows.toint()) + Int64(row) * Int64(64) + Int64(tile_k * 4), packed4)
            else:
                out_p = cute.make_rmem_tensor((4,), Uint32)
                for i in cutlass.range_constexpr(4):
                    x0, x1 = _unpack_bf16x2_to_f32x2(ap[i])
                    gv0, gv1 = _unpack_bf16x2_to_f32x2(gp[i])
                    s0 = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv0, fastmath=False))
                    s1 = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv1, fastmath=False))
                    out_p[i] = _pack_f32x2_to_bf16x2_exact(x0 * s0, x1 * s1)
                st_global_v4_u32(
                    Int64(out_main.toint()) + Int64(row) * Int64(2048 * 2) + Int64(tid * 16),
                    out_p[0], out_p[1], out_p[2], out_p[3],
                )
        elif cutlass.const_expr(self.emit_mxfp8):
            if tid < Int32(16):
                sf_off = (
                    row_tile * Int64(self.k_tiles * 512)
                    + Int64(tid) * Int64(512)
                    + Int64(lane32 * Int32(16) + quarter * Int32(4))
                )
                st_global_u32(mma_base + sf_off, Uint32(_UE8M0_ONE_X4))

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_attn_output_gate(device: torch.device, emit_mxfp8: bool):
    key = ("ovis3_attn_output_gate_2048", torch.cuda.get_device_capability(device), bool(emit_mxfp8))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            out_t = Uint8 if emit_mxfp8 else BFloat16
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _AttnOutputGate2048(emit_mxfp8),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(out_t, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 16),
                    Int32(1),
                    Int32(128),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("ovis3.attn_output_gate", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_ovis3::attn_output_gate", mutates_args=("attended",))
def _op_attn_output_gate(attended: torch.Tensor, qgkv: torch.Tensor) -> None:
    compiled = _get_attn_output_gate(attended.device, False)
    with torch.cuda.device(attended.device):
        run_compiled(
            compiled,
            (
                _ptr(attended, BFloat16, 16),
                _ptr(qgkv, BFloat16, 16),
                _ptr(attended, BFloat16, 16),
                _dummy_ptr(Uint8, 16),
                _dummy_ptr(Uint8, 16),
                Int32(attended.shape[0]),
                Int32(attended.shape[0]),
                current_cuda_stream(),
            ),
        )


@_op_attn_output_gate.register_fake
def _fake_attn_output_gate(attended, qgkv) -> None:
    pass


def cute_attn_output_gate(attended: torch.Tensor, qgkv: torch.Tensor) -> None:
    _op_attn_output_gate(attended, qgkv)


@torch.library.custom_op(
    "flare_ovis3::attn_output_gate_mxfp8",
    mutates_args=("q_out", "scale_rows", "scale_mma"),
)
def _op_attn_output_gate_mxfp8(
    attended: torch.Tensor,
    qgkv: torch.Tensor,
    q_out: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
) -> None:
    compiled = _get_attn_output_gate(attended.device, True)
    num_rows = int(attended.shape[0])
    padded_rows = ((num_rows + 127) // 128) * 128
    with torch.cuda.device(attended.device):
        run_compiled(
            compiled,
            (
                _ptr(attended, BFloat16, 16),
                _ptr(qgkv, BFloat16, 16),
                _ptr(q_out, Uint8, 16),
                _ptr(scale_rows, Uint8, 16),
                _ptr(scale_mma, Uint8, 16),
                Int32(num_rows),
                Int32(padded_rows),
                current_cuda_stream(),
            ),
        )


@_op_attn_output_gate_mxfp8.register_fake
def _fake_attn_output_gate_mxfp8(attended, qgkv, q_out, scale_rows, scale_mma) -> None:
    pass


def cute_attn_output_gate_mxfp8(
    attended: torch.Tensor,
    qgkv: torch.Tensor,
    q_out: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
) -> None:
    _op_attn_output_gate_mxfp8(attended, qgkv, q_out, scale_rows, scale_mma)


# ---------------------------------------------------------------------------
# Eager precompilation before CUDA graph capture / session freeze
# ---------------------------------------------------------------------------
def precompile_all(
    device: torch.device,
    *,
    include_vision: bool = True,
    include_mxfp8: bool = True,
    include_fp8_vit: bool = False,
    kv_fp8: bool = False,
    eps: float = 1e-6,
) -> None:
    """Compile all OvisOCR3 CuTe-DSL kernels eagerly before CUDA graph capture."""
    rms_eps = float(eps)
    _get_gdn_decode_fused(device)
    for pos_cols in (1, 3):
        _get_qk_norm_mrope_kv(device, kv_fp8, False, pos_cols, rms_eps)
        if kv_fp8:
            _get_qk_norm_mrope_kv(device, True, True, pos_cols, rms_eps)
    _get_attn_output_gate(device, False)
    if include_mxfp8:
        _get_residual_rmsnorm_mxfp8_1024(device, False, False, rms_eps)
        _get_residual_rmsnorm_mxfp8_1024(device, True, False, rms_eps)
        _get_residual_rmsnorm_mxfp8_1024(device, False, True, rms_eps)
        _get_residual_rmsnorm_mxfp8_1024(device, True, True, rms_eps)
        _get_attn_output_gate(device, True)
    if include_vision:
        _get_vision_pos_rope(device)
        _get_vision_res_ln(device, False, False, 1e-6)
        _get_vision_res_ln(device, True, False, 1e-6)
        _get_vision_qkv_rope(device, False)
        if include_mxfp8:
            _get_vision_res_ln(device, False, True, 1e-6)
            _get_vision_res_ln(device, True, True, 1e-6)
            _get_vision_gelu_mxfp8(device)
        if include_fp8_vit:
            validate_fp8_vision_attn_support(device)
            _get_vision_qkv_rope(device, True)
            from flashinfer.cute_dsl.attention.fmha.sm120 import compile_sm120_fmha_fp8_ragged_kernel

            compile_sm120_fmha_fp8_ragged_kernel(
                in_dtype=torch.float8_e4m3fn,
                out_dtype=torch.bfloat16,
                num_qo_heads=12,
                num_kv_heads=12,
                head_dim=64,
                is_causal=False,
                kv_tile=128,
                q_tile=128,
                device=device,
                with_lse=False,
                balanced_scheduler=False,
                enable_skip_softmax=False,
            )
