# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native SM120 CuTe-DSL fused kernels for PaddleOCR-VL (PDL, 128-bit vector loads, and FP8 PTX)."""

from __future__ import annotations

import inspect
import threading
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint16, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32_to_e4m3,
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_nc_f32,
    ld_global_nc_u32,
    ld_global_nc_v4_u32,
    ld_global_u32,
    ld_global_v2_u32,
    ld_global_v4_u32,
    st_global_u16,
    st_global_u32,
    st_global_u64,
    st_global_v2_u32,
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


# ---------------------------------------------------------------------------
# 1. Batched Vision 27x27 Bilinear PosEmbed Add (per-patch [r, c, grid_h, grid_w])
# ---------------------------------------------------------------------------
class _PaddleVisionPosAddBatched1152:
    """1 CTA = 1 patch (block=160, active tid < 144 -> 144 * 8 = 1152 BF16).

    Reads per-patch `(r, c, grid_h, grid_w)` from `patch_rc_hw[row, 4]` int32,
    supporting arbitrary multi-image batched Vision graphs with distinct aspect ratios.
    """

    @cute.jit
    def __call__(
        self,
        hidden: cute.Pointer,
        pos_embed: cute.Pointer,
        patch_rc_hw: cute.Pointer,
        num_patches_ptr: cute.Pointer,
        cap: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(hidden, pos_embed, patch_rc_hw, num_patches_ptr, cap).launch(
            grid=(cap, 1, 1), block=(160, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        hidden: cute.Pointer,
        pos_embed: cute.Pointer,
        patch_rc_hw: cute.Pointer,
        num_patches_ptr: cute.Pointer,
        cap: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        n_live = _ld_global_nc_i32(Int64(num_patches_ptr.toint()))

        if (row < n_live) and (tid < Int32(144)):
            r_u, c_u, gh_u, gw_u = ld_global_nc_v4_u32(Int64(patch_rc_hw.toint()) + Int64(row) * Int64(16))
            r = Float32(Int32(r_u))
            c = Float32(Int32(c_u))
            grid_h = Float32(Int32(gh_u))
            grid_w = Float32(Int32(gw_u))

            src_h = (r + Float32(0.5)) * (Float32(27.0) / grid_h) - Float32(0.5)
            src_w = (c + Float32(0.5)) * (Float32(27.0) / grid_w) - Float32(0.5)
            if src_h < Float32(0.0):
                src_h = Float32(0.0)
            if src_h > Float32(26.0):
                src_h = Float32(26.0)
            if src_w < Float32(0.0):
                src_w = Float32(0.0)
            if src_w > Float32(26.0):
                src_w = Float32(26.0)

            h0 = Int32(src_h)
            w0 = Int32(src_w)
            if h0 > Int32(26):
                h0 = Int32(26)
            if w0 > Int32(26):
                w0 = Int32(26)
            h1 = h0 + Int32(1)
            if h1 > Int32(26):
                h1 = Int32(26)
            w1 = w0 + Int32(1)
            if w1 > Int32(26):
                w1 = Int32(26)

            dh = src_h - Float32(h0)
            dw = src_w - Float32(w0)
            wh0 = Float32(1.0) - dh
            ww0 = Float32(1.0) - dw

            w00 = wh0 * ww0
            w01 = wh0 * dw
            w10 = dh * ww0
            w11 = dh * dw

            i00 = Int64(h0 * Int32(27) + w0)
            i01 = Int64(h0 * Int32(27) + w1)
            i10 = Int64(h1 * Int32(27) + w0)
            i11 = Int64(h1 * Int32(27) + w1)

            pe_base = Int64(pos_embed.toint())
            col_bytes = Int64(tid * 16)
            row_stride = Int64(1152 * 2)

            acc = cute.make_rmem_tensor((8,), Float32)
            for k in cutlass.range_constexpr(8):
                acc[k] = Float32(0.0)

            idxs = (i00, i01, i10, i11)
            ws = (w00, w01, w10, w11)
            for corner in cutlass.range_constexpr(4):
                p0, p1, p2, p3 = ld_global_nc_v4_u32(pe_base + idxs[corner] * row_stride + col_bytes)
                pp = (p0, p1, p2, p3)
                pw = ws[corner]
                for k in cutlass.range_constexpr(4):
                    v0, v1 = _unpack_bf16x2_to_f32x2(pp[k])
                    acc[2 * k] = acc[2 * k] + v0 * pw
                    acc[2 * k + 1] = acc[2 * k + 1] + v1 * pw

            h_addr = Int64(hidden.toint()) + Int64(row) * row_stride + col_bytes
            h0_u, h1_u, h2_u, h3_u = ld_global_v4_u32(h_addr)
            hp = (h0_u, h1_u, h2_u, h3_u)
            out_p = cute.make_rmem_tensor((4,), Uint32)
            for k in cutlass.range_constexpr(4):
                a0, a1 = _unpack_bf16x2_to_f32x2(hp[k])
                pe_bf16 = _pack_f32x2_to_bf16x2_exact(acc[2 * k], acc[2 * k + 1])
                b0, b1 = _unpack_bf16x2_to_f32x2(pe_bf16)
                out_p[k] = _pack_f32x2_to_bf16x2_exact(a0 + b0, a1 + b1)
            st_global_v4_u32(h_addr, out_p[0], out_p[1], out_p[2], out_p[3])

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_vision_pos_add_batched(device: torch.device):
    key = ("paddle_vision_pos_add_batched_1152_v1", torch.cuda.get_device_capability(device))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _PaddleVisionPosAddBatched1152(),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Int32, 16),
                    _dummy_ptr(Int32, 4),
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("paddle.vision_pos_add_batched_1152", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_paddle::vision_pos_add_batched_1152", mutates_args=("hidden",))
def _op_vision_pos_add_batched(
    hidden: torch.Tensor,
    pos_embed: torch.Tensor,
    patch_rc_hw: torch.Tensor,
    num_patches: torch.Tensor,
) -> None:
    compiled = _get_vision_pos_add_batched(hidden.device)
    with torch.cuda.device(hidden.device):
        run_compiled(
            compiled,
            (
                _ptr(hidden, BFloat16, 16),
                _ptr(pos_embed, BFloat16, 16),
                _ptr(patch_rc_hw, Int32, 16),
                _ptr(num_patches, Int32, 4),
                Int32(hidden.shape[0]),
                current_cuda_stream(),
            ),
        )


@_op_vision_pos_add_batched.register_fake
def _fake_vision_pos_add_batched(hidden, pos_embed, patch_rc_hw, num_patches) -> None:
    pass


def cute_paddle_vision_pos_add_batched_1152(
    hidden: torch.Tensor,
    pos_embed: torch.Tensor,
    patch_rc_hw: torch.Tensor,
    num_patches: torch.Tensor,
) -> None:
    _op_vision_pos_add_batched(hidden, pos_embed, patch_rc_hw, num_patches)


# ---------------------------------------------------------------------------
# 2c. GPU Antialiased Bicubic + Normalize + 2x2 Merge-Block Patchify + 2D RoPE
# ---------------------------------------------------------------------------
@triton.jit
def _paddle_gpu_bicubic_patchify_kernel(
    raw_rgb_ptr,
    img_meta_ptr,
    cu_seqlens_ptr,
    num_images_ptr,
    num_patches_ptr,
    inv_freq_ptr,
    out_588_ptr,
    cos_out_ptr,
    sin_out_ptr,
    patch_rc_hw_ptr,
    MEAN_R: tl.constexpr,
    MEAN_G: tl.constexpr,
    MEAN_B: tl.constexpr,
    INV_STD_R: tl.constexpr,
    INV_STD_G: tl.constexpr,
    INV_STD_B: tl.constexpr,
    MAX_BATCH: tl.constexpr,
):
    pid = tl.program_id(0)
    n_patches = tl.load(num_patches_ptr)
    n_imgs = tl.load(num_images_ptr)

    px_idx = tl.arange(0, 256)
    valid_px = px_idx < 196
    rope_idx = tl.arange(0, 64)
    valid_rope = rope_idx < 36
    meta_idx = tl.arange(0, 4)

    if (pid >= n_patches) | (n_imgs <= 0):
        zeros_bf16 = tl.zeros((256,), dtype=tl.bfloat16)
        base_out = pid.to(tl.int64) * 588
        tl.store(out_588_ptr + base_out + px_idx, zeros_bf16, mask=valid_px)
        tl.store(out_588_ptr + base_out + 196 + px_idx, zeros_bf16, mask=valid_px)
        tl.store(out_588_ptr + base_out + 392 + px_idx, zeros_bf16, mask=valid_px)
        tl.store(cos_out_ptr + pid.to(tl.int64) * 36 + rope_idx, tl.full((64,), 1.0, tl.float32), mask=valid_rope)
        tl.store(sin_out_ptr + pid.to(tl.int64) * 36 + rope_idx, tl.zeros((64,), dtype=tl.float32), mask=valid_rope)
        tl.store(patch_rc_hw_ptr + pid.to(tl.int64) * 4 + meta_idx, tl.zeros((4,), dtype=tl.int32))
        return

    # Branchless image index lookup over cu_seqlens[1..=MAX_BATCH].
    img_idx = tl.full((), 0, tl.int32)
    for k in range(MAX_BATCH):
        end_k = tl.load(cu_seqlens_ptr + k + 1)
        img_idx += tl.where((k < n_imgs) & (pid >= end_k), 1, 0)

    m_base = img_idx * 10
    rgb_off = tl.load(img_meta_ptr + m_base + 0)
    src_h = tl.load(img_meta_ptr + m_base + 1)
    src_w = tl.load(img_meta_ptr + m_base + 2)
    grid_h = tl.load(img_meta_ptr + m_base + 3)
    grid_w = tl.load(img_meta_ptr + m_base + 4)
    patch_off = tl.load(img_meta_ptr + m_base + 5)

    # 2x2 merge-block order: block_idx = local_p // 4, in_block = local_p % 4.
    local_p = pid - patch_off
    block_idx = local_p // 4
    in_block = local_p - block_idx * 4
    half_w = grid_w // 2
    b_h = block_idx // half_w
    b_w = block_idx - b_h * half_w
    patch_r = b_h * 2 + (in_block // 2)
    patch_c = b_w * 2 + (in_block % 2)

    dst_h = grid_h * 14
    dst_w = grid_w * 14
    py = px_idx // 14
    px = px_idx - py * 14
    dst_y = patch_r * 14 + py
    dst_x = patch_c * 14 + px

    if (src_h == dst_h) & (src_w == dst_w):
        p_off = rgb_off.to(tl.int64) + (dst_y.to(tl.int64) * src_w.to(tl.int64) + dst_x.to(tl.int64)) * 3
        val_r = tl.load(raw_rgb_ptr + p_off, mask=valid_px, other=0).to(tl.float32)
        val_g = tl.load(raw_rgb_ptr + p_off + 1, mask=valid_px, other=0).to(tl.float32)
        val_b = tl.load(raw_rgb_ptr + p_off + 2, mask=valid_px, other=0).to(tl.float32)
    else:
        scale_y = src_h.to(tl.float32) / dst_h.to(tl.float32)
        scale_x = src_w.to(tl.float32) / dst_w.to(tl.float32)
        support_y = tl.where(scale_y > 1.0, 2.0 * scale_y, 2.0)
        support_x = tl.where(scale_x > 1.0, 2.0 * scale_x, 2.0)
        inv_scale_y = tl.where(scale_y > 1.0, 1.0 / scale_y, 1.0)
        inv_scale_x = tl.where(scale_x > 1.0, 1.0 / scale_x, 1.0)
        max_y_taps = tl.ceil(support_y).to(tl.int32) * 2 + 1
        max_x_taps = tl.ceil(support_x).to(tl.int32) * 2 + 1

        cy = scale_y * (dst_y.to(tl.float32) + 0.5)
        cx = scale_x * (dst_x.to(tl.float32) + 0.5)
        sy0 = tl.maximum(tl.floor(cy - support_y + 0.5).to(tl.int32), 0)
        sy1 = tl.minimum(tl.floor(cy + support_y + 0.5).to(tl.int32), src_h)
        sx0 = tl.maximum(tl.floor(cx - support_x + 0.5).to(tl.int32), 0)
        sx1 = tl.minimum(tl.floor(cx + support_x + 0.5).to(tl.int32), src_w)

        acc_r = tl.zeros((256,), dtype=tl.float32)
        acc_g = tl.zeros((256,), dtype=tl.float32)
        acc_b = tl.zeros((256,), dtype=tl.float32)
        sum_y = tl.zeros((256,), dtype=tl.float32)
        src_w64 = src_w.to(tl.int64)
        rgb_off64 = rgb_off.to(tl.int64)

        for dy in range(0, max_y_taps):
            yy = sy0 + dy
            in_y = valid_px & (yy < sy1)
            xy = tl.abs((yy.to(tl.float32) - cy + 0.5) * inv_scale_y)
            wy = tl.where(
                xy < 1.0,
                ((1.5 * xy - 2.5) * xy) * xy + 1.0,
                tl.where(xy < 2.0, ((-0.5 * xy + 2.5) * xy - 4.0) * xy + 2.0, 0.0),
            )
            wy = tl.where(in_y, wy, 0.0)

            row_r = tl.zeros((256,), dtype=tl.float32)
            row_g = tl.zeros((256,), dtype=tl.float32)
            row_b = tl.zeros((256,), dtype=tl.float32)
            sum_x = tl.zeros((256,), dtype=tl.float32)
            row_base = rgb_off64 + yy.to(tl.int64) * src_w64 * 3

            for dx in range(0, max_x_taps):
                xx = sx0 + dx
                in_xy = in_y & (xx < sx1)
                xx_f = tl.abs((xx.to(tl.float32) - cx + 0.5) * inv_scale_x)
                wx = tl.where(
                    xx_f < 1.0,
                    ((1.5 * xx_f - 2.5) * xx_f) * xx_f + 1.0,
                    tl.where(xx_f < 2.0, ((-0.5 * xx_f + 2.5) * xx_f - 4.0) * xx_f + 2.0, 0.0),
                )
                wx = tl.where(in_xy, wx, 0.0)
                p_off = row_base + xx.to(tl.int64) * 3
                r_u8 = tl.load(raw_rgb_ptr + p_off, mask=in_xy, other=0).to(tl.float32)
                g_u8 = tl.load(raw_rgb_ptr + p_off + 1, mask=in_xy, other=0).to(tl.float32)
                b_u8 = tl.load(raw_rgb_ptr + p_off + 2, mask=in_xy, other=0).to(tl.float32)
                row_r += wx * r_u8
                row_g += wx * g_u8
                row_b += wx * b_u8
                sum_x += wx

            inv_sx = tl.where(sum_x != 0.0, 1.0 / sum_x, 0.0)
            hr = tl.floor(tl.minimum(tl.maximum(row_r * inv_sx, 0.0), 255.0) + 0.5)
            hg = tl.floor(tl.minimum(tl.maximum(row_g * inv_sx, 0.0), 255.0) + 0.5)
            hb = tl.floor(tl.minimum(tl.maximum(row_b * inv_sx, 0.0), 255.0) + 0.5)
            acc_r += wy * hr
            acc_g += wy * hg
            acc_b += wy * hb
            sum_y += wy

        inv_sy = tl.where(sum_y != 0.0, 1.0 / sum_y, 0.0)
        val_r = tl.floor(tl.minimum(tl.maximum(acc_r * inv_sy, 0.0), 255.0) + 0.5)
        val_g = tl.floor(tl.minimum(tl.maximum(acc_g * inv_sy, 0.0), 255.0) + 0.5)
        val_b = tl.floor(tl.minimum(tl.maximum(acc_b * inv_sy, 0.0), 255.0) + 0.5)

    inv_255 = 1.0 / 255.0
    out_r = ((val_r * inv_255 - MEAN_R) * INV_STD_R).to(tl.bfloat16)
    out_g = ((val_g * inv_255 - MEAN_G) * INV_STD_G).to(tl.bfloat16)
    out_b = ((val_b * inv_255 - MEAN_B) * INV_STD_B).to(tl.bfloat16)

    base_out = pid.to(tl.int64) * 588
    tl.store(out_588_ptr + base_out + px_idx, out_r, mask=valid_px)
    tl.store(out_588_ptr + base_out + 196 + px_idx, out_g, mask=valid_px)
    tl.store(out_588_ptr + base_out + 392 + px_idx, out_b, mask=valid_px)

    # 2D Axial RoPE cos/sin [pid, 36] FP32 (0..17 = H axis, 18..35 = W axis).
    is_w = rope_idx >= 18
    freq_idx = tl.where(is_w, rope_idx - 18, rope_idx)
    freq = tl.load(inv_freq_ptr + freq_idx, mask=valid_rope, other=0.0)
    pos_f = tl.where(is_w, patch_c.to(tl.float32), patch_r.to(tl.float32))
    angle = pos_f * freq
    tl.store(cos_out_ptr + pid.to(tl.int64) * 36 + rope_idx, tl.cos(angle), mask=valid_rope)
    tl.store(sin_out_ptr + pid.to(tl.int64) * 36 + rope_idx, tl.sin(angle), mask=valid_rope)

    meta_val = tl.where(
        meta_idx == 0,
        patch_r,
        tl.where(meta_idx == 1, patch_c, tl.where(meta_idx == 2, grid_h, grid_w)),
    )
    tl.store(patch_rc_hw_ptr + pid.to(tl.int64) * 4 + meta_idx, meta_val)


def cute_paddle_vision_gpu_bicubic_patchify(
    raw_rgb: torch.Tensor,
    img_meta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_images: torch.Tensor,
    num_patches: torch.Tensor,
    inv_freq: torch.Tensor,
    out_588: torch.Tensor,
    cos_out: torch.Tensor,
    sin_out: torch.Tensor,
    patch_rc_hw_out: torch.Tensor,
    *,
    mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> None:
    cap = int(out_588.shape[0])
    max_batch = int(img_meta.shape[0])
    torch.library.wrap_triton(_paddle_gpu_bicubic_patchify_kernel)[(cap,)](
        raw_rgb,
        img_meta,
        cu_seqlens,
        num_images,
        num_patches,
        inv_freq,
        out_588,
        cos_out,
        sin_out,
        patch_rc_hw_out,
        MEAN_R=float(mean[0]),
        MEAN_G=float(mean[1]),
        MEAN_B=float(mean[2]),
        INV_STD_R=1.0 / float(std[0]),
        INV_STD_G=1.0 / float(std[1]),
        INV_STD_B=1.0 / float(std[2]),
        MAX_BATCH=max_batch,
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# 2d. Packed Prefill Multi-Row Image Feature Injection (HIDDEN = 1024)
# ---------------------------------------------------------------------------
@triton.jit
def _paddle_vision_inject_packed_kernel(
    embedding_ptr,
    arena_ptr,
    token_indices_ptr,
    token_slots_ptr,
    ARENA_SLOTS: tl.constexpr,
    FEATURES: tl.constexpr,
    HIDDEN: tl.constexpr,
):
    tok = tl.program_id(0)
    idx = tl.load(token_indices_ptr + tok)
    slot = tl.load(token_slots_ptr + tok)
    if (idx >= 0) & (idx < FEATURES) & (slot >= 0) & (slot < ARENA_SLOTS):
        cols = tl.arange(0, HIDDEN)
        src = (slot.to(tl.int64) * FEATURES + idx.to(tl.int64)) * HIDDEN + cols
        vals = tl.load(arena_ptr + src)
        tl.store(embedding_ptr + tok.to(tl.int64) * HIDDEN + cols, vals)


def cute_paddle_vision_inject_packed(
    embedding: torch.Tensor,
    arena: torch.Tensor,
    token_indices: torch.Tensor,
    token_slots: torch.Tensor,
) -> None:
    n_tok = int(embedding.shape[0])
    torch.library.wrap_triton(_paddle_vision_inject_packed_kernel)[(n_tok,)](
        embedding,
        arena,
        token_indices,
        token_slots,
        ARENA_SLOTS=int(arena.shape[0]),
        FEATURES=int(arena.shape[1]),
        HIDDEN=int(arena.shape[2]),
        num_warps=8,
    )


# ---------------------------------------------------------------------------
# 3. Vision Optional Residual (+ Optional Update Bias) + LayerNorm(1152) -> BF16 OR MXFP8
# ---------------------------------------------------------------------------
class _PaddleVisionResLayerNorm1152:
    """1 CTA = 1 patch (block=160 = 5 full warps; active tid < 144 -> 144 * 8 = 1152 = 9 k_tiles).

    All 5 warps participate in `_shfl_xor_f32` (lanes tid >= 144 contribute 0.0) so warp 4
    never reads uninitialized lanes. Supports fusing update bias directly into residual add!
    """

    def __init__(self, add_residual: bool, add_upd_bias: bool, emit_mxfp8: bool, eps: float = 1e-6):
        self.add_residual = bool(add_residual)
        self.add_upd_bias = bool(add_upd_bias) and bool(add_residual)
        self.emit_mxfp8 = bool(emit_mxfp8)
        self.eps = float(eps)
        self.k_tiles = 9  # 1152 // 128

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        update: cute.Pointer,
        upd_bias: cute.Pointer,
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
            residual, update, upd_bias, weight, bias, out_main, scale_rows, scale_mma, num_rows, padded_rows
        ).launch(grid=(grid_rows, 1, 1), block=(160, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        residual: cute.Pointer,
        update: cute.Pointer,
        upd_bias: cute.Pointer,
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
        warp_buf = smem.allocate_tensor(Float32, cute.make_layout((10,)), byte_alignment=16)

        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        tile_k = tid >> Int32(4)  # 0..8 for tid < 144 (never crosses warp!)
        lane16 = tid & Int32(15)

        row_tile = Int64(row // Int32(128))
        row_in_tile = row % Int32(128)
        lane32 = row_in_tile % Int32(32)
        quarter = row_in_tile // Int32(32)
        mma_base = Int64(scale_mma.toint())

        if row < num_rows:
            vals = cute.make_rmem_tensor((8,), Float32)
            s_val = Float32(0.0)
            row_bf16 = Int64(row) * Int64(1152 * 2) + Int64(tid * 16)
            if tid < Int32(144):
                r0, r1, r2, r3 = ld_global_v4_u32(Int64(residual.toint()) + row_bf16)
                r_p = (r0, r1, r2, r3)
                if cutlass.const_expr(self.add_residual):
                    u0, u1, u2, u3 = ld_global_v4_u32(Int64(update.toint()) + row_bf16)
                    u_p = (u0, u1, u2, u3)
                    h_out = cute.make_rmem_tensor((4,), Uint32)
                    if cutlass.const_expr(self.add_upd_bias):
                        ub0, ub1, ub2, ub3 = ld_global_nc_v4_u32(Int64(upd_bias.toint()) + Int64(tid * 16))
                        ub_p = (ub0, ub1, ub2, ub3)
                        for i in cutlass.range_constexpr(4):
                            a0, a1 = _unpack_bf16x2_to_f32x2(r_p[i])
                            b0, b1 = _unpack_bf16x2_to_f32x2(u_p[i])
                            c0, c1 = _unpack_bf16x2_to_f32x2(ub_p[i])
                            up = _pack_f32x2_to_bf16x2_exact(b0 + c0, b1 + c1)
                            ubf0, ubf1 = _unpack_bf16x2_to_f32x2(up)
                            hp = _pack_f32x2_to_bf16x2_exact(a0 + ubf0, a1 + ubf1)
                            h_out[i] = hp
                            h0, h1 = _unpack_bf16x2_to_f32x2(hp)
                            vals[2 * i] = h0
                            vals[2 * i + 1] = h1
                            s_val = s_val + h0 + h1
                    else:
                        for i in cutlass.range_constexpr(4):
                            a0, a1 = _unpack_bf16x2_to_f32x2(r_p[i])
                            b0, b1 = _unpack_bf16x2_to_f32x2(u_p[i])
                            hp = _pack_f32x2_to_bf16x2_exact(a0 + b0, a1 + b1)
                            h_out[i] = hp
                            h0, h1 = _unpack_bf16x2_to_f32x2(hp)
                            vals[2 * i] = h0
                            vals[2 * i + 1] = h1
                            s_val = s_val + h0 + h1
                    st_global_v4_u32(Int64(residual.toint()) + row_bf16, h_out[0], h_out[1], h_out[2], h_out[3])
                else:
                    for i in cutlass.range_constexpr(4):
                        h0, h1 = _unpack_bf16x2_to_f32x2(r_p[i])
                        vals[2 * i] = h0
                        vals[2 * i + 1] = h1
                        s_val = s_val + h0 + h1

            for off in (16, 8, 4, 2, 1):
                s_val = s_val + _shfl_xor_f32(s_val, Int32(off))
            if lane == Int32(0):
                warp_buf[warp] = s_val
            cute.arch.sync_threads()

            mean = (
                warp_buf[0] + warp_buf[1] + warp_buf[2] + warp_buf[3] + warp_buf[4]
            ) * Float32(1.0 / 1152.0)

            sq = Float32(0.0)
            if tid < Int32(144):
                for i in cutlass.range_constexpr(8):
                    d = vals[i] - mean
                    vals[i] = d
                    sq = sq + d * d
            for off in (16, 8, 4, 2, 1):
                sq = sq + _shfl_xor_f32(sq, Int32(off))
            if lane == Int32(0):
                warp_buf[Int32(5) + warp] = sq
            cute.arch.sync_threads()

            var = (
                warp_buf[5] + warp_buf[6] + warp_buf[7] + warp_buf[8] + warp_buf[9]
            ) * Float32(1.0 / 1152.0)
            inv_std = cute.math.rsqrt(var + Float32(self.eps), fastmath=False)

            if cutlass.const_expr(self.emit_mxfp8):
                # All 160 threads execute warp shuffles; only tid < 144 (tile_k 0..8) load and store.
                q_vals = cute.make_rmem_tensor((8,), Float32)
                for i in cutlass.range_constexpr(8):
                    q_vals[i] = Float32(0.0)
                if tid < Int32(144):
                    w_off = Int64(tid * 16)
                    w0, w1, w2, w3 = ld_global_nc_v4_u32(Int64(weight.toint()) + w_off)
                    b0, b1, b2, b3 = ld_global_nc_v4_u32(Int64(bias.toint()) + w_off)
                    w_p = (w0, w1, w2, w3)
                    b_p = (b0, b1, b2, b3)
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

                if tid < Int32(144):
                    p_lo = cvt_f32x4_to_e4m3x4(
                        q_vals[0] * inv_s, q_vals[1] * inv_s, q_vals[2] * inv_s, q_vals[3] * inv_s
                    )
                    p_hi = cvt_f32x4_to_e4m3x4(
                        q_vals[4] * inv_s, q_vals[5] * inv_s, q_vals[6] * inv_s, q_vals[7] * inv_s
                    )
                    packed64 = (Uint64(p_hi) << Uint64(32)) | Uint64(p_lo)
                    st_global_u64(Int64(out_main.toint()) + Int64(row) * Int64(1152) + Int64(tid * 8), packed64)

                sb_1 = _shfl_xor_u32(sb, Int32(4))
                pair = sb | (sb_1 << Uint32(8))
                pair_hi = _shfl_xor_u32(pair, Int32(8))
                packed4 = pair | (pair_hi << Uint32(16))

                if (tid < Int32(144)) and (lane16 == Int32(0)):
                    sf_off = (
                        row_tile * Int64(self.k_tiles * 512)
                        + Int64(tile_k) * Int64(512)
                        + Int64(lane32 * Int32(16) + quarter * Int32(4))
                    )
                    st_global_u32(mma_base + sf_off, packed4)
                    st_global_u32(Int64(scale_rows.toint()) + Int64(row) * Int64(36) + Int64(tile_k * 4), packed4)
            else:
                if tid < Int32(144):
                    w_off = Int64(tid * 16)
                    w0, w1, w2, w3 = ld_global_nc_v4_u32(Int64(weight.toint()) + w_off)
                    b0, b1, b2, b3 = ld_global_nc_v4_u32(Int64(bias.toint()) + w_off)
                    w_p = (w0, w1, w2, w3)
                    b_p = (b0, b1, b2, b3)
                    out_p = cute.make_rmem_tensor((4,), Uint32)
                    for i in cutlass.range_constexpr(4):
                        g0, g1 = _unpack_bf16x2_to_f32x2(w_p[i])
                        bi0, bi1 = _unpack_bf16x2_to_f32x2(b_p[i])
                        out_p[i] = _pack_f32x2_to_bf16x2_exact(
                            vals[2 * i] * inv_std * g0 + bi0, vals[2 * i + 1] * inv_std * g1 + bi1
                        )
                    st_global_v4_u32(Int64(out_main.toint()) + row_bf16, out_p[0], out_p[1], out_p[2], out_p[3])
        elif cutlass.const_expr(self.emit_mxfp8):
            if tid < Int32(9):
                sf_off = (
                    row_tile * Int64(self.k_tiles * 512)
                    + Int64(tid) * Int64(512)
                    + Int64(lane32 * Int32(16) + quarter * Int32(4))
                )
                st_global_u32(mma_base + sf_off, Uint32(_UE8M0_ONE_X4))

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_vision_res_ln(device: torch.device, add_residual: bool, add_upd_bias: bool, emit_mxfp8: bool, eps: float):
    key = (
        "paddle_vision_res_ln_1152_v1",
        torch.cuda.get_device_capability(device),
        bool(add_residual),
        bool(add_upd_bias),
        bool(emit_mxfp8),
        float(eps),
    )
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            out_t = Uint8 if emit_mxfp8 else BFloat16
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _PaddleVisionResLayerNorm1152(add_residual, add_upd_bias, emit_mxfp8, eps),
                    _dummy_ptr(BFloat16, 16),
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
                    compile_spec=KernelCompileSpec.from_key("paddle.vision_res_ln_1152", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_paddle::vision_res_layernorm_1152", mutates_args=("residual", "out"))
def _op_vision_res_ln_1152(
    residual: torch.Tensor,
    update: torch.Tensor | None,
    upd_bias: torch.Tensor | None,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out: torch.Tensor,
    eps: float,
) -> None:
    add_res = update is not None
    add_ub = add_res and (upd_bias is not None)
    compiled = _get_vision_res_ln(residual.device, add_res, add_ub, False, eps)
    upd = update if add_res else residual
    ub = upd_bias if add_ub else weight
    with torch.cuda.device(residual.device):
        run_compiled(
            compiled,
            (
                _ptr(residual, BFloat16, 16),
                _ptr(upd, BFloat16, 16),
                _ptr(ub, BFloat16, 16),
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


@_op_vision_res_ln_1152.register_fake
def _fake_vision_res_ln_1152(residual, update, upd_bias, weight, bias, out, eps) -> None:
    pass


def cute_paddle_vision_res_layernorm_1152(
    residual: torch.Tensor,
    update: torch.Tensor | None,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out: torch.Tensor,
    *,
    upd_bias: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> None:
    _op_vision_res_ln_1152(residual, update, upd_bias, weight, bias, out, float(eps))


@torch.library.custom_op(
    "flare_paddle::vision_res_layernorm_1152_mxfp8",
    mutates_args=("residual", "q_out", "scale_rows", "scale_mma"),
)
def _op_vision_res_ln_1152_mxfp8(
    residual: torch.Tensor,
    update: torch.Tensor | None,
    upd_bias: torch.Tensor | None,
    weight: torch.Tensor,
    bias: torch.Tensor,
    q_out: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    eps: float,
) -> None:
    add_res = update is not None
    add_ub = add_res and (upd_bias is not None)
    compiled = _get_vision_res_ln(residual.device, add_res, add_ub, True, eps)
    num_rows = int(residual.shape[0])
    padded_rows = ((num_rows + 127) // 128) * 128
    upd = update if add_res else residual
    ub = upd_bias if add_ub else weight
    with torch.cuda.device(residual.device):
        run_compiled(
            compiled,
            (
                _ptr(residual, BFloat16, 16),
                _ptr(upd, BFloat16, 16),
                _ptr(ub, BFloat16, 16),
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


@_op_vision_res_ln_1152_mxfp8.register_fake
def _fake_vision_res_ln_1152_mxfp8(residual, update, upd_bias, weight, bias, q_out, scale_rows, scale_mma, eps) -> None:
    pass


def cute_paddle_vision_res_layernorm_1152_mxfp8(
    residual: torch.Tensor,
    update: torch.Tensor | None,
    weight: torch.Tensor,
    bias: torch.Tensor,
    q_out: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    *,
    upd_bias: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> None:
    _op_vision_res_ln_1152_mxfp8(residual, update, upd_bias, weight, bias, q_out, scale_rows, scale_mma, float(eps))


# ---------------------------------------------------------------------------
# 4. Vision QKV Split (+ Optional Bias) + 2D Axial RoPE (16H x D=72 -> BF16)
# ---------------------------------------------------------------------------
class _PaddleVisionQKVRopeSplit72:
    """1 CTA = 1 patch (block=128 = 4 warps x 4 heads = 16 heads, active lane < 18 -> 18 bf16x2 = 36 half-dim).

    Zero SMEM, zero barriers, zero shuffles, 4-byte coalesced loads/stores, exact FP32 rotation.
    """

    def __init__(self, add_bias: bool):
        self.add_bias = bool(add_bias)

    @cute.jit
    def __call__(
        self,
        qkv: cute.Pointer,
        qkv_bias: cute.Pointer,
        cos_ptr: cute.Pointer,
        sin_ptr: cute.Pointer,
        q_out: cute.Pointer,
        k_out: cute.Pointer,
        v_out: cute.Pointer,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(qkv, qkv_bias, cos_ptr, sin_ptr, q_out, k_out, v_out, num_tokens).launch(
            grid=(num_tokens, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        qkv: cute.Pointer,
        qkv_bias: cute.Pointer,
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

        if lane < Int32(18):
            cs_off = Int64(tok) * Int64(36 * 4) + Int64(lane * 8)
            c0 = ld_global_nc_f32(Int64(cos_ptr.toint()) + cs_off)
            c1 = ld_global_nc_f32(Int64(cos_ptr.toint()) + cs_off + Int64(4))
            s0 = ld_global_nc_f32(Int64(sin_ptr.toint()) + cs_off)
            s1 = ld_global_nc_f32(Int64(sin_ptr.toint()) + cs_off + Int64(4))

            qkv_row = Int64(qkv.toint()) + Int64(tok) * Int64(3456 * 2)
            qb_base = Int64(qkv_bias.toint())
            q_row = Int64(q_out.toint()) + Int64(tok) * Int64(1152 * 2)
            k_row = Int64(k_out.toint()) + Int64(tok) * Int64(1152 * 2)
            v_row = Int64(v_out.toint()) + Int64(tok) * Int64(1152 * 2)

            lo_off = Int64(lane * 4)
            hi_off = Int64(72 + lane * 4)

            for hi in cutlass.range_constexpr(4):
                head = warp * Int32(4) + Int32(hi)
                h_bytes = Int64(head * 72 * 2)

                # Q
                qa0, qa1 = _unpack_bf16x2_to_f32x2(ld_global_u32(qkv_row + h_bytes + lo_off))
                qb0, qb1 = _unpack_bf16x2_to_f32x2(ld_global_u32(qkv_row + h_bytes + hi_off))
                if cutlass.const_expr(self.add_bias):
                    ba0, ba1 = _unpack_bf16x2_to_f32x2(ld_global_nc_u32(qb_base + h_bytes + lo_off))
                    bb0, bb1 = _unpack_bf16x2_to_f32x2(ld_global_nc_u32(qb_base + h_bytes + hi_off))
                    qa0, qa1 = _unpack_bf16x2_to_f32x2(_pack_f32x2_to_bf16x2_exact(qa0 + ba0, qa1 + ba1))
                    qb0, qb1 = _unpack_bf16x2_to_f32x2(_pack_f32x2_to_bf16x2_exact(qb0 + bb0, qb1 + bb1))
                st_global_u32(
                    q_row + h_bytes + lo_off,
                    _pack_f32x2_to_bf16x2_exact(qa0 * c0 - qb0 * s0, qa1 * c1 - qb1 * s1),
                )
                st_global_u32(
                    q_row + h_bytes + hi_off,
                    _pack_f32x2_to_bf16x2_exact(qb0 * c0 + qa0 * s0, qb1 * c1 + qa1 * s1),
                )

                # K
                k_off = Int64(1152 * 2) + h_bytes
                ka0, ka1 = _unpack_bf16x2_to_f32x2(ld_global_u32(qkv_row + k_off + lo_off))
                kb0, kb1 = _unpack_bf16x2_to_f32x2(ld_global_u32(qkv_row + k_off + hi_off))
                if cutlass.const_expr(self.add_bias):
                    ba0, ba1 = _unpack_bf16x2_to_f32x2(ld_global_nc_u32(qb_base + k_off + lo_off))
                    bb0, bb1 = _unpack_bf16x2_to_f32x2(ld_global_nc_u32(qb_base + k_off + hi_off))
                    ka0, ka1 = _unpack_bf16x2_to_f32x2(_pack_f32x2_to_bf16x2_exact(ka0 + ba0, ka1 + ba1))
                    kb0, kb1 = _unpack_bf16x2_to_f32x2(_pack_f32x2_to_bf16x2_exact(kb0 + bb0, kb1 + bb1))
                st_global_u32(
                    k_row + h_bytes + lo_off,
                    _pack_f32x2_to_bf16x2_exact(ka0 * c0 - kb0 * s0, ka1 * c1 - kb1 * s1),
                )
                st_global_u32(
                    k_row + h_bytes + hi_off,
                    _pack_f32x2_to_bf16x2_exact(kb0 * c0 + ka0 * s0, kb1 * c1 + ka1 * s1),
                )

                # V
                v_off = Int64(2304 * 2) + h_bytes
                va_u = ld_global_u32(qkv_row + v_off + lo_off)
                vb_u = ld_global_u32(qkv_row + v_off + hi_off)
                if cutlass.const_expr(self.add_bias):
                    va0, va1 = _unpack_bf16x2_to_f32x2(va_u)
                    vb0, vb1 = _unpack_bf16x2_to_f32x2(vb_u)
                    ba0, ba1 = _unpack_bf16x2_to_f32x2(ld_global_nc_u32(qb_base + v_off + lo_off))
                    bb0, bb1 = _unpack_bf16x2_to_f32x2(ld_global_nc_u32(qb_base + v_off + hi_off))
                    va_u = _pack_f32x2_to_bf16x2_exact(va0 + ba0, va1 + ba1)
                    vb_u = _pack_f32x2_to_bf16x2_exact(vb0 + bb0, vb1 + bb1)
                st_global_u32(v_row + h_bytes + lo_off, va_u)
                st_global_u32(v_row + h_bytes + hi_off, vb_u)

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_vision_qkv_rope(device: torch.device, add_bias: bool):
    key = ("paddle_vision_qkv_rope72_v1", torch.cuda.get_device_capability(device), bool(add_bias))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _PaddleVisionQKVRopeSplit72(add_bias),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("paddle.vision_qkv_rope72", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_paddle::vision_qkv_rope_split_72", mutates_args=("q_out", "k_out", "v_out"))
def _op_vision_qkv_rope_split_72(
    qkv: torch.Tensor,
    qkv_bias: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
) -> None:
    add_bias = qkv_bias is not None
    compiled = _get_vision_qkv_rope(qkv.device, add_bias)
    bias_t = qkv_bias if add_bias else qkv
    with torch.cuda.device(qkv.device):
        run_compiled(
            compiled,
            (
                _ptr(qkv, BFloat16, 16),
                _ptr(bias_t, BFloat16, 16),
                _ptr(cos, Float32, 16),
                _ptr(sin, Float32, 16),
                _ptr(q_out, BFloat16, 16),
                _ptr(k_out, BFloat16, 16),
                _ptr(v_out, BFloat16, 16),
                Int32(qkv.shape[0]),
                current_cuda_stream(),
            ),
        )


@_op_vision_qkv_rope_split_72.register_fake
def _fake_vision_qkv_rope_split_72(qkv, qkv_bias, cos, sin, q_out, k_out, v_out) -> None:
    pass


def cute_paddle_vision_qkv_rope_split_72(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    *,
    qkv_bias: torch.Tensor | None = None,
) -> None:
    _op_vision_qkv_rope_split_72(qkv, qkv_bias, cos, sin, q_out, k_out, v_out)


# ---------------------------------------------------------------------------
# 5a. Vision gelu_pytorch_tanh In-Place BF16 (I = 4304)
# ---------------------------------------------------------------------------
class _PaddleVisionGeluTanhBF16_4304:
    """1 CTA = 1 patch (block=256, 3 steps cover 538 x 8 = 4304 BF16 in-place with PTX tanh.approx)."""

    @cute.jit
    def __call__(self, x: cute.Pointer, num_rows: Int32, stream: cuda.CUstream):
        self.kernel(x, num_rows).launch(grid=(num_rows, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, x: cute.Pointer, num_rows: Int32):
        cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        row_base = Int64(x.toint()) + Int64(row) * Int64(4304 * 2)

        for step in cutlass.range_constexpr(3):
            idx = tid + Int32(step * 256)
            if idx < Int32(538):
                addr = row_base + Int64(idx * 16)
                u0, u1, u2, u3 = ld_global_v4_u32(addr)
                up = (u0, u1, u2, u3)
                out_p = cute.make_rmem_tensor((4,), Uint32)
                for k in cutlass.range_constexpr(4):
                    v0, v1 = _unpack_bf16x2_to_f32x2(up[k])
                    t0 = _tanh_approx_f32(Float32(_SQRT_2_OVER_PI) * (v0 + Float32(_GELU_COEFF) * v0 * v0 * v0))
                    t1 = _tanh_approx_f32(Float32(_SQRT_2_OVER_PI) * (v1 + Float32(_GELU_COEFF) * v1 * v1 * v1))
                    out_p[k] = _pack_f32x2_to_bf16x2_exact(
                        Float32(0.5) * v0 * (Float32(1.0) + t0),
                        Float32(0.5) * v1 * (Float32(1.0) + t1),
                    )
                st_global_v4_u32(addr, out_p[0], out_p[1], out_p[2], out_p[3])

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_vision_gelu_bf16(device: torch.device):
    key = ("paddle_vision_gelu_bf16_4304_v1", torch.cuda.get_device_capability(device))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _PaddleVisionGeluTanhBF16_4304(),
                    _dummy_ptr(BFloat16, 16),
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("paddle.vision_gelu_bf16_4304", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_paddle::vision_gelu_tanh_bf16_4304", mutates_args=("x",))
def _op_vision_gelu_bf16(x: torch.Tensor) -> None:
    compiled = _get_vision_gelu_bf16(x.device)
    with torch.cuda.device(x.device):
        run_compiled(compiled, (_ptr(x, BFloat16, 16), Int32(x.shape[0]), current_cuda_stream()))


@_op_vision_gelu_bf16.register_fake
def _fake_vision_gelu_bf16(x) -> None:
    pass


def cute_paddle_vision_gelu_tanh_bf16_4304(x: torch.Tensor) -> None:
    _op_vision_gelu_bf16(x)


# ---------------------------------------------------------------------------
# 5b. Vision Optional Bias + gelu_pytorch_tanh(4352) + Direct MXFP8 Quantize
# ---------------------------------------------------------------------------
class _PaddleVisionBiasGeluTanhMXFP8_4352:
    """1 CTA = 1 patch (block=544 = 17 warps; 544 * 8 = 4352 = 34 k_tiles)."""

    def __init__(self, add_bias: bool):
        self.add_bias = bool(add_bias)
        self.k_tiles = 34  # 4352 // 128

    @cute.jit
    def __call__(
        self,
        src: cute.Pointer,
        bias: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(src, bias, q_out, scale_rows, scale_mma, num_rows, padded_rows).launch(
            grid=(padded_rows, 1, 1), block=(544, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        src: cute.Pointer,
        bias: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        tile_k = tid >> Int32(4)  # 0..33
        lane16 = tid & Int32(15)

        row_tile = Int64(row // Int32(128))
        row_in_tile = row % Int32(128)
        lane32 = row_in_tile % Int32(32)
        quarter = row_in_tile // Int32(32)
        mma_base = Int64(scale_mma.toint())

        if row < num_rows:
            s0, s1, s2, s3 = ld_global_v4_u32(Int64(src.toint()) + Int64(row) * Int64(4352 * 2) + Int64(tid * 16))
            sp = (s0, s1, s2, s3)
            q_vals = cute.make_rmem_tensor((8,), Float32)
            if cutlass.const_expr(self.add_bias):
                b0, b1, b2, b3 = ld_global_nc_v4_u32(Int64(bias.toint()) + Int64(tid * 16))
                bp = (b0, b1, b2, b3)
                for i in cutlass.range_constexpr(4):
                    v0, v1 = _unpack_bf16x2_to_f32x2(sp[i])
                    bi0, bi1 = _unpack_bf16x2_to_f32x2(bp[i])
                    v0, v1 = _unpack_bf16x2_to_f32x2(_pack_f32x2_to_bf16x2_exact(v0 + bi0, v1 + bi1))
                    t0 = _tanh_approx_f32(Float32(_SQRT_2_OVER_PI) * (v0 + Float32(_GELU_COEFF) * v0 * v0 * v0))
                    t1 = _tanh_approx_f32(Float32(_SQRT_2_OVER_PI) * (v1 + Float32(_GELU_COEFF) * v1 * v1 * v1))
                    yp = _pack_f32x2_to_bf16x2_exact(
                        Float32(0.5) * v0 * (Float32(1.0) + t0),
                        Float32(0.5) * v1 * (Float32(1.0) + t1),
                    )
                    q_vals[2 * i], q_vals[2 * i + 1] = _unpack_bf16x2_to_f32x2(yp)
            else:
                for i in cutlass.range_constexpr(4):
                    v0, v1 = _unpack_bf16x2_to_f32x2(sp[i])
                    t0 = _tanh_approx_f32(Float32(_SQRT_2_OVER_PI) * (v0 + Float32(_GELU_COEFF) * v0 * v0 * v0))
                    t1 = _tanh_approx_f32(Float32(_SQRT_2_OVER_PI) * (v1 + Float32(_GELU_COEFF) * v1 * v1 * v1))
                    yp = _pack_f32x2_to_bf16x2_exact(
                        Float32(0.5) * v0 * (Float32(1.0) + t0),
                        Float32(0.5) * v1 * (Float32(1.0) + t1),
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
            st_global_u64(Int64(q_out.toint()) + Int64(row) * Int64(4352) + Int64(tid * 8), packed64)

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
                st_global_u32(Int64(scale_rows.toint()) + Int64(row) * Int64(136) + Int64(tile_k * 4), packed4)
        else:
            if tid < Int32(34):
                sf_off = (
                    row_tile * Int64(self.k_tiles * 512)
                    + Int64(tid) * Int64(512)
                    + Int64(lane32 * Int32(16) + quarter * Int32(4))
                )
                st_global_u32(mma_base + sf_off, Uint32(_UE8M0_ONE_X4))

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_vision_gelu_mxfp8(device: torch.device, add_bias: bool):
    key = ("paddle_vision_gelu_mxfp8_4352_v1", torch.cuda.get_device_capability(device), bool(add_bias))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _PaddleVisionBiasGeluTanhMXFP8_4352(add_bias),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 16),
                    Int32(1),
                    Int32(128),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("paddle.vision_gelu_mxfp8_4352", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op(
    "flare_paddle::vision_gelu_tanh_mxfp8_4352",
    mutates_args=("q_out", "scale_rows", "scale_mma"),
)
def _op_vision_gelu_mxfp8_4352(
    src: torch.Tensor,
    bias: torch.Tensor | None,
    q_out: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
) -> None:
    add_bias = bias is not None
    compiled = _get_vision_gelu_mxfp8(src.device, add_bias)
    num_rows = int(src.shape[0])
    padded_rows = ((num_rows + 127) // 128) * 128
    b_t = bias if add_bias else src
    with torch.cuda.device(src.device):
        run_compiled(
            compiled,
            (
                _ptr(src, BFloat16, 16),
                _ptr(b_t, BFloat16, 16),
                _ptr(q_out, Uint8, 16),
                _ptr(scale_rows, Uint8, 16),
                _ptr(scale_mma, Uint8, 16),
                Int32(num_rows),
                Int32(padded_rows),
                current_cuda_stream(),
            ),
        )


@_op_vision_gelu_mxfp8_4352.register_fake
def _fake_vision_gelu_mxfp8_4352(src, bias, q_out, scale_rows, scale_mma) -> None:
    pass


def cute_paddle_vision_gelu_tanh_mxfp8_4352(
    src: torch.Tensor,
    q_out: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
) -> None:
    _op_vision_gelu_mxfp8_4352(src, bias, q_out, scale_rows, scale_mma)


# ---------------------------------------------------------------------------
# 6. Fused Post-ViT Double LayerNorm: res + fc2 (+ fc2_b) -> post_ln(1e-6) -> pre_norm(1e-5)
# ---------------------------------------------------------------------------
class _PaddlePostVitDoubleLN1152:
    """1 CTA = 1 patch (block=160, active tid < 144 -> 1152 BF16). Eliminates intermediate GMEM pass."""

    def __init__(self, add_fc2_bias: bool):
        self.add_fc2_bias = bool(add_fc2_bias)

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        fc2_out: cute.Pointer,
        fc2_bias: cute.Pointer,
        post_w: cute.Pointer,
        post_b: cute.Pointer,
        pre_w: cute.Pointer,
        pre_b: cute.Pointer,
        out: cute.Pointer,
        num_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            residual, fc2_out, fc2_bias, post_w, post_b, pre_w, pre_b, out, num_rows
        ).launch(grid=(num_rows, 1, 1), block=(160, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        residual: cute.Pointer,
        fc2_out: cute.Pointer,
        fc2_bias: cute.Pointer,
        post_w: cute.Pointer,
        post_b: cute.Pointer,
        pre_w: cute.Pointer,
        pre_b: cute.Pointer,
        out: cute.Pointer,
        num_rows: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        smem = cutlass.utils.SmemAllocator()
        warp_buf = smem.allocate_tensor(Float32, cute.make_layout((10,)), byte_alignment=16)

        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        vals = cute.make_rmem_tensor((8,), Float32)
        s1 = Float32(0.0)
        row_bf16 = Int64(row) * Int64(1152 * 2) + Int64(tid * 16)
        if tid < Int32(144):
            r0, r1, r2, r3 = ld_global_v4_u32(Int64(residual.toint()) + row_bf16)
            u0, u1, u2, u3 = ld_global_v4_u32(Int64(fc2_out.toint()) + row_bf16)
            r_p = (r0, r1, r2, r3)
            u_p = (u0, u1, u2, u3)
            if cutlass.const_expr(self.add_fc2_bias):
                fb0, fb1, fb2, fb3 = ld_global_nc_v4_u32(Int64(fc2_bias.toint()) + Int64(tid * 16))
                fb_p = (fb0, fb1, fb2, fb3)
                for i in cutlass.range_constexpr(4):
                    a0, a1 = _unpack_bf16x2_to_f32x2(r_p[i])
                    b0, b1 = _unpack_bf16x2_to_f32x2(u_p[i])
                    c0, c1 = _unpack_bf16x2_to_f32x2(fb_p[i])
                    up = _pack_f32x2_to_bf16x2_exact(b0 + c0, b1 + c1)
                    ub0, ub1 = _unpack_bf16x2_to_f32x2(up)
                    hp = _pack_f32x2_to_bf16x2_exact(a0 + ub0, a1 + ub1)
                    h0, h1 = _unpack_bf16x2_to_f32x2(hp)
                    vals[2 * i] = h0
                    vals[2 * i + 1] = h1
                    s1 = s1 + h0 + h1
            else:
                for i in cutlass.range_constexpr(4):
                    a0, a1 = _unpack_bf16x2_to_f32x2(r_p[i])
                    b0, b1 = _unpack_bf16x2_to_f32x2(u_p[i])
                    hp = _pack_f32x2_to_bf16x2_exact(a0 + b0, a1 + b1)
                    h0, h1 = _unpack_bf16x2_to_f32x2(hp)
                    vals[2 * i] = h0
                    vals[2 * i + 1] = h1
                    s1 = s1 + h0 + h1

        # Pass 1: post_layernorm (eps = 1e-6)
        for off in (16, 8, 4, 2, 1):
            s1 = s1 + _shfl_xor_f32(s1, Int32(off))
        if lane == Int32(0):
            warp_buf[warp] = s1
        cute.arch.sync_threads()
        mean1 = (warp_buf[0] + warp_buf[1] + warp_buf[2] + warp_buf[3] + warp_buf[4]) * Float32(1.0 / 1152.0)

        sq1 = Float32(0.0)
        if tid < Int32(144):
            for i in cutlass.range_constexpr(8):
                d = vals[i] - mean1
                vals[i] = d
                sq1 = sq1 + d * d
        for off in (16, 8, 4, 2, 1):
            sq1 = sq1 + _shfl_xor_f32(sq1, Int32(off))
        if lane == Int32(0):
            warp_buf[Int32(5) + warp] = sq1
        cute.arch.sync_threads()
        inv1 = cute.math.rsqrt(
            (warp_buf[5] + warp_buf[6] + warp_buf[7] + warp_buf[8] + warp_buf[9]) * Float32(1.0 / 1152.0)
            + Float32(1e-6),
            fastmath=False,
        )

        # Round post_layernorm output to BF16 (matching HF PaddleOCRVisionTransformer) + start Pass 2 sum
        s2 = Float32(0.0)
        if tid < Int32(144):
            w_off = Int64(tid * 16)
            pw0, pw1, pw2, pw3 = ld_global_nc_v4_u32(Int64(post_w.toint()) + w_off)
            pb0, pb1, pb2, pb3 = ld_global_nc_v4_u32(Int64(post_b.toint()) + w_off)
            pw_p = (pw0, pw1, pw2, pw3)
            pb_p = (pb0, pb1, pb2, pb3)
            for i in cutlass.range_constexpr(4):
                g0, g1 = _unpack_bf16x2_to_f32x2(pw_p[i])
                bi0, bi1 = _unpack_bf16x2_to_f32x2(pb_p[i])
                yp = _pack_f32x2_to_bf16x2_exact(
                    vals[2 * i] * inv1 * g0 + bi0, vals[2 * i + 1] * inv1 * g1 + bi1
                )
                y0, y1 = _unpack_bf16x2_to_f32x2(yp)
                vals[2 * i] = y0
                vals[2 * i + 1] = y1
                s2 = s2 + y0 + y1

        # Pass 2: mlp_AR.pre_norm (eps = 1e-5)
        for off in (16, 8, 4, 2, 1):
            s2 = s2 + _shfl_xor_f32(s2, Int32(off))
        if lane == Int32(0):
            warp_buf[warp] = s2
        cute.arch.sync_threads()
        mean2 = (warp_buf[0] + warp_buf[1] + warp_buf[2] + warp_buf[3] + warp_buf[4]) * Float32(1.0 / 1152.0)

        sq2 = Float32(0.0)
        if tid < Int32(144):
            for i in cutlass.range_constexpr(8):
                d = vals[i] - mean2
                vals[i] = d
                sq2 = sq2 + d * d
        for off in (16, 8, 4, 2, 1):
            sq2 = sq2 + _shfl_xor_f32(sq2, Int32(off))
        if lane == Int32(0):
            warp_buf[Int32(5) + warp] = sq2
        cute.arch.sync_threads()
        inv2 = cute.math.rsqrt(
            (warp_buf[5] + warp_buf[6] + warp_buf[7] + warp_buf[8] + warp_buf[9]) * Float32(1.0 / 1152.0)
            + Float32(1e-5),
            fastmath=False,
        )

        if tid < Int32(144):
            w_off = Int64(tid * 16)
            mw0, mw1, mw2, mw3 = ld_global_nc_v4_u32(Int64(pre_w.toint()) + w_off)
            mb0, mb1, mb2, mb3 = ld_global_nc_v4_u32(Int64(pre_b.toint()) + w_off)
            mw_p = (mw0, mw1, mw2, mw3)
            mb_p = (mb0, mb1, mb2, mb3)
            out_p = cute.make_rmem_tensor((4,), Uint32)
            for i in cutlass.range_constexpr(4):
                g0, g1 = _unpack_bf16x2_to_f32x2(mw_p[i])
                bi0, bi1 = _unpack_bf16x2_to_f32x2(mb_p[i])
                out_p[i] = _pack_f32x2_to_bf16x2_exact(
                    vals[2 * i] * inv2 * g0 + bi0, vals[2 * i + 1] * inv2 * g1 + bi1
                )
            st_global_v4_u32(Int64(out.toint()) + row_bf16, out_p[0], out_p[1], out_p[2], out_p[3])

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_post_vit_double_ln(device: torch.device, add_fc2_bias: bool):
    key = ("paddle_post_vit_double_ln_1152_v1", torch.cuda.get_device_capability(device), bool(add_fc2_bias))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _PaddlePostVitDoubleLN1152(add_fc2_bias),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("paddle.post_vit_double_ln_1152", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_paddle::post_vit_double_ln_1152", mutates_args=("out",))
def _op_post_vit_double_ln(
    residual: torch.Tensor,
    fc2_out: torch.Tensor,
    fc2_bias: torch.Tensor | None,
    post_w: torch.Tensor,
    post_b: torch.Tensor,
    pre_w: torch.Tensor,
    pre_b: torch.Tensor,
    out: torch.Tensor,
) -> None:
    add_fb = fc2_bias is not None
    compiled = _get_post_vit_double_ln(residual.device, add_fb)
    fb = fc2_bias if add_fb else post_w
    with torch.cuda.device(residual.device):
        run_compiled(
            compiled,
            (
                _ptr(residual, BFloat16, 16),
                _ptr(fc2_out, BFloat16, 16),
                _ptr(fb, BFloat16, 16),
                _ptr(post_w, BFloat16, 16),
                _ptr(post_b, BFloat16, 16),
                _ptr(pre_w, BFloat16, 16),
                _ptr(pre_b, BFloat16, 16),
                _ptr(out, BFloat16, 16),
                Int32(residual.shape[0]),
                current_cuda_stream(),
            ),
        )


@_op_post_vit_double_ln.register_fake
def _fake_post_vit_double_ln(residual, fc2_out, fc2_bias, post_w, post_b, pre_w, pre_b, out) -> None:
    pass


def cute_paddle_post_vit_double_ln_1152(
    residual: torch.Tensor,
    fc2_out: torch.Tensor,
    post_w: torch.Tensor,
    post_b: torch.Tensor,
    pre_w: torch.Tensor,
    pre_b: torch.Tensor,
    out: torch.Tensor,
    *,
    fc2_bias: torch.Tensor | None = None,
) -> None:
    _op_post_vit_double_ln(residual, fc2_out, fc2_bias, post_w, post_b, pre_w, pre_b, out)


# ---------------------------------------------------------------------------
# 7. LLM QKV Split + Contiguous 3D MRoPE [16, 24, 24] + Paged BF16/FP8 KV Scatter
# ---------------------------------------------------------------------------
class _PaddleLLMQKVMRoPEKVWrite:
    """1 CTA = 1 token (block=192 = 6 warps: warps 0..3 -> 16 Q heads, warps 4..5 -> 2 KV heads).

    Zero SMEM, zero CTA barriers. Lane l in 0..31 owns 4 elements [l*4..l*4+3] of head_dim=128;
    `shfl_xor(16)` exchanges exact half-dim (64) partners! All 4 elements of a lane share the
    exact same contiguous MRoPE axis (0 for freq 0..15, 1 for 16..39, 2 for 40..63)!
    """

    def __init__(self, is_3d: bool, kv_fp8: bool, q_fp8: bool):
        self.is_3d = bool(is_3d)
        self.kv_fp8 = bool(kv_fp8)
        self.q_fp8 = bool(q_fp8)

    @cute.jit
    def __call__(
        self,
        qkv: cute.Pointer,
        rope_pos: cute.Pointer,
        inv_freq: cute.Pointer,
        slots: cute.Pointer,
        q_out: cute.Pointer,
        k_cache: cute.Pointer,
        v_cache: cute.Pointer,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(qkv, rope_pos, inv_freq, slots, q_out, k_cache, v_cache, num_tokens).launch(
            grid=(num_tokens, 1, 1), block=(192, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        qkv: cute.Pointer,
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
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        half_lane = lane & Int32(15)
        in_first_half = lane < Int32(16)

        # Select 3D MRoPE axis (contiguous sections [16, 24, 24] -> lanes 0..3=T, 4..9=H, 10..15=W)
        if cutlass.const_expr(self.is_3d):
            axis = Int32(2)
            if half_lane < Int32(4):
                axis = Int32(0)
            elif half_lane < Int32(10):
                axis = Int32(1)
            pos_i = _ld_global_nc_i64(Int64(rope_pos.toint()) + (Int64(tok) * Int64(3) + Int64(axis)) * Int64(8))
        else:
            pos_i = _ld_global_nc_i64(Int64(rope_pos.toint()) + Int64(tok * 8))
        if pos_i < Int64(0):
            pos_i = Int64(0)
        pos_f = Float32(pos_i)

        # Precompute 4 BF16-rounded cos/sin values once per token in registers.
        freq_base = Int64(inv_freq.toint()) + Int64(half_lane * 16)
        c_v = cute.make_rmem_tensor((4,), Float32)
        s_v = cute.make_rmem_tensor((4,), Float32)
        for i in cutlass.range_constexpr(4):
            ang = pos_f * ld_global_nc_f32(freq_base + Int64(i * 4))
            c_v[i] = Float32(BFloat16(cute.math.cos(ang)))
            s_v[i] = Float32(BFloat16(cute.math.sin(ang)))

        qkv_row = Int64(qkv.toint()) + Int64(tok) * Int64(2560 * 2)

        if warp < Int32(4):
            q_elem_bytes = 1 if self.q_fp8 else 2
            q_row_base = Int64(q_out.toint()) + Int64(tok) * Int64(2048 * q_elem_bytes)
            for hi in cutlass.range_constexpr(4):
                head = warp * Int32(4) + Int32(hi)
                src = qkv_row + Int64(head * 128 * 2 + lane * 8)
                u0, u1 = ld_global_v2_u32(src)
                x0, x1 = _unpack_bf16x2_to_f32x2(u0)
                x2, x3 = _unpack_bf16x2_to_f32x2(u1)
                p0 = _shfl_xor_f32(x0, Int32(16))
                p1 = _shfl_xor_f32(x1, Int32(16))
                p2 = _shfl_xor_f32(x2, Int32(16))
                p3 = _shfl_xor_f32(x3, Int32(16))
                if in_first_half:
                    p0, p1, p2, p3 = -p0, -p1, -p2, -p3
                r0 = Float32(BFloat16(Float32(BFloat16(x0 * c_v[0])) + Float32(BFloat16(p0 * s_v[0]))))
                r1 = Float32(BFloat16(Float32(BFloat16(x1 * c_v[1])) + Float32(BFloat16(p1 * s_v[1]))))
                r2 = Float32(BFloat16(Float32(BFloat16(x2 * c_v[2])) + Float32(BFloat16(p2 * s_v[2]))))
                r3 = Float32(BFloat16(Float32(BFloat16(x3 * c_v[3])) + Float32(BFloat16(p3 * s_v[3]))))
                if cutlass.const_expr(self.q_fp8):
                    st_global_u32(q_row_base + Int64(head * 128 + lane * 4), cvt_f32x4_to_e4m3x4(r0, r1, r2, r3))
                else:
                    st_global_v2_u32(
                        q_row_base + Int64(head * 128 * 2 + lane * 8),
                        _pack_f32x2_to_bf16x2_exact(r0, r1),
                        _pack_f32x2_to_bf16x2_exact(r2, r3),
                    )
        else:
            sl = _ld_global_nc_i64(Int64(slots.toint()) + Int64(tok * 8))
            if sl >= Int64(0):
                kh = warp - Int32(4)
                k_src = qkv_row + Int64((2048 + kh * 128) * 2 + lane * 8)
                v_src = qkv_row + Int64((2304 + kh * 128) * 2 + lane * 8)
                ku0, ku1 = ld_global_v2_u32(k_src)
                vu0, vu1 = ld_global_v2_u32(v_src)
                k0, k1 = _unpack_bf16x2_to_f32x2(ku0)
                k2, k3 = _unpack_bf16x2_to_f32x2(ku1)
                pk0 = _shfl_xor_f32(k0, Int32(16))
                pk1 = _shfl_xor_f32(k1, Int32(16))
                pk2 = _shfl_xor_f32(k2, Int32(16))
                pk3 = _shfl_xor_f32(k3, Int32(16))
                if in_first_half:
                    pk0, pk1, pk2, pk3 = -pk0, -pk1, -pk2, -pk3
                rk0 = Float32(BFloat16(Float32(BFloat16(k0 * c_v[0])) + Float32(BFloat16(pk0 * s_v[0]))))
                rk1 = Float32(BFloat16(Float32(BFloat16(k1 * c_v[1])) + Float32(BFloat16(pk1 * s_v[1]))))
                rk2 = Float32(BFloat16(Float32(BFloat16(k2 * c_v[2])) + Float32(BFloat16(pk2 * s_v[2]))))
                rk3 = Float32(BFloat16(Float32(BFloat16(k3 * c_v[3])) + Float32(BFloat16(pk3 * s_v[3]))))
                if cutlass.const_expr(self.kv_fp8):
                    kv_off = (sl * Int64(2) + Int64(kh)) * Int64(128) + Int64(lane * 4)
                    st_global_u32(Int64(k_cache.toint()) + kv_off, cvt_f32x4_to_e4m3x4(rk0, rk1, rk2, rk3))
                    v0, v1 = _unpack_bf16x2_to_f32x2(vu0)
                    v2, v3 = _unpack_bf16x2_to_f32x2(vu1)
                    st_global_u32(Int64(v_cache.toint()) + kv_off, cvt_f32x4_to_e4m3x4(v0, v1, v2, v3))
                else:
                    kv_off = (sl * Int64(2) + Int64(kh)) * Int64(128 * 2) + Int64(lane * 8)
                    st_global_v2_u32(
                        Int64(k_cache.toint()) + kv_off,
                        _pack_f32x2_to_bf16x2_exact(rk0, rk1),
                        _pack_f32x2_to_bf16x2_exact(rk2, rk3),
                    )
                    st_global_v2_u32(Int64(v_cache.toint()) + kv_off, vu0, vu1)

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_llm_qkv_mrope(device: torch.device, is_3d: bool, kv_fp8: bool, q_fp8: bool):
    key = ("paddle_llm_qkv_mrope_v1", torch.cuda.get_device_capability(device), bool(is_3d), bool(kv_fp8), bool(q_fp8))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            q_t = Uint8 if q_fp8 else BFloat16
            kv_t = Uint8 if kv_fp8 else BFloat16
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _PaddleLLMQKVMRoPEKVWrite(is_3d, kv_fp8, q_fp8),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Int64, 8),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(Int64, 8),
                    _dummy_ptr(q_t, 16),
                    _dummy_ptr(kv_t, 16),
                    _dummy_ptr(kv_t, 16),
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("paddle.llm_qkv_mrope", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_paddle::llm_qkv_mrope_kv_write", mutates_args=("q_out", "k_cache", "v_cache"))
def _op_llm_qkv_mrope(
    qkv: torch.Tensor,
    rope_pos: torch.Tensor,
    inv_freq: torch.Tensor,
    slots: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    is_3d: bool,
    kv_fp8: bool,
    q_fp8: bool,
) -> None:
    compiled = _get_llm_qkv_mrope(qkv.device, is_3d, kv_fp8, q_fp8)
    q_t = Uint8 if q_fp8 else BFloat16
    kv_t = Uint8 if kv_fp8 else BFloat16
    with torch.cuda.device(qkv.device):
        run_compiled(
            compiled,
            (
                _ptr(qkv, BFloat16, 16),
                _ptr(rope_pos, Int64, 8),
                _ptr(inv_freq, Float32, 16),
                _ptr(slots, Int64, 8),
                _ptr(q_out, q_t, 16),
                _ptr(k_cache, kv_t, 16),
                _ptr(v_cache, kv_t, 16),
                Int32(qkv.shape[0]),
                current_cuda_stream(),
            ),
        )


@_op_llm_qkv_mrope.register_fake
def _fake_llm_qkv_mrope(qkv, rope_pos, inv_freq, slots, q_out, k_cache, v_cache, is_3d, kv_fp8, q_fp8) -> None:
    pass


def cute_paddle_llm_qkv_mrope_kv_write(
    qkv: torch.Tensor,
    rope_pos: torch.Tensor,
    inv_freq: torch.Tensor,
    slots: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> None:
    is_3d = rope_pos.ndim == 2 and rope_pos.shape[-1] == 3
    kv_fp8 = k_cache.dtype == torch.float8_e4m3fn
    q_fp8 = q_out.dtype == torch.float8_e4m3fn
    _op_llm_qkv_mrope(
        qkv,
        rope_pos.contiguous(),
        inv_freq,
        slots,
        q_out,
        k_cache,
        v_cache,
        is_3d,
        kv_fp8,
        q_fp8,
    )


# ---------------------------------------------------------------------------
# 8. LLM Optional Residual + Standard Ernie4_5RMSNorm(1024, 1e-5) + Direct MXFP8 Quant
# ---------------------------------------------------------------------------
class _PaddleResidualRMSNorm1024MXFP8:
    """1 CTA = 1 token (block=128 = 4 warps x 8 elems = 1024 = 8 k_tiles), standard `* g` RMSNorm."""

    def __init__(self, add_residual: bool, eps: float = 1e-5):
        self.add_residual = bool(add_residual)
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
        num_rows: Int32,
        padded_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(residual, update, weight, q_out, scale_rows, scale_mma, num_rows, padded_rows).launch(
            grid=(padded_rows, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        residual: cute.Pointer,
        update: cute.Pointer,
        weight: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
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
            r_p = (r0, r1, r2, r3)

            vals = cute.make_rmem_tensor((8,), Float32)
            ss = Float32(0.0)
            if cutlass.const_expr(self.add_residual):
                u0, u1, u2, u3 = ld_global_v4_u32(Int64(update.toint()) + row_bf16)
                u_p = (u0, u1, u2, u3)
                h_out = cute.make_rmem_tensor((4,), Uint32)
                for i in cutlass.range_constexpr(4):
                    a0, a1 = _unpack_bf16x2_to_f32x2(r_p[i])
                    b0, b1 = _unpack_bf16x2_to_f32x2(u_p[i])
                    hp = _pack_f32x2_to_bf16x2_exact(a0 + b0, a1 + b1)
                    h_out[i] = hp
                    h0, h1 = _unpack_bf16x2_to_f32x2(hp)
                    vals[2 * i] = h0
                    vals[2 * i + 1] = h1
                    ss = ss + h0 * h0 + h1 * h1
                st_global_v4_u32(Int64(residual.toint()) + row_bf16, h_out[0], h_out[1], h_out[2], h_out[3])
            else:
                for i in cutlass.range_constexpr(4):
                    h0, h1 = _unpack_bf16x2_to_f32x2(r_p[i])
                    vals[2 * i] = h0
                    vals[2 * i + 1] = h1
                    ss = ss + h0 * h0 + h1 * h1

            for off in (16, 8, 4, 2, 1):
                ss = ss + _shfl_xor_f32(ss, Int32(off))
            if lane == Int32(0):
                warp_buf[warp] = ss
            cute.arch.sync_threads()

            inv_rms = cute.math.rsqrt(
                (warp_buf[0] + warp_buf[1] + warp_buf[2] + warp_buf[3]) * Float32(1.0 / 1024.0) + Float32(self.eps),
                fastmath=False,
            )

            w0, w1, w2, w3 = ld_global_nc_v4_u32(Int64(weight.toint()) + Int64(tid * 16))
            w_p = (w0, w1, w2, w3)
            q_vals = cute.make_rmem_tensor((8,), Float32)
            for i in cutlass.range_constexpr(4):
                g0, g1 = _unpack_bf16x2_to_f32x2(w_p[i])
                n0 = Float32(BFloat16(vals[2 * i] * inv_rms))
                n1 = Float32(BFloat16(vals[2 * i + 1] * inv_rms))
                yp = _pack_f32x2_to_bf16x2_exact(n0 * g0, n1 * g1)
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


def _get_residual_rmsnorm_mxfp8(device: torch.device, add_residual: bool, eps: float):
    key = ("paddle_res_rmsnorm_1024_mxfp8_v1", torch.cuda.get_device_capability(device), bool(add_residual), float(eps))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _PaddleResidualRMSNorm1024MXFP8(add_residual, eps),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 16),
                    Int32(1),
                    Int32(128),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("paddle.res_rmsnorm_1024_mxfp8", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op(
    "flare_paddle::residual_rmsnorm_1024_mxfp8",
    mutates_args=("residual", "q_out", "scale_rows", "scale_mma"),
)
def _op_residual_rmsnorm_mxfp8(
    residual: torch.Tensor,
    update: torch.Tensor | None,
    weight: torch.Tensor,
    q_out: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    eps: float,
) -> None:
    add_res = update is not None
    compiled = _get_residual_rmsnorm_mxfp8(residual.device, add_res, eps)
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
                _ptr(q_out, Uint8, 16),
                _ptr(scale_rows, Uint8, 16),
                _ptr(scale_mma, Uint8, 16),
                Int32(num_rows),
                Int32(padded_rows),
                current_cuda_stream(),
            ),
        )


@_op_residual_rmsnorm_mxfp8.register_fake
def _fake_residual_rmsnorm_mxfp8(residual, update, weight, q_out, scale_rows, scale_mma, eps) -> None:
    pass


def cute_paddle_residual_rmsnorm_1024_mxfp8(
    residual: torch.Tensor,
    update: torch.Tensor | None,
    weight: torch.Tensor,
    q_out: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    *,
    eps: float = 1e-5,
) -> None:
    _op_residual_rmsnorm_mxfp8(residual, update, weight, q_out, scale_rows, scale_mma, float(eps))


# ---------------------------------------------------------------------------
# 9. Vision QKV Split (+ Optional Bias) + 2D RoPE -> FP8 E4M3FN Zero-Padded to D=128
# ---------------------------------------------------------------------------
class _PaddleVisionQKVRopeSplit72FP8Pad128:
    """1 CTA = 1 patch (block=128 = 4 warps x 4 heads = 16 heads).
    Lanes 0..17 compute exact FP32 bias + 2D Axial RoPE -> direct E4M3FN bytes [0..71].
    Lanes 18..23 (6 lanes x 4 bytes = 24 bytes) zero-pad active-slice cols [72..95] in parallel.
    """

    def __init__(self, add_bias: bool):
        self.add_bias = bool(add_bias)

    @cute.jit
    def __call__(
        self,
        qkv: cute.Pointer,
        qkv_bias: cute.Pointer,
        cos_ptr: cute.Pointer,
        sin_ptr: cute.Pointer,
        q_out: cute.Pointer,
        k_out: cute.Pointer,
        v_out: cute.Pointer,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(qkv, qkv_bias, cos_ptr, sin_ptr, q_out, k_out, v_out, num_tokens).launch(
            grid=(num_tokens, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        qkv: cute.Pointer,
        qkv_bias: cute.Pointer,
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

        q_row = Int64(q_out.toint()) + Int64(tok) * Int64(16 * 128)
        k_row = Int64(k_out.toint()) + Int64(tok) * Int64(16 * 128)
        v_row = Int64(v_out.toint()) + Int64(tok) * Int64(16 * 128)

        if lane < Int32(18):
            cs_off = Int64(tok) * Int64(36 * 4) + Int64(lane * 8)
            c0 = ld_global_nc_f32(Int64(cos_ptr.toint()) + cs_off)
            c1 = ld_global_nc_f32(Int64(cos_ptr.toint()) + cs_off + Int64(4))
            s0 = ld_global_nc_f32(Int64(sin_ptr.toint()) + cs_off)
            s1 = ld_global_nc_f32(Int64(sin_ptr.toint()) + cs_off + Int64(4))

            qkv_row = Int64(qkv.toint()) + Int64(tok) * Int64(3456 * 2)
            qb_base = Int64(qkv_bias.toint())

            lo_in = Int64(lane * 4)
            hi_in = Int64(72 + lane * 4)
            lo_f8 = Int64(lane * 2)
            hi_f8 = Int64(36 + lane * 2)

            for hi in cutlass.range_constexpr(4):
                head = warp * Int32(4) + Int32(hi)
                h_in = Int64(head * 72 * 2)
                h_out = Int64(head * 128)

                # Q
                qa0, qa1 = _unpack_bf16x2_to_f32x2(ld_global_u32(qkv_row + h_in + lo_in))
                qb0, qb1 = _unpack_bf16x2_to_f32x2(ld_global_u32(qkv_row + h_in + hi_in))
                if cutlass.const_expr(self.add_bias):
                    ba0, ba1 = _unpack_bf16x2_to_f32x2(ld_global_nc_u32(qb_base + h_in + lo_in))
                    bb0, bb1 = _unpack_bf16x2_to_f32x2(ld_global_nc_u32(qb_base + h_in + hi_in))
                    qa0, qa1 = _unpack_bf16x2_to_f32x2(_pack_f32x2_to_bf16x2_exact(qa0 + ba0, qa1 + ba1))
                    qb0, qb1 = _unpack_bf16x2_to_f32x2(_pack_f32x2_to_bf16x2_exact(qb0 + bb0, qb1 + bb1))
                rq0 = qa0 * c0 - qb0 * s0
                rq1 = qa1 * c1 - qb1 * s1
                rq2 = qb0 * c0 + qa0 * s0
                rq3 = qb1 * c1 + qa1 * s1
                q_lo16 = (Uint16(cvt_f32_to_e4m3(rq1)) << Uint16(8)) | Uint16(cvt_f32_to_e4m3(rq0))
                q_hi16 = (Uint16(cvt_f32_to_e4m3(rq3)) << Uint16(8)) | Uint16(cvt_f32_to_e4m3(rq2))
                st_global_u16(q_row + h_out + lo_f8, q_lo16)
                st_global_u16(q_row + h_out + hi_f8, q_hi16)

                # K
                k_in = Int64(1152 * 2) + h_in
                ka0, ka1 = _unpack_bf16x2_to_f32x2(ld_global_u32(qkv_row + k_in + lo_in))
                kb0, kb1 = _unpack_bf16x2_to_f32x2(ld_global_u32(qkv_row + k_in + hi_in))
                if cutlass.const_expr(self.add_bias):
                    ba0, ba1 = _unpack_bf16x2_to_f32x2(ld_global_nc_u32(qb_base + k_in + lo_in))
                    bb0, bb1 = _unpack_bf16x2_to_f32x2(ld_global_nc_u32(qb_base + k_in + hi_in))
                    ka0, ka1 = _unpack_bf16x2_to_f32x2(_pack_f32x2_to_bf16x2_exact(ka0 + ba0, ka1 + ba1))
                    kb0, kb1 = _unpack_bf16x2_to_f32x2(_pack_f32x2_to_bf16x2_exact(kb0 + bb0, kb1 + bb1))
                rk0 = ka0 * c0 - kb0 * s0
                rk1 = ka1 * c1 - kb1 * s1
                rk2 = kb0 * c0 + ka0 * s0
                rk3 = kb1 * c1 + ka1 * s1
                k_lo16 = (Uint16(cvt_f32_to_e4m3(rk1)) << Uint16(8)) | Uint16(cvt_f32_to_e4m3(rk0))
                k_hi16 = (Uint16(cvt_f32_to_e4m3(rk3)) << Uint16(8)) | Uint16(cvt_f32_to_e4m3(rk2))
                st_global_u16(k_row + h_out + lo_f8, k_lo16)
                st_global_u16(k_row + h_out + hi_f8, k_hi16)

                # V
                v_in = Int64(2304 * 2) + h_in
                va0, va1 = _unpack_bf16x2_to_f32x2(ld_global_u32(qkv_row + v_in + lo_in))
                vb0, vb1 = _unpack_bf16x2_to_f32x2(ld_global_u32(qkv_row + v_in + hi_in))
                if cutlass.const_expr(self.add_bias):
                    ba0, ba1 = _unpack_bf16x2_to_f32x2(ld_global_nc_u32(qb_base + v_in + lo_in))
                    bb0, bb1 = _unpack_bf16x2_to_f32x2(ld_global_nc_u32(qb_base + v_in + hi_in))
                    va0, va1 = va0 + ba0, va1 + ba1
                    vb0, vb1 = vb0 + bb0, vb1 + bb1
                v_lo16 = (Uint16(cvt_f32_to_e4m3(va1)) << Uint16(8)) | Uint16(cvt_f32_to_e4m3(va0))
                v_hi16 = (Uint16(cvt_f32_to_e4m3(vb1)) << Uint16(8)) | Uint16(cvt_f32_to_e4m3(vb0))
                st_global_u16(v_row + h_out + lo_f8, v_lo16)
                st_global_u16(v_row + h_out + hi_f8, v_hi16)
        elif lane < Int32(24):
            # Active-slice s128b FMHA reads Q/K cols 0..95 (3 x 32) and V cols 0..79 (5 x 16);
            # cols 96..127 are outside the active head slice, avoiding unnecessary zero-pad stores.
            pad_off = Int64(72 + (lane - Int32(18)) * Int32(4))
            for hi in cutlass.range_constexpr(4):
                head = warp * Int32(4) + Int32(hi)
                h_out = Int64(head * 128) + pad_off
                st_global_u32(q_row + h_out, Uint32(0))
                st_global_u32(k_row + h_out, Uint32(0))
                st_global_u32(v_row + h_out, Uint32(0))

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_vision_qkv_rope_fp8_pad128(device: torch.device, add_bias: bool):
    key = ("paddle_vision_qkv_rope72_fp8_pad128_v2", torch.cuda.get_device_capability(device), bool(add_bias))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _PaddleVisionQKVRopeSplit72FP8Pad128(add_bias),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 16),
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("paddle.vision_qkv_rope72_fp8_pad128", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op(
    "flare_paddle::vision_qkv_rope_split_72_fp8_pad128",
    mutates_args=("q_out", "k_out", "v_out"),
)
def _op_vision_qkv_rope_fp8_pad128(
    qkv: torch.Tensor,
    qkv_bias: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
) -> None:
    add_bias = qkv_bias is not None
    compiled = _get_vision_qkv_rope_fp8_pad128(qkv.device, add_bias)
    qb = qkv_bias if add_bias else qkv
    with torch.cuda.device(qkv.device):
        run_compiled(
            compiled,
            (
                _ptr(qkv, BFloat16, 16),
                _ptr(qb, BFloat16, 16),
                _ptr(cos, Float32, 16),
                _ptr(sin, Float32, 16),
                _ptr(q_out, Uint8, 16),
                _ptr(k_out, Uint8, 16),
                _ptr(v_out, Uint8, 16),
                Int32(int(qkv.shape[0])),
                current_cuda_stream(),
            ),
        )


@_op_vision_qkv_rope_fp8_pad128.register_fake
def _fake_vision_qkv_rope_fp8_pad128(qkv, qkv_bias, cos, sin, q_out, k_out, v_out) -> None:
    pass


def cute_paddle_vision_qkv_rope_split_72_fp8_pad128(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    *,
    qkv_bias: torch.Tensor | None = None,
) -> None:
    _op_vision_qkv_rope_fp8_pad128(qkv, qkv_bias, cos, sin, q_out, k_out, v_out)


def validate_fp8_vision_attn_support(device: torch.device) -> None:
    """Fail closed when SM120 FP8 active-slice vision FMHA is unavailable."""
    cap = torch.cuda.get_device_capability(device)
    if cap != (12, 0):
        raise ValueError(
            f"PaddleOCR-VL FP8 vision attention (*-fp8vit scopes) requires SM120 (12, 0), got SM{cap[0]}{cap[1]}; "
            "use a BF16-attention vision scope such as bf16kv or bf16kv-bf16vit"
        )
    from flashinfer.cute_dsl.attention.fmha.sm120 import compile_sm120_fmha_fp8_ragged_kernel

    if "valid_head_dim" not in inspect.signature(compile_sm120_fmha_fp8_ragged_kernel).parameters:
        raise RuntimeError(
            "PaddleOCR-VL FP8 vision attention (*-fp8vit scopes) requires FlashInfer "
            "compile_sm120_fmha_fp8_ragged_kernel(..., valid_head_dim=72) support "
            "(local-inference-lab/flashinfer#643); use a BF16-attention vision scope such as "
            "bf16kv or bf16kv-bf16vit"
        )


def _get_vision_fp8_fmha(device: torch.device):
    """Compile and cache the SM120 FP8 ragged active-slice D=72 vision FMHA kernel."""
    from .config import VISION_HEAD_DIM, VISION_HEAD_DIM_PAD, VISION_HEADS

    validate_fp8_vision_attn_support(device)
    key = ("paddle_vision_fp8_fmha_d72_v1", torch.cuda.get_device_capability(device))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            from flashinfer.cute_dsl.attention.fmha.sm120 import compile_sm120_fmha_fp8_ragged_kernel

            with torch.cuda.device(device):
                compiled = compile_sm120_fmha_fp8_ragged_kernel(
                    in_dtype=torch.float8_e4m3fn,
                    out_dtype=torch.bfloat16,
                    num_qo_heads=VISION_HEADS,
                    num_kv_heads=VISION_HEADS,
                    head_dim=VISION_HEAD_DIM_PAD,
                    is_causal=False,
                    kv_tile=128,
                    q_tile=128,
                    device=device,
                    balanced_scheduler=False,
                    valid_head_dim=VISION_HEAD_DIM,
                )
            _CACHE[key] = compiled
        return compiled


# ---------------------------------------------------------------------------
# 11. Fused Post-ViT Double LN (1152) -> Direct 2x2 Merged MXFP8 [cap//4, 4608]
# ---------------------------------------------------------------------------
class _PaddlePostVitDoubleLN1152MXFP8:
    """Fuses L26 res+fc2_b -> post_ln(1e-6) -> mlp_AR.pre_norm(1e-5) -> direct MXFP8 [cap//4, 4608].
    1152 / 128 = 9 exact k_tiles per patch -> 36 exact k_tiles per 4-patch merged row (ZERO cross-patch sync!).
    """

    def __init__(self, add_fc2_bias: bool):
        self.add_fc2_bias = bool(add_fc2_bias)
        self.k_tiles = 36

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        fc2_out: cute.Pointer,
        fc2_bias: cute.Pointer,
        post_w: cute.Pointer,
        post_b: cute.Pointer,
        pre_w: cute.Pointer,
        pre_b: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
        padded_grid_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            residual, fc2_out, fc2_bias, post_w, post_b, pre_w, pre_b,
            q_out, scale_rows, scale_mma, num_rows,
        ).launch(grid=(padded_grid_rows, 1, 1), block=(160, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        residual: cute.Pointer,
        fc2_out: cute.Pointer,
        fc2_bias: cute.Pointer,
        post_w: cute.Pointer,
        post_b: cute.Pointer,
        pre_w: cute.Pointer,
        pre_b: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        smem = cutlass.utils.SmemAllocator()
        warp_buf = smem.allocate_tensor(Float32, cute.make_layout((10,)), byte_alignment=16)

        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        m_row = row >> Int32(2)
        sub_p = row & Int32(3)
        row_tile = Int64(m_row // Int32(128))
        row_in_tile = m_row % Int32(128)
        lane32 = row_in_tile % Int32(32)
        quarter = row_in_tile // Int32(32)
        mma_base = Int64(scale_mma.toint())

        if row < num_rows:
            vals = cute.make_rmem_tensor((8,), Float32)
            s1 = Float32(0.0)
            row_bf16 = Int64(row) * Int64(1152 * 2) + Int64(tid * 16)
            if tid < Int32(144):
                r0, r1, r2, r3 = ld_global_v4_u32(Int64(residual.toint()) + row_bf16)
                u0, u1, u2, u3 = ld_global_v4_u32(Int64(fc2_out.toint()) + row_bf16)
                r_p = (r0, r1, r2, r3)
                u_p = (u0, u1, u2, u3)
                if cutlass.const_expr(self.add_fc2_bias):
                    fb0, fb1, fb2, fb3 = ld_global_nc_v4_u32(Int64(fc2_bias.toint()) + Int64(tid * 16))
                    fb_p = (fb0, fb1, fb2, fb3)
                    for i in cutlass.range_constexpr(4):
                        a0, a1 = _unpack_bf16x2_to_f32x2(r_p[i])
                        b0, b1 = _unpack_bf16x2_to_f32x2(u_p[i])
                        c0, c1 = _unpack_bf16x2_to_f32x2(fb_p[i])
                        up = _pack_f32x2_to_bf16x2_exact(b0 + c0, b1 + c1)
                        ub0, ub1 = _unpack_bf16x2_to_f32x2(up)
                        hp = _pack_f32x2_to_bf16x2_exact(a0 + ub0, a1 + ub1)
                        h0, h1 = _unpack_bf16x2_to_f32x2(hp)
                        vals[2 * i], vals[2 * i + 1] = h0, h1
                        s1 = s1 + h0 + h1
                else:
                    for i in cutlass.range_constexpr(4):
                        a0, a1 = _unpack_bf16x2_to_f32x2(r_p[i])
                        b0, b1 = _unpack_bf16x2_to_f32x2(u_p[i])
                        hp = _pack_f32x2_to_bf16x2_exact(a0 + b0, a1 + b1)
                        h0, h1 = _unpack_bf16x2_to_f32x2(hp)
                        vals[2 * i], vals[2 * i + 1] = h0, h1
                        s1 = s1 + h0 + h1

            for off in (16, 8, 4, 2, 1):
                s1 = s1 + _shfl_xor_f32(s1, Int32(off))
            if lane == Int32(0):
                warp_buf[warp] = s1
            cute.arch.sync_threads()
            mean1 = (warp_buf[0] + warp_buf[1] + warp_buf[2] + warp_buf[3] + warp_buf[4]) * Float32(1.0 / 1152.0)

            sq1 = Float32(0.0)
            if tid < Int32(144):
                for i in cutlass.range_constexpr(8):
                    d = vals[i] - mean1
                    vals[i] = d
                    sq1 = sq1 + d * d
            for off in (16, 8, 4, 2, 1):
                sq1 = sq1 + _shfl_xor_f32(sq1, Int32(off))
            if lane == Int32(0):
                warp_buf[Int32(5) + warp] = sq1
            cute.arch.sync_threads()
            inv1 = cute.math.rsqrt(
                (warp_buf[5] + warp_buf[6] + warp_buf[7] + warp_buf[8] + warp_buf[9]) * Float32(1.0 / 1152.0)
                + Float32(1e-6),
                fastmath=False,
            )

            s2 = Float32(0.0)
            if tid < Int32(144):
                w_off = Int64(tid * 16)
                pw0, pw1, pw2, pw3 = ld_global_nc_v4_u32(Int64(post_w.toint()) + w_off)
                pb0, pb1, pb2, pb3 = ld_global_nc_v4_u32(Int64(post_b.toint()) + w_off)
                pw_p = (pw0, pw1, pw2, pw3)
                pb_p = (pb0, pb1, pb2, pb3)
                for i in cutlass.range_constexpr(4):
                    g0, g1 = _unpack_bf16x2_to_f32x2(pw_p[i])
                    bi0, bi1 = _unpack_bf16x2_to_f32x2(pb_p[i])
                    yp = _pack_f32x2_to_bf16x2_exact(
                        vals[2 * i] * inv1 * g0 + bi0, vals[2 * i + 1] * inv1 * g1 + bi1
                    )
                    y0, y1 = _unpack_bf16x2_to_f32x2(yp)
                    vals[2 * i], vals[2 * i + 1] = y0, y1
                    s2 = s2 + y0 + y1

            for off in (16, 8, 4, 2, 1):
                s2 = s2 + _shfl_xor_f32(s2, Int32(off))
            if lane == Int32(0):
                warp_buf[warp] = s2
            cute.arch.sync_threads()
            mean2 = (warp_buf[0] + warp_buf[1] + warp_buf[2] + warp_buf[3] + warp_buf[4]) * Float32(1.0 / 1152.0)

            sq2 = Float32(0.0)
            if tid < Int32(144):
                for i in cutlass.range_constexpr(8):
                    d = vals[i] - mean2
                    vals[i] = d
                    sq2 = sq2 + d * d
            for off in (16, 8, 4, 2, 1):
                sq2 = sq2 + _shfl_xor_f32(sq2, Int32(off))
            if lane == Int32(0):
                warp_buf[Int32(5) + warp] = sq2
            cute.arch.sync_threads()
            inv2 = cute.math.rsqrt(
                (warp_buf[5] + warp_buf[6] + warp_buf[7] + warp_buf[8] + warp_buf[9]) * Float32(1.0 / 1152.0)
                + Float32(1e-5),
                fastmath=False,
            )

            q_vals = cute.make_rmem_tensor((8,), Float32)
            local_amax = Float32(0.0)
            if tid < Int32(144):
                w_off = Int64(tid * 16)
                mw0, mw1, mw2, mw3 = ld_global_nc_v4_u32(Int64(pre_w.toint()) + w_off)
                mb0, mb1, mb2, mb3 = ld_global_nc_v4_u32(Int64(pre_b.toint()) + w_off)
                mw_p = (mw0, mw1, mw2, mw3)
                mb_p = (mb0, mb1, mb2, mb3)
                for i in cutlass.range_constexpr(4):
                    g0, g1 = _unpack_bf16x2_to_f32x2(mw_p[i])
                    bi0, bi1 = _unpack_bf16x2_to_f32x2(mb_p[i])
                    yp = _pack_f32x2_to_bf16x2_exact(
                        vals[2 * i] * inv2 * g0 + bi0, vals[2 * i + 1] * inv2 * g1 + bi1
                    )
                    y0, y1 = _unpack_bf16x2_to_f32x2(yp)
                    q_vals[2 * i], q_vals[2 * i + 1] = y0, y1
                    local_amax = fmax_f32(local_amax, fmax_f32(fabs_f32(y0), fabs_f32(y1)))

            blk_amax = fmax_f32(local_amax, _shfl_xor_f32(local_amax, Int32(1)))
            blk_amax = fmax_f32(blk_amax, _shfl_xor_f32(blk_amax, Int32(2)))
            sb = Uint32(_UE8M0_ONE)
            _, sb = pow2_ceil_ue8m0(blk_amax * Float32(1.0 / FLOAT8_E4M3_MAX))
            if blk_amax == Float32(0.0):
                sb = Uint32(_UE8M0_ONE)
            inv_s = ue8m0_to_output_scale(sb)

            if tid < Int32(144):
                p_lo = cvt_f32x4_to_e4m3x4(
                    q_vals[0] * inv_s, q_vals[1] * inv_s, q_vals[2] * inv_s, q_vals[3] * inv_s
                )
                p_hi = cvt_f32x4_to_e4m3x4(
                    q_vals[4] * inv_s, q_vals[5] * inv_s, q_vals[6] * inv_s, q_vals[7] * inv_s
                )
                packed64 = (Uint64(p_hi) << Uint64(32)) | Uint64(p_lo)
                q_dst = Int64(q_out.toint()) + Int64(m_row) * Int64(4608) + Int64(sub_p * 1152 + tid * 8)
                st_global_u64(q_dst, packed64)

            sb_1 = _shfl_xor_u32(sb, Int32(4))
            pair = sb | (sb_1 << Uint32(8))
            pair_hi = _shfl_xor_u32(pair, Int32(8))
            packed4 = pair | (pair_hi << Uint32(16))

            if (tid < Int32(144)) & ((tid & Int32(15)) == Int32(0)):
                tile_k = sub_p * Int32(9) + (tid >> Int32(4))
                sf_off = (
                    row_tile * Int64(self.k_tiles * 512)
                    + Int64(tile_k) * Int64(512)
                    + Int64(lane32 * Int32(16) + quarter * Int32(4))
                )
                st_global_u32(mma_base + sf_off, packed4)
                st_global_u32(Int64(scale_rows.toint()) + Int64(m_row) * Int64(144) + Int64(tile_k * 4), packed4)
        else:
            if (sub_p == Int32(0)) & (tid < Int32(36)):
                sf_off = (
                    row_tile * Int64(self.k_tiles * 512)
                    + Int64(tid) * Int64(512)
                    + Int64(lane32 * Int32(16) + quarter * Int32(4))
                )
                st_global_u32(mma_base + sf_off, Uint32(_UE8M0_ONE_X4))

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_post_vit_double_ln_mxfp8(device: torch.device, add_fc2_bias: bool):
    key = ("paddle_post_vit_double_ln_1152_mxfp8_v1", torch.cuda.get_device_capability(device), bool(add_fc2_bias))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _PaddlePostVitDoubleLN1152MXFP8(add_fc2_bias),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 16),
                    Int32(4),
                    Int32(512),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("paddle.post_vit_double_ln_1152_mxfp8", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op(
    "flare_paddle::post_vit_double_ln_1152_mxfp8",
    mutates_args=("q_out", "scale_rows", "scale_mma"),
)
def _op_post_vit_double_ln_mxfp8(
    residual: torch.Tensor,
    fc2_out: torch.Tensor,
    fc2_bias: torch.Tensor | None,
    post_w: torch.Tensor,
    post_b: torch.Tensor,
    pre_w: torch.Tensor,
    pre_b: torch.Tensor,
    q_out: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
) -> None:
    add_b = fc2_bias is not None
    compiled = _get_post_vit_double_ln_mxfp8(residual.device, add_b)
    num_rows = int(residual.shape[0])
    padded_m_rows = ((num_rows // 4 + 127) // 128) * 128
    fb = fc2_bias if add_b else post_b
    with torch.cuda.device(residual.device):
        run_compiled(
            compiled,
            (
                _ptr(residual, BFloat16, 16),
                _ptr(fc2_out, BFloat16, 16),
                _ptr(fb, BFloat16, 16),
                _ptr(post_w, BFloat16, 16),
                _ptr(post_b, BFloat16, 16),
                _ptr(pre_w, BFloat16, 16),
                _ptr(pre_b, BFloat16, 16),
                _ptr(q_out, Uint8, 16),
                _ptr(scale_rows, Uint8, 16),
                _ptr(scale_mma, Uint8, 16),
                Int32(num_rows),
                Int32(padded_m_rows * 4),
                current_cuda_stream(),
            ),
        )


@_op_post_vit_double_ln_mxfp8.register_fake
def _fake_post_vit_double_ln_mxfp8(residual, fc2_out, fc2_bias, post_w, post_b, pre_w, pre_b, q_out, scale_rows, scale_mma) -> None:
    pass


def cute_paddle_post_vit_double_ln_1152_mxfp8(
    residual: torch.Tensor,
    fc2_out: torch.Tensor,
    post_w: torch.Tensor,
    post_b: torch.Tensor,
    pre_w: torch.Tensor,
    pre_b: torch.Tensor,
    q_out: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    *,
    fc2_bias: torch.Tensor | None = None,
) -> None:
    _op_post_vit_double_ln_mxfp8(residual, fc2_out, fc2_bias, post_w, post_b, pre_w, pre_b, q_out, scale_rows, scale_mma)


# ---------------------------------------------------------------------------
# 12. Vision Merger Bias + Exact GELU -> Direct MXFP8 [cap//4, 4608]
# ---------------------------------------------------------------------------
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


@cute.jit
def _gelu_exact_f32(x: Float32) -> Float32:
    # Exact GELU via Abramowitz-Stegun 7.1.26 erf(|x|/sqrt(2)) (max err < 1.5e-7 << BF16 ULP)
    z = fabs_f32(x) * Float32(0.7071067811865475)
    t = Float32(1.0) / (Float32(1.0) + Float32(0.3275911) * z)
    poly = (
        ((((Float32(1.061405429) * t - Float32(1.453152027)) * t + Float32(1.421413741)) * t - Float32(0.284496736)) * t + Float32(0.254829592))
        * t
    )
    e = _exp2_approx_f32(-(z * z) * Float32(1.4426950408889634))
    erf_abs = Float32(1.0) - poly * e
    erf_x = erf_abs
    if x < Float32(0.0):
        erf_x = -erf_abs
    return Float32(0.5) * x * (Float32(1.0) + erf_x)


class _PaddleVisionBiasGeluExactMXFP8_4608:
    """1 CTA = 1 merged row (block=576 = 36 k_tiles x 16 lanes = 4608 elems). Fused bias + exact GELU -> MXFP8."""

    def __init__(self, add_bias: bool):
        self.add_bias = bool(add_bias)
        self.k_tiles = 36

    @cute.jit
    def __call__(
        self,
        src: cute.Pointer,
        bias: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(src, bias, q_out, scale_rows, scale_mma, num_rows, padded_rows).launch(
            grid=(padded_rows, 1, 1), block=(576, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        src: cute.Pointer,
        bias: cute.Pointer,
        q_out: cute.Pointer,
        scale_rows: cute.Pointer,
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
            s0, s1, s2, s3 = ld_global_v4_u32(Int64(src.toint()) + Int64(row) * Int64(4608 * 2) + Int64(tid * 16))
            sp = (s0, s1, s2, s3)
            q_vals = cute.make_rmem_tensor((8,), Float32)
            if cutlass.const_expr(self.add_bias):
                b0, b1, b2, b3 = ld_global_nc_v4_u32(Int64(bias.toint()) + Int64(tid * 16))
                bp = (b0, b1, b2, b3)
                for i in cutlass.range_constexpr(4):
                    v0, v1 = _unpack_bf16x2_to_f32x2(sp[i])
                    bi0, bi1 = _unpack_bf16x2_to_f32x2(bp[i])
                    v0, v1 = _unpack_bf16x2_to_f32x2(_pack_f32x2_to_bf16x2_exact(v0 + bi0, v1 + bi1))
                    yp = _pack_f32x2_to_bf16x2_exact(_gelu_exact_f32(v0), _gelu_exact_f32(v1))
                    q_vals[2 * i], q_vals[2 * i + 1] = _unpack_bf16x2_to_f32x2(yp)
            else:
                for i in cutlass.range_constexpr(4):
                    v0, v1 = _unpack_bf16x2_to_f32x2(sp[i])
                    yp = _pack_f32x2_to_bf16x2_exact(_gelu_exact_f32(v0), _gelu_exact_f32(v1))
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
            st_global_u64(Int64(q_out.toint()) + Int64(row) * Int64(4608) + Int64(tid * 8), packed64)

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
                st_global_u32(Int64(scale_rows.toint()) + Int64(row) * Int64(144) + Int64(tile_k * 4), packed4)
        else:
            if tid < Int32(36):
                sf_off = (
                    row_tile * Int64(self.k_tiles * 512)
                    + Int64(tid) * Int64(512)
                    + Int64(lane32 * Int32(16) + quarter * Int32(4))
                )
                st_global_u32(mma_base + sf_off, Uint32(_UE8M0_ONE_X4))

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_vision_gelu_exact_mxfp8_4608(device: torch.device, add_bias: bool):
    key = ("paddle_vision_gelu_exact_mxfp8_4608_v1", torch.cuda.get_device_capability(device), bool(add_bias))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _PaddleVisionBiasGeluExactMXFP8_4608(add_bias),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 16),
                    Int32(1),
                    Int32(128),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("paddle.vision_gelu_exact_mxfp8_4608", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op(
    "flare_paddle::vision_gelu_exact_mxfp8_4608",
    mutates_args=("q_out", "scale_rows", "scale_mma"),
)
def _op_vision_gelu_exact_mxfp8_4608(
    src: torch.Tensor,
    bias: torch.Tensor | None,
    q_out: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
) -> None:
    add_bias = bias is not None
    compiled = _get_vision_gelu_exact_mxfp8_4608(src.device, add_bias)
    num_rows = int(src.shape[0])
    padded_rows = ((num_rows + 127) // 128) * 128
    b_t = bias if add_bias else src
    with torch.cuda.device(src.device):
        run_compiled(
            compiled,
            (
                _ptr(src, BFloat16, 16),
                _ptr(b_t, BFloat16, 16),
                _ptr(q_out, Uint8, 16),
                _ptr(scale_rows, Uint8, 16),
                _ptr(scale_mma, Uint8, 16),
                Int32(num_rows),
                Int32(padded_rows),
                current_cuda_stream(),
            ),
        )


@_op_vision_gelu_exact_mxfp8_4608.register_fake
def _fake_vision_gelu_exact_mxfp8_4608(src, bias, q_out, scale_rows, scale_mma) -> None:
    pass


def cute_paddle_vision_gelu_exact_mxfp8_4608(
    src: torch.Tensor,
    q_out: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
) -> None:
    _op_vision_gelu_exact_mxfp8_4608(src, bias, q_out, scale_rows, scale_mma)


def precompile_all(
    device: torch.device,
    *,
    include_vision: bool = True,
    include_mxfp8_llm: bool = False,
    include_mxfp8_vision: bool = False,
    include_fp8_vision_attn: bool = False,
    kv_fp8: bool = False,
    eps: float = 1e-5,
    vision_eps: float = 1e-6,
) -> None:
    """Warm all PaddleOCR-VL CuTe-DSL kernel variants before CUDA graph capture."""
    if include_vision:
        _get_vision_pos_add_batched(device)
        if include_mxfp8_vision:
            _get_vision_res_ln(device, False, False, True, vision_eps)
            _get_vision_res_ln(device, True, False, True, vision_eps)
            _get_vision_res_ln(device, True, True, True, vision_eps)
            if include_fp8_vision_attn:
                _get_vision_qkv_rope_fp8_pad128(device, True)
                _get_vision_fp8_fmha(device)
            else:
                _get_vision_qkv_rope(device, True)
            _get_vision_gelu_mxfp8(device, True)
            _get_post_vit_double_ln(device, True)
            _get_post_vit_double_ln_mxfp8(device, True)
            _get_vision_gelu_exact_mxfp8_4608(device, True)
        else:
            _get_vision_res_ln(device, False, False, False, vision_eps)
            _get_vision_res_ln(device, True, False, False, vision_eps)
            _get_vision_qkv_rope(device, False)
            _get_vision_gelu_bf16(device)
            _get_post_vit_double_ln(device, False)

    for is_3d in (False, True):
        _get_llm_qkv_mrope(device, is_3d, kv_fp8, False)
    if kv_fp8:
        for is_3d in (False, True):
            _get_llm_qkv_mrope(device, is_3d, True, True)
    if include_mxfp8_llm:
        _get_residual_rmsnorm_mxfp8(device, False, eps)
        _get_residual_rmsnorm_mxfp8(device, True, eps)
