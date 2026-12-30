# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native SM120 CuTe-DSL fused kernels for Dots.OCR (vectorized 128-bit memory ops, FP8 PTX, PDL).

Kernels for the 42-layer ViT and 28-layer Qwen2.5-1.5B LLM:
1. `cute_vision_patch_and_rope2d`: PatchMerge [P,3,2,14,14] FP32 -> [P,588] BF16 + 2D RoPE cos/sin.
2. `cute_vision_qkv_rope_split`: 1 CTA/token (4 warps x 3 heads), 0 B SMEM, 0 barriers, PDL.
3. `cute_post_trunk_rmsnorm_layernorm`: Fuses residual add + RMSNorm(1536,1e-5) + LayerNorm(1536,1e-6).
4. `cute_llm_qkv_bias_rope_kv_write`: 1 CTA/token (8 warps: 6 Q + 2 KV), hardware FP8 PTX, PDL.
5. `cute_residual_rmsnorm_mxfp8`: Fuses optional residual add + RMSNorm(1536) + block-32 MXFP8 quant
   directly into swizzled_128x4 MMA scale layout + compact scale_rows + E4M3 values without writing BF16.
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
    ld_global_nc_u32,
    ld_global_u32,
    ld_global_v4_u32,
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
from hyperflare_recipes.components import sm103_projection

_UE8M0_ONE = 0x7F
_UE8M0_ONE_X4 = 0x7F7F7F7F

_LOCK = threading.RLock()
_CACHE: dict[tuple[Any, ...], object] = {}


def supports_sm12x_fused_mxfp8(device: torch.device) -> bool:
    """Return True on SM120/SM121 GPUs where QuantizedProjection accepts pre-encoded MXFP8 rows."""
    resolved = torch.device(device)
    if resolved.type != "cuda" or sm103_projection.is_sm103(resolved):
        return False
    return torch.cuda.get_device_capability(resolved)[0] == 12


def supports_sm120_fp8_vit_attn(device: torch.device) -> bool:
    """Return True on SM120/SM121 GPUs supported by FlashInfer FP8 ragged FMHA."""
    resolved = torch.device(device)
    if resolved.type != "cuda":
        return False
    return torch.cuda.get_device_capability(resolved) in ((12, 0), (12, 1))


def _ptr(t: torch.Tensor, ctype, align: int = 16):
    return make_ptr(ctype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def _dummy_ptr(ctype, align: int = 16):
    return make_ptr(ctype, 256, cute.AddressSpace.gmem, assumed_align=align)


# ---------------------------------------------------------------------------
# 1. Vision Patch Frame-0 Extract (FP32->BF16) + 2D RoPE cos/sin Precompute
# ---------------------------------------------------------------------------
class _VisionPatchAndRope2D:
    @cute.jit
    def __call__(
        self,
        pixels_1176: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        out_588: cute.Pointer,
        cos_out: cute.Pointer,
        sin_out: cute.Pointer,
        num_patches: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            pixels_1176, positions, inv_freq, out_588, cos_out, sin_out, num_patches
        ).launch(grid=(num_patches, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        pixels_1176: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        out_588: cute.Pointer,
        cos_out: cute.Pointer,
        sin_out: cute.Pointer,
        num_patches: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()

        # Part A: Extract [row, c in 0..3, t=0, hw in 0..196] from [row, 3, 2, 196] FP32 -> [row, 588] BF16.
        # 588 / 2 = 294 bf16x2 pairs -> 256 threads do 1..2 pairs each.
        in_row_base = Int64(pixels_1176.toint()) + Int64(row) * Int64(1176 * 4)
        out_row_base = Int64(out_588.toint()) + Int64(row) * Int64(588 * 2)
        for step in cutlass.range_constexpr(2):
            pair_idx = tid + step * 256
            if pair_idx < 294:
                elem0 = pair_idx * 2
                ch = elem0 // 196
                hw = elem0 - ch * 196
                src_off = Int64((ch * 392 + hw) * 4)
                f0 = ld_global_nc_f32(in_row_base + src_off)
                f1 = ld_global_nc_f32(in_row_base + src_off + Int64(4))
                packed = _pack_f32x2_to_bf16x2_exact(f0, f1)
                st_global_u32(out_row_base + Int64(pair_idx * 4), packed)

        # Part B: Compute 2D RoPE cos/sin [row, 64] FP32 in lanes 0..63.
        if tid < 64:
            axis = tid // 32
            freq_idx = tid - axis * 32
            pos_val = Float32(positions[Int64(row) * Int64(2) + Int64(axis)])
            freq = ld_global_nc_f32(Int64(inv_freq.toint()) + Int64(freq_idx * 4))
            angle = pos_val * freq
            dst = Int64(row) * Int64(64) + Int64(tid)
            cos_out[dst] = cute.math.cos(angle)
            sin_out[dst] = cute.math.sin(angle)

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_vision_patch_rope(device: torch.device):
    key = ("dots_vision_patch_rope2d", torch.cuda.get_device_capability(device))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            entry = _VisionPatchAndRope2D()
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    entry,
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(Int64, 16),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(Float32, 16),
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("dots.vision_patch_rope2d", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_dots::vision_patch_rope2d", mutates_args=("out_588", "cos_out", "sin_out"))
def _op_vision_patch_rope2d(
    pixels_1176: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    out_588: torch.Tensor,
    cos_out: torch.Tensor,
    sin_out: torch.Tensor,
) -> None:
    compiled = _get_vision_patch_rope(pixels_1176.device)
    with torch.cuda.device(pixels_1176.device):
        run_compiled(
            compiled,
            (
                _ptr(pixels_1176, Float32, 16),
                _ptr(positions, Int64, 16),
                _ptr(inv_freq, Float32, 16),
                _ptr(out_588, BFloat16, 16),
                _ptr(cos_out, Float32, 16),
                _ptr(sin_out, Float32, 16),
                Int32(pixels_1176.shape[0]),
                current_cuda_stream(),
            ),
        )


@_op_vision_patch_rope2d.register_fake
def _fake_vision_patch_rope2d(pixels_1176, positions, inv_freq, out_588, cos_out, sin_out) -> None:
    pass


def cute_vision_patch_and_rope2d(
    pixels_1176: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    out_588: torch.Tensor,
    cos_out: torch.Tensor,
    sin_out: torch.Tensor,
) -> None:
    _op_vision_patch_rope2d(pixels_1176, positions, inv_freq, out_588, cos_out, sin_out)


# ---------------------------------------------------------------------------
# 2. Vision QKV Split + 2D NeoX RoPE (0 B SMEM, 0 CTA barriers, 1 CTA/token, PDL)
# ---------------------------------------------------------------------------
class _VisionQKVRopeSplit:
    """1 CTA = 1 token, 128 threads = 4 warps; each warp handles 3 of 12 heads.

    Each lane `l` in 0..31 owns pairs (2*l, 2*l+1) of half-dim 64 (so 4 elements
    per head: 2 in first half + 2 in second half), loading cos/sin ONCE per token
    and reusing across all 3 heads handled by the warp.
    """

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
        warp = tid >> 5
        lane = tid & 31

        # Load cos/sin pair [2*lane, 2*lane+1] ONCE per token into registers.
        cs_off = Int64(tok) * Int64(64 * 4) + Int64(lane * 8)
        c0 = ld_global_nc_f32(Int64(cos_ptr.toint()) + cs_off)
        c1 = ld_global_nc_f32(Int64(cos_ptr.toint()) + cs_off + Int64(4))
        s0 = ld_global_nc_f32(Int64(sin_ptr.toint()) + cs_off)
        s1 = ld_global_nc_f32(Int64(sin_ptr.toint()) + cs_off + Int64(4))

        qkv_row = Int64(qkv.toint()) + Int64(tok) * Int64(4608 * 2)
        q_row = Int64(q_out.toint()) + Int64(tok) * Int64(1536 * 2)
        k_row = Int64(k_out.toint()) + Int64(tok) * Int64(1536 * 2)
        v_row = Int64(v_out.toint()) + Int64(tok) * Int64(1536 * 2)
        lane_off = Int64(lane * 4)  # 2 bf16 = 4 bytes

        for hi in cutlass.range_constexpr(3):
            head = warp * 3 + hi
            h_bytes = Int64(head * 128 * 2)

            # Q: offset 0..1536 (use coherent ld_global_u32 since qkv is written by the preceding PDL GEMM)
            qa = ld_global_u32(qkv_row + h_bytes + lane_off)
            qb = ld_global_u32(qkv_row + h_bytes + Int64(128) + lane_off)
            qa0, qa1 = _unpack_bf16x2_to_f32x2(qa)
            qb0, qb1 = _unpack_bf16x2_to_f32x2(qb)
            st_global_u32(q_row + h_bytes + lane_off, _pack_f32x2_to_bf16x2_exact(qa0 * c0 - qb0 * s0, qa1 * c1 - qb1 * s1))
            st_global_u32(q_row + h_bytes + Int64(128) + lane_off, _pack_f32x2_to_bf16x2_exact(qb0 * c0 + qa0 * s0, qb1 * c1 + qa1 * s1))

            # K: offset 1536..3072
            k_src = qkv_row + Int64(1536 * 2) + h_bytes
            ka = ld_global_u32(k_src + lane_off)
            kb = ld_global_u32(k_src + Int64(128) + lane_off)
            ka0, ka1 = _unpack_bf16x2_to_f32x2(ka)
            kb0, kb1 = _unpack_bf16x2_to_f32x2(kb)
            st_global_u32(k_row + h_bytes + lane_off, _pack_f32x2_to_bf16x2_exact(ka0 * c0 - kb0 * s0, ka1 * c1 - kb1 * s1))
            st_global_u32(k_row + h_bytes + Int64(128) + lane_off, _pack_f32x2_to_bf16x2_exact(kb0 * c0 + ka0 * s0, kb1 * c1 + ka1 * s1))

            # V: offset 3072..4608 (direct copy)
            v_src = qkv_row + Int64(3072 * 2) + h_bytes
            va = ld_global_u32(v_src + lane_off)
            vb = ld_global_u32(v_src + Int64(128) + lane_off)
            st_global_u32(v_row + h_bytes + lane_off, va)
            st_global_u32(v_row + h_bytes + Int64(128) + lane_off, vb)

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_vision_qkv_rope_split(device: torch.device):
    key = ("dots_vision_qkv_rope_split", torch.cuda.get_device_capability(device))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            entry = _VisionQKVRopeSplit()
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    entry,
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("dots.vision_qkv_rope_split", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_dots::vision_qkv_rope_split", mutates_args=("q_out", "k_out", "v_out"))
def _op_vision_qkv_rope_split(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
) -> None:
    compiled = _get_vision_qkv_rope_split(qkv.device)
    with torch.cuda.device(qkv.device):
        run_compiled(
            compiled,
            (
                _ptr(qkv, BFloat16, 16),
                _ptr(cos, Float32, 16),
                _ptr(sin, Float32, 16),
                _ptr(q_out, BFloat16, 16),
                _ptr(k_out, BFloat16, 16),
                _ptr(v_out, BFloat16, 16),
                Int32(qkv.shape[0]),
                current_cuda_stream(),
            ),
        )


@_op_vision_qkv_rope_split.register_fake
def _fake_vision_qkv_rope_split(qkv, cos, sin, q_out, k_out, v_out) -> None:
    pass


def cute_vision_qkv_rope_split(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
) -> None:
    _op_vision_qkv_rope_split(qkv, cos, sin, q_out, k_out, v_out)


# ---------------------------------------------------------------------------
# 2b. Vision QKV Split + 2D NeoX RoPE -> Scaled FP8 E4M3 + SM120 FP8 TMA FMHA
# ---------------------------------------------------------------------------
# Power-of-2 Q/K/V scaling (8.0) shifts ViT activations (|Q|,|K|<=19, |V|<=12)
# into FP8 E4M3 normal range without clipping (max ~152 << 448) or mantissa
# rounding error; sm_scale divides by 8*8=64 and v_scale divides by 8 in SM120 FMHA.
VISION_FP8_QK_SCALE = 8.0
VISION_FP8_V_SCALE = 8.0


class _VisionQKVRopeSplitFP8:
    """1 CTA = 1 token, 128 threads = 4 warps (3 heads/warp).

    Fuses QKV split, 2D NeoX RoPE, power-of-2 scaling (8x), hardware satfinite
    `cvt_f32x4_to_e4m3x4` PTX conversion, and coalesced 32-bit FP8 stores.
    """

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
        warp = tid >> 5
        lane = tid & 31

        cs_off = Int64(tok) * Int64(64 * 4) + Int64(lane * 8)
        c0 = ld_global_nc_f32(Int64(cos_ptr.toint()) + cs_off)
        c1 = ld_global_nc_f32(Int64(cos_ptr.toint()) + cs_off + Int64(4))
        s0 = ld_global_nc_f32(Int64(sin_ptr.toint()) + cs_off)
        s1 = ld_global_nc_f32(Int64(sin_ptr.toint()) + cs_off + Int64(4))

        qkv_row = Int64(qkv.toint()) + Int64(tok) * Int64(4608 * 2)
        q_row = Int64(q_out.toint()) + Int64(tok) * Int64(1536)
        k_row = Int64(k_out.toint()) + Int64(tok) * Int64(1536)
        v_row = Int64(v_out.toint()) + Int64(tok) * Int64(1536)
        lane_off = Int64(lane * 4)   # 2 bf16 = 4 bytes
        fp8_off = Int64(lane * 2)    # even lane writes 4 fp8 bytes starting at 2*lane

        qk_sc = Float32(VISION_FP8_QK_SCALE)
        v_sc = Float32(VISION_FP8_V_SCALE)

        for hi in cutlass.range_constexpr(3):
            head = warp * 3 + hi
            h_bf16 = Int64(head * 128 * 2)
            h_fp8 = Int64(head * 128)

            # Q
            qa = ld_global_u32(qkv_row + h_bf16 + lane_off)
            qb = ld_global_u32(qkv_row + h_bf16 + Int64(128) + lane_off)
            qa0, qa1 = _unpack_bf16x2_to_f32x2(qa)
            qb0, qb1 = _unpack_bf16x2_to_f32x2(qb)
            rq0 = (qa0 * c0 - qb0 * s0) * qk_sc
            rq1 = (qa1 * c1 - qb1 * s1) * qk_sc
            rq2 = (qb0 * c0 + qa0 * s0) * qk_sc
            rq3 = (qb1 * c1 + qa1 * s1) * qk_sc
            rq0_n = _shfl_xor_f32(rq0, Int32(1))
            rq1_n = _shfl_xor_f32(rq1, Int32(1))
            rq2_n = _shfl_xor_f32(rq2, Int32(1))
            rq3_n = _shfl_xor_f32(rq3, Int32(1))

            # K
            k_src = qkv_row + Int64(1536 * 2) + h_bf16
            ka = ld_global_u32(k_src + lane_off)
            kb = ld_global_u32(k_src + Int64(128) + lane_off)
            ka0, ka1 = _unpack_bf16x2_to_f32x2(ka)
            kb0, kb1 = _unpack_bf16x2_to_f32x2(kb)
            rk0 = (ka0 * c0 - kb0 * s0) * qk_sc
            rk1 = (ka1 * c1 - kb1 * s1) * qk_sc
            rk2 = (kb0 * c0 + ka0 * s0) * qk_sc
            rk3 = (kb1 * c1 + ka1 * s1) * qk_sc
            rk0_n = _shfl_xor_f32(rk0, Int32(1))
            rk1_n = _shfl_xor_f32(rk1, Int32(1))
            rk2_n = _shfl_xor_f32(rk2, Int32(1))
            rk3_n = _shfl_xor_f32(rk3, Int32(1))

            # V
            v_src = qkv_row + Int64(3072 * 2) + h_bf16
            va = ld_global_u32(v_src + lane_off)
            vb = ld_global_u32(v_src + Int64(128) + lane_off)
            va0, va1 = _unpack_bf16x2_to_f32x2(va)
            vb0, vb1 = _unpack_bf16x2_to_f32x2(vb)
            rv0 = va0 * v_sc
            rv1 = va1 * v_sc
            rv2 = vb0 * v_sc
            rv3 = vb1 * v_sc
            rv0_n = _shfl_xor_f32(rv0, Int32(1))
            rv1_n = _shfl_xor_f32(rv1, Int32(1))
            rv2_n = _shfl_xor_f32(rv2, Int32(1))
            rv3_n = _shfl_xor_f32(rv3, Int32(1))

            if (lane & 1) == 0:
                st_global_u32(q_row + h_fp8 + fp8_off, cvt_f32x4_to_e4m3x4(rq0, rq1, rq0_n, rq1_n))
                st_global_u32(q_row + h_fp8 + Int64(64) + fp8_off, cvt_f32x4_to_e4m3x4(rq2, rq3, rq2_n, rq3_n))
                st_global_u32(k_row + h_fp8 + fp8_off, cvt_f32x4_to_e4m3x4(rk0, rk1, rk0_n, rk1_n))
                st_global_u32(k_row + h_fp8 + Int64(64) + fp8_off, cvt_f32x4_to_e4m3x4(rk2, rk3, rk2_n, rk3_n))
                st_global_u32(v_row + h_fp8 + fp8_off, cvt_f32x4_to_e4m3x4(rv0, rv1, rv0_n, rv1_n))
                st_global_u32(v_row + h_fp8 + Int64(64) + fp8_off, cvt_f32x4_to_e4m3x4(rv2, rv3, rv2_n, rv3_n))

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_vision_qkv_rope_split_fp8(device: torch.device):
    key = ("dots_vision_qkv_rope_split_fp8_s8", torch.cuda.get_device_capability(device))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            entry = _VisionQKVRopeSplitFP8()
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    entry,
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 16),
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("dots.vision_qkv_rope_split_fp8", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_dots::vision_qkv_rope_split_fp8", mutates_args=("q_out", "k_out", "v_out"))
def _op_vision_qkv_rope_split_fp8(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
) -> None:
    compiled = _get_vision_qkv_rope_split_fp8(qkv.device)
    with torch.cuda.device(qkv.device):
        run_compiled(
            compiled,
            (
                _ptr(qkv, BFloat16, 16),
                _ptr(cos, Float32, 16),
                _ptr(sin, Float32, 16),
                _ptr(q_out, Uint8, 16),
                _ptr(k_out, Uint8, 16),
                _ptr(v_out, Uint8, 16),
                Int32(qkv.shape[0]),
                current_cuda_stream(),
            ),
        )


@_op_vision_qkv_rope_split_fp8.register_fake
def _fake_vision_qkv_rope_split_fp8(qkv, cos, sin, q_out, k_out, v_out) -> None:
    pass


def cute_vision_qkv_rope_split_fp8(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
) -> None:
    _op_vision_qkv_rope_split_fp8(qkv, cos, sin, q_out, k_out, v_out)


def _normalize_cuda_device(device: torch.device) -> torch.device:
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


def _get_vision_sm120_fp8_attn_kernel(device: torch.device):
    """Compile or fetch the cached SM120 FP8 ragged FMHA kernel shared by prewarm and capture."""
    from flashinfer.cute_dsl.attention.fmha.sm120 import compile_sm120_fmha_fp8_ragged_kernel

    return compile_sm120_fmha_fp8_ragged_kernel(
        in_dtype=torch.float8_e4m3fn,
        out_dtype=torch.bfloat16,
        num_qo_heads=12,
        num_kv_heads=12,
        head_dim=128,
        is_causal=False,
        kv_tile=128,
        q_tile=128,
        device=_normalize_cuda_device(device),
        with_lse=False,
        balanced_scheduler=False,
        enable_skip_softmax=False,
    )


@torch.library.custom_op("flare_dots::vision_sm120_fp8_attn", mutates_args=("out",))
def _op_vision_sm120_fp8_attn(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor,
    max_seqlen: int,
) -> None:
    if k_fp8.shape[0] == 0:
        out.zero_()
        return
    cu_i32 = cu_seqlens if cu_seqlens.dtype == torch.int32 else cu_seqlens.to(torch.int32)
    kernel_fn = _get_vision_sm120_fp8_attn_kernel(q_fp8.device)
    sm_scale = (1.0 / math.sqrt(128.0)) / (VISION_FP8_QK_SCALE * VISION_FP8_QK_SCALE)
    scale_log2 = Float32(sm_scale * math.log2(math.e))
    output_scale = Float32(1.0 / VISION_FP8_V_SCALE)
    # `use_pdl` is a runtime-dynamic bool parameter in the compiled TVM-FFI kernel;
    # invoking the same cached kernel returned by `precompile_all` guarantees zero lazy JIT.
    kernel_fn(
        q_fp8,
        k_fp8,
        v_fp8,
        out,
        None,
        scale_log2,
        output_scale,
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
# 3. Fused ViT Post-Trunk: residual + mlp_out -> RMSNorm(1e-5) -> LayerNorm(1e-6)
# ---------------------------------------------------------------------------
class _PostTrunkRMSNormLayerNorm:
    """Single-pass 192-thread (6 warps x 8 BF16 = 1536) fused residual + RMSNorm + LayerNorm."""

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        mlp_out: cute.Pointer,
        rms_w: cute.Pointer,
        ln_w: cute.Pointer,
        ln_b: cute.Pointer,
        out_ptr: cute.Pointer,
        num_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(residual, mlp_out, rms_w, ln_w, ln_b, out_ptr, num_rows).launch(
            grid=(num_rows, 1, 1), block=(192, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        residual: cute.Pointer,
        mlp_out: cute.Pointer,
        rms_w: cute.Pointer,
        ln_w: cute.Pointer,
        ln_b: cute.Pointer,
        out_ptr: cute.Pointer,
        num_rows: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        smem = cutlass.utils.SmemAllocator()
        warp_buf = smem.allocate_tensor(Float32, cute.make_layout((12,)), byte_alignment=16)

        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> 5
        lane = tid & 31

        row_off = Int64(row) * Int64(1536 * 2) + Int64(tid * 16)
        w_off = Int64(tid * 16)

        r0, r1, r2, r3 = ld_global_v4_u32(Int64(residual.toint()) + row_off)
        m0, m1, m2, m3 = ld_global_v4_u32(Int64(mlp_out.toint()) + row_off)
        rw0, rw1, rw2, rw3 = ld_global_v4_u32(Int64(rms_w.toint()) + w_off)

        vals = cute.make_rmem_tensor((8,), Float32)
        r_pairs = (r0, r1, r2, r3)
        m_pairs = (m0, m1, m2, m3)
        ss = Float32(0.0)
        for i in cutlass.range_constexpr(4):
            a0, a1 = _unpack_bf16x2_to_f32x2(r_pairs[i])
            b0, b1 = _unpack_bf16x2_to_f32x2(m_pairs[i])
            # Match BF16 residual add rounding
            h_pack = _pack_f32x2_to_bf16x2_exact(a0 + b0, a1 + b1)
            h0, h1 = _unpack_bf16x2_to_f32x2(h_pack)
            vals[2 * i] = h0
            vals[2 * i + 1] = h1
            ss = ss + h0 * h0 + h1 * h1

        # Warp reduce sum-of-squares across 6 warps
        for off in (16, 8, 4, 2, 1):
            ss = ss + _shfl_xor_f32(ss, Int32(off))
        if lane == 0:
            warp_buf[warp] = ss
        cute.arch.sync_threads()

        tot_ss = Float32(0.0)
        for wi in cutlass.range_constexpr(6):
            tot_ss = tot_ss + warp_buf[wi]
        inv_rms = cute.math.rsqrt(tot_ss * Float32(1.0 / 1536.0) + Float32(1e-5))

        # Apply RMSNorm (rounded to BF16 to match sequential post_trunk_norm -> ln_q) & compute mean/sq for LN
        rw_pairs = (rw0, rw1, rw2, rw3)
        sum_x = Float32(0.0)
        sum_x2 = Float32(0.0)
        for i in cutlass.range_constexpr(4):
            w0, w1 = _unpack_bf16x2_to_f32x2(rw_pairs[i])
            y_pack = _pack_f32x2_to_bf16x2_exact(vals[2 * i] * inv_rms * w0, vals[2 * i + 1] * inv_rms * w1)
            y0, y1 = _unpack_bf16x2_to_f32x2(y_pack)
            vals[2 * i] = y0
            vals[2 * i + 1] = y1
            sum_x = sum_x + y0 + y1
            sum_x2 = sum_x2 + y0 * y0 + y1 * y1

        for off in (16, 8, 4, 2, 1):
            sum_x = sum_x + _shfl_xor_f32(sum_x, Int32(off))
            sum_x2 = sum_x2 + _shfl_xor_f32(sum_x2, Int32(off))
        if lane == 0:
            warp_buf[warp] = sum_x
            warp_buf[6 + warp] = sum_x2
        cute.arch.sync_threads()

        tot_x = Float32(0.0)
        tot_x2 = Float32(0.0)
        for wi in cutlass.range_constexpr(6):
            tot_x = tot_x + warp_buf[wi]
            tot_x2 = tot_x2 + warp_buf[6 + wi]
        mean = tot_x * Float32(1.0 / 1536.0)
        var = fmax_f32(tot_x2 * Float32(1.0 / 1536.0) - mean * mean, Float32(0.0))
        inv_std = cute.math.rsqrt(var + Float32(1e-6))

        lw0, lw1, lw2, lw3 = ld_global_v4_u32(Int64(ln_w.toint()) + w_off)
        lb0, lb1, lb2, lb3 = ld_global_v4_u32(Int64(ln_b.toint()) + w_off)
        lw_pairs = (lw0, lw1, lw2, lw3)
        lb_pairs = (lb0, lb1, lb2, lb3)

        out_p = cute.make_rmem_tensor((4,), Uint32)
        for i in cutlass.range_constexpr(4):
            g0, g1 = _unpack_bf16x2_to_f32x2(lw_pairs[i])
            b0, b1 = _unpack_bf16x2_to_f32x2(lb_pairs[i])
            o0 = (vals[2 * i] - mean) * inv_std * g0 + b0
            o1 = (vals[2 * i + 1] - mean) * inv_std * g1 + b1
            out_p[i] = _pack_f32x2_to_bf16x2_exact(o0, o1)

        st_global_v4_u32(Int64(out_ptr.toint()) + row_off, out_p[0], out_p[1], out_p[2], out_p[3])
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_post_trunk_norm(device: torch.device):
    key = ("dots_post_trunk_rmsnorm_ln", torch.cuda.get_device_capability(device))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            entry = _PostTrunkRMSNormLayerNorm()
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    entry,
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("dots.post_trunk_rmsnorm_ln", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_dots::post_trunk_rmsnorm_ln", mutates_args=("out",))
def _op_post_trunk_norm(
    residual: torch.Tensor,
    mlp_out: torch.Tensor,
    rms_w: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    out: torch.Tensor,
) -> None:
    compiled = _get_post_trunk_norm(residual.device)
    with torch.cuda.device(residual.device):
        run_compiled(
            compiled,
            (
                _ptr(residual, BFloat16, 16),
                _ptr(mlp_out, BFloat16, 16),
                _ptr(rms_w, BFloat16, 16),
                _ptr(ln_w, BFloat16, 16),
                _ptr(ln_b, BFloat16, 16),
                _ptr(out, BFloat16, 16),
                Int32(residual.shape[0]),
                current_cuda_stream(),
            ),
        )


@_op_post_trunk_norm.register_fake
def _fake_post_trunk_norm(residual, mlp_out, rms_w, ln_w, ln_b, out) -> None:
    pass


def cute_post_trunk_rmsnorm_layernorm(
    residual: torch.Tensor,
    mlp_out: torch.Tensor,
    rms_w: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    out: torch.Tensor,
) -> None:
    _op_post_trunk_norm(residual, mlp_out, rms_w, ln_w, ln_b, out)


# ---------------------------------------------------------------------------
# 4. LLM QKV Bias + 1D NeoX RoPE + Direct Paged BF16/FP8 KV Cache Write (PDL)
# ---------------------------------------------------------------------------
class _LLMQKVBiasRopeKVWrite:
    """1 CTA = 1 token, 256 threads = 8 warps:
      - Warps 0..5: 2 Q heads each (12 Q heads total), adding Q bias + 1D NeoX RoPE -> q_out
      - Warps 6..7: 1 KV head each (2 KV heads total), adding K/V bias + 1D RoPE(K) -> paged cache
        using hardware cvt_f32x4_to_e4m3x4 PTX when kv_fp8=True.
    0 B SMEM, 0 CTA barriers, 100% lane utilization, PDL overlap.
    """

    def __init__(self, kv_fp8: bool, max_pos: int):
        self.kv_fp8 = bool(kv_fp8)
        self.max_pos = int(max_pos)

    @cute.jit
    def __call__(
        self,
        qkv: cute.Pointer,
        bias: cute.Pointer,
        positions: cute.Pointer,
        slots: cute.Pointer,
        cos_table: cute.Pointer,
        sin_table: cute.Pointer,
        q_out: cute.Pointer,
        k_cache: cute.Pointer,
        v_cache: cute.Pointer,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            qkv, bias, positions, slots, cos_table, sin_table, q_out, k_cache, v_cache, num_tokens
        ).launch(grid=(num_tokens, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        qkv: cute.Pointer,
        bias: cute.Pointer,
        positions: cute.Pointer,
        slots: cute.Pointer,
        cos_table: cute.Pointer,
        sin_table: cute.Pointer,
        q_out: cute.Pointer,
        k_cache: cute.Pointer,
        v_cache: cute.Pointer,
        num_tokens: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        tok, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> 5
        lane = tid & 31

        raw_pos = positions[Int64(tok)]
        pos = raw_pos
        if pos < Int64(0):
            pos = Int64(0)
        if pos >= Int64(self.max_pos):
            pos = Int64(self.max_pos - 1)

        cs_off = pos * Int64(64 * 4) + Int64(lane * 8)
        c0 = ld_global_nc_f32(Int64(cos_table.toint()) + cs_off)
        c1 = ld_global_nc_f32(Int64(cos_table.toint()) + cs_off + Int64(4))
        s0 = ld_global_nc_f32(Int64(sin_table.toint()) + cs_off)
        s1 = ld_global_nc_f32(Int64(sin_table.toint()) + cs_off + Int64(4))

        qkv_row = Int64(qkv.toint()) + Int64(tok) * Int64(2048 * 2)
        bias_base = Int64(bias.toint())
        lane_off = Int64(lane * 4)

        if warp < 6:
            q_row = Int64(q_out.toint()) + Int64(tok) * Int64(1536 * 2)
            for hi in cutlass.range_constexpr(2):
                head = warp * 2 + hi
                h_bytes = Int64(head * 128 * 2)
                qa = ld_global_u32(qkv_row + h_bytes + lane_off)
                qb = ld_global_u32(qkv_row + h_bytes + Int64(128) + lane_off)
                ba = ld_global_nc_u32(bias_base + h_bytes + lane_off)
                bb = ld_global_nc_u32(bias_base + h_bytes + Int64(128) + lane_off)
                qa0, qa1 = _unpack_bf16x2_to_f32x2(qa)
                qb0, qb1 = _unpack_bf16x2_to_f32x2(qb)
                ba0, ba1 = _unpack_bf16x2_to_f32x2(ba)
                bb0, bb1 = _unpack_bf16x2_to_f32x2(bb)
                # Round bias-added Q to BF16 before FP32 RoPE for exact Qwen2 parity
                q0_p = _pack_f32x2_to_bf16x2_exact(qa0 + ba0, qa1 + ba1)
                q1_p = _pack_f32x2_to_bf16x2_exact(qb0 + bb0, qb1 + bb1)
                x0, x1 = _unpack_bf16x2_to_f32x2(q0_p)
                y0, y1 = _unpack_bf16x2_to_f32x2(q1_p)
                st_global_u32(q_row + h_bytes + lane_off, _pack_f32x2_to_bf16x2_exact(x0 * c0 - y0 * s0, x1 * c1 - y1 * s1))
                st_global_u32(q_row + h_bytes + Int64(128) + lane_off, _pack_f32x2_to_bf16x2_exact(y0 * c0 + x0 * s0, y1 * c1 + x1 * s1))
        else:
            slot = slots[Int64(tok)]
            if slot >= Int64(0):
                kv_h = warp - 6
                k_off = Int64((12 + kv_h) * 128 * 2)
                v_off = Int64((14 + kv_h) * 128 * 2)

                ka = ld_global_u32(qkv_row + k_off + lane_off)
                kb = ld_global_u32(qkv_row + k_off + Int64(128) + lane_off)
                kba = ld_global_nc_u32(bias_base + k_off + lane_off)
                kbb = ld_global_nc_u32(bias_base + k_off + Int64(128) + lane_off)
                ka0, ka1 = _unpack_bf16x2_to_f32x2(ka)
                kb0, kb1 = _unpack_bf16x2_to_f32x2(kb)
                kba0, kba1 = _unpack_bf16x2_to_f32x2(kba)
                kbb0, kbb1 = _unpack_bf16x2_to_f32x2(kbb)
                k0_p = _pack_f32x2_to_bf16x2_exact(ka0 + kba0, ka1 + kba1)
                k1_p = _pack_f32x2_to_bf16x2_exact(kb0 + kbb0, kb1 + kbb1)
                kx0, kx1 = _unpack_bf16x2_to_f32x2(k0_p)
                ky0, ky1 = _unpack_bf16x2_to_f32x2(k1_p)
                rk0 = kx0 * c0 - ky0 * s0
                rk1 = kx1 * c1 - ky1 * s1
                rk2 = ky0 * c0 + kx0 * s0
                rk3 = ky1 * c1 + kx1 * s1

                va = ld_global_u32(qkv_row + v_off + lane_off)
                vb = ld_global_u32(qkv_row + v_off + Int64(128) + lane_off)
                vba = ld_global_nc_u32(bias_base + v_off + lane_off)
                vbb = ld_global_nc_u32(bias_base + v_off + Int64(128) + lane_off)
                va0, va1 = _unpack_bf16x2_to_f32x2(va)
                vb0, vb1 = _unpack_bf16x2_to_f32x2(vb)
                vba0, vba1 = _unpack_bf16x2_to_f32x2(vba)
                vbb0, vbb1 = _unpack_bf16x2_to_f32x2(vbb)
                vp0 = _pack_f32x2_to_bf16x2_exact(va0 + vba0, va1 + vba1)
                vp1 = _pack_f32x2_to_bf16x2_exact(vb0 + vbb0, vb1 + vbb1)

                if cutlass.const_expr(self.kv_fp8):
                    # Shuffle adjacent lane pairs via xor-1 to emit coalesced 32-bit FP8 stores.
                    rv0, rv1 = _unpack_bf16x2_to_f32x2(vp0)
                    rv2, rv3 = _unpack_bf16x2_to_f32x2(vp1)
                    # Convert (rk0, rk1) and neighbor lane's (rk0, rk1) via butterfly xor 1 for coalesced u32 store
                    rk0_n = _shfl_xor_f32(rk0, Int32(1))
                    rk1_n = _shfl_xor_f32(rk1, Int32(1))
                    rk2_n = _shfl_xor_f32(rk2, Int32(1))
                    rk3_n = _shfl_xor_f32(rk3, Int32(1))
                    rv0_n = _shfl_xor_f32(rv0, Int32(1))
                    rv1_n = _shfl_xor_f32(rv1, Int32(1))
                    rv2_n = _shfl_xor_f32(rv2, Int32(1))
                    rv3_n = _shfl_xor_f32(rv3, Int32(1))
                    if (lane & 1) == 0:
                        base_b = (slot * Int64(2) + Int64(kv_h)) * Int64(128)
                        half_b = Int64(lane * 2)  # 2 lanes * 2 elems = 4 bytes
                        k_lo = cvt_f32x4_to_e4m3x4(rk0, rk1, rk0_n, rk1_n)
                        k_hi = cvt_f32x4_to_e4m3x4(rk2, rk3, rk2_n, rk3_n)
                        v_lo = cvt_f32x4_to_e4m3x4(rv0, rv1, rv0_n, rv1_n)
                        v_hi = cvt_f32x4_to_e4m3x4(rv2, rv3, rv2_n, rv3_n)
                        st_global_u32(Int64(k_cache.toint()) + base_b + half_b, k_lo)
                        st_global_u32(Int64(k_cache.toint()) + base_b + Int64(64) + half_b, k_hi)
                        st_global_u32(Int64(v_cache.toint()) + base_b + half_b, v_lo)
                        st_global_u32(Int64(v_cache.toint()) + base_b + Int64(64) + half_b, v_hi)
                else:
                    base_b = (slot * Int64(2) + Int64(kv_h)) * Int64(128 * 2)
                    st_global_u32(Int64(k_cache.toint()) + base_b + lane_off, _pack_f32x2_to_bf16x2_exact(rk0, rk1))
                    st_global_u32(Int64(k_cache.toint()) + base_b + Int64(128) + lane_off, _pack_f32x2_to_bf16x2_exact(rk2, rk3))
                    st_global_u32(Int64(v_cache.toint()) + base_b + lane_off, vp0)
                    st_global_u32(Int64(v_cache.toint()) + base_b + Int64(128) + lane_off, vp1)

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_llm_qkv_rope_kv(device: torch.device, kv_fp8: bool, max_pos: int):
    key = ("dots_llm_qkv_bias_rope_kv", torch.cuda.get_device_capability(device), bool(kv_fp8), int(max_pos))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            entry = _LLMQKVBiasRopeKVWrite(kv_fp8, max_pos)
            kv_ctype = Uint8 if kv_fp8 else BFloat16
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    entry,
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Int64, 16),
                    _dummy_ptr(Int64, 16),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(kv_ctype, 16),
                    _dummy_ptr(kv_ctype, 16),
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("dots.llm_qkv_bias_rope_kv", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_dots::llm_qkv_bias_rope_kv", mutates_args=("q_out", "k_cache", "v_cache"))
def _op_llm_qkv_rope_kv(
    qkv: torch.Tensor,
    bias: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_fp8: bool,
) -> None:
    max_pos = int(cos_table.shape[0])
    compiled = _get_llm_qkv_rope_kv(qkv.device, kv_fp8, max_pos)
    kv_ctype = Uint8 if kv_fp8 else BFloat16
    with torch.cuda.device(qkv.device):
        run_compiled(
            compiled,
            (
                _ptr(qkv, BFloat16, 16),
                _ptr(bias, BFloat16, 16),
                _ptr(positions, Int64, 16),
                _ptr(slots, Int64, 16),
                _ptr(cos_table, Float32, 16),
                _ptr(sin_table, Float32, 16),
                _ptr(q_out, BFloat16, 16),
                _ptr(k_cache, kv_ctype, 16),
                _ptr(v_cache, kv_ctype, 16),
                Int32(qkv.shape[0]),
                current_cuda_stream(),
            ),
        )


@_op_llm_qkv_rope_kv.register_fake
def _fake_llm_qkv_rope_kv(qkv, bias, positions, slots, cos_table, sin_table, q_out, k_cache, v_cache, kv_fp8) -> None:
    pass


def cute_llm_qkv_bias_rope_kv_write(
    qkv: torch.Tensor,
    bias: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> None:
    kv_fp8 = k_cache.dtype == torch.float8_e4m3fn
    _op_llm_qkv_rope_kv(qkv, bias, positions, slots, cos_table, sin_table, q_out, k_cache, v_cache, kv_fp8)


# ---------------------------------------------------------------------------
# 5. Fused Residual-Add + RMSNorm(1536) + Block-32 MXFP8 Quantize
# ---------------------------------------------------------------------------
class _ResidualRMSNormMXFP8:
    """Single-launch SM120 CuTe-DSL fused (optional residual += update) + RMSNorm(1536) -> MXFP8Rows.

    Geometry: hidden=1536 = 48 block-32 MXFP8 blocks = 12 k_tiles (128 elems each).
    192 threads = 6 warps per CTA, 1 thread = 8 elements (1 ld_global_v4_u32):
      - 4 threads = 32 elements = 1 MXFP8 block (warp-local shuffle_sync_bfly xor 1, 2)
      - 16 threads = 128 elements = 1 k_tile (warp-local shuffle_sync_bfly xor 4, 8 -> 1 st_global_u32)
    Writes E4M3 values, compact scale_rows, and canonical SM120 swizzled_128x4 scale_mma in one pass.
    Handles padded scale rows [M, align_up(M, 128)) with UE8M0 0x7F padding.
    """

    def __init__(self, add_residual: bool, eps: float):
        self.add_residual = bool(add_residual)
        self.eps = float(eps)
        self.k_tiles = 12  # 1536 // 128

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
        self.kernel(
            residual, update, weight, q_out, scale_rows, scale_mma, num_rows, padded_rows
        ).launch(grid=(padded_rows, 1, 1), block=(192, 1, 1), stream=stream, use_pdl=True)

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
        warp_buf = smem.allocate_tensor(Float32, cute.make_layout((6,)), byte_alignment=16)

        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> 5
        lane = tid & 31
        tile_k = tid >> 4  # 0..11 (16 threads per 128-elem k_tile)
        lane16 = tid & 15

        row_tile = Int64(row // Int32(128))
        row_in_tile = row % Int32(128)
        lane32 = row_in_tile % Int32(32)
        quarter = row_in_tile // Int32(32)
        mma_base = Int64(scale_mma.toint())

        if row < num_rows:
            row_bf16_off = Int64(row) * Int64(1536 * 2) + Int64(tid * 16)
            w_off = Int64(tid * 16)
            r0, r1, r2, r3 = ld_global_v4_u32(Int64(residual.toint()) + row_bf16_off)
            r_pairs = (r0, r1, r2, r3)

            vals = cute.make_rmem_tensor((8,), Float32)
            ss = Float32(0.0)
            if cutlass.const_expr(self.add_residual):
                u0, u1, u2, u3 = ld_global_v4_u32(Int64(update.toint()) + row_bf16_off)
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
                st_global_v4_u32(Int64(residual.toint()) + row_bf16_off, h_out[0], h_out[1], h_out[2], h_out[3])
            else:
                for i in cutlass.range_constexpr(4):
                    h0, h1 = _unpack_bf16x2_to_f32x2(r_pairs[i])
                    vals[2 * i] = h0
                    vals[2 * i + 1] = h1
                    ss = ss + h0 * h0 + h1 * h1

            for off in (16, 8, 4, 2, 1):
                ss = ss + _shfl_xor_f32(ss, Int32(off))
            if lane == 0:
                warp_buf[warp] = ss
            cute.arch.sync_threads()

            tot_ss = Float32(0.0)
            for wi in cutlass.range_constexpr(6):
                tot_ss = tot_ss + warp_buf[wi]
            inv_rms = cute.math.rsqrt(tot_ss * Float32(1.0 / 1536.0) + Float32(self.eps))

            w0, w1, w2, w3 = ld_global_v4_u32(Int64(weight.toint()) + w_off)
            w_pairs = (w0, w1, w2, w3)
            q_vals = cute.make_rmem_tensor((8,), Float32)
            for i in cutlass.range_constexpr(4):
                g0, g1 = _unpack_bf16x2_to_f32x2(w_pairs[i])
                yp = _pack_f32x2_to_bf16x2_exact(vals[2 * i] * inv_rms * g0, vals[2 * i + 1] * inv_rms * g1)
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
            st_global_u64(Int64(q_out.toint()) + Int64(row) * Int64(1536) + Int64(tid * 8), packed64)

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
                st_global_u32(Int64(scale_rows.toint()) + Int64(row) * Int64(48) + Int64(tile_k * 4), packed4)
        else:
            # Padded rows [num_rows, padded_rows): write UE8M0 0x7F into swizzled MMA scales.
            if tid < 12:
                sf_off = (
                    row_tile * Int64(self.k_tiles * 512)
                    + Int64(tid) * Int64(512)
                    + Int64(lane32 * Int32(16) + quarter * Int32(4))
                )
                st_global_u32(mma_base + sf_off, Uint32(_UE8M0_ONE_X4))

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_residual_rmsnorm_mxfp8(device: torch.device, add_residual: bool, eps: float):
    key = ("dots_res_rmsnorm_mxfp8_1536", torch.cuda.get_device_capability(device), bool(add_residual), float(eps))
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            entry = _ResidualRMSNormMXFP8(add_residual, eps)
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    entry,
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 16),
                    Int32(1),
                    Int32(128),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("dots.res_rmsnorm_mxfp8", 1, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op(
    "flare_dots::residual_rmsnorm_mxfp8",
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
    upd_t = update if add_res else residual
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
                Int32(num_rows),
                Int32(padded_rows),
                current_cuda_stream(),
            ),
        )


@_op_residual_rmsnorm_mxfp8.register_fake
def _fake_residual_rmsnorm_mxfp8(residual, update, weight, q_out, scale_rows, scale_mma, eps) -> None:
    pass


def cute_residual_rmsnorm_mxfp8(
    residual: torch.Tensor,
    update: torch.Tensor | None,
    weight: torch.Tensor,
    q_out: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    *,
    eps: float,
) -> None:
    _op_residual_rmsnorm_mxfp8(
        residual,
        update,
        weight,
        q_out,
        scale_rows,
        scale_mma,
        float(eps),
    )


def precompile_all(
    device: torch.device,
    *,
    max_pos: int = 16384,
    include_mxfp8: bool = True,
    include_fp8_vit: bool = False,
) -> None:
    """Warm up all CuTe-DSL modules eagerly before CUDA graph capture / session freeze."""
    _get_vision_patch_rope(device)
    _get_vision_qkv_rope_split(device)
    _get_post_trunk_norm(device)
    _get_llm_qkv_rope_kv(device, False, max_pos)
    _get_llm_qkv_rope_kv(device, True, max_pos)
    if include_mxfp8:
        _get_residual_rmsnorm_mxfp8(device, False, 1e-5)
        _get_residual_rmsnorm_mxfp8(device, True, 1e-5)
        _get_residual_rmsnorm_mxfp8(device, False, 1e-6)
        _get_residual_rmsnorm_mxfp8(device, True, 1e-6)
    if include_fp8_vit:
        _get_vision_qkv_rope_split_fp8(device)
        _get_vision_sm120_fp8_attn_kernel(device)
