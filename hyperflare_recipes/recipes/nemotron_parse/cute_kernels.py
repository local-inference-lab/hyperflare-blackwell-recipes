# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CuTe-DSL fused kernels for Nemotron-3.5-Parse (C-RADIOv4 + 10L NoPE GQA + MTP)."""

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
    ld_global_cs_v4_u32,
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

from hyperflare_recipes.components._cuda_device import resolve_cuda_target

_UE8M0_ONE = 0x7F
_UE8M0_ONE_X4 = 0x7F7F7F7F
_INV_SQRT_2 = 0.7071067811865475
_LOG2_E = 1.4426950408889634

# Static E4M3 scales for C-RADIOv4-SO400M ViT Q/K/V activations calibrated on real
# HF-preprocessed OmniDocBench pages + extreme checkerboard (observed global max
# |Q|=19.38, |K|=18.75, |V|=10.75 across all 27 blocks including CLS/register tokens;
# saturation limits: |Q|,|K|<=224.0 (>11x headroom), |V|<=112.0 (>10x headroom)).
RADIO_FP8_QK_SCALE = 2.0
RADIO_FP8_V_SCALE = 4.0

_LOCK = threading.RLock()
_CACHE: dict[tuple[Any, ...], object] = {}


def _resolve_cuda_target(device: torch.device, *operands: torch.Tensor | None) -> tuple[int, torch.device]:
    return resolve_cuda_target(device, *operands, op_name="Nemotron-3.5-Parse CuTe kernels")


def _ptr(t: torch.Tensor, ctype, align: int = 16):
    return make_ptr(ctype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def _dummy_ptr(ctype, align: int = 16):
    return make_ptr(ctype, 256, cute.AddressSpace.gmem, assumed_align=align)


@dsl_user_op
def _ex2_approx_f32(x: Float32, *, loc=None, ip=None) -> Float32:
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


def _gelu_exact_f32(x: Float32) -> Float32:
    """Exact erf-based GELU using Abramowitz & Stegun 7.1.26 (max abs error < 1.5e-7, 0 ULP in BF16)."""
    z = fabs_f32(x) * Float32(_INV_SQRT_2)
    t = Float32(1.0) / (Float32(1.0) + Float32(0.3275911) * z)
    poly = t * (
        Float32(0.254829592)
        + t
        * (
            Float32(-0.284496736)
            + t * (Float32(1.421413741) + t * (Float32(-1.453152027) + t * Float32(1.061405429)))
        )
    )
    e = _ex2_approx_f32(-(z * z) * Float32(_LOG2_E))
    erf_abs = Float32(1.0) - poly * e
    erf_val = cutlass.select_(x >= Float32(0.0), erf_abs, -erf_abs)
    return Float32(0.5) * x * (Float32(1.0) + erf_val)


# ---------------------------------------------------------------------------
# 1. RADIO Content-Normalized 2D Positional Embedding + 10 CLS Prepend
# ---------------------------------------------------------------------------
class _RadioPosFilters1D:
    """Builds exact separable 1D filter matrices Fy[128, 128] and Fx[104, 128] on GPU.

    Reads `pos_meta = [[H_pad, W_pad], [content_h, content_w]]` (4 int64s) from device memory,
    matching `hf_prefix_geometry._normalized_2d_position_pages` (both antialiased bilinear
    and `min(content_rows, content_cols) == 1` adaptive_avg_pool2d fallback) inside a static CUDA graph.
    """

    @cute.jit
    def __call__(
        self,
        pos_meta: cute.Pointer,
        fy_out: cute.Pointer,
        fx_out: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(pos_meta, fy_out, fx_out).launch(
            grid=(2, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, pos_meta: cute.Pointer, fy_out: cute.Pointer, fx_out: cute.Pointer):
        cute.arch.griddepcontrol_wait()
        axis, _, _ = cute.arch.block_idx()  # 0 = Y (128 rows), 1 = X (104 cols)
        r, _, _ = cute.arch.thread_idx()    # 0..127

        meta_t = cute.make_tensor(pos_meta, cute.make_layout((4,)))
        h_pad = Int32(meta_t[0])
        w_pad = Int32(meta_t[1])
        ch = Int32(meta_t[2])
        cw = Int32(meta_t[3])

        content_rows = (ch + Int32(15)) // Int32(16)
        content_cols = (cw + Int32(15)) // Int32(16)
        use_avg_pool = (content_rows <= Int32(1)) | (content_cols <= Int32(1))

        out_max = Int32(128)
        out_cells = h_pad // Int32(16)
        content_px = ch
        content_cells = content_rows
        out_ptr = Int64(fy_out.toint())
        if axis != Int32(0):
            out_max = Int32(104)
            out_cells = w_pad // Int32(16)
            content_px = cw
            content_cells = content_cols
            out_ptr = Int64(fx_out.toint())

        if r < out_max:
            row_base = out_ptr + Int64(r) * Int64(128 * 4)
            if (r >= out_cells) | (content_px <= Int32(0)) | (content_cells <= Int32(0)):
                for s in range(128):
                    st_global_f32(row_base + Int64(s * 4), Float32(0.0))
            else:
                # grid_sample coordinate for output cell r
                start = Float32(r * Int32(16))
                rem = Float32(content_px) - start
                extent = fmax_f32(Float32(0.0), rem if rem < Float32(16.0) else Float32(16.0))
                mid = start + Float32(0.5) * extent
                mid_clamped = mid if mid < Float32(content_px) else Float32(content_px)
                norm = mid_clamped / Float32(content_px)
                ix = norm * Float32(content_cells) - Float32(0.5)
                k0 = Int32(cute.math.floor(ix))
                w1 = ix - Float32(k0)
                w0 = Float32(1.0) - w1
                k1 = k0 + Int32(1)
                k0c = cutlass.max(Int32(0), cutlass.min(content_cells - Int32(1), k0))
                k1c = cutlass.max(Int32(0), cutlass.min(content_cells - Int32(1), k1))

                # Evaluate exact 1D weights for k0c and k1c over s = 0..127
                scale = Float32(128.0) / Float32(content_cells)
                support = fmax_f32(scale, Float32(1.0))
                invscale = (Float32(1.0) / scale) if scale >= Float32(1.0) else Float32(1.0)

                c0 = scale * (Float32(k0c) + Float32(0.5))
                c1 = scale * (Float32(k1c) + Float32(0.5))
                xmin0 = cutlass.max(Int32(0), Int32(cute.math.floor(c0 - support + Float32(0.5))))
                xmax0 = cutlass.min(Int32(128), Int32(cute.math.floor(c0 + support + Float32(0.5))))
                xmin1 = cutlass.max(Int32(0), Int32(cute.math.floor(c1 - support + Float32(0.5))))
                xmax1 = cutlass.min(Int32(128), Int32(cute.math.floor(c1 + support + Float32(0.5))))

                # Adaptive average pool bounds (matching PyTorch adaptive_avg_pool2d)
                a0_lo = (k0c * Int32(128)) // content_cells
                a0_hi = ((k0c + Int32(1)) * Int32(128) + content_cells - Int32(1)) // content_cells
                a1_lo = (k1c * Int32(128)) // content_cells
                a1_hi = ((k1c + Int32(1)) * Int32(128) + content_cells - Int32(1)) // content_cells

                sum0 = Float32(0.0)
                sum1 = Float32(0.0)
                if use_avg_pool:
                    sum0 = Float32(a0_hi - a0_lo)
                    sum1 = Float32(a1_hi - a1_lo)
                else:
                    for s in range(128):
                        if (s >= xmin0) & (s < xmax0):
                            x0 = fabs_f32((Float32(s) - c0 + Float32(0.5)) * invscale)
                            sum0 = sum0 + fmax_f32(Float32(0.0), Float32(1.0) - x0)
                        if (s >= xmin1) & (s < xmax1):
                            x1 = fabs_f32((Float32(s) - c1 + Float32(0.5)) * invscale)
                            sum1 = sum1 + fmax_f32(Float32(0.0), Float32(1.0) - x1)
                inv_sum0 = (Float32(1.0) / sum0) if sum0 > Float32(0.0) else Float32(0.0)
                inv_sum1 = (Float32(1.0) / sum1) if sum1 > Float32(0.0) else Float32(0.0)

                for s in range(128):
                    v0 = Float32(0.0)
                    v1 = Float32(0.0)
                    if use_avg_pool:
                        if (s >= a0_lo) & (s < a0_hi):
                            v0 = inv_sum0
                        if (s >= a1_lo) & (s < a1_hi):
                            v1 = inv_sum1
                    else:
                        if (s >= xmin0) & (s < xmax0):
                            x0 = fabs_f32((Float32(s) - c0 + Float32(0.5)) * invscale)
                            v0 = fmax_f32(Float32(0.0), Float32(1.0) - x0) * inv_sum0
                        if (s >= xmin1) & (s < xmax1):
                            x1 = fabs_f32((Float32(s) - c1 + Float32(0.5)) * invscale)
                            v1 = fmax_f32(Float32(0.0), Float32(1.0) - x1) * inv_sum1
                    st_global_f32(row_base + Int64(s * 4), w0 * v0 + w1 * v1)

        cute.arch.griddepcontrol_launch_dependents()


class _RadioAddPosAndCls:
    """Writes hidden[cap + 10, 1152]: [0..10] = cls_token, [10..10+N] = patches_emb + pos_2d[r, c]."""

    @cute.jit
    def __call__(
        self,
        patches_emb: cute.Pointer,
        pos_2d: cute.Pointer,       # [128, 104, 1152] BF16
        cls_token: cute.Pointer,    # [10, 1152] BF16
        pos_meta: cute.Pointer,     # [4] int64: H_pad, W_pad, ch, cw
        num_patches_ptr: cute.Pointer,  # [1] int32
        hidden_out: cute.Pointer,   # [cap + 10, 1152] BF16
        total_rows: Int32,
        stream: cuda.CUstream,
    ):
        # 144 threads x 8 BF16 = 1152 elements per row (160 threads = 5 full warps)
        self.kernel(
            patches_emb, pos_2d, cls_token, pos_meta, num_patches_ptr, hidden_out, total_rows
        ).launch(grid=(total_rows, 1, 1), block=(160, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        patches_emb: cute.Pointer,
        pos_2d: cute.Pointer,
        cls_token: cute.Pointer,
        pos_meta: cute.Pointer,
        num_patches_ptr: cute.Pointer,
        hidden_out: cute.Pointer,
        total_rows: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        if tid < Int32(144):
            meta_t = cute.make_tensor(pos_meta, cute.make_layout((4,)))
            cols = Int32(meta_t[1]) // Int32(16)
            np_t = cute.make_tensor(num_patches_ptr, cute.make_layout((1,)))
            n_patches = np_t[0]

            out_addr = Int64(hidden_out.toint()) + Int64(row) * Int64(1152 * 2) + Int64(tid * 16)
            if row < Int32(10):
                cls_addr = Int64(cls_token.toint()) + Int64(row) * Int64(1152 * 2) + Int64(tid * 16)
                c0, c1, c2, c3 = ld_global_nc_v4_u32(cls_addr)
                st_global_v4_u32(out_addr, c0, c1, c2, c3)
            else:
                idx = row - Int32(10)
                if (idx < n_patches) & (cols > Int32(0)):
                    rr = idx // cols
                    cc = idx - rr * cols
                    p_addr = Int64(patches_emb.toint()) + Int64(idx) * Int64(1152 * 2) + Int64(tid * 16)
                    pe_addr = Int64(pos_2d.toint()) + Int64(rr * Int32(104) + cc) * Int64(1152 * 2) + Int64(tid * 16)
                    a0, a1, a2, a3 = ld_global_v4_u32(p_addr)
                    b0, b1, b2, b3 = ld_global_nc_v4_u32(pe_addr)
                    a_p = (a0, a1, a2, a3)
                    b_p = (b0, b1, b2, b3)
                    o_p = cute.make_rmem_tensor((4,), Uint32)
                    for i in cutlass.range_constexpr(4):
                        x0, x1 = _unpack_bf16x2_to_f32x2(a_p[i])
                        y0, y1 = _unpack_bf16x2_to_f32x2(b_p[i])
                        o_p[i] = _pack_f32x2_to_bf16x2_exact(x0 + y0, x1 + y1)
                    st_global_v4_u32(out_addr, o_p[0], o_p[1], o_p[2], o_p[3])
                else:
                    st_global_v4_u32(out_addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        cute.arch.griddepcontrol_launch_dependents()


def _get_radio_pos_filters(device: torch.device):
    ordinal, target = _resolve_cuda_target(device)
    spec_key = ("nemo_radio_pos_filters", torch.cuda.get_device_capability(target))
    key = (ordinal, *spec_key)
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            with torch.cuda.device(target):
                compiled = b12x_compile(
                    _RadioPosFilters1D(),
                    _dummy_ptr(Int64, 8),
                    _dummy_ptr(Float32, 16),
                    _dummy_ptr(Float32, 16),
                    current_cuda_stream(target),
                    compile_spec=KernelCompileSpec.from_key("nemo.radio_pos_filters", 1, spec_key),
                )
            _CACHE[key] = compiled
        return compiled


def _get_radio_add_pos_and_cls(device: torch.device):
    ordinal, target = _resolve_cuda_target(device)
    spec_key = ("nemo_radio_add_pos_cls", torch.cuda.get_device_capability(target))
    key = (ordinal, *spec_key)
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            with torch.cuda.device(target):
                compiled = b12x_compile(
                    _RadioAddPosAndCls(),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Int64, 8),
                    _dummy_ptr(Int32, 4),
                    _dummy_ptr(BFloat16, 16),
                    Int32(16),
                    current_cuda_stream(target),
                    compile_spec=KernelCompileSpec.from_key("nemo.radio_add_pos_cls", 1, spec_key),
                )
            _CACHE[key] = compiled
        return compiled


def _validate_pos_meta(pos_meta: torch.Tensor) -> torch.Tensor:
    if pos_meta.dtype != torch.int64:
        raise TypeError(f"pos_meta must have dtype torch.int64, got {pos_meta.dtype}")
    if pos_meta.numel() != 4:
        raise ValueError(
            f"pos_meta must contain exactly 4 int64 pixel bounds ([[H_pad, W_pad], [content_h, content_w]]), "
            f"got shape {tuple(pos_meta.shape)}"
        )
    if not pos_meta.is_contiguous():
        raise ValueError("pos_meta must be contiguous")
    return pos_meta.reshape(4)


@torch.library.custom_op("flare_nemo::radio_pos_filters", mutates_args=("fy", "fx"))
def _op_radio_pos_filters(pos_meta: torch.Tensor, fy: torch.Tensor, fx: torch.Tensor) -> None:
    meta = _validate_pos_meta(pos_meta)
    _, target = _resolve_cuda_target(meta.device, fy, fx)
    with torch.cuda.device(target):
        run_compiled(
            _get_radio_pos_filters(target),
            (_ptr(meta, Int64, 8), _ptr(fy, Float32, 16), _ptr(fx, Float32, 16), current_cuda_stream(target)),
        )


@_op_radio_pos_filters.register_fake
def _fake_radio_pos_filters(pos_meta, fy, fx) -> None:
    pass


@torch.library.custom_op("flare_nemo::radio_add_pos_cls", mutates_args=("hidden_out",))
def _op_radio_add_pos_cls(
    patches_emb: torch.Tensor,
    pos_2d: torch.Tensor,
    cls_token: torch.Tensor,
    pos_meta: torch.Tensor,
    num_patches: torch.Tensor,
    hidden_out: torch.Tensor,
) -> None:
    meta = _validate_pos_meta(pos_meta)
    _, target = _resolve_cuda_target(patches_emb.device, pos_2d, cls_token, meta, num_patches, hidden_out)
    with torch.cuda.device(target):
        run_compiled(
            _get_radio_add_pos_and_cls(target),
            (
                _ptr(patches_emb, BFloat16),
                _ptr(pos_2d, BFloat16),
                _ptr(cls_token, BFloat16),
                _ptr(meta, Int64, 8),
                _ptr(num_patches, Int32, 4),
                _ptr(hidden_out, BFloat16),
                Int32(hidden_out.shape[0]),
                current_cuda_stream(target),
            ),
        )


@_op_radio_add_pos_cls.register_fake
def _fake_radio_add_pos_cls(patches_emb, pos_2d, cls_token, pos_meta, num_patches, hidden_out) -> None:
    pass


def cute_radio_pos_and_cls(
    patches_emb: torch.Tensor,
    pos_embed_128x128: torch.Tensor,  # [128, 128, 1152] FP32 (contiguous) or [128, 1152, 128] FP32
    cls_token: torch.Tensor,          # [10, 1152] BF16
    pos_meta: torch.Tensor,           # [2, 2] int64: [[H_pad, W_pad], [content_h, content_w]]
    num_patches: torch.Tensor,        # [1] int32
    hidden_out: torch.Tensor,         # [cap + 10, 1152] BF16
) -> None:
    """100% static CUDA-graph content-normalized 2D pos_embed + 10 CLS token prepend."""
    meta = _validate_pos_meta(pos_meta)
    dev = patches_emb.device
    fy = torch.empty((128, 128), dtype=torch.float32, device=dev)
    fx = torch.empty((104, 128), dtype=torch.float32, device=dev)
    _op_radio_pos_filters(meta, fy, fx)
    # pos_embed_128x128 is stored pre-transposed as [128, 1152, 128] FP32 for 2 fast static GEMMs!
    # Step A: [128*1152, 128] @ fx.T [128, 104] -> [128, 1152, 104]
    tmp = torch.matmul(pos_embed_128x128.reshape(128 * 1152, 128), fx.t()).view(128, 1152 * 104)
    # Step B: fy [128, 128] @ [128, 1152*104] -> [128, 1152, 104] -> permute(0, 2, 1) -> [128, 104, 1152] BF16
    pos_2d = torch.matmul(fy, tmp).view(128, 1152, 104).permute(0, 2, 1).contiguous().to(torch.bfloat16)
    _op_radio_add_pos_cls(patches_emb, pos_2d, cls_token, meta, num_patches, hidden_out)


# ---------------------------------------------------------------------------
# 2. Fused Residual + LayerNorm (D=1152 ViT / D=1024 Decoder) + Optional Direct MXFP8
# ---------------------------------------------------------------------------
class _ResLayerNorm:
    """128-bit vectorized fused optional residual add + LayerNorm(D, eps) (+ direct MXFP8 quant).

    Supports D=1152 (5 warps, 144 active threads, 9 k-tiles of 128) and D=1024 (4 warps, 128 threads, 8 k-tiles).
    """

    def __init__(self, hidden_dim: int, add_residual: bool, emit_mxfp8: bool, eps: float):
        assert hidden_dim in (1024, 1152)
        self.hidden_dim = hidden_dim
        self.active_threads = hidden_dim // 8  # 128 or 144
        self.num_warps = (self.active_threads + 31) // 32  # 4 or 5
        self.block_threads = self.num_warps * 32  # 128 or 160
        self.k_tiles = hidden_dim // 128  # 8 or 9
        self.scale_row_bytes = hidden_dim // 32  # 32 or 36
        self.add_residual = add_residual
        self.emit_mxfp8 = emit_mxfp8
        self.eps = float(eps)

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
        ).launch(grid=(grid_rows, 1, 1), block=(self.block_threads, 1, 1), stream=stream, use_pdl=True)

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
        warp_buf = smem.allocate_tensor(Float32, cute.make_layout((self.num_warps * 2,)), byte_alignment=16)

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
        D = self.hidden_dim

        if row < num_rows:
            vals = cute.make_rmem_tensor((8,), Float32)
            s_val = Float32(0.0)
            is_active = tid < Int32(self.active_threads)
            if is_active:
                row_bf16 = Int64(row) * Int64(D * 2) + Int64(tid * 16)
                r0, r1, r2, r3 = ld_global_v4_u32(Int64(residual.toint()) + row_bf16)
                r_pairs = (r0, r1, r2, r3)
                if cutlass.const_expr(self.add_residual):
                    u0, u1, u2, u3 = ld_global_cs_v4_u32(Int64(update.toint()) + row_bf16)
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
            else:
                for i in cutlass.range_constexpr(8):
                    vals[i] = Float32(0.0)

            for off in (16, 8, 4, 2, 1):
                s_val = s_val + _shfl_xor_f32(s_val, Int32(off))
            if lane == Int32(0):
                warp_buf[warp] = s_val
            cute.arch.sync_threads()

            total_s = warp_buf[0]
            for w_idx in cutlass.range_constexpr(1, self.num_warps):
                total_s = total_s + warp_buf[w_idx]
            mean = total_s * Float32(1.0 / float(D))

            sq = Float32(0.0)
            if is_active:
                for i in cutlass.range_constexpr(8):
                    d = vals[i] - mean
                    vals[i] = d
                    sq = sq + d * d
            for off in (16, 8, 4, 2, 1):
                sq = sq + _shfl_xor_f32(sq, Int32(off))
            if lane == Int32(0):
                warp_buf[Int32(self.num_warps) + warp] = sq
            cute.arch.sync_threads()

            total_sq = warp_buf[self.num_warps]
            for w_idx in cutlass.range_constexpr(1, self.num_warps):
                total_sq = total_sq + warp_buf[self.num_warps + w_idx]
            inv_std = cute.math.rsqrt(total_sq * Float32(1.0 / float(D)) + Float32(self.eps))

            if cutlass.const_expr(self.emit_mxfp8):
                q_vals = cute.make_rmem_tensor((8,), Float32)
                if is_active:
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
                else:
                    for i in cutlass.range_constexpr(8):
                        q_vals[i] = Float32(0.0)

                # Warp-uniform shfl_xor across all 32 lanes (critical for D=1152 warp 4!).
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

                sb_1 = _shfl_xor_u32(sb, Int32(4))
                pair = sb | (sb_1 << Uint32(8))
                pair_hi = _shfl_xor_u32(pair, Int32(8))
                packed4 = pair | (pair_hi << Uint32(16))

                if is_active:
                    p_lo = cvt_f32x4_to_e4m3x4(q_vals[0] * inv_s, q_vals[1] * inv_s, q_vals[2] * inv_s, q_vals[3] * inv_s)
                    p_hi = cvt_f32x4_to_e4m3x4(q_vals[4] * inv_s, q_vals[5] * inv_s, q_vals[6] * inv_s, q_vals[7] * inv_s)
                    packed64 = (Uint64(p_hi) << Uint64(32)) | Uint64(p_lo)
                    st_global_u64(Int64(out_main.toint()) + Int64(row) * Int64(D) + Int64(tid * 8), packed64)
                    if lane16 == Int32(0):
                        sf_off = (
                            row_tile * Int64(self.k_tiles * 512)
                            + Int64(tile_k) * Int64(512)
                            + Int64(lane32 * Int32(16) + quarter * Int32(4))
                        )
                        st_global_u32(mma_base + sf_off, packed4)
                        st_global_u32(
                            Int64(scale_rows.toint()) + Int64(row) * Int64(self.scale_row_bytes) + Int64(tile_k * 4),
                            packed4,
                        )
            elif is_active:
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
                st_global_v4_u32(
                    Int64(out_main.toint()) + Int64(row) * Int64(D * 2) + Int64(tid * 16),
                    out_p[0], out_p[1], out_p[2], out_p[3],
                )
        elif cutlass.const_expr(self.emit_mxfp8):
            if tid < Int32(self.k_tiles):
                sf_off = (
                    row_tile * Int64(self.k_tiles * 512)
                    + Int64(tid) * Int64(512)
                    + Int64(lane32 * Int32(16) + quarter * Int32(4))
                )
                st_global_u32(mma_base + sf_off, Uint32(_UE8M0_ONE_X4))

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _get_res_ln(device: torch.device, hidden_dim: int, add_residual: bool, emit_mxfp8: bool, eps: float):
    ordinal, target = _resolve_cuda_target(device)
    spec_key = (
        "nemo_res_ln",
        torch.cuda.get_device_capability(target),
        int(hidden_dim),
        bool(add_residual),
        bool(emit_mxfp8),
        float(eps),
    )
    key = (ordinal, *spec_key)
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            out_ct = Uint8 if emit_mxfp8 else BFloat16
            with torch.cuda.device(target):
                compiled = b12x_compile(
                    _ResLayerNorm(hidden_dim, add_residual, emit_mxfp8, eps),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(out_ct, 16),
                    _dummy_ptr(Uint8, 4),
                    _dummy_ptr(Uint8, 4),
                    Int32(16),
                    Int32(128),
                    current_cuda_stream(target),
                    compile_spec=KernelCompileSpec.from_key("nemo.res_ln", 2, spec_key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_nemo::res_layernorm", mutates_args=("residual", "out"))
def _op_res_layernorm(
    residual: torch.Tensor,
    update: torch.Tensor | None,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out: torch.Tensor,
    eps: float,
) -> None:
    d = int(residual.shape[-1])
    add_res = update is not None
    upd = residual if update is None else update
    n = int(residual.shape[0])
    _, target = _resolve_cuda_target(residual.device, update, weight, bias, out)
    with torch.cuda.device(target):
        run_compiled(
            _get_res_ln(target, d, add_res, False, eps),
            (
                _ptr(residual, BFloat16),
                _ptr(upd, BFloat16),
                _ptr(weight, BFloat16),
                _ptr(bias, BFloat16),
                _ptr(out, BFloat16),
                _dummy_ptr(Uint8, 4),
                _dummy_ptr(Uint8, 4),
                Int32(n),
                Int32(n),
                current_cuda_stream(target),
            ),
        )


@_op_res_layernorm.register_fake
def _fake_res_layernorm(residual, update, weight, bias, out, eps) -> None:
    pass


@torch.library.custom_op(
    "flare_nemo::res_layernorm_mxfp8", mutates_args=("residual", "out_fp8", "scale_rows", "scale_mma")
)
def _op_res_layernorm_mxfp8(
    residual: torch.Tensor,
    update: torch.Tensor | None,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out_fp8: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    eps: float,
) -> None:
    d = int(residual.shape[-1])
    add_res = update is not None
    upd = residual if update is None else update
    n = int(residual.shape[0])
    padded = ((n + 127) // 128) * 128
    _, target = _resolve_cuda_target(residual.device, update, weight, bias, out_fp8, scale_rows, scale_mma)
    with torch.cuda.device(target):
        run_compiled(
            _get_res_ln(target, d, add_res, True, eps),
            (
                _ptr(residual, BFloat16),
                _ptr(upd, BFloat16),
                _ptr(weight, BFloat16),
                _ptr(bias, BFloat16),
                _ptr(out_fp8, Uint8),
                _ptr(scale_rows, Uint8, 4),
                _ptr(scale_mma, Uint8, 4),
                Int32(n),
                Int32(padded),
                current_cuda_stream(target),
            ),
        )


@_op_res_layernorm_mxfp8.register_fake
def _fake_res_layernorm_mxfp8(residual, update, weight, bias, out_fp8, scale_rows, scale_mma, eps) -> None:
    pass


def cute_res_layernorm(
    residual: torch.Tensor, update: torch.Tensor | None, weight: torch.Tensor, bias: torch.Tensor, out: torch.Tensor, eps: float
) -> None:
    _op_res_layernorm(residual, update, weight, bias, out, float(eps))


def cute_res_layernorm_mxfp8(
    residual: torch.Tensor,
    update: torch.Tensor | None,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out_fp8: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    eps: float,
) -> None:
    _op_res_layernorm_mxfp8(residual, update, weight, bias, out_fp8, scale_rows, scale_mma, float(eps))


# ---------------------------------------------------------------------------
# 3. RADIO QKV Split (BF16 d=72 OR FP8 d=128 zero-padded) + SM120 FP8 FMHA
# ---------------------------------------------------------------------------
class _RadioQkvSplit:
    """Splits `[N, 3456]` (Q, K, V concatenated `[3, 16, 72]`) into Q, K, V tensors.

    - BF16 mode: `[N, 16, 72]` BF16 (direct 128-bit copy).
    - FP8 mode: `[N, 16, 128]` FP8 E4M3 with calibrated static scales (`RADIO_FP8_QK_SCALE=2.0`,
      `RADIO_FP8_V_SCALE=4.0`; dynamic-range limits `|Q|, |K| <= 224.0` and `|V| <= 112.0` before
      E4M3 saturation at 448) and dims `[72..128)` zero-padded for SM120 FP8-TMA FMHA (`d=128`).
    """

    def __init__(self, emit_fp8: bool):
        self.emit_fp8 = emit_fp8

    @cute.jit
    def __call__(
        self,
        qkv: cute.Pointer,
        q_out: cute.Pointer,
        k_out: cute.Pointer,
        v_out: cute.Pointer,
        num_rows: Int32,
        stream: cuda.CUstream,
    ):
        # 16 heads per row.
        # BF16: 16 * 9 = 144 threads (160 threads, 9 threads/head x 8 BF16 = 72 elems)
        # FP8:  16 * 16 = 256 threads (16 threads/head x 8 elems = 128 elems; threads 0..8 read 72, 9..15 zero)
        threads = 256 if self.emit_fp8 else 160
        self.kernel(qkv, q_out, k_out, v_out, num_rows).launch(
            grid=(num_rows, 1, 1), block=(threads, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        qkv: cute.Pointer,
        q_out: cute.Pointer,
        k_out: cute.Pointer,
        v_out: cute.Pointer,
        num_rows: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        qkv_base = Int64(qkv.toint()) + Int64(row) * Int64(3456 * 2)

        if cutlass.const_expr(self.emit_fp8):
            head = tid >> Int32(4)       # 0..15
            sub = tid & Int32(15)        # 0..15 (8 elems each -> 128)
            dst_off = Int64(row) * Int64(16 * 128) + Int64(head * Int32(128) + sub * Int32(8))
            if sub < Int32(9):
                src_in_part = Int64(head * Int32(72) + sub * Int32(8)) * Int64(2)
                # Q
                a0, a1, a2, a3 = ld_global_cs_v4_u32(qkv_base + src_in_part)
                x0, x1 = _unpack_bf16x2_to_f32x2(a0)
                x2, x3 = _unpack_bf16x2_to_f32x2(a1)
                x4, x5 = _unpack_bf16x2_to_f32x2(a2)
                x6, x7 = _unpack_bf16x2_to_f32x2(a3)
                s_qk = Float32(RADIO_FP8_QK_SCALE)
                lo = cvt_f32x4_to_e4m3x4(x0 * s_qk, x1 * s_qk, x2 * s_qk, x3 * s_qk)
                hi = cvt_f32x4_to_e4m3x4(x4 * s_qk, x5 * s_qk, x6 * s_qk, x7 * s_qk)
                st_global_u64(Int64(q_out.toint()) + dst_off, (Uint64(hi) << Uint64(32)) | Uint64(lo))
                # K
                a0, a1, a2, a3 = ld_global_cs_v4_u32(qkv_base + Int64(1152 * 2) + src_in_part)
                x0, x1 = _unpack_bf16x2_to_f32x2(a0)
                x2, x3 = _unpack_bf16x2_to_f32x2(a1)
                x4, x5 = _unpack_bf16x2_to_f32x2(a2)
                x6, x7 = _unpack_bf16x2_to_f32x2(a3)
                lo = cvt_f32x4_to_e4m3x4(x0 * s_qk, x1 * s_qk, x2 * s_qk, x3 * s_qk)
                hi = cvt_f32x4_to_e4m3x4(x4 * s_qk, x5 * s_qk, x6 * s_qk, x7 * s_qk)
                st_global_u64(Int64(k_out.toint()) + dst_off, (Uint64(hi) << Uint64(32)) | Uint64(lo))
                # V
                a0, a1, a2, a3 = ld_global_cs_v4_u32(qkv_base + Int64(2304 * 2) + src_in_part)
                x0, x1 = _unpack_bf16x2_to_f32x2(a0)
                x2, x3 = _unpack_bf16x2_to_f32x2(a1)
                x4, x5 = _unpack_bf16x2_to_f32x2(a2)
                x6, x7 = _unpack_bf16x2_to_f32x2(a3)
                s_v = Float32(RADIO_FP8_V_SCALE)
                lo = cvt_f32x4_to_e4m3x4(x0 * s_v, x1 * s_v, x2 * s_v, x3 * s_v)
                hi = cvt_f32x4_to_e4m3x4(x4 * s_v, x5 * s_v, x6 * s_v, x7 * s_v)
                st_global_u64(Int64(v_out.toint()) + dst_off, (Uint64(hi) << Uint64(32)) | Uint64(lo))
            else:
                st_global_u64(Int64(q_out.toint()) + dst_off, Uint64(0))
                st_global_u64(Int64(k_out.toint()) + dst_off, Uint64(0))
                st_global_u64(Int64(v_out.toint()) + dst_off, Uint64(0))
        else:
            if tid < Int32(144):
                off = Int64(tid * 16)
                dst_row = Int64(row) * Int64(1152 * 2) + off
                q0, q1, q2, q3 = ld_global_cs_v4_u32(qkv_base + off)
                k0, k1, k2, k3 = ld_global_cs_v4_u32(qkv_base + Int64(1152 * 2) + off)
                v0, v1, v2, v3 = ld_global_cs_v4_u32(qkv_base + Int64(2304 * 2) + off)
                st_global_v4_u32(Int64(q_out.toint()) + dst_row, q0, q1, q2, q3)
                st_global_v4_u32(Int64(k_out.toint()) + dst_row, k0, k1, k2, k3)
                st_global_v4_u32(Int64(v_out.toint()) + dst_row, v0, v1, v2, v3)
        cute.arch.griddepcontrol_launch_dependents()


class _RadioAttnUnpad72:
    """Slices `[N, 16, 128]` BF16 FMHA output back to contiguous `[N, 1152]` (`[N, 16, 72]`) BF16.

    Zeroes inactive tail rows (`row >= cu_seqlens[1]`) directly without per-block buffer memsets.
    """

    @cute.jit
    def __call__(
        self,
        attn_128: cute.Pointer,
        cu_seqlens: cute.Pointer,
        out_72: cute.Pointer,
        num_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(attn_128, cu_seqlens, out_72, num_rows).launch(
            grid=(num_rows, 1, 1), block=(160, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        attn_128: cute.Pointer,
        cu_seqlens: cute.Pointer,
        out_72: cute.Pointer,
        num_rows: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        if tid < Int32(144):
            cu_t = cute.make_tensor(cu_seqlens, cute.make_layout((2,), stride=(1,)))
            valid_rows = cu_t[Int32(1)]
            dst_addr = Int64(out_72.toint()) + Int64(row) * Int64(1152 * 2) + Int64(tid * 16)
            if row < valid_rows:
                head = tid // Int32(9)
                sub = tid - head * Int32(9)
                src_addr = Int64(attn_128.toint()) + (Int64(row) * Int64(16 * 128) + Int64(head * Int32(128) + sub * Int32(8))) * Int64(2)
                a0, a1, a2, a3 = ld_global_cs_v4_u32(src_addr)
                st_global_v4_u32(dst_addr, a0, a1, a2, a3)
            else:
                st_global_v4_u32(dst_addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        cute.arch.griddepcontrol_launch_dependents()


def _get_radio_qkv_split(device: torch.device, emit_fp8: bool):
    ordinal, target = _resolve_cuda_target(device)
    spec_key = (
        "nemo_radio_qkv_split",
        torch.cuda.get_device_capability(target),
        bool(emit_fp8),
        float(RADIO_FP8_QK_SCALE) if emit_fp8 else 0.0,
        float(RADIO_FP8_V_SCALE) if emit_fp8 else 0.0,
    )
    key = (ordinal, *spec_key)
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            ct = Uint8 if emit_fp8 else BFloat16
            with torch.cuda.device(target):
                compiled = b12x_compile(
                    _RadioQkvSplit(emit_fp8),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(ct, 16),
                    _dummy_ptr(ct, 16),
                    _dummy_ptr(ct, 16),
                    Int32(16),
                    current_cuda_stream(target),
                    compile_spec=KernelCompileSpec.from_key("nemo.radio_qkv_split", 3, spec_key),
                )
            _CACHE[key] = compiled
        return compiled


def _get_radio_attn_unpad72(device: torch.device):
    ordinal, target = _resolve_cuda_target(device)
    spec_key = ("nemo_radio_unpad72", torch.cuda.get_device_capability(target))
    key = (ordinal, *spec_key)
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            with torch.cuda.device(target):
                compiled = b12x_compile(
                    _RadioAttnUnpad72(),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Int32, 4),
                    _dummy_ptr(BFloat16, 16),
                    Int32(16),
                    current_cuda_stream(target),
                    compile_spec=KernelCompileSpec.from_key("nemo.radio_unpad72", 3, spec_key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_nemo::radio_qkv_split", mutates_args=("q_out", "k_out", "v_out"))
def _op_radio_qkv_split(
    qkv: torch.Tensor, q_out: torch.Tensor, k_out: torch.Tensor, v_out: torch.Tensor, emit_fp8: bool
) -> None:
    ct = Uint8 if emit_fp8 else BFloat16
    _, target = _resolve_cuda_target(qkv.device, q_out, k_out, v_out)
    with torch.cuda.device(target):
        run_compiled(
            _get_radio_qkv_split(target, emit_fp8),
            (
                _ptr(qkv, BFloat16),
                _ptr(q_out, ct),
                _ptr(k_out, ct),
                _ptr(v_out, ct),
                Int32(qkv.shape[0]),
                current_cuda_stream(target),
            ),
        )


@_op_radio_qkv_split.register_fake
def _fake_radio_qkv_split(qkv, q_out, k_out, v_out, emit_fp8) -> None:
    pass


def _get_radio_sm120_fp8_attn(device: torch.device):
    """Validate SM120/SM121 capability and flashinfer ragged FMHA symbol, then compile and cache once."""
    import inspect

    ordinal, target = _resolve_cuda_target(device)
    capability = torch.cuda.get_device_capability(target)
    if capability not in ((12, 0), (12, 1)):
        raise RuntimeError(
            "Nemotron-3.5-Parse SM120/SM121 FP8-TMA ViT attention requires SM120 or SM121, "
            f"got SM{capability[0]}{capability[1]}"
        )
    key = (ordinal, "nemo_radio_sm120_fp8_attn", capability)
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            try:
                from flashinfer.cute_dsl.attention.fmha.sm120 import compile_sm120_fmha_fp8_ragged_kernel
            except ImportError as exc:
                raise RuntimeError(
                    "Nemotron-3.5-Parse SM120 FP8-TMA ViT attention requires "
                    "flashinfer.cute_dsl.attention.fmha.sm120.compile_sm120_fmha_fp8_ragged_kernel"
                ) from exc
            sig = inspect.signature(compile_sm120_fmha_fp8_ragged_kernel)
            if "valid_head_dim" not in sig.parameters:
                raise RuntimeError(
                    "Nemotron-3.5-Parse SM120 FP8-TMA ViT attention requires flashinfer "
                    "compile_sm120_fmha_fp8_ragged_kernel with valid_head_dim support (flashinfer#643)"
                )
            with torch.cuda.device(target):
                compiled = compile_sm120_fmha_fp8_ragged_kernel(
                    in_dtype=torch.float8_e4m3fn,
                    out_dtype=torch.bfloat16,
                    num_qo_heads=16,
                    num_kv_heads=16,
                    head_dim=128,
                    is_causal=False,
                    kv_tile=128,
                    q_tile=128,
                    device=target,
                    with_lse=False,
                    balanced_scheduler=False,
                    enable_skip_softmax=False,
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_nemo::radio_sm120_fp8_attn", mutates_args=("tmp_128", "out_1152"))
def _op_radio_sm120_fp8_attn(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    cu_seqlens: torch.Tensor,
    tmp_128: torch.Tensor,
    out_1152: torch.Tensor,
    max_seqlen: int,
) -> None:
    sm_scale = (1.0 / math.sqrt(72.0)) / (RADIO_FP8_QK_SCALE * RADIO_FP8_QK_SCALE)
    v_scale = 1.0 / RADIO_FP8_V_SCALE
    _, target = _resolve_cuda_target(q_fp8.device, k_fp8, v_fp8, cu_seqlens, tmp_128, out_1152)
    with torch.cuda.device(target):
        cu_i32 = cu_seqlens.to(torch.int32)
        kernel_fn = _get_radio_sm120_fp8_attn(target)
        kernel_fn(
            q_fp8,
            k_fp8,
            v_fp8,
            tmp_128,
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
        run_compiled(
            _get_radio_attn_unpad72(target),
            (
                _ptr(tmp_128, BFloat16),
                _ptr(cu_i32, Int32, 4),
                _ptr(out_1152, BFloat16),
                Int32(q_fp8.shape[0]),
                current_cuda_stream(target),
            ),
        )


@_op_radio_sm120_fp8_attn.register_fake
def _fake_radio_sm120_fp8_attn(q_fp8, k_fp8, v_fp8, cu_seqlens, tmp_128, out_1152, max_seqlen) -> None:
    pass


def cute_radio_qkv_split(qkv, q_out, k_out, v_out) -> None:
    _op_radio_qkv_split(qkv, q_out, k_out, v_out, False)


def cute_radio_qkv_split_fp8_pad128(qkv, q_out, k_out, v_out) -> None:
    _op_radio_qkv_split(qkv, q_out, k_out, v_out, True)


def cute_radio_sm120_fp8_attn(q_fp8, k_fp8, v_fp8, cu_seqlens, tmp_128, out_1152, max_seqlen: int) -> None:
    _op_radio_sm120_fp8_attn(q_fp8, k_fp8, v_fp8, cu_seqlens, tmp_128, out_1152, int(max_seqlen))


# ---------------------------------------------------------------------------
# 4. Exact erf-GELU + Optional Tail Zero-Pad + Direct MXFP8 Quantize
#    Supports ViT (real=4304, pad=4352, k_tiles=34) AND Decoder (real=4096, pad=4096, k_tiles=32)
# ---------------------------------------------------------------------------
class _GeluExactMXFP8:
    """1 CTA per (row, 512-elem chunk -> 64 threads = 2 warps = 4 k-tiles of 128)."""

    def __init__(self, real_dim: int, pad_dim: int):
        assert pad_dim % 128 == 0 and real_dim <= pad_dim
        self.real_dim = real_dim
        self.pad_dim = pad_dim
        self.k_tiles = pad_dim // 128
        self.chunks_per_row = (pad_dim + 511) // 512
        self.scale_row_bytes = pad_dim // 32

    @cute.jit
    def __call__(
        self,
        inp: cute.Pointer,       # [num_rows, pad_dim] BF16 (with bias already added, or real_dim if real_dim==pad_dim)
        bias: cute.Pointer,      # [pad_dim] BF16 (fused bias add!)
        out_fp8: cute.Pointer,   # [num_rows, pad_dim] FP8
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(inp, bias, out_fp8, scale_rows, scale_mma, num_rows, padded_rows).launch(
            grid=(padded_rows, self.chunks_per_row, 1), block=(64, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        inp: cute.Pointer,
        bias: cute.Pointer,
        out_fp8: cute.Pointer,
        scale_rows: cute.Pointer,
        scale_mma: cute.Pointer,
        num_rows: Int32,
        padded_rows: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        row, chunk, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        sub_k = tid >> Int32(4)  # 0..3
        lane16 = tid & Int32(15)
        tile_k = chunk * Int32(4) + sub_k
        col = tile_k * Int32(128) + lane16 * Int32(8)

        row_tile = Int64(row // Int32(128))
        row_in_tile = row % Int32(128)
        lane32 = row_in_tile % Int32(32)
        quarter = row_in_tile // Int32(32)
        mma_base = Int64(scale_mma.toint())

        if tile_k < Int32(self.k_tiles):
            if row < num_rows:
                y = cute.make_rmem_tensor((8,), Float32)
                if col < Int32(self.real_dim):
                    src_off = Int64(row) * Int64(self.pad_dim * 2) + Int64(col * 2)
                    a0, a1, a2, a3 = ld_global_cs_v4_u32(Int64(inp.toint()) + src_off)
                    b0, b1, b2, b3 = ld_global_nc_v4_u32(Int64(bias.toint()) + Int64(col * 2))
                    ap = (a0, a1, a2, a3)
                    bp = (b0, b1, b2, b3)
                    for i in cutlass.range_constexpr(4):
                        x0, x1 = _unpack_bf16x2_to_f32x2(ap[i])
                        bi0, bi1 = _unpack_bf16x2_to_f32x2(bp[i])
                        g0 = _gelu_exact_f32(x0 + bi0)
                        g1 = _gelu_exact_f32(x1 + bi1)
                        # Round to BF16 before MXFP8 quant for bit-consistent activation statistics
                        gp = _pack_f32x2_to_bf16x2_exact(g0, g1)
                        y[2 * i], y[2 * i + 1] = _unpack_bf16x2_to_f32x2(gp)
                else:
                    for i in cutlass.range_constexpr(8):
                        y[i] = Float32(0.0)

                local_amax = fabs_f32(y[0])
                for i in cutlass.range_constexpr(1, 8):
                    local_amax = fmax_f32(local_amax, fabs_f32(y[i]))
                blk_amax = fmax_f32(local_amax, _shfl_xor_f32(local_amax, Int32(1)))
                blk_amax = fmax_f32(blk_amax, _shfl_xor_f32(blk_amax, Int32(2)))

                sb = Uint32(_UE8M0_ONE)
                _, sb = pow2_ceil_ue8m0(blk_amax * Float32(1.0 / FLOAT8_E4M3_MAX))
                if blk_amax == Float32(0.0):
                    sb = Uint32(_UE8M0_ONE)
                inv_s = ue8m0_to_output_scale(sb)

                p_lo = cvt_f32x4_to_e4m3x4(y[0] * inv_s, y[1] * inv_s, y[2] * inv_s, y[3] * inv_s)
                p_hi = cvt_f32x4_to_e4m3x4(y[4] * inv_s, y[5] * inv_s, y[6] * inv_s, y[7] * inv_s)
                st_global_u64(
                    Int64(out_fp8.toint()) + Int64(row) * Int64(self.pad_dim) + Int64(col),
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
                    st_global_u32(
                        Int64(scale_rows.toint()) + Int64(row) * Int64(self.scale_row_bytes) + Int64(tile_k * 4),
                        packed4,
                    )
            elif lane16 == Int32(0):
                sf_off = (
                    row_tile * Int64(self.k_tiles * 512)
                    + Int64(tile_k) * Int64(512)
                    + Int64(lane32 * Int32(16) + quarter * Int32(4))
                )
                st_global_u32(mma_base + sf_off, Uint32(_UE8M0_ONE_X4))

        cute.arch.griddepcontrol_launch_dependents()


def _get_gelu_exact_mxfp8(device: torch.device, real_dim: int, pad_dim: int):
    ordinal, target = _resolve_cuda_target(device)
    spec_key = ("nemo_gelu_mxfp8", torch.cuda.get_device_capability(target), int(real_dim), int(pad_dim))
    key = (ordinal, *spec_key)
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            with torch.cuda.device(target):
                compiled = b12x_compile(
                    _GeluExactMXFP8(real_dim, pad_dim),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Uint8, 16),
                    _dummy_ptr(Uint8, 4),
                    _dummy_ptr(Uint8, 4),
                    Int32(16),
                    Int32(128),
                    current_cuda_stream(target),
                    compile_spec=KernelCompileSpec.from_key("nemo.gelu_mxfp8", 2, spec_key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_nemo::gelu_exact_mxfp8", mutates_args=("out_fp8", "scale_rows", "scale_mma"))
def _op_gelu_exact_mxfp8(
    inp: torch.Tensor,
    bias: torch.Tensor,
    out_fp8: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    real_dim: int,
) -> None:
    n = int(inp.shape[0])
    pad_dim = int(inp.shape[1])
    padded = ((n + 127) // 128) * 128
    _, target = _resolve_cuda_target(inp.device, bias, out_fp8, scale_rows, scale_mma)
    with torch.cuda.device(target):
        run_compiled(
            _get_gelu_exact_mxfp8(target, int(real_dim), pad_dim),
            (
                _ptr(inp, BFloat16),
                _ptr(bias, BFloat16),
                _ptr(out_fp8, Uint8),
                _ptr(scale_rows, Uint8, 4),
                _ptr(scale_mma, Uint8, 4),
                Int32(n),
                Int32(padded),
                current_cuda_stream(target),
            ),
        )


@_op_gelu_exact_mxfp8.register_fake
def _fake_gelu_exact_mxfp8(inp, bias, out_fp8, scale_rows, scale_mma, real_dim) -> None:
    pass


def cute_gelu_exact_mxfp8(
    inp: torch.Tensor, bias: torch.Tensor, out_fp8: torch.Tensor, scale_rows: torch.Tensor, scale_mma: torch.Tensor, real_dim: int
) -> None:
    _op_gelu_exact_mxfp8(inp, bias, out_fp8, scale_rows, scale_mma, int(real_dim))


# ---------------------------------------------------------------------------
# 5. Decoder Fused NoPE QKV Split + Paged BF16/FP8 KV Cache Scatter
#    qkv: [N, 2048] (Q=16x64=1024, K=8x64=512, V=8x64=512), bias: [2048]
# ---------------------------------------------------------------------------
class _DecoderNoPEKvWrite:
    """1 CTA per token, 256 threads (128 Q threads + 64 K threads + 64 V threads, 8 elems/thread)."""

    def __init__(self, kv_fp8: bool, add_bias: bool, page_tokens: int = 128):
        self.kv_fp8 = kv_fp8
        self.add_bias = add_bias
        self.page_tokens = page_tokens

    @cute.jit
    def __call__(
        self,
        qkv: cute.Pointer,
        qkv_bias: cute.Pointer,
        slots: cute.Pointer,     # [N] int64 (token_slot = page * 128 + offset, -1 = skip)
        q_out: cute.Pointer,     # [N, 16, 64] BF16
        k_cache: cute.Pointer,   # [num_pages, 128, 8, 64] BF16 or FP8
        v_cache: cute.Pointer,   # [num_pages, 128, 8, 64] BF16 or FP8
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(qkv, qkv_bias, slots, q_out, k_cache, v_cache, num_tokens).launch(
            grid=(num_tokens, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        qkv: cute.Pointer,
        qkv_bias: cute.Pointer,
        slots: cute.Pointer,
        q_out: cute.Pointer,
        k_cache: cute.Pointer,
        v_cache: cute.Pointer,
        num_tokens: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()

        src_addr = Int64(qkv.toint()) + Int64(row) * Int64(2048 * 2) + Int64(tid * 16)
        a0, a1, a2, a3 = ld_global_v4_u32(src_addr)
        ap = (a0, a1, a2, a3)
        out_p = cute.make_rmem_tensor((4,), Uint32)

        if cutlass.const_expr(self.add_bias):
            b0, b1, b2, b3 = ld_global_nc_v4_u32(Int64(qkv_bias.toint()) + Int64(tid * 16))
            bp = (b0, b1, b2, b3)
            for i in cutlass.range_constexpr(4):
                x0, x1 = _unpack_bf16x2_to_f32x2(ap[i])
                bi0, bi1 = _unpack_bf16x2_to_f32x2(bp[i])
                out_p[i] = _pack_f32x2_to_bf16x2_exact(x0 + bi0, x1 + bi1)
        else:
            for i in cutlass.range_constexpr(4):
                out_p[i] = ap[i]

        if tid < Int32(128):
            dst_q = Int64(q_out.toint()) + Int64(row) * Int64(1024 * 2) + Int64(tid * 16)
            st_global_v4_u32(dst_q, out_p[0], out_p[1], out_p[2], out_p[3])
        else:
            slots_t = cute.make_tensor(slots, cute.make_layout((num_tokens,)))
            slot = slots_t[row]
            if slot >= Int64(0):
                is_v = tid >= Int32(192)
                sub_tid = cutlass.select_(is_v, tid - Int32(192), tid - Int32(128))  # 0..63 (64*8=512 elems)
                cache_base = cutlass.select_(is_v, Int64(v_cache.toint()), Int64(k_cache.toint()))
                if cutlass.const_expr(self.kv_fp8):
                    f0, f1 = _unpack_bf16x2_to_f32x2(out_p[0])
                    f2, f3 = _unpack_bf16x2_to_f32x2(out_p[1])
                    f4, f5 = _unpack_bf16x2_to_f32x2(out_p[2])
                    f6, f7 = _unpack_bf16x2_to_f32x2(out_p[3])
                    lo = cvt_f32x4_to_e4m3x4(f0, f1, f2, f3)
                    hi = cvt_f32x4_to_e4m3x4(f4, f5, f6, f7)
                    dst_kv = cache_base + slot * Int64(512) + Int64(sub_tid * 8)
                    st_global_u64(dst_kv, (Uint64(hi) << Uint64(32)) | Uint64(lo))
                else:
                    dst_kv = cache_base + slot * Int64(512 * 2) + Int64(sub_tid * 16)
                    st_global_v4_u32(dst_kv, out_p[0], out_p[1], out_p[2], out_p[3])

        cute.arch.griddepcontrol_launch_dependents()


def _get_decoder_kv_write(device: torch.device, kv_fp8: bool, add_bias: bool):
    ordinal, target = _resolve_cuda_target(device)
    spec_key = ("nemo_kv_write", torch.cuda.get_device_capability(target), bool(kv_fp8), bool(add_bias))
    key = (ordinal, *spec_key)
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            kv_ct = Uint8 if kv_fp8 else BFloat16
            with torch.cuda.device(target):
                compiled = b12x_compile(
                    _DecoderNoPEKvWrite(kv_fp8, add_bias),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Int64, 8),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(kv_ct, 16),
                    _dummy_ptr(kv_ct, 16),
                    Int32(16),
                    current_cuda_stream(target),
                    compile_spec=KernelCompileSpec.from_key("nemo.kv_write", 1, spec_key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_nemo::decoder_kv_write", mutates_args=("q_out", "k_cache", "v_cache"))
def _op_decoder_kv_write(
    qkv: torch.Tensor,
    qkv_bias: torch.Tensor | None,
    slots: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> None:
    kv_fp8 = k_cache.dtype == torch.float8_e4m3fn
    add_bias = qkv_bias is not None
    b = qkv if qkv_bias is None else qkv_bias
    kv_ct = Uint8 if kv_fp8 else BFloat16
    _, target = _resolve_cuda_target(qkv.device, qkv_bias, slots, q_out, k_cache, v_cache)
    with torch.cuda.device(target):
        run_compiled(
            _get_decoder_kv_write(target, kv_fp8, add_bias),
            (
                _ptr(qkv, BFloat16),
                _ptr(b, BFloat16),
                _ptr(slots, Int64, 8),
                _ptr(q_out, BFloat16),
                _ptr(k_cache, kv_ct),
                _ptr(v_cache, kv_ct),
                Int32(qkv.shape[0]),
                current_cuda_stream(target),
            ),
        )


@_op_decoder_kv_write.register_fake
def _fake_decoder_kv_write(qkv, qkv_bias, slots, q_out, k_cache, v_cache) -> None:
    pass


def cute_decoder_kv_write(
    qkv: torch.Tensor,
    qkv_bias: torch.Tensor | None,
    slots: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> None:
    _op_decoder_kv_write(qkv, qkv_bias, slots, q_out, k_cache, v_cache)


# ---------------------------------------------------------------------------
# 6. RADIO Neck Finalize: places summary at [num_features - 1] and zeros padded tail
# ---------------------------------------------------------------------------
class _RadioNeckFinalize:
    """Writes out[0..nf-1] = feats[0..nf-1], out[nf-1] = summary[0], out[nf..cap_feats] = 0."""

    @cute.jit
    def __call__(
        self,
        feats: cute.Pointer,       # [cap // 4, 1024] BF16
        summary: cute.Pointer,     # [1, 1024] BF16
        num_features_ptr: cute.Pointer,  # [1] int32
        out: cute.Pointer,         # [cap // 4 + 1, 1024] BF16
        cap_feats: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(feats, summary, num_features_ptr, out, cap_feats).launch(
            grid=(cap_feats, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        feats: cute.Pointer,
        summary: cute.Pointer,
        num_features_ptr: cute.Pointer,
        out: cute.Pointer,
        cap_feats: Int32,
    ):
        cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        nf_t = cute.make_tensor(num_features_ptr, cute.make_layout((1,)))
        nf = nf_t[0]
        dst_addr = Int64(out.toint()) + Int64(row) * Int64(1024 * 2) + Int64(tid * 16)
        if (nf > Int32(0)) & (row < nf - Int32(1)):
            a0, a1, a2, a3 = ld_global_cs_v4_u32(Int64(feats.toint()) + Int64(row) * Int64(1024 * 2) + Int64(tid * 16))
            st_global_v4_u32(dst_addr, a0, a1, a2, a3)
        elif (nf > Int32(0)) & (row == nf - Int32(1)):
            a0, a1, a2, a3 = ld_global_nc_v4_u32(Int64(summary.toint()) + Int64(tid * 16))
            st_global_v4_u32(dst_addr, a0, a1, a2, a3)
        else:
            st_global_v4_u32(dst_addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        cute.arch.griddepcontrol_launch_dependents()


def _get_radio_neck_finalize(device: torch.device):
    ordinal, target = _resolve_cuda_target(device)
    spec_key = ("nemo_neck_finalize", torch.cuda.get_device_capability(target))
    key = (ordinal, *spec_key)
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            with torch.cuda.device(target):
                compiled = b12x_compile(
                    _RadioNeckFinalize(),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(BFloat16, 16),
                    _dummy_ptr(Int32, 4),
                    _dummy_ptr(BFloat16, 16),
                    Int32(16),
                    current_cuda_stream(target),
                    compile_spec=KernelCompileSpec.from_key("nemo.neck_finalize", 2, spec_key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op("flare_nemo::radio_neck_finalize", mutates_args=("out",))
def _op_radio_neck_finalize(
    feats: torch.Tensor, summary: torch.Tensor, num_features: torch.Tensor, out: torch.Tensor
) -> None:
    _, target = _resolve_cuda_target(feats.device, summary, num_features, out)
    with torch.cuda.device(target):
        run_compiled(
            _get_radio_neck_finalize(target),
            (
                _ptr(feats, BFloat16),
                _ptr(summary, BFloat16),
                _ptr(num_features, Int32, 4),
                _ptr(out, BFloat16),
                Int32(out.shape[0]),
                current_cuda_stream(target),
            ),
        )


@_op_radio_neck_finalize.register_fake
def _fake_radio_neck_finalize(feats, summary, num_features, out) -> None:
    pass


def cute_radio_neck_finalize(feats: torch.Tensor, summary: torch.Tensor, num_features: torch.Tensor, out: torch.Tensor) -> None:
    _op_radio_neck_finalize(feats, summary, num_features, out)


def precompile_all(device: torch.device, *, fp8_vision_attn: bool = False) -> None:
    """Precompile all SM120 CuTe-DSL kernels before CUDA graph capture."""
    _get_radio_pos_filters(device)
    _get_radio_add_pos_and_cls(device)
    for d, eps in ((1152, 1e-6), (1024, 1e-5)):
        for add_res in (False, True):
            for q in (False, True):
                _get_res_ln(device, d, add_res, q, eps)
    _get_radio_qkv_split(device, False)
    _get_radio_qkv_split(device, True)
    _get_radio_attn_unpad72(device)
    if fp8_vision_attn:
        _get_radio_sm120_fp8_attn(device)
    _get_gelu_exact_mxfp8(device, 4304, 4352)
    _get_gelu_exact_mxfp8(device, 4096, 4096)
    for kv_fp8 in (False, True):
        for add_b in (False, True):
            _get_decoder_kv_write(device, kv_fp8, add_b)
    _get_radio_neck_finalize(device)
