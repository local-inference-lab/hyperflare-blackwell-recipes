# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Persistent SM120 CuTe-DSL 18-Layer Cooperative BF16 Decode Megakernel for PaddleOCR-VL.

Single-launch cooperative SM120 megakernel executing all 18 Ernie4_5 GQA layers in one launch:
  - Dispatched for plain BF16 single-GPU decode at `B in {1, 2, 4}` (`MEGAKERNEL_MAX_BATCH = 4`).
  - Supports both BF16 KV (`kv_fp8=False`) and FP8 E4M3 KV (`kv_fp8=True`).
  - Uses `query_start_loc` and `live_counts` to guard inactive rows and padded slots.
  - Zeroes Layer 0 `o_fp32` and `down_fp32` accumulators at kernel entry before the first grid
    barrier so one shared disposable scratch buffer serves `B in {1, 2, 4}` without cross-batch
    aliasing or stale sentinel reads.
  - Keeps the 256-byte 3-slot cooperative ring barrier in a separate persistent tensor outside
    `export_zero_ranges`.
  - Clamp-safe cooperative grid (`COOPERATIVE_GRID_POLICY_CLAMP_LARGEST_AXIS`,
    `min_compute_sms=1`): reads the runtime CTA count via `cute.arch.grid_dim()[0]` for every
    3-slot ring barrier and grid-stride stage loop so one compiled specialization runs cleanly at
    any grid size `gdim >= 1` across smaller-SM SKUs and CUDA Green Context partitions without
    pinning graphs to the export GPU's SM count.
  - Stage pipeline (`block = (128, 1, 1)` = 4 warps):
      * Entry:     Zero Layer 0 `o_fp32` and `down_fp32` across active CTAs.
      * Stage 1+2: In-SMEM RMSNorm(1024) + RoPE-paired `W_qkv [2560, 1024]` (160 tiles) + fused
                   NeoX 1D RoPE + direct paged KV scatter.
      * Stage 3:   Dynamic Split-KV Paged GQA 8:1 (`D=128`, 2 Q-heads per warp in registers so all
                   8 Q-heads share one 16-token K/V SMEM load), 4-token unrolled softmax.
      * Stage 4:   `W_o [1024, 2048]` (`o_split_k=4`, 256 tiles).
      * Stage 5:   In-SMEM Post-Attn RMSNorm(1024) + paired `W_gate_up [6144, 1024]` (384 tiles)
                   with in-register `bf16(silu(bf16(g))) * bf16(u)` into `act_buf`.
      * Stage 6:   `W_down [1024, 3072]` (`down_split_k in {3, 6}`).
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
    ld_global_nc_f32,
    ld_global_nc_v4_u32,
    ld_global_u32,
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
from b12x._lib.utils.device import current_cuda_stream, get_active_sm_count
from b12x._lib.utils.pointers import make_ptr
from b12x.quantization.mxfp8._fused_act_mxfp8 import (
    _pack_f32x2_to_bf16x2_exact,
    _shfl_xor_f32,
    _unpack_bf16x2_to_f32x2,
)

# Fixed PaddleOCR-VL Ernie4_5 architecture constants
NUM_LAYERS = 18
HIDDEN = 1024
Q_HEADS = 16
KV_HEADS = 2
HEAD_DIM = 128
HALF_DIM = 64
Q_OUT = 2048
KV_OUT = 256
QKV_OUT = 2560
INTER = 3072
PAGE_TOKENS = 128
RMS_EPS = 1e-5
ATTN_SCALE = 1.0 / math.sqrt(HEAD_DIM)
LOG2E = 1.4426950408889634

# Exact per-layer BF16 byte strides (all dims exact multiples of 128)
NORM_LAYER_BYTES = HIDDEN * 2
W_QKV_BYTES_BF16 = QKV_OUT * HIDDEN * 2
W_O_BYTES_BF16 = HIDDEN * Q_OUT * 2
W_GU_BYTES_BF16 = (2 * INTER) * HIDDEN * 2
W_DOWN_BYTES_BF16 = HIDDEN * INTER * 2

# Production serving dispatch cap (`B in {1, 2, 4}`).
MEGAKERNEL_MAX_BATCH = 4
MEGAKERNEL_SERVE_MAX_BATCH = 4
MEGAKERNEL_BARRIER_BYTES = 256
DEFAULT_DOWN_SPLIT_K = 3
MEGAKERNEL_MIN_COMPUTE_SMS = 1
MEGAKERNEL_THREADS = 128
MEGAKERNEL_TARGET_BLOCKS_PER_SM = 2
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


def compute_splits(batch_size: int, num_ctas: int) -> int:
    groups = batch_size * KV_HEADS
    if groups >= num_ctas:
        return 1
    return min(64, max(1, num_ctas // groups))


def optimal_num_ctas(device: torch.device, batch_size: int) -> int:
    """Return the default cooperative CTA count for ``device`` using active SM residency."""
    del batch_size
    sms = int(get_active_sm_count(device))
    return max(1, sms * MEGAKERNEL_TARGET_BLOCKS_PER_SM)


def megakernel_scratch_layout(
    batch_size: int, num_ctas: int, *, splits: int | None = None
) -> dict[str, int]:
    """Disposable write-before-read scratch buffer layout (~0.6-2.0 MiB, 256B aligned)."""
    resolved_splits = compute_splits(batch_size, num_ctas) if splits is None else int(splits)
    if resolved_splits < 1:
        raise ValueError(f"megakernel splits must be positive, got {resolved_splits}")
    off = 0
    layout: dict[str, int] = {"splits": resolved_splits}

    def alloc(name: str, nbytes: int):
        nonlocal off
        layout[name] = off
        off = _align256(off + nbytes)

    alloc("res_tmp", batch_size * HIDDEN * 2)
    alloc("q_buf", batch_size * Q_OUT * 2)
    alloc("attn_out", batch_size * Q_OUT * 2)
    alloc("act_buf", batch_size * INTER * 2)
    alloc("o_fp32", batch_size * HIDDEN * 4)
    alloc("down_fp32", batch_size * HIDDEN * 4)
    alloc("split_o", batch_size * Q_HEADS * resolved_splits * HEAD_DIM * 4)
    alloc("split_ml", batch_size * Q_HEADS * resolved_splits * 2 * 4)
    layout["total_bytes"] = off
    return layout


def _compiled_cufunction_handle(compiled: object) -> int:
    """Resolve the CUfunction handle from a compiled CuTe program when loaded."""
    ex = getattr(compiled, "_executable", compiled)
    lib = getattr(ex, "library", None)
    if lib is None:
        jit_mod = getattr(ex, "jit_module", None)
        libs = getattr(jit_mod, "cuda_library", None)
        if libs:
            lib = libs[0]
    kernel_info = getattr(ex, "kernel_info", None)
    if lib is None or not kernel_info:
        return 0
    kname = next(iter(kernel_info.keys()))
    err, kern = cuda.cuLibraryGetKernel(cuda.CUlibrary(int(lib)), kname.encode())
    if err != cuda.CUresult.CUDA_SUCCESS:
        return 0
    err_fn, fn = cuda.cuKernelGetFunction(kern)
    if err_fn != cuda.CUresult.CUDA_SUCCESS:
        return 0
    return int(fn)


def _compiled_blocks_per_sm(compiled: object, *, dynamic_smem_bytes: int = 0) -> int:
    """Query active resident CTAs/SM for a loaded compiled megakernel without launching it."""
    fn_handle = _compiled_cufunction_handle(compiled)
    if fn_handle <= 0:
        return 0
    err, blocks_per_sm = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        cuda.CUfunction(fn_handle),
        MEGAKERNEL_THREADS,
        int(dynamic_smem_bytes),
    )
    if err != cuda.CUresult.CUDA_SUCCESS or int(blocks_per_sm) <= 0:
        return 0
    return int(blocks_per_sm)


def _megakernel_dynamic_smem_bytes(batch_size: int) -> int:
    """Upper-bound dynamic shared memory usage for occupancy queries."""
    # kv_ptrs (288B) + warp_smem (16B) + red_smem (1536B) + k_smem (4096B) + v_smem (4096B)
    # + xn_smem (batch_size * 512 * 4B), rounded up to 256B alignment.
    return _align256(288 + 16 + 1536 + 4096 + 4096 + int(batch_size) * 512 * 4)


def resolve_launch_grid_x(
    compiled: object,
    device: torch.device,
    batch_size: int,
    *,
    blocks_per_sm: int | None = None,
) -> int:
    """Choose a residency-safe cooperative grid size for ``device``."""
    active_sms = int(get_active_sm_count(device))
    if active_sms < MEGAKERNEL_MIN_COMPUTE_SMS:
        raise ValueError(
            f"PaddleOCR-VL cooperative decode megakernel requires at least "
            f"{MEGAKERNEL_MIN_COMPUTE_SMS} active SM, got {active_sms}"
        )
    if blocks_per_sm is None:
        fn_handle = _compiled_cufunction_handle(compiled)
        if fn_handle > 0:
            bps = _compiled_blocks_per_sm(
                compiled, dynamic_smem_bytes=_megakernel_dynamic_smem_bytes(batch_size)
            )
            if bps <= 0:
                raise RuntimeError(
                    f"PaddleOCR-VL cooperative decode megakernel reported invalid occupancy blocks_per_sm={bps}"
                )
        else:
            bps = MEGAKERNEL_TARGET_BLOCKS_PER_SM
    else:
        bps = int(blocks_per_sm)
        if bps <= 0:
            raise ValueError(f"blocks_per_sm must be positive, got {bps}")
    return max(1, active_sms * min(MEGAKERNEL_TARGET_BLOCKS_PER_SM, bps))


def _record_megakernel_cooperative_capture(
    compiled: object,
    grid_x: int,
    *,
    min_compute_sms: int = MEGAKERNEL_MIN_COMPUTE_SMS,
    blocks_per_sm: int | None = None,
) -> None:
    """Record cooperative grid-clamping policy and minimum SM floor during graph capture."""
    from b12x._lib.utils import device as b12x_device
    from ignition.runtime_patches import static_triton

    if getattr(b12x_device, "_compile_only_launches_active", lambda: False)():
        return
    if not (
        static_triton._has_active_cooperative_policy_tracker()
        or static_triton._has_active_min_compute_sms_tracker()
    ):
        return
    fn_handle = _compiled_cufunction_handle(compiled)
    static_triton.record_cooperative_kernel_capture(
        fn_handle,
        policy=COOPERATIVE_GRID_POLICY,
        min_compute_sms=int(min_compute_sms),
        total_ctas=int(grid_x),
        blocks_per_sm=blocks_per_sm,
    )


class _PersistentPaddleDecodeMegakernel18L:
    """Single-launch SM120 cooperative BF16 megakernel for all 18 PaddleOCR-VL Ernie4_5 layers.

    Supports single-token decode (`B in {1, 2, 4}`) with runtime grid clamping via
    `cute.arch.grid_dim()[0]` so one compiled kernel executes at any grid size `>= 1`.
    """

    def __init__(
        self,
        batch_size: int,
        num_seqs: int,
        max_splits: int,
        kv_fp8: bool,
        page_table_stride: int,
        down_split_k: int = DEFAULT_DOWN_SPLIT_K,
    ):
        if not 1 <= batch_size <= MEGAKERNEL_MAX_BATCH:
            raise ValueError(f"PaddleOCR-VL decode megakernel requires 1 <= batch_size <= {MEGAKERNEL_MAX_BATCH}")
        if not 1 <= num_seqs <= MEGAKERNEL_MAX_BATCH:
            raise ValueError(f"PaddleOCR-VL decode megakernel requires 1 <= num_seqs <= {MEGAKERNEL_MAX_BATCH}")
        if not 1 <= max_splits <= 64:
            raise ValueError(f"PaddleOCR-VL decode megakernel requires 1 <= max_splits <= 64, got {max_splits}")
        if down_split_k not in (3, 6):
            raise ValueError(f"down_split_k must be 3 or 6 (exact divisor of 24/4), got {down_split_k}")
        self.batch_size = int(batch_size)
        self.num_seqs = int(num_seqs)
        self.kv_fp8 = bool(kv_fp8)
        self.page_table_stride = int(page_table_stride)
        self.layout = megakernel_scratch_layout(self.batch_size, 0, splits=int(max_splits))
        self.splits = int(self.layout["splits"])
        self.o_split_k = 4  # 2048 / 4 = 512 = 4 warps x 128 -> 256 tiles
        self.down_split_k = int(down_split_k)
        self.down_chunks_per_warp = 24 // (4 * self.down_split_k)  # 1 when split_k=6, 2 when split_k=3

    @cute.jit
    def _grid_barrier(self, bar_addr: Int64, bar_slot: Int32, bid: Int32, gdim: Int32, tid: Int32) -> Int32:
        """Race-free 3-slot ring cooperative grid barrier using runtime gridDim.x."""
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
        norm_w_ptr: Int64,
        xn_smem,
        warp_smem,
        bid: Int32,
        tid: Int32,
        warp: Int32,
        lane: Int32,
    ):
        """Standard non-zero-centered Ernie4_5RMSNorm(1024, 1e-5) into SMEM for B <= 4."""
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
                    hp = _pack_f32x2_to_bf16x2_exact(
                        a0 + Float32(BFloat16(d0)), a1 + Float32(BFloat16(d1))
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
                n0 = Float32(BFloat16(vals[2 * i] * inv_rms))
                n1 = Float32(BFloat16(vals[2 * i + 1] * inv_rms))
                xn_smem[sm_row + Int32(i)] = _pack_f32x2_to_bf16x2_exact(n0 * g0, n1 * g1)
            cute.arch.sync_threads()

    @cute.jit
    def _commit_res_and_zero_upd(
        self, res_base: Int64, res_tmp_base: Int64, upd_fp32_base: Int64, bid: Int32, gdim: Int32, tid: Int32
    ):
        b_idx = bid
        while b_idx < Int32(self.batch_size):
            r_off = Int64(b_idx) * Int64(HIDDEN * 2) + Int64(tid * 16)
            v0, v1, v2, v3 = ld_global_cg_v4_u32(res_tmp_base + r_off)
            st_global_v4_u32(res_base + r_off, v0, v1, v2, v3)
            u_off = upd_fp32_base + Int64(b_idx) * Int64(HIDDEN * 4) + Int64(tid * 32)
            for i in cutlass.range_constexpr(8):
                st_global_f32(u_off + Int64(i * 4), Float32(0.0))
            b_idx = b_idx + gdim

    @cute.jit
    def _mma_k1024_smem(
        self,
        xn_smem,
        w_base: Int64,
        row_a: Int32,
        row_b: Int32,
        warp: Int32,
        group: Int32,
        quad: Int32,
        acc,
    ):
        """Accumulate 2 chunks of 128 (= 256 K/warp x 4 warps = 1024) reading x from SMEM."""
        tok = cutlass.min(group, Int32(self.batch_size - 1))
        sm_tok_base = tok * Int32(512)
        for step in cutlass.range_constexpr(2):
            chunk128 = warp * Int32(2) + Int32(step)
            k_col = chunk128 * Int32(128) + quad * Int32(32)
            sm_k = sm_tok_base + (k_col >> Int32(1))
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
        row_a: Int32,
        row_b: Int32,
        chunk128: Int32,
        group: Int32,
        quad: Int32,
        acc,
        k_dim: cutlass.Constexpr[int],
    ):
        """Accumulate 1 chunk of 128 K-elements reading x from L2/GMEM (split-K W_o & W_down)."""
        k_col = chunk128 * Int32(128) + quad * Int32(32)
        tok = cutlass.min(group, Int32(self.batch_size - 1))
        x_tok_base = x_base + (Int64(tok) * Int64(k_dim) + Int64(k_col)) * Int64(2)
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
        live_counts: cute.Pointer,
        inv_freq: cute.Pointer,
        norm1_all: cute.Pointer,
        norm2_all: cute.Pointer,
        w_qkv_all: cute.Pointer,
        w_o_all: cute.Pointer,
        w_gu_all: cute.Pointer,
        w_down_all: cute.Pointer,
        scratch: cute.Pointer,
        barrier: cute.Pointer,
        k0: cute.Pointer, k1: cute.Pointer, k2: cute.Pointer, k3: cute.Pointer, k4: cute.Pointer, k5: cute.Pointer,
        k6: cute.Pointer, k7: cute.Pointer, k8: cute.Pointer, k9: cute.Pointer, k10: cute.Pointer, k11: cute.Pointer,
        k12: cute.Pointer, k13: cute.Pointer, k14: cute.Pointer, k15: cute.Pointer, k16: cute.Pointer, k17: cute.Pointer,
        v0: cute.Pointer, v1: cute.Pointer, v2: cute.Pointer, v3: cute.Pointer, v4: cute.Pointer, v5: cute.Pointer,
        v6: cute.Pointer, v7: cute.Pointer, v8: cute.Pointer, v9: cute.Pointer, v10: cute.Pointer, v11: cute.Pointer,
        v12: cute.Pointer, v13: cute.Pointer, v14: cute.Pointer, v15: cute.Pointer, v16: cute.Pointer, v17: cute.Pointer,
        grid_x: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            residual, rope_pos, slots, page_table, lengths, query_start_loc, live_counts, inv_freq,
            norm1_all, norm2_all, w_qkv_all, w_o_all, w_gu_all, w_down_all, scratch, barrier,
            k0, k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, k11, k12, k13, k14, k15, k16, k17,
            v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(MEGAKERNEL_THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
            cooperative=True,
        )

    @cute.kernel
    def kernel(
        self,
        residual: cute.Pointer,
        rope_pos: cute.Pointer,
        slots: cute.Pointer,
        page_table: cute.Pointer,
        lengths: cute.Pointer,
        query_start_loc: cute.Pointer,
        live_counts: cute.Pointer,
        inv_freq: cute.Pointer,
        norm1_all: cute.Pointer,
        norm2_all: cute.Pointer,
        w_qkv_all: cute.Pointer,
        w_o_all: cute.Pointer,
        w_gu_all: cute.Pointer,
        w_down_all: cute.Pointer,
        scratch: cute.Pointer,
        barrier: cute.Pointer,
        k0: cute.Pointer, k1: cute.Pointer, k2: cute.Pointer, k3: cute.Pointer, k4: cute.Pointer, k5: cute.Pointer,
        k6: cute.Pointer, k7: cute.Pointer, k8: cute.Pointer, k9: cute.Pointer, k10: cute.Pointer, k11: cute.Pointer,
        k12: cute.Pointer, k13: cute.Pointer, k14: cute.Pointer, k15: cute.Pointer, k16: cute.Pointer, k17: cute.Pointer,
        v0: cute.Pointer, v1: cute.Pointer, v2: cute.Pointer, v3: cute.Pointer, v4: cute.Pointer, v5: cute.Pointer,
        v6: cute.Pointer, v7: cute.Pointer, v8: cute.Pointer, v9: cute.Pointer, v10: cute.Pointer, v11: cute.Pointer,
        v12: cute.Pointer, v13: cute.Pointer, v14: cute.Pointer, v15: cute.Pointer, v16: cute.Pointer, v17: cute.Pointer,
    ):
        cute.arch.griddepcontrol_wait()
        bid, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        group = lane >> Int32(2)
        quad = lane & Int32(3)

        smem = cutlass.utils.SmemAllocator()
        kv_ptrs = smem.allocate_tensor(Int64, cute.make_layout((36,)), byte_alignment=16)
        warp_smem = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
        red_smem = smem.allocate_tensor(Float32, cute.make_layout((384,)), byte_alignment=16)
        k_smem = smem.allocate_tensor(Uint32, cute.make_layout((1024,)), byte_alignment=16)
        v_smem = smem.allocate_tensor(Uint32, cute.make_layout((1024,)), byte_alignment=16)
        xn_smem = smem.allocate_tensor(Uint32, cute.make_layout((self.batch_size * 512,)), byte_alignment=16)

        if tid == Int32(0):
            k_tuple = (k0, k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, k11, k12, k13, k14, k15, k16, k17)
            v_tuple = (v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
            for li_c in cutlass.range_constexpr(18):
                kv_ptrs[li_c] = Int64(k_tuple[li_c].toint())
                kv_ptrs[18 + li_c] = Int64(v_tuple[li_c].toint())
        cute.arch.sync_threads()

        res_base = Int64(residual.toint())
        rpos_base = Int64(rope_pos.toint())
        slots_base = Int64(slots.toint())
        pt_base = Int64(page_table.toint())
        len_base = Int64(lengths.toint())
        qsl_base = Int64(query_start_loc.toint())
        inv_base = Int64(inv_freq.toint())

        live_seqs = _ld_global_nc_i32(Int64(live_counts.toint()) + Int64(4))

        scr_base = Int64(scratch.toint())
        bar_addr = Int64(barrier.toint())
        res_tmp_base = scr_base + Int64(self.layout["res_tmp"])
        qbuf_base = scr_base + Int64(self.layout["q_buf"])
        attn_base = scr_base + Int64(self.layout["attn_out"])
        act_base = scr_base + Int64(self.layout["act_buf"])
        ofp32_base = scr_base + Int64(self.layout["o_fp32"])
        down_base = scr_base + Int64(self.layout["down_fp32"])
        so_base = scr_base + Int64(self.layout["split_o"])
        sml_base = scr_base + Int64(self.layout["split_ml"])

        # Zero Layer 0 FP32 split-K accumulators before Layer 0's first grid barrier so
        # shared scratch survives cross-batch (B=1/2/4) aliasing and disposable sentinel fills.
        b_init = bid
        while b_init < Int32(self.batch_size):
            o_off = ofp32_base + Int64(b_init) * Int64(HIDDEN * 4) + Int64(tid * 32)
            d_off = down_base + Int64(b_init) * Int64(HIDDEN * 4) + Int64(tid * 32)
            for i in cutlass.range_constexpr(8):
                st_global_f32(o_off + Int64(i * 4), Float32(0.0))
                st_global_f32(d_off + Int64(i * 4), Float32(0.0))
            b_init = b_init + gdim

        bar_slot = _ld_global_acquire_i32(bar_addr + Int64(12))
        acc = cute.make_rmem_tensor((4,), Float32)

        for layer in range(NUM_LAYERS):
            li = Int64(layer)
            n1_ptr = Int64(norm1_all.toint()) + li * Int64(NORM_LAYER_BYTES)
            n2_ptr = Int64(norm2_all.toint()) + li * Int64(NORM_LAYER_BYTES)
            wqkv_ptr = Int64(w_qkv_all.toint()) + li * Int64(W_QKV_BYTES_BF16)
            wo_ptr = Int64(w_o_all.toint()) + li * Int64(W_O_BYTES_BF16)
            wgu_ptr = Int64(w_gu_all.toint()) + li * Int64(W_GU_BYTES_BF16)
            wd_ptr = Int64(w_down_all.toint()) + li * Int64(W_DOWN_BYTES_BF16)
            k_cache_ptr = kv_ptrs[layer]
            v_cache_ptr = kv_ptrs[layer + Int32(18)]

            # ------------------------------------------------------------------
            # STAGE 1+2: In-SMEM RMSNorm + RoPE-Paired W_qkv + 1D RoPE + KV Write
            # 160 tiles distributed grid-stride across active CTAs (single pass when gdim >= 160).
            # ------------------------------------------------------------------
            if bid < Int32(160):
                self._rmsnorm_1024_into_smem(
                    res_base, res_tmp_base, down_base,
                    Int32(1) if layer > Int32(0) else Int32(0),
                    n1_ptr, xn_smem, warp_smem, bid, tid, warp, lane,
                )
                qkv_tile = bid
                while qkv_tile < Int32(160):
                    head = qkv_tile >> Int32(3)
                    sub = qkv_tile & Int32(7)
                    d_lo = sub * Int32(8) + group
                    row_a = head * Int32(128) + d_lo
                    row_b = row_a + Int32(64)

                    acc[0] = Float32(0.0)
                    acc[1] = Float32(0.0)
                    acc[2] = Float32(0.0)
                    acc[3] = Float32(0.0)
                    self._mma_k1024_smem(xn_smem, wqkv_ptr, row_a, row_b, warp, group, quad, acc)
                    v0_s, v1_s, v2_s, v3_s = self._reduce_4warps_smem(acc, warp, lane, red_smem)

                    if warp == Int32(0):
                        freq = ld_global_nc_f32(inv_base + Int64(d_lo * 4))
                        for sub_t in cutlass.range_constexpr(2):
                            tok = quad * Int32(2) + Int32(sub_t)
                            if tok < Int32(self.batch_size):
                                xa = Float32(BFloat16(v0_s if cutlass.const_expr(sub_t == 0) else v1_s))
                                xb = Float32(BFloat16(v2_s if cutlass.const_expr(sub_t == 0) else v3_s))
                                if head < Int32(18):
                                    p_val = _ld_global_nc_i64(rpos_base + Int64(tok) * Int64(8))
                                    if p_val < Int64(0):
                                        p_val = Int64(0)
                                    ang = Float32(p_val) * freq
                                    cv = Float32(BFloat16(cute.math.cos(ang)))
                                    sv = Float32(BFloat16(cute.math.sin(ang)))
                                    rot_a = Float32(BFloat16(Float32(BFloat16(xa * cv)) - Float32(BFloat16(xb * sv))))
                                    rot_b = Float32(BFloat16(Float32(BFloat16(xb * cv)) + Float32(BFloat16(xa * sv))))
                                    if head < Int32(16):
                                        dst_q = qbuf_base + (Int64(tok) * Int64(Q_HEADS) + Int64(head)) * Int64(HEAD_DIM * 2)
                                        st_global_u16(dst_q + Int64(d_lo * 2), _f32_to_bf16_bits(rot_a))
                                        st_global_u16(dst_q + Int64((d_lo + Int32(64)) * 2), _f32_to_bf16_bits(rot_b))
                                    else:
                                        sl = _ld_global_nc_i64(slots_base + Int64(tok * 8))
                                        if sl >= Int64(0):
                                            kh = head - Int32(16)
                                            if cutlass.const_expr(self.kv_fp8):
                                                dst_k = k_cache_ptr + (sl * Int64(KV_HEADS) + Int64(kh)) * Int64(HEAD_DIM)
                                                st_global_u8(dst_k + Int64(d_lo), Uint8(cvt_f32_to_e4m3(rot_a)))
                                                st_global_u8(dst_k + Int64(d_lo + Int32(64)), Uint8(cvt_f32_to_e4m3(rot_b)))
                                            else:
                                                dst_k = k_cache_ptr + (sl * Int64(KV_HEADS) + Int64(kh)) * Int64(HEAD_DIM * 2)
                                                st_global_u16(dst_k + Int64(d_lo * 2), _f32_to_bf16_bits(rot_a))
                                                st_global_u16(dst_k + Int64((d_lo + Int32(64)) * 2), _f32_to_bf16_bits(rot_b))
                                else:
                                    sl = _ld_global_nc_i64(slots_base + Int64(tok * 8))
                                    if sl >= Int64(0):
                                        kh = head - Int32(18)
                                        if cutlass.const_expr(self.kv_fp8):
                                            dst_v = v_cache_ptr + (sl * Int64(KV_HEADS) + Int64(kh)) * Int64(HEAD_DIM)
                                            st_global_u8(dst_v + Int64(d_lo), Uint8(cvt_f32_to_e4m3(xa)))
                                            st_global_u8(dst_v + Int64(d_lo + Int32(64)), Uint8(cvt_f32_to_e4m3(xb)))
                                        else:
                                            dst_v = v_cache_ptr + (sl * Int64(KV_HEADS) + Int64(kh)) * Int64(HEAD_DIM * 2)
                                            st_global_u16(dst_v + Int64(d_lo * 2), _f32_to_bf16_bits(xa))
                                            st_global_u16(dst_v + Int64((d_lo + Int32(64)) * 2), _f32_to_bf16_bits(xb))
                    qkv_tile = qkv_tile + gdim
            bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, gdim, tid)

            if layer > Int32(0):
                self._commit_res_and_zero_upd(res_base, res_tmp_base, down_base, bid, gdim, tid)

            # ------------------------------------------------------------------
            # STAGE 3: Multi-Query Causal Dynamic Split-KV Paged GQA 8:1 (B=1..8, W=1..8, P <= 8)
            # Exact causal limit per query token: tok_kv_len = seq_len - (tok_end - tok_start) + (tok - tok_start) + 1
            # ------------------------------------------------------------------
            total_attn_tasks = Int32(self.batch_size * KV_HEADS * self.splits)
            a_task = bid
            while a_task < total_attn_tasks:
                s_id = a_task % Int32(self.splits)
                grp_id = a_task // Int32(self.splits)
                kv_h = grp_id % Int32(KV_HEADS)
                tok = grp_id // Int32(KV_HEADS)

                owner_seq = Int32(-1)
                tok_start = Int32(0)
                tok_end = Int32(0)
                for s_scan in cutlass.range_constexpr(self.num_seqs):
                    qs = _ld_global_nc_i32(qsl_base + Int64(s_scan * 4))
                    qe = _ld_global_nc_i32(qsl_base + Int64((s_scan + 1) * 4))
                    if (Int32(s_scan) < live_seqs) & (tok >= qs) & (tok < qe):
                        owner_seq = Int32(s_scan)
                        tok_start = qs
                        tok_end = qe

                tok_kv_len = Int32(0)
                act_splits = Int32(0)
                if owner_seq >= Int32(0):
                    seq_len = _ld_global_nc_i32(len_base + Int64(owner_seq * 4))
                    q_len = tok_end - tok_start
                    tok_kv_len = seq_len - q_len + (tok - tok_start) + Int32(1)
                    if tok_kv_len < Int32(0):
                        tok_kv_len = Int32(0)
                    act_splits = cutlass.min(Int32(self.splits), cutlass.max(Int32(1), (tok_kv_len + Int32(31)) // Int32(32)))

                if (owner_seq >= Int32(0)) & (s_id < act_splits):
                    qh0 = kv_h * Int32(8) + warp
                    qh1 = qh0 + Int32(4)
                    qa_addr = qbuf_base + (Int64(tok) * Int64(Q_HEADS) + Int64(qh0)) * Int64(HEAD_DIM * 2) + Int64(lane * 8)
                    qb_addr = qbuf_base + (Int64(tok) * Int64(Q_HEADS) + Int64(qh1)) * Int64(HEAD_DIM * 2) + Int64(lane * 8)
                    qau0, qau1 = _ld_global_cg_v2_u32(qa_addr)
                    qbu0, qbu1 = _ld_global_cg_v2_u32(qb_addr)
                    qa0, qa1 = _unpack_bf16x2_to_f32x2(qau0)
                    qa2, qa3 = _unpack_bf16x2_to_f32x2(qau1)
                    qb0, qb1 = _unpack_bf16x2_to_f32x2(qbu0)
                    qb2, qb3 = _unpack_bf16x2_to_f32x2(qbu1)
                    sc = Float32(ATTN_SCALE)
                    qa0, qa1, qa2, qa3 = qa0 * sc, qa1 * sc, qa2 * sc, qa3 * sc
                    qb0, qb1, qb2, qb3 = qb0 * sc, qb1 * sc, qb2 * sc, qb3 * sc

                    ma, la = Float32(-1e30), Float32(0.0)
                    mb, lb = Float32(-1e30), Float32(0.0)
                    oa0, oa1, oa2, oa3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    ob0, ob1, ob2, ob3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

                    if tok_kv_len > Int32(0):
                        tps = (tok_kv_len + act_splits - Int32(1)) // act_splits
                        t_start = s_id * tps
                        t_end = cutlass.min(tok_kv_len, t_start + tps)
                        pt_row = pt_base + Int64(owner_seq) * Int64(self.page_table_stride * 4)

                        t_cur = t_start
                        while t_cur < t_end:
                            tile_n = cutlass.min(Int32(16), t_end - t_cur)
                            ti = tid >> Int32(3)   # 0..15
                            ch = tid & Int32(7)    # 0..7 (16 elems/thread)
                            if ti < tile_n:
                                t_pos = t_cur + ti
                                pg_idx = t_pos // Int32(PAGE_TOKENS)
                                pg_off = t_pos % Int32(PAGE_TOKENS)
                                phys_pg = Int64(ld_global_u32(pt_row + Int64(pg_idx * 4)))
                                sl_idx = phys_pg * Int64(PAGE_TOKENS) + Int64(pg_off)
                                sm_off = ti * Int32(64) + ch * Int32(8)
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
                            cute.arch.sync_threads()

                            if tile_n == Int32(16):
                                for grp4 in cutlass.range_constexpr(4):
                                    t0_i = Int32(grp4 * 4)
                                    da = cute.make_rmem_tensor((4,), Float32)
                                    db = cute.make_rmem_tensor((4,), Float32)
                                    for j in cutlass.range_constexpr(4):
                                        sm_idx = (t0_i + Int32(j)) * Int32(64) + lane * Int32(2)
                                        kk0, kk1 = _unpack_bf16x2_to_f32x2(k_smem[sm_idx])
                                        kk2, kk3 = _unpack_bf16x2_to_f32x2(k_smem[sm_idx + Int32(1)])
                                        va_d = qa0 * kk0 + qa1 * kk1 + qa2 * kk2 + qa3 * kk3
                                        vb_d = qb0 * kk0 + qb1 * kk1 + qb2 * kk2 + qb3 * kk3
                                        for off in (16, 8, 4, 2, 1):
                                            va_d = va_d + _shfl_xor_f32(va_d, Int32(off))
                                            vb_d = vb_d + _shfl_xor_f32(vb_d, Int32(off))
                                        da[j] = va_d
                                        db[j] = vb_d
                                    ma_new = fmax_f32(ma, fmax_f32(fmax_f32(da[0], da[1]), fmax_f32(da[2], da[3])))
                                    mb_new = fmax_f32(mb, fmax_f32(fmax_f32(db[0], db[1]), fmax_f32(db[2], db[3])))
                                    al_a = _fast_exp2_f32((ma - ma_new) * Float32(LOG2E))
                                    al_b = _fast_exp2_f32((mb - mb_new) * Float32(LOG2E))
                                    oa0, oa1, oa2, oa3 = oa0 * al_a, oa1 * al_a, oa2 * al_a, oa3 * al_a
                                    ob0, ob1, ob2, ob3 = ob0 * al_b, ob1 * al_b, ob2 * al_b, ob3 * al_b
                                    la = la * al_a
                                    lb = lb * al_b
                                    ma, mb = ma_new, mb_new
                                    for j in cutlass.range_constexpr(4):
                                        pa = _fast_exp2_f32((da[j] - ma_new) * Float32(LOG2E))
                                        pb = _fast_exp2_f32((db[j] - mb_new) * Float32(LOG2E))
                                        la = la + pa
                                        lb = lb + pb
                                        sm_idx = (t0_i + Int32(j)) * Int32(64) + lane * Int32(2)
                                        vv0, vv1 = _unpack_bf16x2_to_f32x2(v_smem[sm_idx])
                                        vv2, vv3 = _unpack_bf16x2_to_f32x2(v_smem[sm_idx + Int32(1)])
                                        oa0, oa1, oa2, oa3 = oa0 + pa * vv0, oa1 + pa * vv1, oa2 + pa * vv2, oa3 + pa * vv3
                                        ob0, ob1, ob2, ob3 = ob0 + pb * vv0, ob1 + pb * vv1, ob2 + pb * vv2, ob3 + pb * vv3
                            else:
                                ti_l = Int32(0)
                                while ti_l < tile_n:
                                    sm_idx = ti_l * Int32(64) + lane * Int32(2)
                                    kk0, kk1 = _unpack_bf16x2_to_f32x2(k_smem[sm_idx])
                                    kk2, kk3 = _unpack_bf16x2_to_f32x2(k_smem[sm_idx + Int32(1)])
                                    va_d = qa0 * kk0 + qa1 * kk1 + qa2 * kk2 + qa3 * kk3
                                    vb_d = qb0 * kk0 + qb1 * kk1 + qb2 * kk2 + qb3 * kk3
                                    for off in (16, 8, 4, 2, 1):
                                        va_d = va_d + _shfl_xor_f32(va_d, Int32(off))
                                        vb_d = vb_d + _shfl_xor_f32(vb_d, Int32(off))
                                    ma_new = fmax_f32(ma, va_d)
                                    mb_new = fmax_f32(mb, vb_d)
                                    al_a = _fast_exp2_f32((ma - ma_new) * Float32(LOG2E))
                                    al_b = _fast_exp2_f32((mb - mb_new) * Float32(LOG2E))
                                    pa = _fast_exp2_f32((va_d - ma_new) * Float32(LOG2E))
                                    pb = _fast_exp2_f32((vb_d - mb_new) * Float32(LOG2E))
                                    la = la * al_a + pa
                                    lb = lb * al_b + pb
                                    vv0, vv1 = _unpack_bf16x2_to_f32x2(v_smem[sm_idx])
                                    vv2, vv3 = _unpack_bf16x2_to_f32x2(v_smem[sm_idx + Int32(1)])
                                    oa0, oa1 = oa0 * al_a + pa * vv0, oa1 * al_a + pa * vv1
                                    oa2, oa3 = oa2 * al_a + pa * vv2, oa3 * al_a + pa * vv3
                                    ob0, ob1 = ob0 * al_b + pb * vv0, ob1 * al_b + pb * vv1
                                    ob2, ob3 = ob2 * al_b + pb * vv2, ob3 * al_b + pb * vv3
                                    ma, mb = ma_new, mb_new
                                    ti_l = ti_l + Int32(1)
                            cute.arch.sync_threads()
                            t_cur = t_cur + Int32(16)

                    if act_splits == Int32(1):
                        inv_la = _fast_rcp_f32(la) if la > Float32(0.0) else Float32(0.0)
                        inv_lb = _fast_rcp_f32(lb) if lb > Float32(0.0) else Float32(0.0)
                        da_dst = attn_base + (Int64(tok) * Int64(Q_HEADS) + Int64(qh0)) * Int64(HEAD_DIM * 2) + Int64(lane * 8)
                        db_dst = attn_base + (Int64(tok) * Int64(Q_HEADS) + Int64(qh1)) * Int64(HEAD_DIM * 2) + Int64(lane * 8)
                        st_global_v2_u32(
                            da_dst,
                            _pack_f32x2_to_bf16x2_exact(oa0 * inv_la, oa1 * inv_la),
                            _pack_f32x2_to_bf16x2_exact(oa2 * inv_la, oa3 * inv_la),
                        )
                        st_global_v2_u32(
                            db_dst,
                            _pack_f32x2_to_bf16x2_exact(ob0 * inv_lb, ob1 * inv_lb),
                            _pack_f32x2_to_bf16x2_exact(ob2 * inv_lb, ob3 * inv_lb),
                        )
                    else:
                        sa_idx = (Int64(tok) * Int64(Q_HEADS) + Int64(qh0)) * Int64(self.splits) + Int64(s_id)
                        sb_idx = (Int64(tok) * Int64(Q_HEADS) + Int64(qh1)) * Int64(self.splits) + Int64(s_id)
                        st_global_v4_f32(so_base + sa_idx * Int64(HEAD_DIM * 4) + Int64(lane * 16), oa0, oa1, oa2, oa3)
                        st_global_v4_f32(so_base + sb_idx * Int64(HEAD_DIM * 4) + Int64(lane * 16), ob0, ob1, ob2, ob3)
                        if lane == Int32(0):
                            st_global_f32(sml_base + sa_idx * Int64(8), ma)
                            st_global_f32(sml_base + sa_idx * Int64(8) + Int64(4), la)
                            st_global_f32(sml_base + sb_idx * Int64(8), mb)
                            st_global_f32(sml_base + sb_idx * Int64(8) + Int64(4), lb)
                cute.arch.sync_threads()
                a_task = a_task + gdim
            bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, gdim, tid)

            # ------------------------------------------------------------------
            # STAGE 3b: Split-KV Combine (1 warp = 1 (tok, q_h)) + Padded Tail Zeroing
            # ------------------------------------------------------------------
            c_task = bid * Int32(4) + warp
            total_c_tasks = Int32(self.batch_size * Q_HEADS)
            while c_task < total_c_tasks:
                tok = c_task >> Int32(4)
                q_h = c_task & Int32(15)
                owner_seq = Int32(-1)
                tok_start = Int32(0)
                tok_end = Int32(0)
                for s_scan in cutlass.range_constexpr(self.num_seqs):
                    qs = _ld_global_nc_i32(qsl_base + Int64(s_scan * 4))
                    qe = _ld_global_nc_i32(qsl_base + Int64((s_scan + 1) * 4))
                    if (Int32(s_scan) < live_seqs) & (tok >= qs) & (tok < qe):
                        owner_seq = Int32(s_scan)
                        tok_start = qs
                        tok_end = qe

                act_splits = Int32(0)
                if owner_seq >= Int32(0):
                    seq_len = _ld_global_nc_i32(len_base + Int64(owner_seq * 4))
                    tok_kv_len = seq_len - (tok_end - tok_start) + (tok - tok_start) + Int32(1)
                    if tok_kv_len < Int32(0):
                        tok_kv_len = Int32(0)
                    act_splits = cutlass.min(Int32(self.splits), cutlass.max(Int32(1), (tok_kv_len + Int32(31)) // Int32(32)))

                if (owner_seq >= Int32(0)) & (act_splits > Int32(1)):
                    bh_idx = Int64(tok) * Int64(Q_HEADS) + Int64(q_h)
                    m_glob = Float32(-1e30)
                    s_i = Int32(0)
                    while s_i < act_splits:
                        ms = ld_global_cg_f32(sml_base + (bh_idx * Int64(self.splits) + Int64(s_i)) * Int64(8))
                        m_glob = fmax_f32(m_glob, ms)
                        s_i = s_i + Int32(1)
                    l_tot = Float32(0.0)
                    c0, c1, c2, c3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    s_i = Int32(0)
                    while s_i < act_splits:
                        ml_off = (bh_idx * Int64(self.splits) + Int64(s_i)) * Int64(8)
                        ms = ld_global_cg_f32(sml_base + ml_off)
                        ls = ld_global_cg_f32(sml_base + ml_off + Int64(4))
                        ws = _fast_exp2_f32((ms - m_glob) * Float32(LOG2E))
                        l_tot = l_tot + ls * ws
                        p0, p1, p2, p3 = ld_global_v4_f32(
                            so_base + (bh_idx * Int64(self.splits) + Int64(s_i)) * Int64(HEAD_DIM * 4) + Int64(lane * 16)
                        )
                        c0, c1, c2, c3 = c0 + p0 * ws, c1 + p1 * ws, c2 + p2 * ws, c3 + p3 * ws
                        s_i = s_i + Int32(1)
                    inv_l = _fast_rcp_f32(l_tot) if l_tot > Float32(0.0) else Float32(0.0)
                    st_global_v2_u32(
                        attn_base + bh_idx * Int64(HEAD_DIM * 2) + Int64(lane * 8),
                        _pack_f32x2_to_bf16x2_exact(c0 * inv_l, c1 * inv_l),
                        _pack_f32x2_to_bf16x2_exact(c2 * inv_l, c3 * inv_l),
                    )

                if owner_seq < Int32(0):
                    st_global_v2_u32(
                        attn_base + (Int64(tok) * Int64(Q_HEADS) + Int64(q_h)) * Int64(HEAD_DIM * 2) + Int64(lane * 8),
                        Uint32(0),
                        Uint32(0),
                    )
                c_task = c_task + gdim * Int32(4)
            bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, gdim, tid)

            # ------------------------------------------------------------------
            # STAGE 4: W_o [1024, 2048] (o_split_k=4 -> 256 tiles)
            # ------------------------------------------------------------------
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
                self._mma_k128_gmem(attn_base, wo_ptr, row_a, row_b, chunk128, group, quad, acc, Q_OUT)
                v0_s, v1_s, v2_s, v3_s = self._reduce_4warps_smem(acc, warp, lane, red_smem)
                if warp == Int32(0):
                    for sub_t in cutlass.range_constexpr(2):
                        tok = quad * Int32(2) + Int32(sub_t)
                        if tok < Int32(self.batch_size):
                            oa = v0_s if cutlass.const_expr(sub_t == 0) else v1_s
                            ob = v2_s if cutlass.const_expr(sub_t == 0) else v3_s
                            dst_o = ofp32_base + Int64(tok) * Int64(HIDDEN * 4)
                            red_add_global_f32(dst_o + Int64(row_a * 4), oa)
                            red_add_global_f32(dst_o + Int64(row_b * 4), ob)
                ot = ot + gdim
            bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, gdim, tid)

            # ------------------------------------------------------------------
            # STAGE 5: In-SMEM Post-Attn RMSNorm + Paired W_gate_up [6144, 1024] + SwiGLU
            # 384 paired tiles into act_buf.
            # ------------------------------------------------------------------
            self._rmsnorm_1024_into_smem(
                res_base, res_tmp_base, ofp32_base, Int32(1), n2_ptr, xn_smem, warp_smem, bid, tid, warp, lane
            )
            tile_g = bid
            while tile_g < Int32(INTER // 8):
                row_a = tile_g * Int32(8) + group
                row_b = Int32(INTER) + row_a
                acc[0] = Float32(0.0)
                acc[1] = Float32(0.0)
                acc[2] = Float32(0.0)
                acc[3] = Float32(0.0)
                self._mma_k1024_smem(xn_smem, wgu_ptr, row_a, row_b, warp, group, quad, acc)
                v0_s, v1_s, v2_s, v3_s = self._reduce_4warps_smem(acc, warp, lane, red_smem)
                if warp == Int32(0):
                    for sub_t in cutlass.range_constexpr(2):
                        tok = quad * Int32(2) + Int32(sub_t)
                        if tok < Int32(self.batch_size):
                            g_r = Float32(BFloat16(v0_s if cutlass.const_expr(sub_t == 0) else v1_s))
                            u_r = Float32(BFloat16(v2_s if cutlass.const_expr(sub_t == 0) else v3_s))
                            silu_g = Float32(
                                BFloat16(g_r * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-g_r, fastmath=False)))
                            )
                            st_global_u16(
                                act_base + Int64(tok) * Int64(INTER * 2) + Int64(row_a * 2),
                                _f32_to_bf16_bits(silu_g * u_r),
                            )
                tile_g = tile_g + gdim
            bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, gdim, tid)

            self._commit_res_and_zero_upd(res_base, res_tmp_base, ofp32_base, bid, gdim, tid)

            # ------------------------------------------------------------------
            # STAGE 6: W_down [1024, 3072] (down_split_k=6 -> 384 tiles, or 3 -> 192 tiles)
            # ------------------------------------------------------------------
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
                for step in cutlass.range_constexpr(self.down_chunks_per_warp):
                    chunk128 = (ks * Int32(self.down_chunks_per_warp) + Int32(step)) * Int32(4) + warp
                    self._mma_k128_gmem(act_base, wd_ptr, row_a, row_b, chunk128, group, quad, acc, INTER)
                v0_s, v1_s, v2_s, v3_s = self._reduce_4warps_smem(acc, warp, lane, red_smem)
                if warp == Int32(0):
                    for sub_t in cutlass.range_constexpr(2):
                        tok = quad * Int32(2) + Int32(sub_t)
                        if tok < Int32(self.batch_size):
                            da = v0_s if cutlass.const_expr(sub_t == 0) else v1_s
                            db = v2_s if cutlass.const_expr(sub_t == 0) else v3_s
                            dst_d = down_base + Int64(tok) * Int64(HIDDEN * 4)
                            red_add_global_f32(dst_d + Int64(row_a * 4), da)
                            red_add_global_f32(dst_d + Int64(row_b * 4), db)
                dt = dt + gdim
            bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, gdim, tid)

        # Final epilogue after Layer 17: residual += down_fp32; zero down_fp32; persist bar_slot
        b_idx = bid
        while b_idx < Int32(self.batch_size):
            r_off = Int64(b_idx) * Int64(HIDDEN * 2) + Int64(tid * 16)
            u_off = down_base + Int64(b_idx) * Int64(HIDDEN * 4) + Int64(tid * 32)
            r0, r1, r2, r3 = ld_global_cg_v4_u32(res_base + r_off)
            r_p = (r0, r1, r2, r3)
            out_p = cute.make_rmem_tensor((4,), Uint32)
            for i in cutlass.range_constexpr(4):
                a0, a1 = _unpack_bf16x2_to_f32x2(r_p[i])
                d0 = ld_global_cg_f32(u_off + Int64(i * 8))
                d1 = ld_global_cg_f32(u_off + Int64(i * 8 + 4))
                out_p[i] = _pack_f32x2_to_bf16x2_exact(
                    a0 + Float32(BFloat16(d0)), a1 + Float32(BFloat16(d1))
                )
                st_global_f32(u_off + Int64(i * 8), Float32(0.0))
                st_global_f32(u_off + Int64(i * 8 + 4), Float32(0.0))
            st_global_v4_u32(res_base + r_off, out_p[0], out_p[1], out_p[2], out_p[3])
            b_idx = b_idx + gdim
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
    num_seqs: int,
    kv_fp8: bool,
    page_table_stride: int,
    *,
    down_split_k: int = DEFAULT_DOWN_SPLIT_K,
    max_splits: int | None = None,
):
    resolved_splits = (
        compute_splits(batch_size, optimal_num_ctas(device, batch_size))
        if max_splits is None
        else int(max_splits)
    )
    key = (
        "paddle_decode_megakernel_18l_bf16_coop",
        torch.cuda.get_device_capability(device),
        int(batch_size),
        int(num_seqs),
        int(resolved_splits),
        bool(kv_fp8),
        int(page_table_stride),
        int(down_split_k),
    )
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            kv_t = Uint8 if kv_fp8 else BFloat16
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _PersistentPaddleDecodeMegakernel18L(
                        batch_size,
                        num_seqs,
                        resolved_splits,
                        kv_fp8,
                        page_table_stride,
                        down_split_k=down_split_k,
                    ),
                    _dummy_ptr(BFloat16, 16),  # residual
                    _dummy_ptr(Int64, 8),      # rope_pos
                    _dummy_ptr(Int64, 8),      # slots
                    _dummy_ptr(Int32, 4),      # page_table
                    _dummy_ptr(Int32, 4),      # lengths
                    _dummy_ptr(Int32, 4),      # query_start_loc
                    _dummy_ptr(Int32, 4),      # live_counts
                    _dummy_ptr(Float32, 16),   # inv_freq
                    _dummy_ptr(BFloat16, 16),  # norm1_all
                    _dummy_ptr(BFloat16, 16),  # norm2_all
                    _dummy_ptr(BFloat16, 16),  # w_qkv_all
                    _dummy_ptr(BFloat16, 16),  # w_o_all
                    _dummy_ptr(BFloat16, 16),  # w_gu_all
                    _dummy_ptr(BFloat16, 16),  # w_down_all
                    _dummy_ptr(Uint8, 256),    # scratch (disposable)
                    _dummy_ptr(Uint8, 256),    # barrier (persistent)
                    *[_dummy_ptr(kv_t, 16) for _ in range(36)],
                    Int32(max(1, optimal_num_ctas(device, batch_size))),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("paddle.decode_megakernel_18l_coop", 2, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op(
    "flare_paddle::decode_megakernel_18l",
    mutates_args=("residual", "scratch", "barrier", "k_caches", "v_caches"),
)
def _op_decode_megakernel_18l(
    residual: torch.Tensor,
    rope_pos: torch.Tensor,
    slots: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    live_counts: torch.Tensor,
    inv_freq: torch.Tensor,
    norm1_all: torch.Tensor,
    norm2_all: torch.Tensor,
    w_qkv_all: torch.Tensor,
    w_o_all: torch.Tensor,
    w_gu_all: torch.Tensor,
    w_down_all: torch.Tensor,
    scratch: torch.Tensor,
    barrier: torch.Tensor,
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
    kv_fp8: bool,
    down_split_k: int,
    grid_x: int = 0,
) -> None:
    batch_size = int(residual.shape[0])
    num_seqs = int(lengths.numel())
    pt_stride = int(page_table.stride(0))
    compiled = get_compiled_megakernel(
        residual.device,
        batch_size,
        num_seqs,
        kv_fp8,
        pt_stride,
        down_split_k=down_split_k,
    )
    if grid_x < 0:
        raise ValueError(f"megakernel grid_x must be >= 0, got {grid_x}")
    launch_grid_x = (
        int(grid_x)
        if grid_x > 0
        else resolve_launch_grid_x(compiled, residual.device, batch_size)
    )
    kv_t = Uint8 if kv_fp8 else BFloat16
    args = [
        _ptr(residual, BFloat16, 16),
        _ptr(rope_pos, Int64, 8),
        _ptr(slots, Int64, 8),
        _ptr(page_table, Int32, 4),
        _ptr(lengths, Int32, 4),
        _ptr(query_start_loc, Int32, 4),
        _ptr(live_counts, Int32, 4),
        _ptr(inv_freq, Float32, 16),
        _ptr(norm1_all, BFloat16, 16),
        _ptr(norm2_all, BFloat16, 16),
        _ptr(w_qkv_all, BFloat16, 16),
        _ptr(w_o_all, BFloat16, 16),
        _ptr(w_gu_all, BFloat16, 16),
        _ptr(w_down_all, BFloat16, 16),
        _ptr(scratch, Uint8, 256),
        _ptr(barrier, Uint8, 256),
    ]
    args.extend(_ptr(t, kv_t, 16) for t in k_caches)
    args.extend(_ptr(t, kv_t, 16) for t in v_caches)
    args.append(Int32(launch_grid_x))
    args.append(current_cuda_stream())
    with torch.cuda.device(residual.device):
        run_compiled(compiled, tuple(args))
        _record_megakernel_cooperative_capture(compiled, launch_grid_x)


@_op_decode_megakernel_18l.register_fake
def _fake_decode_megakernel_18l(
    residual, rope_pos, slots, page_table, lengths, query_start_loc, live_counts, inv_freq,
    norm1_all, norm2_all, w_qkv_all, w_o_all, w_gu_all, w_down_all,
    scratch, barrier, k_caches, v_caches, kv_fp8, down_split_k, grid_x=0,
) -> None:
    pass


def cute_decode_megakernel_18l(
    residual: torch.Tensor,
    rope_pos: torch.Tensor,
    slots: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    live_counts: torch.Tensor,
    inv_freq: torch.Tensor,
    stacked,
    scratch: torch.Tensor,
    barrier: torch.Tensor,
    k_caches: list[torch.Tensor] | tuple[torch.Tensor, ...],
    v_caches: list[torch.Tensor] | tuple[torch.Tensor, ...],
    *,
    down_split_k: int = DEFAULT_DOWN_SPLIT_K,
    grid_x: int | None = None,
) -> None:
    """Invoke the single-launch persistent 18-layer SM120 BF16 decode megakernel."""
    if barrier.nbytes < MEGAKERNEL_BARRIER_BYTES:
        raise ValueError(
            f"megakernel barrier requires at least {MEGAKERNEL_BARRIER_BYTES} bytes, got {barrier.nbytes}"
        )
    kv_fp8 = k_caches[0].dtype == torch.float8_e4m3fn
    resolved_grid_x = 0 if grid_x is None else int(grid_x)
    if grid_x is not None and resolved_grid_x < 1:
        raise ValueError(f"megakernel grid_x must be positive when specified, got {grid_x}")
    _op_decode_megakernel_18l(
        residual,
        rope_pos.reshape(-1).contiguous(),
        slots,
        page_table,
        lengths,
        query_start_loc,
        live_counts,
        inv_freq,
        stacked.norm1_all,
        stacked.norm2_all,
        stacked.w_qkv_all,
        stacked.w_o_all,
        stacked.w_gu_all,
        stacked.w_down_all,
        scratch,
        barrier,
        list(k_caches),
        list(v_caches),
        kv_fp8,
        int(down_split_k),
        resolved_grid_x,
    )
