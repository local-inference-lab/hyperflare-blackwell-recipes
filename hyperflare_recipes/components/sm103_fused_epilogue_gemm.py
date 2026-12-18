# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 CuTe-DSL epilogue-fused warp split-K BF16 GEMM kernels for NemoChonk decode.

Extends FlashInfer's warp-specialized ``cp.async`` + ``L2::evict_first`` +
``ldmatrix`` + ``mma.sync.m16n8k16`` + PDL BF16 GEMM mainloop with two fused
epilogues for low-M decode and speculative verification (``1 <= M <= 8``):

1. ``run_bf16_gemm_clamped_relu2_into``: fuses ``ClampedReLU2`` directly into
   the BF16 GEMM epilogue across all four compute warps, eliminating the
   standalone activation kernel launch and intermediate memory roundtrip.
2. ``run_bf16_gemm_wide_res_into``: fuses ``WideResidualStep`` (optional
   ``extra_update``, 3-stream discount and write, 1-2 BF16 reads with RMSNorm,
   optional ``ln1`` LayerNorm) into the BF16 GEMM epilogue using a 4-warp
   parallel Stage A, a lock-free last-CTA arrival counter over a 2-slot
   alternating reduction state (``EPILOGUE_WORK_FLOATS = 72``), and a 128-bit
   vectorized Stage B with GPU-coherent L2 bypass loads (zero ``grid.sync()``,
   zero cooperative launch, deadlock-free under concurrent ``side_stream`` MoE).
"""

from __future__ import annotations

import functools
import math

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
from cutlass import const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import warp
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims
import torch as _torch

from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import (
    _A_LOADER_WARPS,
    _COMPUTE_WARPS,
    _CTA_RESERVED_SMEM,
    _MAILBOX_GROUP_VALUES,
    _MAILBOX_PADDED_GROUP_VALUES,
    _MAX_K_TILES,
    _MAX_M,
    _MAX_STAGES,
    _MMA_SHAPE,
    _SM_SMEM_BYTES,
    _SMEM_CAPACITY,
    _SUPPORTED_K_TILES,
    _SUPPORTED_OUTPUT_TILES,
    WarpSplitKTactic,
    _a_fragment_offset,
    _b_pair_offset,
    _from_dlpack,
    _issue_weight_tile,
    _k_tile_count_supported,
    _l2_policy_evict_first,
    _ldmatrix_x4,
    _make_smem_layout,
    _min_stages,
    _partial_offset,
    _smem_bytes,
)

# 2-slot alternating state inside work_f32 (float32 / int32 view):
#   [0]        : step_slot (int32: 0 or 1)
#   [8 .. 40)  : slot 0: [0..8)=ss1, [8..16)=ss2, [16]=done_cnt (int32)
#   [40 .. 72) : slot 1: [0..8)=ss1, [8..16)=ss2, [16]=done_cnt (int32)
EPILOGUE_WORK_FLOATS = 72

_WIDE_RES_EXTRA_SMEM = 256


# =============================================================================
# Tactic selection tuned for SM103 multi-wave residency (e.g. 152-SM GB300)
# =============================================================================


def _legal_stages_extended(
    output_tile: int,
    token_tile: int,
    k_tile: int,
    k: int,
    b_loader_warps: int,
    extra_smem: int = 0,
) -> tuple[int, ...]:
    k_tile_count = k // k_tile
    if k_tile_count <= 0 or not _k_tile_count_supported(k_tile, k_tile_count):
        return ()
    return tuple(
        stages
        for stages in range(_min_stages(k, k_tile), min(_MAX_STAGES, k_tile_count) + 1)
        if _smem_bytes(WarpSplitKTactic(output_tile, token_tile, k_tile, stages, b_loader_warps))
        + extra_smem
        <= _SMEM_CAPACITY
    )


def select_sm103_tactic(
    m: int,
    n: int,
    k: int,
    *,
    device_index: int | None = None,
    extra_smem: int = 0,
) -> WarpSplitKTactic:
    """Select an SM103 ``WarpSplitKTactic`` avoiding tail waves and supporting ``K > 16384``.

    Unlike FlashInfer's ``default_tactic`` (which caps ``target_residency`` at 2 CTAs/SM,
    spilling 352-CTA and 448-CTA grids on 152-SM GB300 into a partial second wave), this
    selector scales ``target_residency`` up to ``min(waves, 4)`` so full grids co-reside
    in a single wave whenever shared memory permits.
    """
    if not (1 <= m <= 8) or n <= 0 or k <= 0:
        raise ValueError(f"unsupported shape {(m, n, k)}")
    k_tile = 128 if (k <= 512 or k % 256 != 0) else 256
    if k % k_tile != 0:
        raise ValueError(f"K={k} must be divisible by k_tile={k_tile}")
    k_tile_count = k // k_tile
    if not _k_tile_count_supported(k_tile, k_tile_count):
        k_tile = 128
        k_tile_count = k // k_tile

    dev = _torch.cuda.current_device() if device_index is None else device_index
    sm_count = _torch.cuda.get_device_properties(dev).multi_processor_count

    output_tiles = tuple(tile for tile in _SUPPORTED_OUTPUT_TILES if n % tile == 0)
    if not output_tiles:
        raise ValueError(f"N={n} must be divisible by 16 or 32")

    # Prefer minimizing wave work; on near-full single-wave 32-row grids (e.g. N=4608,
    # 144 CTAs on 152 SMs), 16-row tiles double CTA count to 2 CTAs/SM for better latency hiding.
    output_tile = min(
        output_tiles,
        key=lambda tile: (
            ((n // tile + sm_count - 1) // sm_count) * tile,
            -tile,
        ),
    )
    if output_tile == 32 and 16 in output_tiles:
        ctas_32 = n // 32
        ctas_16 = n // 16
        # When 32-row tiles leave SMs partially filled (>75% of 1 wave) and 16-row tiles fit
        # cleanly in 2 CTAs/SM without spilling into wave 3, 2 CTAs/SM improves HBM utilization.
        if (sm_count * 3) // 4 < ctas_32 <= sm_count and ctas_16 <= 2 * sm_count:
            output_tile = 16

    token_tile = 8
    b_loader_warps = 2 if k_tile_count >= 8 else 1
    legal_stages = _legal_stages_extended(
        output_tile, token_tile, k_tile, k, b_loader_warps, extra_smem=extra_smem
    )
    if not legal_stages:
        raise ValueError(f"no legal tactic for shape {(m, n, k)}")

    cta_count = n // output_tile
    waves = (cta_count + sm_count - 1) // sm_count
    target_residency = min(waves, 4)

    resident_stages = tuple(
        stages
        for stages in legal_stages
        if target_residency
        * (
            _smem_bytes(WarpSplitKTactic(output_tile, token_tile, k_tile, stages, b_loader_warps))
            + extra_smem
            + _CTA_RESERVED_SMEM
        )
        <= _SM_SMEM_BYTES
    )
    if not resident_stages and target_residency > 2:
        # Fall back to the highest residency that fits at least min_stages.
        for res in range(target_residency - 1, 0, -1):
            resident_stages = tuple(
                stages
                for stages in legal_stages
                if res
                * (
                    _smem_bytes(WarpSplitKTactic(output_tile, token_tile, k_tile, stages, b_loader_warps))
                    + extra_smem
                    + _CTA_RESERVED_SMEM
                )
                <= _SM_SMEM_BYTES
            )
            if resident_stages:
                break
    stages = max(resident_stages or legal_stages)
    return WarpSplitKTactic(output_tile, token_tile, k_tile, stages, b_loader_warps)


# =============================================================================
# Inline PTX Primitives (Math, Warp Reduction, GPU-Coherent Loads/Stores)
# =============================================================================


@dsl_user_op
def _tanh_approx_f32(x, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [x.ir_value(loc=loc, ip=ip)],
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _fmax_zero_f32(x, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [x.ir_value(loc=loc, ip=ip)],
            "max.f32 $0, $1, 0f00000000;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _exp2_approx_f32(x, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [x.ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _rcp_approx_f32(x, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [x.ir_value(loc=loc, ip=ip)],
            "rcp.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _rsqrt_approx_f32(x, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [x.ir_value(loc=loc, ip=ip)],
            "rsqrt.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _fast_sigmoid_f32(x, *, loc=None, ip=None):
    neg_scaled = x * cutlass.Float32(-1.4426950408889634)
    return _rcp_approx_f32(
        cutlass.Float32(1.0) + _exp2_approx_f32(neg_scaled, loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_gpu(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.gpu;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _atomic_add_f32_global(ptr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            val.ir_value(loc=loc, ip=ip),
        ],
        "red.relaxed.gpu.global.add.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _atomic_add_i32_global(ptr, val, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [
                ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
                val.ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _ld_global_cg_i32(ptr, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _ld_global_cg_f32(ptr, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _st_global_cg_i32(ptr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            val.ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.s32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _st_global_cg_f32(ptr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            val.ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _ld_global_cg_v4_u32(ptr, *, loc=None, ip=None):
    struct_ty = llvm.StructType.get_literal([cutlass.Int32.mlir_type] * 4)
    res = llvm.inline_asm(
        struct_ty,
        [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(cutlass.Int32.mlir_type, res, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _ld_global_v4_u32(ptr, *, loc=None, ip=None):
    struct_ty = llvm.StructType.get_literal([cutlass.Int32.mlir_type] * 4)
    res = llvm.inline_asm(
        struct_ty,
        [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(cutlass.Int32.mlir_type, res, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _st_global_v4_u32(ptr, r0, r1, r2, r3, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            r0.ir_value(loc=loc, ip=ip),
            r1.ir_value(loc=loc, ip=ip),
            r2.ir_value(loc=loc, ip=ip),
            r3.ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _bf16x2_to_f32x2(packed, *, loc=None, ip=None):
    struct_ty = llvm.StructType.get_literal([cutlass.Float32.mlir_type] * 2)
    res = llvm.inline_asm(
        struct_ty,
        [packed.ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, $2; cvt.f32.bf16 $0, h0; cvt.f32.bf16 $1, h1; }",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return (
        cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _f32x2_to_bf16x2(lo, hi, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [hi.ir_value(loc=loc, ip=ip), lo.ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _shfl_xor_f32(val, offset_imm: int, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [val.ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {offset_imm}, 0x1f, 0xffffffff;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


# =============================================================================
# Kernel 1: CpAsyncWarpSplitK + ClampedReLU2 Epilogue
# =============================================================================


class CpAsyncWarpSplitKClampedReLU2Kernel:
    """BF16 warp split-K GEMM with 4-warp parallel ``ClampedReLU2`` epilogue."""

    def __init__(self, tactic: WarpSplitKTactic, use_pdl: bool, clamp_scale: float) -> None:
        self.output_tile = tactic.output_tile
        self.token_tile = tactic.token_tile
        self.k_tile = tactic.k_tile
        self.stages = tactic.stages
        self.b_loader_warps = tactic.b_loader_warps
        self.compute_warp_base = _A_LOADER_WARPS + self.b_loader_warps
        self.threads = (self.compute_warp_base + _COMPUTE_WARPS) * 32
        self.load_threads = self.compute_warp_base * 32
        self.use_pdl = use_pdl
        self.clamp_scale = float(clamp_scale)
        self.inv_clamp_scale = float(1.0 / clamp_scale)
        self.smem_bytes = _smem_bytes(tactic)

    @cute.experimental.jit
    def __call__(self, weight, activation, output, stream: _cuda.CUstream):
        sA_layout = _make_smem_layout(weight.element_type, self.output_tile, self.k_tile, self.stages)
        sB_layout = _make_smem_layout(activation.element_type, self.token_tile, self.k_tile, self.stages)
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(weight.element_type, cutlass.Float32, _MMA_SHAPE),
            cute.make_layout((1, 1, _COMPUTE_WARPS)),
            permutation_mnk=(self.output_tile, self.token_tile, self.k_tile),
        )
        self.kernel(weight, activation, output, sA_layout, sB_layout, tiled_mma).launch(
            grid=(
                cute.ceil_div(weight.shape[0], self.output_tile),
                cute.ceil_div(activation.shape[0], self.token_tile),
                1,
            ),
            block=(self.threads, 1, 1),
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        weight: cute.Tensor,
        activation: cute.Tensor,
        output: cute.Tensor,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        output_tile_idx, token_tile_idx, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx % cute.arch.WARP_SIZE
        k_size = cute.size(weight, mode=[1])
        reuse_stages = k_size > self.stages * self.k_tile

        sA = cute_ext.allocate(weight.element_type, cute.AddressSpace.smem, sA_layout, alignment=1024)
        sB = cute_ext.allocate(activation.element_type, cute.AddressSpace.smem, sB_layout, alignment=1024)
        values_per_lane = self.output_tile * self.token_tile // cute.arch.WARP_SIZE
        partial_stride = (
            self.output_tile * self.token_tile // _MAILBOX_GROUP_VALUES
        ) * _MAILBOX_PADDED_GROUP_VALUES
        partials = cute_ext.allocate(
            cutlass.Float32,
            cute.AddressSpace.smem,
            cute.make_layout(_COMPUTE_WARPS * partial_stride),
            alignment=16,
        )
        bar_full_arr = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(self.stages), alignment=8
        )
        bar_empty_arr = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(self.stages), alignment=8
        )
        bar_full = bar_full_arr.iterator
        bar_empty = bar_empty_arr.iterator
        k_tile_count = k_size // self.k_tile

        if warp_idx < _A_LOADER_WARPS:
            _issue_weight_tile(
                sA, weight, tidx, output_tile_idx, 0, 0, cutlass.Int64(0), self.output_tile, self.k_tile, False
            )
        if warp_idx == self.compute_warp_base:
            if lane_idx < self.stages:
                cute.arch.mbarrier_init(bar_full + lane_idx, self.load_threads)
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_init(bar_empty + lane_idx, _COMPUTE_WARPS)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        if warp_idx < _A_LOADER_WARPS:
            weight_policy = _l2_policy_evict_first()
            empty_phase = cutlass.Int32(1)
            prims.cp_async_mbarrier_arrive(bar_full.llvm_ptr, noinc=True)
            for k_tile in cutlass.range(1, k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                _issue_weight_tile(
                    sA, weight, tidx, output_tile_idx, k_tile, stage, weight_policy, self.output_tile, self.k_tile, True
                )
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
        elif warp_idx < self.compute_warp_base:
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            b_loader_threads = self.b_loader_warps * 32
            local_tid = tidx - _A_LOADER_WARPS * 32
            copy_count = self.token_tile * self.k_tile // (8 * b_loader_threads)
            empty_phase = cutlass.Int32(1)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                for copy_idx in cutlass.range_constexpr(copy_count):
                    linear = local_tid * 8 + copy_idx * b_loader_threads * 8
                    row = linear // self.k_tile
                    col = linear % self.k_tile
                    global_row = token_tile_idx * self.token_tile + row
                    if global_row < cute.size(activation, mode=[0]):
                        dst = (
                            sB.iterator.raw_ptr()
                            + stage * self.token_tile * self.k_tile
                            + row * self.k_tile
                            + (col ^ ((row % 8) * 8))
                        )
                        src = activation.iterator.raw_ptr() + activation.layout(
                            (global_row, k_tile * self.k_tile + col)
                        )
                        prims.cp_async_shared_global(dst, src, 16, "cg")
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
        else:
            mma_tid = tidx - self.compute_warp_base * cute.arch.WARP_SIZE
            compute_warp = warp_idx - self.compute_warp_base
            thr_mma = tiled_mma.get_slice(mma_tid)
            acc = cute.make_rmem_tensor(
                thr_mma.partition_shape_C((self.output_tile, self.token_tile)), cutlass.Float32
            )
            acc.fill(0.0)
            k_phases = self.k_tile // (_COMPUTE_WARPS * _MMA_SHAPE[2])
            m_iters = self.output_tile // _MMA_SHAPE[0]
            n_iters = self.token_tile // _MMA_SHAPE[1]
            a_offsets = tuple(
                tuple(_a_fragment_offset(lane_idx, compute_warp, m_iter, phase, self.k_tile) for phase in range(k_phases))
                for m_iter in range(m_iters)
            )
            b_offsets = tuple(
                tuple(
                    _b_pair_offset(lane_idx, compute_warp, n_iter, pair, self.token_tile, self.k_tile)
                    for pair in range(k_phases // 2)
                )
                for n_iter in range(n_iters)
            )
            a_stage_elems = self.output_tile * self.k_tile
            b_stage_elems = self.token_tile * self.k_tile
            full_phase = cutlass.Int32(0)
            if const_expr(k_tile_count <= _MAX_K_TILES):
                for k_tile in cutlass.range(k_tile_count, unroll_full=True):
                    stage = k_tile % self.stages
                    cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                    a_base = stage * a_stage_elems
                    b_base = stage * b_stage_elems
                    a_registers = tuple(
                        tuple(_ldmatrix_x4(sA, a_base + a_offsets[m_iter][phase]) for phase in range(k_phases))
                        for m_iter in range(m_iters)
                    )
                    b_registers = tuple(
                        tuple(_ldmatrix_x4(sB, b_base + b_offsets[n_iter][pair]) for pair in range(k_phases // 2))
                        for n_iter in range(n_iters)
                    )
                    for phase in cutlass.range_constexpr(k_phases):
                        for n_iter in cutlass.range_constexpr(n_iters):
                            packed_b = b_registers[n_iter][phase // 2]
                            b_offset = (phase % 2) * 2
                            for m_iter in cutlass.range_constexpr(m_iters):
                                acc_base = (m_iter * n_iters + n_iter) * 4
                                result = prims.mma_sync(
                                    llvm.StructType.get_literal([cutlass.Float32.mlir_type] * 4),
                                    shape=_MMA_SHAPE,
                                    layout_a=prims.MMALayout.ROW,
                                    layout_b=prims.MMALayout.COL,
                                    operand_a=[a_registers[m_iter][phase][i].ir_value() for i in range(4)],
                                    operand_b=[packed_b[b_offset + i].ir_value() for i in range(2)],
                                    operand_c=[acc[acc_base + i].ir_value() for i in range(4)],
                                    multiplicand_a_ptx_type=prims.MMAType.BF16,
                                    multiplicand_b_ptx_type=prims.MMAType.BF16,
                                )
                                for i in cutlass.range_constexpr(4):
                                    acc[acc_base + i] = cutlass.Float32(
                                        llvm.extractvalue(cutlass.Float32.mlir_type, result, [i])
                                    )
                    if const_expr(reuse_stages):
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(bar_empty + stage)
                    if stage == self.stages - 1:
                        full_phase = full_phase ^ 1
            else:
                for k_tile in cutlass.range(k_tile_count, unroll=1):
                    stage = k_tile % self.stages
                    cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                    a_base = stage * a_stage_elems
                    b_base = stage * b_stage_elems
                    a_registers = tuple(
                        tuple(_ldmatrix_x4(sA, a_base + a_offsets[m_iter][phase]) for phase in range(k_phases))
                        for m_iter in range(m_iters)
                    )
                    b_registers = tuple(
                        tuple(_ldmatrix_x4(sB, b_base + b_offsets[n_iter][pair]) for pair in range(k_phases // 2))
                        for n_iter in range(n_iters)
                    )
                    for phase in cutlass.range_constexpr(k_phases):
                        for n_iter in cutlass.range_constexpr(n_iters):
                            packed_b = b_registers[n_iter][phase // 2]
                            b_offset = (phase % 2) * 2
                            for m_iter in cutlass.range_constexpr(m_iters):
                                acc_base = (m_iter * n_iters + n_iter) * 4
                                result = prims.mma_sync(
                                    llvm.StructType.get_literal([cutlass.Float32.mlir_type] * 4),
                                    shape=_MMA_SHAPE,
                                    layout_a=prims.MMALayout.ROW,
                                    layout_b=prims.MMALayout.COL,
                                    operand_a=[a_registers[m_iter][phase][i].ir_value() for i in range(4)],
                                    operand_b=[packed_b[b_offset + i].ir_value() for i in range(2)],
                                    operand_c=[acc[acc_base + i].ir_value() for i in range(4)],
                                    multiplicand_a_ptx_type=prims.MMAType.BF16,
                                    multiplicand_b_ptx_type=prims.MMAType.BF16,
                                )
                                for i in cutlass.range_constexpr(4):
                                    acc[acc_base + i] = cutlass.Float32(
                                        llvm.extractvalue(cutlass.Float32.mlir_type, result, [i])
                                    )
                    if const_expr(reuse_stages):
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(bar_empty + stage)
                    if stage == self.stages - 1:
                        full_phase = full_phase ^ 1

            for value in cutlass.range_constexpr(values_per_lane):
                atom = value % 4
                fragment = value // 4
                m_iter = fragment // n_iters
                n_iter = fragment % n_iters
                feature = lane_idx // 4 + 8 * (atom // 2) + m_iter * _MMA_SHAPE[0]
                token = 8 * n_iter + 2 * (lane_idx % 4) + atom % 2
                partials[compute_warp * partial_stride + _partial_offset(feature, token, self.token_tile)] = acc[value]
            prims.barrier_cta_sync(1, thread_count=_COMPUTE_WARPS * 32)

            # 4-warp parallel ClampedReLU2 epilogue: relu(clamp_scale * tanh(bf16_round(acc) / clamp_scale))^2
            cs = cutlass.Float32(self.clamp_scale)
            ics = cutlass.Float32(self.inv_clamp_scale)
            output_base = output_tile_idx * self.output_tile
            token_base = token_tile_idx * self.token_tile
            m_limit = cute.size(output, mode=[0])
            iters_per_warp = values_per_lane // _COMPUTE_WARPS
            for it in cutlass.range_constexpr(iters_per_warp):
                linear = (compute_warp * iters_per_warp + it) * cute.arch.WARP_SIZE + lane_idx
                feature = linear % self.output_tile
                token = linear // self.output_tile
                if token_base + token < m_limit:
                    total = cutlass.Float32(0.0)
                    for peer in cutlass.range_constexpr(_COMPUTE_WARPS):
                        total = total + partials[
                            peer * partial_stride + _partial_offset(feature, token, self.token_tile)
                        ]
                    v = total.to(cutlass.BFloat16).to(cutlass.Float32)
                    c = cs * _tanh_approx_f32(v * ics)
                    r = _fmax_zero_f32(c)
                    output[token_base + token, output_base + feature] = (r * r).to(output.element_type)


@functools.cache
def _compile_clamped_relu2(
    device_index: int,
    n: int,
    k: int,
    tactic: WarpSplitKTactic,
    use_pdl: bool,
    clamp_scale: float,
):
    with _torch.cuda.device(device_index):
        return cute_ext.compile(
            CpAsyncWarpSplitKClampedReLU2Kernel(tactic, use_pdl, clamp_scale),
            _from_dlpack(_torch.empty((n, k), device="cuda", dtype=_torch.bfloat16), dynamic_m=False),
            _from_dlpack(_torch.empty((_MAX_M, k), device="cuda", dtype=_torch.bfloat16), dynamic_m=True),
            _from_dlpack(_torch.empty((_MAX_M, n), device="cuda", dtype=_torch.bfloat16), dynamic_m=True),
            _cuda.CUstream(_torch.cuda.current_stream().cuda_stream),
        )


def can_use_fused_clamped_relu2_gemm(m: int, n: int, k: int) -> bool:
    if not (1 <= m <= 8) or n <= 0 or k <= 0:
        return False
    try:
        select_sm103_tactic(m, n, k)
        return True
    except Exception:
        return False


def warmup_bf16_gemm_clamped_relu2(
    m: int,
    n: int,
    k: int,
    *,
    device_index: int,
    clamp_scale: float,
    pdl: bool = True,
    tactic: WarpSplitKTactic | None = None,
) -> None:
    """Pre-compile the fused ClampedReLU2 kernel outside CUDA graph capture."""
    chosen = select_sm103_tactic(m, n, k, device_index=device_index) if tactic is None else tactic
    _compile_clamped_relu2(device_index, n, k, chosen, pdl, float(clamp_scale))


def run_bf16_gemm_clamped_relu2_into(
    x: _torch.Tensor,
    weight: _torch.Tensor,
    out: _torch.Tensor,
    *,
    clamp_scale: float,
    pdl: bool = True,
    tactic: WarpSplitKTactic | None = None,
) -> _torch.Tensor:
    """Execute BF16 ``ClampedReLU2(x @ weight.T) -> out`` in one SM103 CuTe-DSL launch."""
    if clamp_scale <= 0.0:
        raise ValueError(f"clamp_scale must be positive, got {clamp_scale}")
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(weight.shape[0])
    if weight.shape != (n, k) or out.shape != (m, n):
        raise ValueError(
            f"incompatible shapes: x={tuple(x.shape)}, weight={tuple(weight.shape)}, out={tuple(out.shape)}"
        )
    device_index = x.device.index
    assert device_index is not None
    chosen = select_sm103_tactic(m, n, k, device_index=device_index) if tactic is None else tactic
    with _torch.cuda.device(x.device):
        compiled = _compile_clamped_relu2(device_index, n, k, chosen, pdl, float(clamp_scale))
        compiled(
            _from_dlpack(weight),
            _from_dlpack(x, dynamic_m=True),
            _from_dlpack(out, dynamic_m=True),
            _cuda.CUstream(_torch.cuda.current_stream(x.device).cuda_stream),
        )
    return out


# =============================================================================
# Kernel 2: CpAsyncWarpSplitK + WideResidualStep Epilogue (Lock-Free Last-CTA)
# =============================================================================


class CpAsyncWarpSplitKWideResKernel:
    """Fused BF16 GEMM + 3-stream WideResidualStep with lock-free last-CTA RMSNorm completion.

    Supports ``1 <= M <= 8`` (``token_tile == 8``, so ``gridDim.y == 1`` and all
    ``gridDim.x = dim // output_tile`` CTAs cover ``[0 .. dim)`` in one grid).
    Stage A executes across all four compute warps in parallel; Stage B executes on the
    last arriving CTA using 128-bit vectorized L2-coherent loads and stores.
    """

    def __init__(
        self,
        tactic: WarpSplitKTactic,
        use_pdl: bool,
        *,
        dim: int,
        has_extra: bool,
        has_read2: bool,
        has_ln1: bool,
        ln1_has_bias: bool,
        max_forget: float,
        eps1: float,
        eps2: float,
        ln1_eps: float,
    ) -> None:
        assert tactic.token_tile == 8, "WideRes epilogue requires token_tile == 8 (1 <= M <= 8)"
        assert dim % 8 == 0, f"WideRes Stage B vectorization requires dim % 8 == 0, got {dim}"
        self.dim = int(dim)
        self.output_tile = tactic.output_tile
        self.token_tile = tactic.token_tile
        self.k_tile = tactic.k_tile
        self.stages = tactic.stages
        self.b_loader_warps = tactic.b_loader_warps
        self.compute_warp_base = _A_LOADER_WARPS + self.b_loader_warps
        self.threads = (self.compute_warp_base + _COMPUTE_WARPS) * 32
        self.num_warps = self.threads // 32
        self.load_threads = self.compute_warp_base * 32
        self.n_vecs = self.dim // 8
        self.stage_b_vecs = (self.n_vecs + self.threads - 1) // self.threads
        self.use_pdl = use_pdl
        self.has_extra = has_extra
        self.has_read2 = has_read2
        self.has_ln1 = has_ln1
        self.ln1_has_bias = ln1_has_bias
        self.max_forget = float(max_forget)
        self.eps1 = float(eps1)
        self.eps2 = float(eps2)
        self.ln1_eps = float(ln1_eps)
        self.smem_bytes = _smem_bytes(tactic) + _WIDE_RES_EXTRA_SMEM

    @cute.experimental.jit
    def __call__(
        self,
        weight,
        activation,
        streams_in,
        streams_out,
        extra_update,
        write_logit,
        ret_logit,
        read_logit1,
        weight1,
        out1,
        read_logit2,
        weight2,
        out2,
        ln1_weight,
        ln1_bias,
        ln1_out,
        mix1_buf,
        mix2_buf,
        work_f32,
        work_i32,
        stream: _cuda.CUstream,
    ):
        sA_layout = _make_smem_layout(weight.element_type, self.output_tile, self.k_tile, self.stages)
        sB_layout = _make_smem_layout(activation.element_type, self.token_tile, self.k_tile, self.stages)
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(weight.element_type, cutlass.Float32, _MMA_SHAPE),
            cute.make_layout((1, 1, _COMPUTE_WARPS)),
            permutation_mnk=(self.output_tile, self.token_tile, self.k_tile),
        )
        self.kernel(
            weight,
            activation,
            streams_in,
            streams_out,
            extra_update,
            write_logit,
            ret_logit,
            read_logit1,
            weight1,
            out1,
            read_logit2,
            weight2,
            out2,
            ln1_weight,
            ln1_bias,
            ln1_out,
            mix1_buf,
            mix2_buf,
            work_f32,
            work_i32,
            sA_layout,
            sB_layout,
            tiled_mma,
        ).launch(
            grid=(cute.ceil_div(weight.shape[0], self.output_tile), 1, 1),
            block=(self.threads, 1, 1),
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        weight: cute.Tensor,
        activation: cute.Tensor,
        streams_in: cute.Tensor,    # [M, 3 * dim]
        streams_out: cute.Tensor,   # [M, 3 * dim]
        extra_update: cute.Tensor,  # [M, dim]
        write_logit: cute.Tensor,   # [3]
        ret_logit: cute.Tensor,     # [3]
        read_logit1: cute.Tensor,   # [3]
        weight1: cute.Tensor,       # [dim]
        out1: cute.Tensor,          # [M, dim]
        read_logit2: cute.Tensor,   # [3]
        weight2: cute.Tensor,       # [dim]
        out2: cute.Tensor,          # [M, dim]
        ln1_weight: cute.Tensor,    # [dim]
        ln1_bias: cute.Tensor,      # [dim]
        ln1_out: cute.Tensor,       # [M, dim]
        mix1_buf: cute.Tensor,      # [M, dim]
        mix2_buf: cute.Tensor,      # [M, dim]
        work_f32: cute.Tensor,      # [72] float32
        work_i32: cute.Tensor,      # [72] int32 (aliases work_f32)
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        output_tile_idx, _, _ = cute.arch.block_idx()
        num_ctas, _, _ = cute.arch.grid_dim()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx % cute.arch.WARP_SIZE
        k_size = cute.size(weight, mode=[1])
        reuse_stages = k_size > self.stages * self.k_tile
        dim = self.dim
        m_rows = cute.size(activation, mode=[0])

        sA = cute_ext.allocate(weight.element_type, cute.AddressSpace.smem, sA_layout, alignment=1024)
        sB = cute_ext.allocate(activation.element_type, cute.AddressSpace.smem, sB_layout, alignment=1024)
        values_per_lane = self.output_tile * self.token_tile // cute.arch.WARP_SIZE
        partial_stride = (
            self.output_tile * self.token_tile // _MAILBOX_GROUP_VALUES
        ) * _MAILBOX_PADDED_GROUP_VALUES
        partials = cute_ext.allocate(
            cutlass.Float32,
            cute.AddressSpace.smem,
            cute.make_layout(_COMPUTE_WARPS * partial_stride),
            alignment=16,
        )
        bar_full_arr = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(self.stages), alignment=8
        )
        bar_empty_arr = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(self.stages), alignment=8
        )
        smem_meta = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(4), alignment=16
        )
        smem_inv_rms = cute_ext.allocate(
            cutlass.Float32, cute.AddressSpace.smem, cute.make_layout(16), alignment=16
        )
        smem_ln1 = cute_ext.allocate(
            cutlass.Float32, cute.AddressSpace.smem, cute.make_layout(32), alignment=16
        )
        bar_full = bar_full_arr.iterator
        bar_empty = bar_empty_arr.iterator
        k_tile_count = k_size // self.k_tile

        if warp_idx < _A_LOADER_WARPS:
            _issue_weight_tile(
                sA, weight, tidx, output_tile_idx, 0, 0, cutlass.Int64(0), self.output_tile, self.k_tile, False
            )
        if warp_idx == self.compute_warp_base:
            if lane_idx < self.stages:
                cute.arch.mbarrier_init(bar_full + lane_idx, self.load_threads)
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_init(bar_empty + lane_idx, _COMPUTE_WARPS)
        if tidx == 0:
            smem_meta[0] = cutlass.Int32(0)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        if warp_idx < _A_LOADER_WARPS:
            weight_policy = _l2_policy_evict_first()
            empty_phase = cutlass.Int32(1)
            prims.cp_async_mbarrier_arrive(bar_full.llvm_ptr, noinc=True)
            for k_tile in cutlass.range(1, k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                _issue_weight_tile(
                    sA, weight, tidx, output_tile_idx, k_tile, stage, weight_policy, self.output_tile, self.k_tile, True
                )
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
        elif warp_idx < self.compute_warp_base:
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            b_loader_threads = self.b_loader_warps * 32
            local_tid = tidx - _A_LOADER_WARPS * 32
            copy_count = self.token_tile * self.k_tile // (8 * b_loader_threads)
            empty_phase = cutlass.Int32(1)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                for copy_idx in cutlass.range_constexpr(copy_count):
                    linear = local_tid * 8 + copy_idx * b_loader_threads * 8
                    row = linear // self.k_tile
                    col = linear % self.k_tile
                    if row < m_rows:
                        dst = (
                            sB.iterator.raw_ptr()
                            + stage * self.token_tile * self.k_tile
                            + row * self.k_tile
                            + (col ^ ((row % 8) * 8))
                        )
                        src = activation.iterator.raw_ptr() + activation.layout((row, k_tile * self.k_tile + col))
                        prims.cp_async_shared_global(dst, src, 16, "cg")
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
        else:
            mma_tid = tidx - self.compute_warp_base * cute.arch.WARP_SIZE
            compute_warp = warp_idx - self.compute_warp_base
            # Preload 3-stream logits into registers before waiting on Tile 0 from HBM so
            # their global loads and sigmoid math overlap completely with the first HBM fetch.
            mf = cutlass.Float32(self.max_forget)
            ws0 = _fast_sigmoid_f32(write_logit[0].to(cutlass.Float32)) * cutlass.Float32(2.0)
            ws1 = _fast_sigmoid_f32(write_logit[1].to(cutlass.Float32)) * cutlass.Float32(2.0)
            ws2 = _fast_sigmoid_f32(write_logit[2].to(cutlass.Float32)) * cutlass.Float32(2.0)

            ret0 = cutlass.Float32(1.0) - mf * _fast_sigmoid_f32(-ret_logit[0].to(cutlass.Float32))
            ret1 = cutlass.Float32(1.0) - mf * _fast_sigmoid_f32(-ret_logit[1].to(cutlass.Float32))
            ret2 = cutlass.Float32(1.0) - mf * _fast_sigmoid_f32(-ret_logit[2].to(cutlass.Float32))

            f1_0 = _fast_sigmoid_f32(read_logit1[0].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32)
            f1_1 = _fast_sigmoid_f32(read_logit1[1].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32)
            f1_2 = _fast_sigmoid_f32(read_logit1[2].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32)

            f2_0 = cutlass.Float32(0.0)
            f2_1 = cutlass.Float32(0.0)
            f2_2 = cutlass.Float32(0.0)
            if const_expr(self.has_read2):
                f2_0 = _fast_sigmoid_f32(read_logit2[0].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32)
                f2_1 = _fast_sigmoid_f32(read_logit2[1].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32)
                f2_2 = _fast_sigmoid_f32(read_logit2[2].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32)

            thr_mma = tiled_mma.get_slice(mma_tid)
            acc = cute.make_rmem_tensor(
                thr_mma.partition_shape_C((self.output_tile, self.token_tile)), cutlass.Float32
            )
            acc.fill(0.0)
            k_phases = self.k_tile // (_COMPUTE_WARPS * _MMA_SHAPE[2])
            m_iters = self.output_tile // _MMA_SHAPE[0]
            n_iters = self.token_tile // _MMA_SHAPE[1]
            a_offsets = tuple(
                tuple(_a_fragment_offset(lane_idx, compute_warp, m_iter, phase, self.k_tile) for phase in range(k_phases))
                for m_iter in range(m_iters)
            )
            b_offsets = tuple(
                tuple(
                    _b_pair_offset(lane_idx, compute_warp, n_iter, pair, self.token_tile, self.k_tile)
                    for pair in range(k_phases // 2)
                )
                for n_iter in range(n_iters)
            )
            a_stage_elems = self.output_tile * self.k_tile
            b_stage_elems = self.token_tile * self.k_tile
            full_phase = cutlass.Int32(0)
            if const_expr(k_tile_count <= _MAX_K_TILES):
                for k_tile in cutlass.range(k_tile_count, unroll_full=True):
                    stage = k_tile % self.stages
                    cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                    a_base = stage * a_stage_elems
                    b_base = stage * b_stage_elems
                    a_registers = tuple(
                        tuple(_ldmatrix_x4(sA, a_base + a_offsets[m_iter][phase]) for phase in range(k_phases))
                        for m_iter in range(m_iters)
                    )
                    b_registers = tuple(
                        tuple(_ldmatrix_x4(sB, b_base + b_offsets[n_iter][pair]) for pair in range(k_phases // 2))
                        for n_iter in range(n_iters)
                    )
                    for phase in cutlass.range_constexpr(k_phases):
                        for n_iter in cutlass.range_constexpr(n_iters):
                            packed_b = b_registers[n_iter][phase // 2]
                            b_offset = (phase % 2) * 2
                            for m_iter in cutlass.range_constexpr(m_iters):
                                acc_base = (m_iter * n_iters + n_iter) * 4
                                result = prims.mma_sync(
                                    llvm.StructType.get_literal([cutlass.Float32.mlir_type] * 4),
                                    shape=_MMA_SHAPE,
                                    layout_a=prims.MMALayout.ROW,
                                    layout_b=prims.MMALayout.COL,
                                    operand_a=[a_registers[m_iter][phase][i].ir_value() for i in range(4)],
                                    operand_b=[packed_b[b_offset + i].ir_value() for i in range(2)],
                                    operand_c=[acc[acc_base + i].ir_value() for i in range(4)],
                                    multiplicand_a_ptx_type=prims.MMAType.BF16,
                                    multiplicand_b_ptx_type=prims.MMAType.BF16,
                                )
                                for i in cutlass.range_constexpr(4):
                                    acc[acc_base + i] = cutlass.Float32(
                                        llvm.extractvalue(cutlass.Float32.mlir_type, result, [i])
                                    )
                    if const_expr(reuse_stages):
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(bar_empty + stage)
                    if stage == self.stages - 1:
                        full_phase = full_phase ^ 1
            else:
                for k_tile in cutlass.range(k_tile_count, unroll=1):
                    stage = k_tile % self.stages
                    cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                    a_base = stage * a_stage_elems
                    b_base = stage * b_stage_elems
                    a_registers = tuple(
                        tuple(_ldmatrix_x4(sA, a_base + a_offsets[m_iter][phase]) for phase in range(k_phases))
                        for m_iter in range(m_iters)
                    )
                    b_registers = tuple(
                        tuple(_ldmatrix_x4(sB, b_base + b_offsets[n_iter][pair]) for pair in range(k_phases // 2))
                        for n_iter in range(n_iters)
                    )
                    for phase in cutlass.range_constexpr(k_phases):
                        for n_iter in cutlass.range_constexpr(n_iters):
                            packed_b = b_registers[n_iter][phase // 2]
                            b_offset = (phase % 2) * 2
                            for m_iter in cutlass.range_constexpr(m_iters):
                                acc_base = (m_iter * n_iters + n_iter) * 4
                                result = prims.mma_sync(
                                    llvm.StructType.get_literal([cutlass.Float32.mlir_type] * 4),
                                    shape=_MMA_SHAPE,
                                    layout_a=prims.MMALayout.ROW,
                                    layout_b=prims.MMALayout.COL,
                                    operand_a=[a_registers[m_iter][phase][i].ir_value() for i in range(4)],
                                    operand_b=[packed_b[b_offset + i].ir_value() for i in range(2)],
                                    operand_c=[acc[acc_base + i].ir_value() for i in range(4)],
                                    multiplicand_a_ptx_type=prims.MMAType.BF16,
                                    multiplicand_b_ptx_type=prims.MMAType.BF16,
                                )
                                for i in cutlass.range_constexpr(4):
                                    acc[acc_base + i] = cutlass.Float32(
                                        llvm.extractvalue(cutlass.Float32.mlir_type, result, [i])
                                    )
                    if const_expr(reuse_stages):
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(bar_empty + stage)
                    if stage == self.stages - 1:
                        full_phase = full_phase ^ 1

            for value in cutlass.range_constexpr(values_per_lane):
                atom = value % 4
                fragment = value // 4
                m_iter = fragment // n_iters
                n_iter = fragment % n_iters
                feature = lane_idx // 4 + 8 * (atom // 2) + m_iter * _MMA_SHAPE[0]
                token = 8 * n_iter + 2 * (lane_idx % 4) + atom % 2
                partials[compute_warp * partial_stride + _partial_offset(feature, token, self.token_tile)] = acc[value]
            prims.barrier_cta_sync(1, thread_count=_COMPUTE_WARPS * 32)

            # ---- Stage A: 4-warp parallel 3-stream WideResidual Write + Partial Sum-of-Squares ----
            # Each compute warp owns 2 disjoint tokens (compute_warp * 2 and compute_warp * 2 + 1).
            cur_slot = _ld_global_cg_i32(work_i32.iterator) & cutlass.Int32(1)
            slot_off = cutlass.Int32(8) + cur_slot * cutlass.Int32(32)
            if compute_warp * cutlass.Int32(2) < m_rows:
                output_base = output_tile_idx * self.output_tile
                iters_per_warp = values_per_lane // _COMPUTE_WARPS
                for it in cutlass.range_constexpr(iters_per_warp):
                    linear = (compute_warp * iters_per_warp + it) * cute.arch.WARP_SIZE + lane_idx
                    feature = linear % self.output_tile
                    token = linear // self.output_tile
                    sq1_v = cutlass.Float32(0.0)
                    sq2_v = cutlass.Float32(0.0)
                    if token < m_rows:
                        total = cutlass.Float32(0.0)
                        for peer in cutlass.range_constexpr(_COMPUTE_WARPS):
                            total = total + partials[
                                peer * partial_stride + _partial_offset(feature, token, self.token_tile)
                            ]
                        upd = total.to(cutlass.BFloat16).to(cutlass.Float32)
                        col0 = output_base + feature
                        if const_expr(self.has_extra):
                            upd = upd + extra_update[token, col0].to(cutlass.Float32)

                        col1 = dim + col0
                        col2 = dim * 2 + col0
                        b0 = (upd * ws0 + streams_in[token, col0].to(cutlass.Float32) * ret0).to(cutlass.BFloat16)
                        b1 = (upd * ws1 + streams_in[token, col1].to(cutlass.Float32) * ret1).to(cutlass.BFloat16)
                        b2 = (upd * ws2 + streams_in[token, col2].to(cutlass.Float32) * ret2).to(cutlass.BFloat16)
                        streams_out[token, col0] = b0
                        streams_out[token, col1] = b1
                        streams_out[token, col2] = b2

                        r0 = b0.to(cutlass.Float32)
                        r1 = b1.to(cutlass.Float32)
                        r2 = b2.to(cutlass.Float32)
                        m1_bf = (f1_0 * r0 + f1_1 * r1 + f1_2 * r2).to(cutlass.BFloat16)
                        mix1_buf[token, col0] = m1_bf
                        m1_f = m1_bf.to(cutlass.Float32)
                        sq1_v = m1_f * m1_f
                        if const_expr(self.has_read2):
                            m2_bf = (f2_0 * r0 + f2_1 * r1 + f2_2 * r2).to(cutlass.BFloat16)
                            mix2_buf[token, col0] = m2_bf
                            m2_f = m2_bf.to(cutlass.Float32)
                            sq2_v = m2_f * m2_f

                    sq1_v = sq1_v + _shfl_xor_f32(sq1_v, 8)
                    sq1_v = sq1_v + _shfl_xor_f32(sq1_v, 4)
                    sq1_v = sq1_v + _shfl_xor_f32(sq1_v, 2)
                    sq1_v = sq1_v + _shfl_xor_f32(sq1_v, 1)
                    if const_expr(self.output_tile == 32):
                        sq1_v = sq1_v + _shfl_xor_f32(sq1_v, 16)
                    if const_expr(self.has_read2):
                        sq2_v = sq2_v + _shfl_xor_f32(sq2_v, 8)
                        sq2_v = sq2_v + _shfl_xor_f32(sq2_v, 4)
                        sq2_v = sq2_v + _shfl_xor_f32(sq2_v, 2)
                        sq2_v = sq2_v + _shfl_xor_f32(sq2_v, 1)
                        if const_expr(self.output_tile == 32):
                            sq2_v = sq2_v + _shfl_xor_f32(sq2_v, 16)

                    if feature == 0 and token < m_rows:
                        _atomic_add_f32_global(work_f32.iterator + slot_off + token, sq1_v)
                        if const_expr(self.has_read2):
                            _atomic_add_f32_global(work_f32.iterator + slot_off + cutlass.Int32(8) + token, sq2_v)

                # Only active compute warps issue GPU-scope fence for their Stage A writes/reductions.
                _fence_gpu()

            prims.barrier_cta_sync(1, thread_count=_COMPUTE_WARPS * 32)
            if compute_warp == 0 and lane_idx == 0:
                arrived = _atomic_add_i32_global(work_i32.iterator + slot_off + cutlass.Int32(16), cutlass.Int32(1))
                if arrived == num_ctas - cutlass.Int32(1):
                    smem_meta[0] = cutlass.Int32(1)
                    smem_meta[1] = cur_slot

        cute.arch.barrier()

        # ---- Stage B: Lock-Free Last-CTA Vectorized 128-bit RMSNorm (+ Optional LN1) ----
        # Warp 0 lane 0's atom.acq_rel.gpu + bar.sync 0 establishes GPU-scope acquire for all warps.
        if smem_meta[0] != cutlass.Int32(0):
            cur_slot = smem_meta[1]
            next_slot = cur_slot ^ cutlass.Int32(1)
            slot_off = cutlass.Int32(8) + cur_slot * cutlass.Int32(32)
            next_off = cutlass.Int32(8) + next_slot * cutlass.Int32(32)

            inv_dim = cutlass.Float32(1.0 / float(dim))
            if tidx < cutlass.Int32(8):
                if tidx < m_rows:
                    ss1 = _ld_global_cg_f32(work_f32.iterator + slot_off + tidx)
                    smem_inv_rms[tidx] = _rsqrt_approx_f32(ss1 * inv_dim + cutlass.Float32(self.eps1))
                    if const_expr(self.has_read2):
                        ss2 = _ld_global_cg_f32(work_f32.iterator + slot_off + cutlass.Int32(8) + tidx)
                        smem_inv_rms[cutlass.Int32(8) + tidx] = _rsqrt_approx_f32(
                            ss2 * inv_dim + cutlass.Float32(self.eps2)
                        )
            # Clear next_slot and advance step_slot (all other CTAs already read cur_slot and exited).
            if tidx < cutlass.Int32(16):
                _st_global_cg_f32(work_f32.iterator + next_off + tidx, cutlass.Float32(0.0))
            if tidx == cutlass.Int32(0):
                _st_global_cg_i32(work_i32.iterator + next_off + cutlass.Int32(16), cutlass.Int32(0))
                _st_global_cg_i32(work_i32.iterator, next_slot)

            cute.arch.barrier()

            m1_pk = cute.make_rmem_tensor(cute.make_layout((self.stage_b_vecs, 4)), cutlass.Int32)
            # When has_read2 and not has_ln1, overlap mix1 and mix2 L2 loads in a second register buffer
            # (keeps register count <= 64 -> 3 CTAs/SM while halving L2 roundtrips per token).
            m2_pk = cute.make_rmem_tensor(cute.make_layout((self.stage_b_vecs, 4)), cutlass.Int32)

            for m in cutlass.range(m_rows, unroll=1):
                ir1 = smem_inv_rms[m]

                # Issue all 128-bit L2-coherent loads of mix1 (and mix2 if no ln1) back-to-back.
                for v in cutlass.range_constexpr(self.stage_b_vecs):
                    vec_idx = tidx + v * self.threads
                    if vec_idx < self.n_vecs:
                        col0 = vec_idx * cutlass.Int32(8)
                        a0, a1, a2, a3 = _ld_global_cg_v4_u32(mix1_buf.iterator + mix1_buf.layout((m, col0)))
                        m1_pk[v, 0] = a0
                        m1_pk[v, 1] = a1
                        m1_pk[v, 2] = a2
                        m1_pk[v, 3] = a3
                        if const_expr(self.has_read2 and not self.has_ln1):
                            b0, b1, b2, b3 = _ld_global_cg_v4_u32(mix2_buf.iterator + mix2_buf.layout((m, col0)))
                            m2_pk[v, 0] = b0
                            m2_pk[v, 1] = b1
                            m2_pk[v, 2] = b2
                            m2_pk[v, 3] = b3

                l_sum = cutlass.Float32(0.0)
                l_sq = cutlass.Float32(0.0)
                for v in cutlass.range_constexpr(self.stage_b_vecs):
                    vec_idx = tidx + v * self.threads
                    if vec_idx < self.n_vecs:
                        col0 = vec_idx * cutlass.Int32(8)
                        w0, w1, w2, w3 = _ld_global_v4_u32(weight1.iterator + col0)

                        mx0, mx1 = _bf16x2_to_f32x2(m1_pk[v, 0])
                        wt0, wt1 = _bf16x2_to_f32x2(w0)
                        o0 = _f32x2_to_bf16x2(mx0 * ir1 * wt0, mx1 * ir1 * wt1)
                        if const_expr(self.has_ln1):
                            r0, r1 = _bf16x2_to_f32x2(o0)
                            l_sum = l_sum + r0 + r1
                            l_sq = l_sq + r0 * r0 + r1 * r1

                        mx2, mx3 = _bf16x2_to_f32x2(m1_pk[v, 1])
                        wt2, wt3 = _bf16x2_to_f32x2(w1)
                        o1 = _f32x2_to_bf16x2(mx2 * ir1 * wt2, mx3 * ir1 * wt3)
                        if const_expr(self.has_ln1):
                            r2, r3 = _bf16x2_to_f32x2(o1)
                            l_sum = l_sum + r2 + r3
                            l_sq = l_sq + r2 * r2 + r3 * r3

                        mx4, mx5 = _bf16x2_to_f32x2(m1_pk[v, 2])
                        wt4, wt5 = _bf16x2_to_f32x2(w2)
                        o2 = _f32x2_to_bf16x2(mx4 * ir1 * wt4, mx5 * ir1 * wt5)
                        if const_expr(self.has_ln1):
                            r4, r5 = _bf16x2_to_f32x2(o2)
                            l_sum = l_sum + r4 + r5
                            l_sq = l_sq + r4 * r4 + r5 * r5

                        mx6, mx7 = _bf16x2_to_f32x2(m1_pk[v, 3])
                        wt6, wt7 = _bf16x2_to_f32x2(w3)
                        o3 = _f32x2_to_bf16x2(mx6 * ir1 * wt6, mx7 * ir1 * wt7)
                        if const_expr(self.has_ln1):
                            r6, r7 = _bf16x2_to_f32x2(o3)
                            l_sum = l_sum + r6 + r7
                            l_sq = l_sq + r6 * r6 + r7 * r7

                        _st_global_v4_u32(out1.iterator + out1.layout((m, col0)), o0, o1, o2, o3)

                        if const_expr(self.has_read2 and not self.has_ln1):
                            ir2 = smem_inv_rms[cutlass.Int32(8) + m]
                            u0, u1, u2, u3 = _ld_global_v4_u32(weight2.iterator + col0)
                            nx0, nx1 = _bf16x2_to_f32x2(m2_pk[v, 0])
                            vt0, vt1 = _bf16x2_to_f32x2(u0)
                            p0 = _f32x2_to_bf16x2(nx0 * ir2 * vt0, nx1 * ir2 * vt1)
                            nx2, nx3 = _bf16x2_to_f32x2(m2_pk[v, 1])
                            vt2, vt3 = _bf16x2_to_f32x2(u1)
                            p1 = _f32x2_to_bf16x2(nx2 * ir2 * vt2, nx3 * ir2 * vt3)
                            nx4, nx5 = _bf16x2_to_f32x2(m2_pk[v, 2])
                            vt4, vt5 = _bf16x2_to_f32x2(u2)
                            p2 = _f32x2_to_bf16x2(nx4 * ir2 * vt4, nx5 * ir2 * vt5)
                            nx6, nx7 = _bf16x2_to_f32x2(m2_pk[v, 3])
                            vt6, vt7 = _bf16x2_to_f32x2(u3)
                            p3 = _f32x2_to_bf16x2(nx6 * ir2 * vt6, nx7 * ir2 * vt7)
                            _st_global_v4_u32(out2.iterator + out2.layout((m, col0)), p0, p1, p2, p3)

                if const_expr(self.has_read2 and self.has_ln1):
                    ir2 = smem_inv_rms[cutlass.Int32(8) + m]
                    # Reuse m1_pk register array for mix2 when has_ln1 is active to stay <= 58 regs.
                    for v in cutlass.range_constexpr(self.stage_b_vecs):
                        vec_idx = tidx + v * self.threads
                        if vec_idx < self.n_vecs:
                            col0 = vec_idx * cutlass.Int32(8)
                            b0, b1, b2, b3 = _ld_global_cg_v4_u32(mix2_buf.iterator + mix2_buf.layout((m, col0)))
                            m1_pk[v, 0] = b0
                            m1_pk[v, 1] = b1
                            m1_pk[v, 2] = b2
                            m1_pk[v, 3] = b3
                    for v in cutlass.range_constexpr(self.stage_b_vecs):
                        vec_idx = tidx + v * self.threads
                        if vec_idx < self.n_vecs:
                            col0 = vec_idx * cutlass.Int32(8)
                            u0, u1, u2, u3 = _ld_global_v4_u32(weight2.iterator + col0)
                            nx0, nx1 = _bf16x2_to_f32x2(m1_pk[v, 0])
                            vt0, vt1 = _bf16x2_to_f32x2(u0)
                            p0 = _f32x2_to_bf16x2(nx0 * ir2 * vt0, nx1 * ir2 * vt1)
                            nx2, nx3 = _bf16x2_to_f32x2(m1_pk[v, 1])
                            vt2, vt3 = _bf16x2_to_f32x2(u1)
                            p1 = _f32x2_to_bf16x2(nx2 * ir2 * vt2, nx3 * ir2 * vt3)
                            nx4, nx5 = _bf16x2_to_f32x2(m1_pk[v, 2])
                            vt4, vt5 = _bf16x2_to_f32x2(u2)
                            p2 = _f32x2_to_bf16x2(nx4 * ir2 * vt4, nx5 * ir2 * vt5)
                            nx6, nx7 = _bf16x2_to_f32x2(m1_pk[v, 3])
                            vt6, vt7 = _bf16x2_to_f32x2(u3)
                            p3 = _f32x2_to_bf16x2(nx6 * ir2 * vt6, nx7 * ir2 * vt7)
                            _st_global_v4_u32(out2.iterator + out2.layout((m, col0)), p0, p1, p2, p3)

                if const_expr(self.has_ln1):
                    l_sum = l_sum + _shfl_xor_f32(l_sum, 16)
                    l_sum = l_sum + _shfl_xor_f32(l_sum, 8)
                    l_sum = l_sum + _shfl_xor_f32(l_sum, 4)
                    l_sum = l_sum + _shfl_xor_f32(l_sum, 2)
                    l_sum = l_sum + _shfl_xor_f32(l_sum, 1)
                    l_sq = l_sq + _shfl_xor_f32(l_sq, 16)
                    l_sq = l_sq + _shfl_xor_f32(l_sq, 8)
                    l_sq = l_sq + _shfl_xor_f32(l_sq, 4)
                    l_sq = l_sq + _shfl_xor_f32(l_sq, 2)
                    l_sq = l_sq + _shfl_xor_f32(l_sq, 1)
                    if lane_idx == 0:
                        smem_ln1[warp_idx] = l_sum
                        smem_ln1[cutlass.Int32(16) + warp_idx] = l_sq
                    cute.arch.barrier()
                    tot_s = cutlass.Float32(0.0)
                    tot_q = cutlass.Float32(0.0)
                    for w in cutlass.range_constexpr(self.num_warps):
                        tot_s = tot_s + smem_ln1[w]
                        tot_q = tot_q + smem_ln1[16 + w]
                    mu = tot_s * inv_dim
                    var = _fmax_zero_f32(tot_q * inv_dim - mu * mu)
                    inv_std = _rsqrt_approx_f32(var + cutlass.Float32(self.ln1_eps))

                    # Re-read L1-hot out1 vectors back-to-back into m1_pk (keeps register count <= 56).
                    for v in cutlass.range_constexpr(self.stage_b_vecs):
                        vec_idx = tidx + v * self.threads
                        if vec_idx < self.n_vecs:
                            col0 = vec_idx * cutlass.Int32(8)
                            c0, c1, c2, c3 = _ld_global_v4_u32(out1.iterator + out1.layout((m, col0)))
                            m1_pk[v, 0] = c0
                            m1_pk[v, 1] = c1
                            m1_pk[v, 2] = c2
                            m1_pk[v, 3] = c3
                    for v in cutlass.range_constexpr(self.stage_b_vecs):
                        vec_idx = tidx + v * self.threads
                        if vec_idx < self.n_vecs:
                            col0 = vec_idx * cutlass.Int32(8)
                            lw0, lw1, lw2, lw3 = _ld_global_v4_u32(ln1_weight.iterator + col0)
                            lb0 = cutlass.Int32(0)
                            lb1 = cutlass.Int32(0)
                            lb2 = cutlass.Int32(0)
                            lb3 = cutlass.Int32(0)
                            if const_expr(self.ln1_has_bias):
                                lb0, lb1, lb2, lb3 = _ld_global_v4_u32(ln1_bias.iterator + col0)

                            v0, v1 = _bf16x2_to_f32x2(m1_pk[v, 0])
                            g0, g1 = _bf16x2_to_f32x2(lw0)
                            y0 = (v0 - mu) * inv_std * g0
                            y1 = (v1 - mu) * inv_std * g1
                            if const_expr(self.ln1_has_bias):
                                k0, k1 = _bf16x2_to_f32x2(lb0)
                                y0 = y0 + k0
                                y1 = y1 + k1
                            q0 = _f32x2_to_bf16x2(y0, y1)

                            v2, v3 = _bf16x2_to_f32x2(m1_pk[v, 1])
                            g2, g3 = _bf16x2_to_f32x2(lw1)
                            y2 = (v2 - mu) * inv_std * g2
                            y3 = (v3 - mu) * inv_std * g3
                            if const_expr(self.ln1_has_bias):
                                k2, k3 = _bf16x2_to_f32x2(lb1)
                                y2 = y2 + k2
                                y3 = y3 + k3
                            q1 = _f32x2_to_bf16x2(y2, y3)

                            v4, v5 = _bf16x2_to_f32x2(m1_pk[v, 2])
                            g4, g5 = _bf16x2_to_f32x2(lw2)
                            y4 = (v4 - mu) * inv_std * g4
                            y5 = (v5 - mu) * inv_std * g5
                            if const_expr(self.ln1_has_bias):
                                k4, k5 = _bf16x2_to_f32x2(lb2)
                                y4 = y4 + k4
                                y5 = y5 + k5
                            q2 = _f32x2_to_bf16x2(y4, y5)

                            v6, v7 = _bf16x2_to_f32x2(m1_pk[v, 3])
                            g6, g7 = _bf16x2_to_f32x2(lw3)
                            y6 = (v6 - mu) * inv_std * g6
                            y7 = (v7 - mu) * inv_std * g7
                            if const_expr(self.ln1_has_bias):
                                k6, k7 = _bf16x2_to_f32x2(lb3)
                                y6 = y6 + k6
                                y7 = y7 + k7
                            q3 = _f32x2_to_bf16x2(y6, y7)

                            _st_global_v4_u32(ln1_out.iterator + ln1_out.layout((m, col0)), q0, q1, q2, q3)
                    cute.arch.barrier()


@functools.cache
def _compile_wide_res(
    device_index: int,
    dim: int,
    k: int,
    tactic: WarpSplitKTactic,
    use_pdl: bool,
    has_extra: bool,
    has_read2: bool,
    has_ln1: bool,
    ln1_has_bias: bool,
    max_forget: float,
    eps1: float,
    eps2: float,
    ln1_eps: float,
):
    with _torch.cuda.device(device_index):
        bf16 = _torch.bfloat16
        f32 = _torch.float32
        i32 = _torch.int32
        return cute_ext.compile(
            CpAsyncWarpSplitKWideResKernel(
                tactic,
                use_pdl,
                dim=dim,
                has_extra=has_extra,
                has_read2=has_read2,
                has_ln1=has_ln1,
                ln1_has_bias=ln1_has_bias,
                max_forget=max_forget,
                eps1=eps1,
                eps2=eps2,
                ln1_eps=ln1_eps,
            ),
            _from_dlpack(_torch.empty((dim, k), device="cuda", dtype=bf16), dynamic_m=False),
            _from_dlpack(_torch.empty((8, k), device="cuda", dtype=bf16), dynamic_m=True),
            _from_dlpack(_torch.empty((8, 3 * dim), device="cuda", dtype=bf16), dynamic_m=True),
            _from_dlpack(_torch.empty((8, 3 * dim), device="cuda", dtype=bf16), dynamic_m=True),
            _from_dlpack(_torch.empty((8, dim), device="cuda", dtype=bf16), dynamic_m=True),
            _from_dlpack(_torch.empty((3,), device="cuda", dtype=bf16), dynamic_m=False),
            _from_dlpack(_torch.empty((3,), device="cuda", dtype=bf16), dynamic_m=False),
            _from_dlpack(_torch.empty((3,), device="cuda", dtype=bf16), dynamic_m=False),
            _from_dlpack(_torch.empty((dim,), device="cuda", dtype=bf16), dynamic_m=False),
            _from_dlpack(_torch.empty((8, dim), device="cuda", dtype=bf16), dynamic_m=True),
            _from_dlpack(_torch.empty((3,), device="cuda", dtype=bf16), dynamic_m=False),
            _from_dlpack(_torch.empty((dim,), device="cuda", dtype=bf16), dynamic_m=False),
            _from_dlpack(_torch.empty((8, dim), device="cuda", dtype=bf16), dynamic_m=True),
            _from_dlpack(_torch.empty((dim,), device="cuda", dtype=bf16), dynamic_m=False),
            _from_dlpack(_torch.empty((dim,), device="cuda", dtype=bf16), dynamic_m=False),
            _from_dlpack(_torch.empty((8, dim), device="cuda", dtype=bf16), dynamic_m=True),
            _from_dlpack(_torch.empty((8, dim), device="cuda", dtype=bf16), dynamic_m=True),
            _from_dlpack(_torch.empty((8, dim), device="cuda", dtype=bf16), dynamic_m=True),
            _from_dlpack(_torch.empty((EPILOGUE_WORK_FLOATS,), device="cuda", dtype=f32), dynamic_m=False),
            _from_dlpack(_torch.empty((EPILOGUE_WORK_FLOATS,), device="cuda", dtype=i32), dynamic_m=False),
            _cuda.CUstream(_torch.cuda.current_stream().cuda_stream),
        )


def can_use_fused_wide_res_gemm(m: int, dim: int, k: int) -> bool:
    if not (1 <= m <= 8) or dim <= 0 or k <= 0 or dim % 8 != 0:
        return False
    try:
        tactic = select_sm103_tactic(m, dim, k, extra_smem=_WIDE_RES_EXTRA_SMEM)
        return tactic.token_tile == 8
    except Exception:
        return False


def warmup_bf16_gemm_wide_res(
    m: int,
    dim: int,
    k: int,
    *,
    device_index: int,
    has_extra: bool = False,
    has_read2: bool = False,
    has_ln1: bool = False,
    ln1_has_bias: bool = False,
    max_forget: float = 0.1,
    eps1: float = 1e-5,
    eps2: float = 1e-5,
    ln1_eps: float = 1e-6,
    pdl: bool = True,
    tactic: WarpSplitKTactic | None = None,
) -> None:
    """Pre-compile the fused WideResidualStep kernel outside CUDA graph capture."""
    chosen = (
        select_sm103_tactic(m, dim, k, device_index=device_index, extra_smem=_WIDE_RES_EXTRA_SMEM)
        if tactic is None
        else tactic
    )
    _compile_wide_res(
        device_index,
        dim,
        k,
        chosen,
        pdl,
        has_extra,
        has_read2,
        has_ln1,
        ln1_has_bias,
        float(max_forget),
        float(eps1),
        float(eps2),
        float(ln1_eps),
    )


def run_bf16_gemm_wide_res_into(
    x: _torch.Tensor,
    weight: _torch.Tensor,
    streams_in: _torch.Tensor,
    streams_out: _torch.Tensor,
    write_logit: _torch.Tensor,
    ret_logit: _torch.Tensor,
    read_logit1: _torch.Tensor,
    weight1: _torch.Tensor,
    out1: _torch.Tensor,
    mix1_buf: _torch.Tensor,
    work_f32: _torch.Tensor,
    *,
    extra_update: _torch.Tensor | None = None,
    read_logit2: _torch.Tensor | None = None,
    weight2: _torch.Tensor | None = None,
    out2: _torch.Tensor | None = None,
    mix2_buf: _torch.Tensor | None = None,
    ln1_weight: _torch.Tensor | None = None,
    ln1_bias: _torch.Tensor | None = None,
    ln1_out: _torch.Tensor | None = None,
    max_forget: float = 0.1,
    eps1: float = 1e-5,
    eps2: float = 1e-5,
    ln1_eps: float = 1e-6,
    pdl: bool = True,
    tactic: WarpSplitKTactic | None = None,
) -> None:
    """Execute BF16 ``x @ weight.T`` + 3-stream ``WideResidualStep`` in one SM103 CuTe-DSL launch."""
    m, k = int(x.shape[0]), int(x.shape[1])
    dim = int(weight.shape[0])
    if weight.shape != (dim, k):
        raise ValueError(f"incompatible shapes: x={tuple(x.shape)}, weight={tuple(weight.shape)}")
    if streams_in.shape != (m, 3 * dim) or streams_out.shape != (m, 3 * dim):
        raise ValueError(
            f"expected streams [M, 3*dim]={(m, 3 * dim)}, got in={tuple(streams_in.shape)} out={tuple(streams_out.shape)}"
        )
    if work_f32.numel() < EPILOGUE_WORK_FLOATS or work_f32.dtype != _torch.float32:
        raise ValueError(
            f"work_f32 must be float32 with at least {EPILOGUE_WORK_FLOATS} elements, "
            f"got dtype={work_f32.dtype} numel={work_f32.numel()}"
        )
    device_index = x.device.index
    assert device_index is not None
    chosen = (
        select_sm103_tactic(m, dim, k, device_index=device_index, extra_smem=_WIDE_RES_EXTRA_SMEM)
        if tactic is None
        else tactic
    )

    has_extra = extra_update is not None
    has_read2 = read_logit2 is not None and weight2 is not None and out2 is not None
    has_ln1 = ln1_weight is not None and ln1_out is not None
    ln1_has_bias = has_ln1 and ln1_bias is not None

    with _torch.cuda.device(x.device):
        compiled = _compile_wide_res(
            device_index,
            dim,
            k,
            chosen,
            pdl,
            has_extra,
            has_read2,
            has_ln1,
            ln1_has_bias,
            float(max_forget),
            float(eps1),
            float(eps2),
            float(ln1_eps),
        )
        compiled(
            _from_dlpack(weight),
            _from_dlpack(x, dynamic_m=True),
            _from_dlpack(streams_in, dynamic_m=True),
            _from_dlpack(streams_out, dynamic_m=True),
            _from_dlpack(extra_update if has_extra else out1, dynamic_m=True),
            _from_dlpack(write_logit),
            _from_dlpack(ret_logit),
            _from_dlpack(read_logit1),
            _from_dlpack(weight1),
            _from_dlpack(out1, dynamic_m=True),
            _from_dlpack(read_logit2 if has_read2 else read_logit1),
            _from_dlpack(weight2 if has_read2 else weight1),
            _from_dlpack(out2 if has_read2 else out1, dynamic_m=True),
            _from_dlpack(ln1_weight if has_ln1 else weight1),
            _from_dlpack(ln1_bias if ln1_has_bias else weight1),
            _from_dlpack(ln1_out if has_ln1 else out1, dynamic_m=True),
            _from_dlpack(mix1_buf, dynamic_m=True),
            _from_dlpack(mix2_buf if (has_read2 and mix2_buf is not None) else mix1_buf, dynamic_m=True),
            _from_dlpack(work_f32),
            _from_dlpack(work_f32.view(_torch.int32)),
            _cuda.CUstream(_torch.cuda.current_stream(x.device).cuda_stream),
        )
