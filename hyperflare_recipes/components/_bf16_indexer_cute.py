# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native SM120 CuTeDSL all-BF16 DSA sparse indexer kernels (exact 32-bit IEEE FP32).

Replaces the register-spilling Triton bitonic-sort partition scanners with native SM120
``bf16_mma_m16n8k16_f32`` fused kernels featuring:
  - Full IEEE-754 FP32 scoring & exact 32-bit FP32 top-k selection (equal FP32 precision
    to Triton/PyTorch, zero BF16 score truncation, zero fastmath),
  - 2-stage ``cp.async.cg`` double-buffered, XOR-swizzled (zero bank-conflict) BF16 K loads,
  - Exact 32-bit IEEE-754 FP32 in-SMEM MSD radix trimming with lock-free warp-ballot
    order-preserving compaction (maintaining strictly ascending token/block IDs),
  - Contiguous balanced partitioning so every partition's output IDs are strictly monotonic
    across partitions, enabling exact deterministic smallest-ID tie-breaking through
    ``b12x``'s native ``run_row_topk(..., stable_ties=True)``,
  - Strict separation of unused padding sentinel (``0xFFFFFFFF`` -> u32 ``0x00000000``),
    real ``-inf`` (``0x007FFFFF``), finite FP32 (``0x00800000..0xFF7FFFFF``), and mandatory
    newest block priority (``+inf`` -> ``0xFF800000``),
  - Exact mixed-request page-table fallback inside ``Q_TILE=4`` / ``Q_TILE=2`` groups,
  - Full ``ignition`` preparation contract (``custom_plan`` + ``CompileJob.DEVICE_ORDINAL``
    + ``@torch.library.custom_op`` with ``register_fake`` and unbacked ``SymInt`` handles)
    plus ``kernel_resolution_guard``-aware standalone fallback for direct unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs, compile_only_launches, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.gating import has_cutlass_dsl
from b12x._lib.intrinsics.atomics import (
    ld_shared_f32,
    ld_shared_i32,
    ld_shared_u32,
    red_add_shared_i32,
    st_shared_f32,
    st_shared_i32,
)
from b12x._lib.intrinsics.math import fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_cs_v4_u32,
    ld_global_nc_f32,
    ld_global_nc_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.program_cache import program_cache, register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.attention.dsa_indexer.tiled_topk import _convert_to_uint32, run_row_topk
from b12x.preparation import MemoryRequirements, PreparedCall, custom_plan
from b12x.preparation.types import plan_from_handle, require_prepared

from ignition.preparation.tuning import RecordedPreparationSession, declare

from .native_operator import is_sm120, native_contract
from ._cuda_device import cuda_device_context, same_operand_device

_PAD_SENTINEL_BITS = 0xFFFFFFFF  # -qNaN -> u32 key 0x00000000, coarse bin 7 (< -inf bin 15)
_NEG_INF_BITS = 0xFF800000       # -inf  -> u32 key 0x007FFFFF, coarse bin 15
_POS_MAX_BITS = 0x7F7FFFFF       # +FLT_MAX -> u32 key 0xFF7FFFFF
_POS_INF_BITS = 0x7F800000       # +inf  -> u32 key 0xFF800000 (reserved for mandatory newest block)
_FLAT_BLK_ELEM_LIMIT = 4_194_304  # 16 MiB cap for direct flat block-score buffer (Decode L20)
_STANDALONE_LOCK = threading.RLock()
_STANDALONE_CACHE: dict[tuple[Any, ...], Any] = {}
register_program_cache(_STANDALONE_CACHE, lock=_STANDALONE_LOCK)


def supports_sm120_bf16_cute_indexer(device: torch.device | str) -> bool:
    """Return True when SM120 CuTeDSL BF16 indexer kernels can execute on ``device``."""
    if not torch.cuda.is_available():
        return False
    dev = torch.device(device)
    if dev.type != "cuda":
        return False
    if dev.index is not None and not (0 <= dev.index < torch.cuda.device_count()):
        return False
    return has_cutlass_dsl() and is_sm120(dev)


# =============================================================================
# Low-level PTX Intrinsics (all memory & warp-convergent ops have side effects)
# =============================================================================


@dsl_user_op
def _cp_async_cg_16_pred(
    smem_addr: Int32, gmem_addr: Int64, pred: Int32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(pred).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .pred p;
            setp.ne.s32 p, $2, 0;
            @p cp.async.cg.shared.global [$0], [$1], 16;
            @!p st.shared.v4.u32 [$0], {0, 0, 0, 0};
        }""",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_commit(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "cp.async.commit_group;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_wait_1(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "cp.async.wait_group 1;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_wait_0(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "cp.async.wait_group 0;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bf16_u16_to_f32(u16_in_u32: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(u16_in_u32).ir_value(loc=loc, ip=ip)],
            "{ .reg .u32 bits; shl.b32 bits, $1, 16; mov.b32 $0, bits; }",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_u16_as_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .u16 v; ld.global.nc.u16 v, [$1]; cvt.u32.u16 $0, v; }",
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
def _st_global_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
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
def _ballot_sync_i32(pred: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(pred).ir_value(loc=loc, ip=ip)],
            """{
                .reg .pred p;
                setp.ne.s32 p, $1, 0;
                vote.sync.ballot.b32 $0, p, 0xffffffff;
            }""",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _popc_u32(val: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _lane_mask_lt(*, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [],
            "mov.u32 $0, %lanemask_lt;",
            "=r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _relu_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    """Exact NaN-propagating FP32 ReLU matching ``torch.relu`` via SM120 ``max.NaN.f32``."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "max.NaN.f32 $0, $1, 0f00000000;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _sanitize_tok_score(val: Float32, neg_inf: Float32) -> Float32:
    """Canonicalize -0.0 -> +0.0 and map NaN -> -inf so qNaN never poisons radix cuts."""
    clean = val if (val == val) else neg_inf
    return Float32(0.0) if clean == Float32(0.0) else clean


@cute.jit
def _sanitize_blk_score(val: Float32, neg_inf: Float32, pos_max: Float32) -> Float32:
    """Clamp non-newest block scores to [-inf, +FLT_MAX] so newest (+inf) is strictly highest."""
    clean = val if (val == val) else neg_inf
    clean = Float32(0.0) if clean == Float32(0.0) else clean
    return pos_max if clean > pos_max else clean


@cute.jit
def _load_weight_f32(
    w_base: Int64,
    row: Int64,
    head: Int32,
    w_s0: Int64,
    w_s1: Int64,
    w_is_f32: cutlass.Constexpr[bool],
) -> Float32:
    if cutlass.const_expr(w_is_f32):
        return ld_global_nc_f32(w_base + (row * w_s0 + Int64(head) * w_s1) * Int64(4))
    return _bf16_u16_to_f32(
        _ld_global_nc_u16_as_u32(w_base + (row * w_s0 + Int64(head) * w_s1) * Int64(2))
    )


@cute.jit
def _cta_exclusive_prefix_sum_bit(
    bit: Int32,
    tx: Int32,
    num_warps: cutlass.Constexpr[int],
    scratch_addr: Int32,
) -> tuple[Int32, Int32]:
    """Return ``(exclusive_rank, total_count)`` of a 0/1 predicate across the CTA.

    Uses 132 bytes at ``scratch_addr``. Callers ping-pong disjoint 256-byte halves of
    ``hist_addr`` across consecutive calls so 2 full CTA barriers separate every reuse.
    """
    warp = tx >> Int32(5)
    lane = tx & Int32(31)
    mask = _ballot_sync_i32(bit)
    lane_rank = _popc_u32(mask & _lane_mask_lt())
    warp_cnt = _popc_u32(mask)
    if lane == Int32(0):
        st_shared_i32(scratch_addr + warp * Int32(4), warp_cnt)
    cute.arch.sync_threads()
    if tx < Int32(32):
        w_val = ld_shared_i32(scratch_addr + tx * Int32(4)) if tx < Int32(num_warps) else Int32(0)
        inc = w_val
        for dist in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_up(inc, 1 << dist)
            if tx >= Int32(1 << dist):
                inc += other
        st_shared_i32(scratch_addr + tx * Int32(4), inc - w_val)
        if tx == Int32(31):
            st_shared_i32(scratch_addr + Int32(128), inc)
    cute.arch.sync_threads()
    warp_off = ld_shared_i32(scratch_addr + warp * Int32(4))
    total = ld_shared_i32(scratch_addr + Int32(128))
    return warp_off + lane_rank, total


@cute.jit
def _radix_select_exact_f32_stable_smem(
    buf_v_addr: Int32,
    buf_i_addr: Int32,
    n_total: Int32,
    topk: cutlass.Constexpr[int],
    cap: cutlass.Constexpr[int],
    threads: cutlass.Constexpr[int],
    tx: Int32,
    hist_addr: Int32,
    scalars_addr: Int32,
) -> Uint32:
    """Exact 32-bit IEEE FP32 radix select preserving strictly ascending SMEM order.

    Precondition: ``n_total > topk`` and ``buf_i[0:n_total]`` is strictly ascending.
    Selects all items with ``key > prefix`` plus the first ``remaining`` items (smallest
    IDs) with ``key == prefix``, compacting them in-place to ``buf[0:topk]`` in strictly
    ascending ID order with zero SMEM atomic contention and ping-ponged scan scratch.
    """
    slots: cutlass.Constexpr[int] = (cap + threads - 1) // threads
    num_warps: cutlass.Constexpr[int] = threads // 32

    keys_r = cute.make_rmem_tensor((slots,), Uint32)
    for s in cutlass.range_constexpr(slots):
        idx = tx + Int32(s * threads)
        if idx < n_total:
            v = ld_shared_f32(buf_v_addr + idx * Int32(4))
            vc = Float32(0.0) if v == Float32(0.0) else v
            keys_r[s] = _convert_to_uint32(vc)
        else:
            keys_r[s] = Uint32(0)

    piv_addr = scalars_addr
    rem_addr = scalars_addr + Int32(4)

    prefix = Uint32(0)
    prefix_mask = Uint32(0)
    remaining = Int32(topk)

    # 4 exact 8-bit MSD radix rounds over the full 32-bit ordered IEEE float key.
    for rnd in cutlass.range_constexpr(4):
        shift: cutlass.Constexpr[int] = 24 - rnd * 8
        if tx < Int32(256):
            st_shared_i32(hist_addr + tx * Int32(4), Int32(0))
        cute.arch.sync_threads()
        for s in cutlass.range_constexpr(slots):
            idx = tx + Int32(s * threads)
            if idx < n_total:
                k = Uint32(keys_r[s])
                if (k & prefix_mask) == prefix:
                    d = (k >> Uint32(shift)) & Uint32(255)
                    red_add_shared_i32(hist_addr + Int32(d) * Int32(4), Int32(1))
        cute.arch.sync_threads()
        if tx < Int32(32):
            base = hist_addr + tx * Int32(32)
            c0, c1, c2, c3 = ld_shared_v4_u32(base)
            c4, c5, c6, c7 = ld_shared_v4_u32(base + Int32(16))
            s7 = Int32(c7)
            s6 = s7 + Int32(c6)
            s5 = s6 + Int32(c5)
            s4 = s5 + Int32(c4)
            s3 = s4 + Int32(c3)
            s2 = s3 + Int32(c2)
            s1 = s2 + Int32(c1)
            s0 = s1 + Int32(c0)
            above = s0
            for dist in cutlass.range_constexpr(5):
                other = cute.arch.shuffle_sync_down(above, 1 << dist)
                if tx + Int32(1 << dist) < Int32(32):
                    above += other
            above -= s0
            suf = [
                s0 + above,
                s1 + above,
                s2 + above,
                s3 + above,
                s4 + above,
                s5 + above,
                s6 + above,
                s7 + above,
                above,
            ]
            for d in cutlass.range_constexpr(8):
                if (suf[d] >= remaining) & (suf[d + 1] < remaining):
                    st_shared_i32(piv_addr, tx * Int32(8) + Int32(d))
                    st_shared_i32(rem_addr, remaining - suf[d + 1])
        cute.arch.sync_threads()
        pivot = ld_shared_i32(piv_addr)
        next_rem = ld_shared_i32(rem_addr)
        prefix = prefix | (Uint32(pivot) << Uint32(shift))
        prefix_mask = prefix_mask | (Uint32(255) << Uint32(shift))
        remaining = next_rem

    # Order-preserving compaction across chunks s = 0..slots-1.
    # Ping-pong hist_addr+0 / hist_addr+256 so 2 full CTA barriers separate every scratch reuse.
    eq_base = Int32(0)
    dst_base = Int32(0)
    dst_r = cute.make_rmem_tensor((slots,), Int32)
    for s in cutlass.range_constexpr(slots):
        idx = tx + Int32(s * threads)
        k = Uint32(keys_r[s])
        is_gt = Int32(1) if (idx < n_total and k > prefix) else Int32(0)
        is_eq = Int32(1) if (idx < n_total and k == prefix) else Int32(0)
        eq_off, eq_tot = _cta_exclusive_prefix_sum_bit(is_eq, tx, num_warps, hist_addr)
        keep_bit = (
            Int32(1)
            if (is_gt != Int32(0) or (is_eq != Int32(0) and (eq_base + eq_off) < remaining))
            else Int32(0)
        )
        k_off, k_tot = _cta_exclusive_prefix_sum_bit(
            keep_bit, tx, num_warps, hist_addr + Int32(256)
        )
        dst_r[s] = (dst_base + k_off) if keep_bit != Int32(0) else Int32(-1)
        eq_base += eq_tot
        dst_base += k_tot

    # Load kept (v, i) from SMEM AFTER dst_r (when keys_r is dead) to keep peak regs <= 64.
    vals_r = cute.make_rmem_tensor((slots,), Float32)
    ids_r = cute.make_rmem_tensor((slots,), Int32)
    for s in cutlass.range_constexpr(slots):
        if Int32(dst_r[s]) >= Int32(0):
            idx = tx + Int32(s * threads)
            v = ld_shared_f32(buf_v_addr + idx * Int32(4))
            vals_r[s] = Float32(0.0) if v == Float32(0.0) else v
            ids_r[s] = ld_shared_i32(buf_i_addr + idx * Int32(4))
    cute.arch.sync_threads()
    for s in cutlass.range_constexpr(slots):
        dst = Int32(dst_r[s])
        if dst >= Int32(0) and dst < Int32(topk):
            st_shared_f32(buf_v_addr + dst * Int32(4), Float32(vals_r[s]))
            st_shared_i32(buf_i_addr + dst * Int32(4), Int32(ids_r[s]))
    cute.arch.sync_threads()
    return prefix


# =============================================================================
# Kernel 1: Q_TILE=4 Fused BF16 Indexer (Decode L2/8/14, Decode L20, Prefill L2/8/14)
# =============================================================================


class BF16Q4FusedScanKernel:
    """1024-thread SM120 CuTeDSL Q_TILE=4 BF16 indexer with 2-stage cp.async & exact radix trim."""

    def __init__(
        self,
        *,
        num_parts: int,
        page_size: int,
        w_is_f32: bool,
        short_ctx_bypass: bool,
        write_flat_blocks: bool,
    ):
        self.num_parts = int(num_parts)
        self.page_size = int(page_size)
        self.w_is_f32 = bool(w_is_f32)
        self.short_ctx_bypass = bool(short_ctx_bypass)
        self.write_flat_blocks = bool(write_flat_blocks)
        # SMEM layout (68,736 B = 67.1 KiB <= 99 KiB SM120 limit):
        #   K_smem[2]: 32,768 B (offset 0)
        #   sc_smem:    2,048 B (offset 32,768)
        #   buf_v[4]:  16,384 B (offset 34,816)
        #   buf_i[4]:  16,384 B (offset 51,200)
        #   hist:       1,024 B (offset 67,584)
        #   scalars:      128 B (offset 68,608)
        self.smem_bytes = 68736

    @cute.jit
    def __call__(
        self,
        q_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        cache_ptr: cute.Pointer,
        pages_ptr: cute.Pointer,
        lengths_ptr: cute.Pointer,
        pv_ptr: cute.Pointer,
        pi_ptr: cute.Pointer,
        blk_sc_ptr: cute.Pointer,
        blk_len_ptr: cute.Pointer,
        q_s0: Int64,
        q_s1: Int64,
        w_s0: Int64,
        w_s1: Int64,
        cache_page_stride: Int64,
        num_pages: Int64,
        pt_s0: Int64,
        pt_s1: Int64,
        pt_width: Int64,
        pv_s0: Int64,
        pv_s1: Int64,
        blk_s0: Int64,
        num_groups: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q_ptr,
            w_ptr,
            cache_ptr,
            pages_ptr,
            lengths_ptr,
            pv_ptr,
            pi_ptr,
            blk_sc_ptr,
            blk_len_ptr,
            q_s0,
            q_s1,
            w_s0,
            w_s1,
            cache_page_stride,
            num_pages,
            pt_s0,
            pt_s1,
            pt_width,
            pv_s0,
            pv_s1,
            blk_s0,
        ).launch(
            grid=(num_groups, Int32(self.num_parts), 1),
            block=(1024, 1, 1),
            smem=self.smem_bytes,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        cache_ptr: cute.Pointer,
        pages_ptr: cute.Pointer,
        lengths_ptr: cute.Pointer,
        pv_ptr: cute.Pointer,
        pi_ptr: cute.Pointer,
        blk_sc_ptr: cute.Pointer,
        blk_len_ptr: cute.Pointer,
        q_s0: Int64,
        q_s1: Int64,
        w_s0: Int64,
        w_s1: Int64,
        cache_page_stride: Int64,
        num_pages: Int64,
        pt_s0: Int64,
        pt_s1: Int64,
        pt_width: Int64,
        pv_s0: Int64,
        pv_s1: Int64,
        blk_s0: Int64,
    ):
        smem = cutlass.memory.SmemAllocator()
        smem_buf = smem.allocate_tensor(
            cutlass.Uint32, cute.make_layout((self.smem_bytes // 4,)), 16
        )
        smem_base = shared_ptr_to_u32(smem_buf.iterator)

        k_smem0 = smem_base
        sc_smem = smem_base + Int32(32768)
        buf_v_base = smem_base + Int32(34816)
        buf_i_base = smem_base + Int32(51200)
        hist_addr = smem_base + Int32(67584)
        scalars_addr = smem_base + Int32(68608)
        cnt_addr = scalars_addr + Int32(16)

        tx_raw, _, _ = cute.arch.thread_idx()
        grp_raw, part_raw, _ = cute.arch.block_idx()
        tx = Int32(tx_raw)
        grp = Int64(grp_raw)
        part_id = Int64(part_raw)
        r0 = grp * Int64(4)

        pad_sent = u32_as_f32(Uint32(_PAD_SENTINEL_BITS))
        neg_inf = u32_as_f32(Uint32(_NEG_INF_BITS))
        pos_max = u32_as_f32(Uint32(_POS_MAX_BITS))
        pos_inf = u32_as_f32(Uint32(_POS_INF_BITS))

        cap = pt_width * Int64(self.page_size)
        len_addr = Int64(lengths_ptr.toint())
        len0 = Int64(_ld_global_nc_i32(len_addr + r0 * Int64(4)))
        len1 = Int64(_ld_global_nc_i32(len_addr + (r0 + Int64(1)) * Int64(4)))
        len2 = Int64(_ld_global_nc_i32(len_addr + (r0 + Int64(2)) * Int64(4)))
        len3 = Int64(_ld_global_nc_i32(len_addr + (r0 + Int64(3)) * Int64(4)))
        if len0 < Int64(0):
            len0 = Int64(0)
        if len0 > cap:
            len0 = cap
        if len1 < Int64(0):
            len1 = Int64(0)
        if len1 > cap:
            len1 = cap
        if len2 < Int64(0):
            len2 = Int64(0)
        if len2 > cap:
            len2 = cap
        if len3 < Int64(0):
            len3 = Int64(0)
        if len3 > cap:
            len3 = cap

        if cutlass.const_expr(self.write_flat_blocks):
            if part_id == Int64(0) and tx < Int32(4):
                li_w = len0
                if tx == Int32(1):
                    li_w = len1
                elif tx == Int32(2):
                    li_w = len2
                elif tx == Int32(3):
                    li_w = len3
                # Length 0 when <= 16384 so run_row_topk skips 2048-block select and expand uses identity!
                nb_w = Int32((li_w + Int64(7)) // Int64(8)) if li_w > Int64(16384) else Int32(0)
                _st_global_i32(Int64(blk_len_ptr.toint()) + (r0 + Int64(tx)) * Int64(4), nb_w)

        max_len = len0
        if len1 > max_len:
            max_len = len1
        if len2 > max_len:
            max_len = len2
        if len3 > max_len:
            max_len = len3

        pv_base = Int64(pv_ptr.toint())
        pi_base = Int64(pi_ptr.toint())
        pages_base = Int64(pages_ptr.toint())
        blk_sc_base = Int64(blk_sc_ptr.toint())

        # Contiguous exact-balanced partition range [t_begin, t_end) of 64-token tiles.
        num_tiles = (max_len + Int64(63)) // Int64(64)
        q_div = num_tiles // Int64(self.num_parts)
        rem = num_tiles - q_div * Int64(self.num_parts)
        min_pr = part_id if part_id < rem else rem
        t_begin = part_id * q_div + min_pr
        t_end = t_begin + q_div + (Int64(1) if part_id < rem else Int64(0))

        # Set-exact Short-Context Bypass: when max_len <= 512, emit all valid token IDs on part 0.
        is_short_bypass = self.short_ctx_bypass and (max_len <= Int64(512))
        if is_short_bypass:
            if part_id == Int64(0):
                if tx < Int32(512):
                    l_page = Int64(tx) // Int64(self.page_size)
                    in_pt_s = l_page < pt_width
                    for qi in cutlass.range_constexpr(4):
                        ri = r0 + Int64(qi)
                        li = len0
                        if qi == 1:
                            li = len1
                        elif qi == 2:
                            li = len2
                        elif qi == 3:
                            li = len3
                        t_in = Int64(tx) < li
                        p_s = (
                            _ld_global_nc_i32(pages_base + (ri * pt_s0 + l_page * pt_s1) * Int64(4))
                            if (t_in and in_pt_s)
                            else Int32(-1)
                        )
                        v_ok = t_in and in_pt_s and (p_s >= Int32(0)) and (Int64(p_s) < num_pages)
                        off = (ri * pv_s0 + Int64(tx)) * Int64(4)
                        _st_global_f32(pv_base + off, Float32(0.0) if v_ok else pad_sent)
                        _st_global_i32(pi_base + off, tx if v_ok else Int32(-1))
            else:
                if tx < Int32(512):
                    for qi in cutlass.range_constexpr(4):
                        off = ((r0 + Int64(qi)) * pv_s0 + part_id * pv_s1 + Int64(tx)) * Int64(4)
                        _st_global_f32(pv_base + off, pad_sent)
                        _st_global_i32(pi_base + off, Int32(-1))
        elif t_begin >= t_end:
            if tx < Int32(512):
                for qi in cutlass.range_constexpr(4):
                    off = ((r0 + Int64(qi)) * pv_s0 + part_id * pv_s1 + Int64(tx)) * Int64(4)
                    _st_global_f32(pv_base + off, pad_sent)
                    _st_global_i32(pi_base + off, Int32(-1))
        else:
            warp = tx >> Int32(5)
            lane = tx & Int32(31)
            q_i = warp >> Int32(3)
            h_half = (warp >> Int32(2)) & Int32(1)
            n_tile = warp & Int32(3)
            gid = lane >> Int32(2)
            tig = lane & Int32(3)

            q_base = Int64(q_ptr.toint())
            h0 = h_half * Int32(16) + gid
            h1 = h0 + Int32(8)
            q_row_addr0 = q_base + ((r0 + Int64(q_i)) * q_s0 + Int64(h0) * q_s1) * Int64(2)
            q_row_addr1 = q_base + ((r0 + Int64(q_i)) * q_s0 + Int64(h1) * q_s1) * Int64(2)
            q_a0 = cute.make_rmem_tensor((8,), Uint32)
            q_a1 = cute.make_rmem_tensor((8,), Uint32)
            q_a2 = cute.make_rmem_tensor((8,), Uint32)
            q_a3 = cute.make_rmem_tensor((8,), Uint32)
            for ks in cutlass.range_constexpr(8):
                col0 = Int64(ks * 16) + Int64(tig * 2)
                col2 = col0 + Int64(8)
                q_a0[ks] = ld_global_nc_u32(q_row_addr0 + col0 * Int64(2))
                q_a1[ks] = ld_global_nc_u32(q_row_addr1 + col0 * Int64(2))
                q_a2[ks] = ld_global_nc_u32(q_row_addr0 + col2 * Int64(2))
                q_a3[ks] = ld_global_nc_u32(q_row_addr1 + col2 * Int64(2))

            w_base = Int64(w_ptr.toint())
            w_h0 = _load_weight_f32(w_base, r0 + Int64(q_i), h0, w_s0, w_s1, self.w_is_f32)
            w_h1 = _load_weight_f32(w_base, r0 + Int64(q_i), h1, w_s0, w_s1, self.w_is_f32)

            if tx < Int32(4):
                st_shared_i32(cnt_addr + tx * Int32(4), Int32(0))
            cut0 = Uint32(0)
            cut1 = Uint32(0)
            cut2 = Uint32(0)
            cut3 = Uint32(0)
            tr0 = Int32(0)
            tr1 = Int32(0)
            tr2 = Int32(0)
            tr3 = Int32(0)
            cute.arch.sync_threads()

            cache_base = Int64(cache_ptr.toint())
            k_load_row = tx >> Int32(4)
            k_load_vec = tx & Int32(15)
            k_swz_vec = k_load_vec ^ (k_load_row & Int32(7))
            k_store_off = k_load_row * Int32(256) + k_swz_vec * Int32(16)

            k_row0 = n_tile * Int32(16) + gid
            k_row1 = k_row0 + Int32(8)
            swz0 = k_row0 & Int32(7)
            swz1 = k_row1 & Int32(7)

            # Prologue: resolve pages for t_begin and issue stage-0 cp.async if shared.
            tile = t_begin
            stage = Int32(0)
            t0_start = tile * Int64(64)
            lp0 = t0_start // Int64(self.page_size)
            lt0 = t0_start - lp0 * Int64(self.page_size)
            in_pt0 = lp0 < pt_width
            cur_p0 = (
                _ld_global_nc_i32(pages_base + (r0 * pt_s0 + lp0 * pt_s1) * Int64(4))
                if (in_pt0 and t0_start < len0)
                else Int32(-1)
            )
            cur_p1 = (
                _ld_global_nc_i32(pages_base + ((r0 + Int64(1)) * pt_s0 + lp0 * pt_s1) * Int64(4))
                if (in_pt0 and t0_start < len1)
                else Int32(-1)
            )
            cur_p2 = (
                _ld_global_nc_i32(pages_base + ((r0 + Int64(2)) * pt_s0 + lp0 * pt_s1) * Int64(4))
                if (in_pt0 and t0_start < len2)
                else Int32(-1)
            )
            cur_p3 = (
                _ld_global_nc_i32(pages_base + ((r0 + Int64(3)) * pt_s0 + lp0 * pt_s1) * Int64(4))
                if (in_pt0 and t0_start < len3)
                else Int32(-1)
            )
            cur_ok0 = (cur_p0 >= Int32(0)) and (Int64(cur_p0) < num_pages)
            cur_ok1 = (cur_p1 >= Int32(0)) and (Int64(cur_p1) < num_pages)
            cur_ok2 = (cur_p2 >= Int32(0)) and (Int64(cur_p2) < num_pages)
            cur_ok3 = (cur_p3 >= Int32(0)) and (Int64(cur_p3) < num_pages)
            cur_ref_p = cur_p0 if cur_ok0 else (cur_p1 if cur_ok1 else (cur_p2 if cur_ok2 else cur_p3))
            cur_any_ok = cur_ok0 or cur_ok1 or cur_ok2 or cur_ok3
            cur_all_shared = (
                cur_any_ok
                and ((not cur_ok0) or (cur_p0 == cur_ref_p))
                and ((not cur_ok1) or (cur_p1 == cur_ref_p))
                and ((not cur_ok2) or (cur_p2 == cur_ref_p))
                and ((not cur_ok3) or (cur_p3 == cur_ref_p))
            )
            if cur_all_shared:
                vlen0 = Int64(0)
                if cur_ok0 and len0 > vlen0:
                    vlen0 = len0
                if cur_ok1 and len1 > vlen0:
                    vlen0 = len1
                if cur_ok2 and len2 > vlen0:
                    vlen0 = len2
                if cur_ok3 and len3 > vlen0:
                    vlen0 = len3
                k_val0 = Int32(1) if (t0_start + Int64(k_load_row) < vlen0) else Int32(0)
                g0 = (
                    cache_base
                    + (Int64(cur_ref_p) * cache_page_stride + (lt0 + Int64(k_load_row)) * Int64(128))
                    * Int64(2)
                    + Int64(k_load_vec * 16)
                )
                _cp_async_cg_16_pred(k_smem0 + k_store_off, g0, k_val0)
            _cp_async_commit()

            while tile < t_end:
                tile_start = tile * Int64(64)
                cur_lt = tile_start - (tile_start // Int64(self.page_size)) * Int64(self.page_size)
                next_tile = tile + Int64(1)
                next_stage = Int32(1) - stage
                np0 = Int32(-1)
                np1 = Int32(-1)
                np2 = Int32(-1)
                np3 = Int32(-1)
                nok0 = False
                nok1 = False
                nok2 = False
                nok3 = False
                n_all_shared = False
                if next_tile < t_end:
                    nt_start = next_tile * Int64(64)
                    nlp = nt_start // Int64(self.page_size)
                    nlt = nt_start - nlp * Int64(self.page_size)
                    nin_pt = nlp < pt_width
                    np0 = (
                        _ld_global_nc_i32(pages_base + (r0 * pt_s0 + nlp * pt_s1) * Int64(4))
                        if (nin_pt and nt_start < len0)
                        else Int32(-1)
                    )
                    np1 = (
                        _ld_global_nc_i32(
                            pages_base + ((r0 + Int64(1)) * pt_s0 + nlp * pt_s1) * Int64(4)
                        )
                        if (nin_pt and nt_start < len1)
                        else Int32(-1)
                    )
                    np2 = (
                        _ld_global_nc_i32(
                            pages_base + ((r0 + Int64(2)) * pt_s0 + nlp * pt_s1) * Int64(4)
                        )
                        if (nin_pt and nt_start < len2)
                        else Int32(-1)
                    )
                    np3 = (
                        _ld_global_nc_i32(
                            pages_base + ((r0 + Int64(3)) * pt_s0 + nlp * pt_s1) * Int64(4)
                        )
                        if (nin_pt and nt_start < len3)
                        else Int32(-1)
                    )
                    nok0 = (np0 >= Int32(0)) and (Int64(np0) < num_pages)
                    nok1 = (np1 >= Int32(0)) and (Int64(np1) < num_pages)
                    nok2 = (np2 >= Int32(0)) and (Int64(np2) < num_pages)
                    nok3 = (np3 >= Int32(0)) and (Int64(np3) < num_pages)
                    nref = np0 if nok0 else (np1 if nok1 else (np2 if nok2 else np3))
                    n_any_ok = nok0 or nok1 or nok2 or nok3
                    n_all_shared = (
                        n_any_ok
                        and ((not nok0) or (np0 == nref))
                        and ((not nok1) or (np1 == nref))
                        and ((not nok2) or (np2 == nref))
                        and ((not nok3) or (np3 == nref))
                    )
                    if n_all_shared:
                        nvlen = Int64(0)
                        if nok0 and len0 > nvlen:
                            nvlen = len0
                        if nok1 and len1 > nvlen:
                            nvlen = len1
                        if nok2 and len2 > nvlen:
                            nvlen = len2
                        if nok3 and len3 > nvlen:
                            nvlen = len3
                        nk_val = Int32(1) if (nt_start + Int64(k_load_row) < nvlen) else Int32(0)
                        ng = (
                            cache_base
                            + (
                                Int64(nref) * cache_page_stride
                                + (nlt + Int64(k_load_row)) * Int64(128)
                            )
                            * Int64(2)
                            + Int64(k_load_vec * 16)
                        )
                        _cp_async_cg_16_pred(
                            k_smem0 + next_stage * Int32(16384) + k_store_off, ng, nk_val
                        )
                    _cp_async_commit()
                    _cp_async_wait_1()
                else:
                    _cp_async_wait_0()
                cute.arch.sync_threads()

                cur_k_smem = k_smem0 + stage * Int32(16384)
                if cur_all_shared:
                    d0 = Float32(0.0)
                    d1 = Float32(0.0)
                    d2 = Float32(0.0)
                    d3 = Float32(0.0)
                    e0 = Float32(0.0)
                    e1 = Float32(0.0)
                    e2 = Float32(0.0)
                    e3 = Float32(0.0)
                    for ks in cutlass.range_constexpr(8):
                        ch0_0 = Int32(2 * ks) ^ swz0
                        ch1_0 = Int32(2 * ks + 1) ^ swz0
                        ch0_1 = Int32(2 * ks) ^ swz1
                        ch1_1 = Int32(2 * ks + 1) ^ swz1
                        in_ch = tig * Int32(4)
                        b00 = ld_shared_u32(
                            cur_k_smem + k_row0 * Int32(256) + ch0_0 * Int32(16) + in_ch
                        )
                        b01 = ld_shared_u32(
                            cur_k_smem + k_row0 * Int32(256) + ch1_0 * Int32(16) + in_ch
                        )
                        b10 = ld_shared_u32(
                            cur_k_smem + k_row1 * Int32(256) + ch0_1 * Int32(16) + in_ch
                        )
                        b11 = ld_shared_u32(
                            cur_k_smem + k_row1 * Int32(256) + ch1_1 * Int32(16) + in_ch
                        )
                        a0 = Uint32(q_a0[ks])
                        a1 = Uint32(q_a1[ks])
                        a2 = Uint32(q_a2[ks])
                        a3 = Uint32(q_a3[ks])
                        d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                            d0, d1, d2, d3, a0, a1, a2, a3, b00, b01
                        )
                        e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                            e0, e1, e2, e3, a0, a1, a2, a3, b10, b11
                        )

                    sk0 = _relu_f32(d0) * w_h0 + _relu_f32(d2) * w_h1
                    sk1 = _relu_f32(d1) * w_h0 + _relu_f32(d3) * w_h1
                    sk2 = _relu_f32(e0) * w_h0 + _relu_f32(e2) * w_h1
                    sk3 = _relu_f32(e1) * w_h0 + _relu_f32(e3) * w_h1
                    sk0 = sk0 + cute.arch.shuffle_sync_bfly(sk0, 16)
                    sk1 = sk1 + cute.arch.shuffle_sync_bfly(sk1, 16)
                    sk2 = sk2 + cute.arch.shuffle_sync_bfly(sk2, 16)
                    sk3 = sk3 + cute.arch.shuffle_sync_bfly(sk3, 16)
                    sk0 = sk0 + cute.arch.shuffle_sync_bfly(sk0, 8)
                    sk1 = sk1 + cute.arch.shuffle_sync_bfly(sk1, 8)
                    sk2 = sk2 + cute.arch.shuffle_sync_bfly(sk2, 8)
                    sk3 = sk3 + cute.arch.shuffle_sync_bfly(sk3, 8)
                    sk0 = sk0 + cute.arch.shuffle_sync_bfly(sk0, 4)
                    sk1 = sk1 + cute.arch.shuffle_sync_bfly(sk1, 4)
                    sk2 = sk2 + cute.arch.shuffle_sync_bfly(sk2, 4)
                    sk3 = sk3 + cute.arch.shuffle_sync_bfly(sk3, 4)
                    if gid == Int32(0):
                        base_sc = (
                            sc_smem
                            + (q_i * Int32(128) + h_half * Int32(64) + n_tile * Int32(16))
                            * Int32(4)
                        )
                        st_shared_f32(base_sc + (tig * Int32(2)) * Int32(4), sk0)
                        st_shared_f32(base_sc + (tig * Int32(2) + Int32(1)) * Int32(4), sk1)
                        st_shared_f32(base_sc + (Int32(8) + tig * Int32(2)) * Int32(4), sk2)
                        st_shared_f32(
                            base_sc + (Int32(8) + tig * Int32(2) + Int32(1)) * Int32(4), sk3
                        )
                    cute.arch.sync_threads()
                else:
                    # Mixed-request page-table fallback: score each active query on its own page
                    # using synchronous global loads into cur_k_smem (leaves next_stage cp.async intact).
                    for mq in cutlass.range_constexpr(4):
                        mp = cur_p0
                        mok = cur_ok0
                        mlen = len0
                        if mq == 1:
                            mp = cur_p1
                            mok = cur_ok1
                            mlen = len1
                        elif mq == 2:
                            mp = cur_p2
                            mok = cur_ok2
                            mlen = len2
                        elif mq == 3:
                            mp = cur_p3
                            mok = cur_ok3
                            mlen = len3
                        if mok:
                            if tile_start + Int64(k_load_row) < mlen:
                                mg = (
                                    cache_base
                                    + (
                                        Int64(mp) * cache_page_stride
                                        + (cur_lt + Int64(k_load_row)) * Int64(128)
                                    )
                                    * Int64(2)
                                    + Int64(k_load_vec * 16)
                                )
                                v0, v1, v2, v3 = ld_global_cs_v4_u32(mg)
                                st_shared_v4_u32(cur_k_smem + k_store_off, v0, v1, v2, v3)
                            else:
                                st_shared_v4_u32(
                                    cur_k_smem + k_store_off,
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                )
                            cute.arch.sync_threads()
                            if q_i == Int32(mq):
                                d0 = Float32(0.0)
                                d1 = Float32(0.0)
                                d2 = Float32(0.0)
                                d3 = Float32(0.0)
                                e0 = Float32(0.0)
                                e1 = Float32(0.0)
                                e2 = Float32(0.0)
                                e3 = Float32(0.0)
                                for ks in cutlass.range_constexpr(8):
                                    ch0_0 = Int32(2 * ks) ^ swz0
                                    ch1_0 = Int32(2 * ks + 1) ^ swz0
                                    ch0_1 = Int32(2 * ks) ^ swz1
                                    ch1_1 = Int32(2 * ks + 1) ^ swz1
                                    in_ch = tig * Int32(4)
                                    b00 = ld_shared_u32(
                                        cur_k_smem + k_row0 * Int32(256) + ch0_0 * Int32(16) + in_ch
                                    )
                                    b01 = ld_shared_u32(
                                        cur_k_smem + k_row0 * Int32(256) + ch1_0 * Int32(16) + in_ch
                                    )
                                    b10 = ld_shared_u32(
                                        cur_k_smem + k_row1 * Int32(256) + ch0_1 * Int32(16) + in_ch
                                    )
                                    b11 = ld_shared_u32(
                                        cur_k_smem + k_row1 * Int32(256) + ch1_1 * Int32(16) + in_ch
                                    )
                                    a0 = Uint32(q_a0[ks])
                                    a1 = Uint32(q_a1[ks])
                                    a2 = Uint32(q_a2[ks])
                                    a3 = Uint32(q_a3[ks])
                                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                        d0, d1, d2, d3, a0, a1, a2, a3, b00, b01
                                    )
                                    e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                                        e0, e1, e2, e3, a0, a1, a2, a3, b10, b11
                                    )
                                sk0 = _relu_f32(d0) * w_h0 + _relu_f32(d2) * w_h1
                                sk1 = _relu_f32(d1) * w_h0 + _relu_f32(d3) * w_h1
                                sk2 = _relu_f32(e0) * w_h0 + _relu_f32(e2) * w_h1
                                sk3 = _relu_f32(e1) * w_h0 + _relu_f32(e3) * w_h1
                                sk0 = sk0 + cute.arch.shuffle_sync_bfly(sk0, 16)
                                sk1 = sk1 + cute.arch.shuffle_sync_bfly(sk1, 16)
                                sk2 = sk2 + cute.arch.shuffle_sync_bfly(sk2, 16)
                                sk3 = sk3 + cute.arch.shuffle_sync_bfly(sk3, 16)
                                sk0 = sk0 + cute.arch.shuffle_sync_bfly(sk0, 8)
                                sk1 = sk1 + cute.arch.shuffle_sync_bfly(sk1, 8)
                                sk2 = sk2 + cute.arch.shuffle_sync_bfly(sk2, 8)
                                sk3 = sk3 + cute.arch.shuffle_sync_bfly(sk3, 8)
                                sk0 = sk0 + cute.arch.shuffle_sync_bfly(sk0, 4)
                                sk1 = sk1 + cute.arch.shuffle_sync_bfly(sk1, 4)
                                sk2 = sk2 + cute.arch.shuffle_sync_bfly(sk2, 4)
                                sk3 = sk3 + cute.arch.shuffle_sync_bfly(sk3, 4)
                                if gid == Int32(0):
                                    base_sc = (
                                        sc_smem
                                        + (q_i * Int32(128) + h_half * Int32(64) + n_tile * Int32(16))
                                        * Int32(4)
                                    )
                                    st_shared_f32(base_sc + (tig * Int32(2)) * Int32(4), sk0)
                                    st_shared_f32(base_sc + (tig * Int32(2) + Int32(1)) * Int32(4), sk1)
                                    st_shared_f32(base_sc + (Int32(8) + tig * Int32(2)) * Int32(4), sk2)
                                    st_shared_f32(
                                        base_sc + (Int32(8) + tig * Int32(2) + Int32(1)) * Int32(4),
                                        sk3,
                                    )
                            cute.arch.sync_threads()

                # 4 warps (tx < 128): 1 warp per query processes keys 0..31 and 32..63 via
                # warp-ballot prefix sum -> ZERO atomics, STRICTLY ASCENDING token ID order!
                if tx < Int32(128):
                    qi = tx >> Int32(5)  # 0..3
                    ln = tx & Int32(31)  # 0..31
                    li = len0
                    oki = cur_ok0
                    cut_i = cut0
                    tri = tr0
                    if qi == Int32(1):
                        li = len1
                        oki = cur_ok1
                        cut_i = cut1
                        tri = tr1
                    elif qi == Int32(2):
                        li = len2
                        oki = cur_ok2
                        cut_i = cut2
                        tri = tr2
                    elif qi == Int32(3):
                        li = len3
                        oki = cur_ok3
                        cut_i = cut3
                        tri = tr3

                    t_pos0 = tile_start + Int64(ln)
                    t_pos1 = tile_start + Int64(32) + Int64(ln)
                    v0_ok = oki and (t_pos0 < li)
                    v1_ok = oki and (t_pos1 < li)
                    sc0 = neg_inf
                    sc1 = neg_inf
                    pass0 = Int32(0)
                    pass1 = Int32(0)
                    if v0_ok:
                        sa0 = ld_shared_f32(sc_smem + (qi * Int32(128) + ln) * Int32(4))
                        sb0 = ld_shared_f32(
                            sc_smem + (qi * Int32(128) + Int32(64) + ln) * Int32(4)
                        )
                        sc0 = _sanitize_tok_score(sa0 + sb0, neg_inf)
                        uk0 = _convert_to_uint32(sc0)
                        if (tri == Int32(0)) or (uk0 > cut_i):
                            pass0 = Int32(1)
                    if v1_ok:
                        sa1 = ld_shared_f32(
                            sc_smem + (qi * Int32(128) + Int32(32) + ln) * Int32(4)
                        )
                        sb1 = ld_shared_f32(
                            sc_smem + (qi * Int32(128) + Int32(96) + ln) * Int32(4)
                        )
                        sc1 = _sanitize_tok_score(sa1 + sb1, neg_inf)
                        uk1 = _convert_to_uint32(sc1)
                        if (tri == Int32(0)) or (uk1 > cut_i):
                            pass1 = Int32(1)

                    lmask = _lane_mask_lt()
                    m0 = _ballot_sync_i32(pass0)
                    c0_w = _popc_u32(m0)
                    r0_w = _popc_u32(m0 & lmask)
                    m1 = _ballot_sync_i32(pass1)
                    c1_w = _popc_u32(m1)
                    r1_w = _popc_u32(m1 & lmask)

                    # ITS-safe warp counter update: lane 0 loads & broadcasts via shuffle_sync before storing.
                    base_cnt_l0 = ld_shared_i32(cnt_addr + qi * Int32(4)) if ln == Int32(0) else Int32(0)
                    base_cnt = cute.arch.shuffle_sync(base_cnt_l0, 0)
                    if ln == Int32(0):
                        st_shared_i32(cnt_addr + qi * Int32(4), base_cnt + c0_w + c1_w)
                    if pass0 != Int32(0):
                        p_out = base_cnt + r0_w
                        st_shared_f32(buf_v_base + (qi * Int32(1024) + p_out) * Int32(4), sc0)
                        st_shared_i32(
                            buf_i_base + (qi * Int32(1024) + p_out) * Int32(4), Int32(t_pos0)
                        )
                    if pass1 != Int32(0):
                        p_out = base_cnt + c0_w + r1_w
                        st_shared_f32(buf_v_base + (qi * Int32(1024) + p_out) * Int32(4), sc1)
                        st_shared_i32(
                            buf_i_base + (qi * Int32(1024) + p_out) * Int32(4), Int32(t_pos1)
                        )

                    if cutlass.const_expr(self.write_flat_blocks):
                        if li > Int64(16384):
                            # 8-token block max across sub-warps of 8 lanes; non-newest clamped <= +FLT_MAX,
                            # newest block receives exclusive +inf priority (0xFF800000).
                            bm0 = sc0
                            bm1 = sc1
                            bm0 = fmax_f32(bm0, cute.arch.shuffle_sync_bfly(bm0, 4))
                            bm1 = fmax_f32(bm1, cute.arch.shuffle_sync_bfly(bm1, 4))
                            bm0 = fmax_f32(bm0, cute.arch.shuffle_sync_bfly(bm0, 2))
                            bm1 = fmax_f32(bm1, cute.arch.shuffle_sync_bfly(bm1, 2))
                            bm0 = fmax_f32(bm0, cute.arch.shuffle_sync_bfly(bm0, 1))
                            bm1 = fmax_f32(bm1, cute.arch.shuffle_sync_bfly(bm1, 1))
                            if (ln & Int32(7)) == Int32(0):
                                nb_i = (li + Int64(7)) // Int64(8)
                                newest_i = (li - Int64(1)) // Int64(8)
                                b0_id = (tile_start >> Int64(3)) + Int64(ln >> Int32(3))
                                b1_id = b0_id + Int64(4)
                                ri_blk = (r0 + Int64(qi)) * blk_s0
                                if b0_id < nb_i:
                                    val_b0 = (
                                        pos_inf
                                        if (b0_id == newest_i)
                                        else _sanitize_blk_score(bm0, neg_inf, pos_max)
                                    )
                                    _st_global_f32(
                                        blk_sc_base + (ri_blk + b0_id) * Int64(4), val_b0
                                    )
                                if b1_id < nb_i:
                                    val_b1 = (
                                        pos_inf
                                        if (b1_id == newest_i)
                                        else _sanitize_blk_score(bm1, neg_inf, pos_max)
                                    )
                                    _st_global_f32(
                                        blk_sc_base + (ri_blk + b1_id) * Int64(4), val_b1
                                    )
                cute.arch.sync_threads()

                # Trim any query with >= 960 items (959 + 64 = 1023 < 1024 -> zero overflow!).
                c0_n = ld_shared_i32(cnt_addr)
                if c0_n >= Int32(960):
                    cut0 = _radix_select_exact_f32_stable_smem(
                        buf_v_base, buf_i_base, c0_n, 512, 1024, 1024, tx, hist_addr, scalars_addr
                    )
                    tr0 = Int32(1)
                    if tx == Int32(0):
                        st_shared_i32(cnt_addr, Int32(512))
                    cute.arch.sync_threads()
                c1_n = ld_shared_i32(cnt_addr + Int32(4))
                if c1_n >= Int32(960):
                    cut1 = _radix_select_exact_f32_stable_smem(
                        buf_v_base + Int32(4096),
                        buf_i_base + Int32(4096),
                        c1_n,
                        512,
                        1024,
                        1024,
                        tx,
                        hist_addr,
                        scalars_addr,
                    )
                    tr1 = Int32(1)
                    if tx == Int32(0):
                        st_shared_i32(cnt_addr + Int32(4), Int32(512))
                    cute.arch.sync_threads()
                c2_n = ld_shared_i32(cnt_addr + Int32(8))
                if c2_n >= Int32(960):
                    cut2 = _radix_select_exact_f32_stable_smem(
                        buf_v_base + Int32(8192),
                        buf_i_base + Int32(8192),
                        c2_n,
                        512,
                        1024,
                        1024,
                        tx,
                        hist_addr,
                        scalars_addr,
                    )
                    tr2 = Int32(1)
                    if tx == Int32(0):
                        st_shared_i32(cnt_addr + Int32(8), Int32(512))
                    cute.arch.sync_threads()
                c3_n = ld_shared_i32(cnt_addr + Int32(12))
                if c3_n >= Int32(960):
                    cut3 = _radix_select_exact_f32_stable_smem(
                        buf_v_base + Int32(12288),
                        buf_i_base + Int32(12288),
                        c3_n,
                        512,
                        1024,
                        1024,
                        tx,
                        hist_addr,
                        scalars_addr,
                    )
                    tr3 = Int32(1)
                    if tx == Int32(0):
                        st_shared_i32(cnt_addr + Int32(12), Int32(512))
                    cute.arch.sync_threads()

                tile = next_tile
                stage = next_stage
                cur_p0 = np0
                cur_p1 = np1
                cur_p2 = np2
                cur_p3 = np3
                cur_ok0 = nok0
                cur_ok1 = nok1
                cur_ok2 = nok2
                cur_ok3 = nok3
                cur_all_shared = n_all_shared

            # Final exact trim (> 512 -> 512) and contiguous ascending-ID store to PartVals/PartIds.
            for qi in cutlass.range_constexpr(4):
                cn = ld_shared_i32(cnt_addr + Int32(qi * 4))
                if cn > Int32(512):
                    _radix_select_exact_f32_stable_smem(
                        buf_v_base + Int32(qi * 4096),
                        buf_i_base + Int32(qi * 4096),
                        cn,
                        512,
                        1024,
                        1024,
                        tx,
                        hist_addr,
                        scalars_addr,
                    )
                    cn = Int32(512)
                if tx < Int32(512):
                    off = ((r0 + Int64(qi)) * pv_s0 + part_id * pv_s1 + Int64(tx)) * Int64(4)
                    if tx < cn:
                        v = ld_shared_f32(buf_v_base + Int32(qi * 4096) + tx * Int32(4))
                        i = ld_shared_i32(buf_i_base + Int32(qi * 4096) + tx * Int32(4))
                        _st_global_f32(pv_base + off, v)
                        _st_global_i32(pi_base + off, i)
                    else:
                        _st_global_f32(pv_base + off, pad_sent)
                        _st_global_i32(pi_base + off, Int32(-1))


# =============================================================================
# Kernel 2: Q_TILE=2 Fused BF16 Indexer + In-SMEM 2048-Block Trim (Prefill L20!)
# =============================================================================


class BF16Q2BlockScanKernel:
    """512-thread SM120 CuTeDSL Q_TILE=2 BF16 indexer with O(1) bounded in-SMEM 2048-block trim."""

    def __init__(
        self,
        *,
        num_parts: int,
        page_size: int,
        w_is_f32: bool,
        short_ctx_bypass: bool,
    ):
        self.num_parts = int(num_parts)
        self.page_size = int(page_size)
        self.w_is_f32 = bool(w_is_f32)
        self.short_ctx_bypass = bool(short_ctx_bypass)
        # SMEM layout (88,192 B = 86.1 KiB <= 99 KiB SM120 limit):
        #   K_smem[2]:   32,768 B (offset 0)
        #   sc_smem:      1,024 B (offset 32,768)
        #   tok_v[2]:     8,192 B (offset 33,792)  [2 x 1024]
        #   tok_i[2]:     8,192 B (offset 41,984)  [2 x 1024]
        #   blk_v[2]:    18,432 B (offset 50,176)  [2 x 2304]
        #   blk_i[2]:    18,432 B (offset 68,608)  [2 x 2304]
        #   hist:         1,024 B (offset 87,040)
        #   scalars:        128 B (offset 88,064)
        self.smem_bytes = 88192

    @cute.jit
    def __call__(
        self,
        q_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        cache_ptr: cute.Pointer,
        pages_ptr: cute.Pointer,
        lengths_ptr: cute.Pointer,
        pv_ptr: cute.Pointer,
        pi_ptr: cute.Pointer,
        pbv_ptr: cute.Pointer,
        pbi_ptr: cute.Pointer,
        blk_mlen_ptr: cute.Pointer,
        q_s0: Int64,
        q_s1: Int64,
        w_s0: Int64,
        w_s1: Int64,
        cache_page_stride: Int64,
        num_pages: Int64,
        pt_s0: Int64,
        pt_s1: Int64,
        pt_width: Int64,
        pv_s0: Int64,
        pv_s1: Int64,
        pb_s0: Int64,
        pb_s1: Int64,
        num_groups: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q_ptr,
            w_ptr,
            cache_ptr,
            pages_ptr,
            lengths_ptr,
            pv_ptr,
            pi_ptr,
            pbv_ptr,
            pbi_ptr,
            blk_mlen_ptr,
            q_s0,
            q_s1,
            w_s0,
            w_s1,
            cache_page_stride,
            num_pages,
            pt_s0,
            pt_s1,
            pt_width,
            pv_s0,
            pv_s1,
            pb_s0,
            pb_s1,
        ).launch(
            grid=(num_groups, Int32(self.num_parts), 1),
            block=(512, 1, 1),
            smem=self.smem_bytes,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        cache_ptr: cute.Pointer,
        pages_ptr: cute.Pointer,
        lengths_ptr: cute.Pointer,
        pv_ptr: cute.Pointer,
        pi_ptr: cute.Pointer,
        pbv_ptr: cute.Pointer,
        pbi_ptr: cute.Pointer,
        blk_mlen_ptr: cute.Pointer,
        q_s0: Int64,
        q_s1: Int64,
        w_s0: Int64,
        w_s1: Int64,
        cache_page_stride: Int64,
        num_pages: Int64,
        pt_s0: Int64,
        pt_s1: Int64,
        pt_width: Int64,
        pv_s0: Int64,
        pv_s1: Int64,
        pb_s0: Int64,
        pb_s1: Int64,
    ):
        smem = cutlass.memory.SmemAllocator()
        smem_buf = smem.allocate_tensor(
            cutlass.Uint32, cute.make_layout((self.smem_bytes // 4,)), 16
        )
        smem_base = shared_ptr_to_u32(smem_buf.iterator)

        k_smem0 = smem_base
        sc_smem = smem_base + Int32(32768)
        tok_v_base = smem_base + Int32(33792)
        tok_i_base = smem_base + Int32(41984)
        blk_v_base = smem_base + Int32(50176)
        blk_i_base = smem_base + Int32(68608)
        hist_addr = smem_base + Int32(87040)
        scalars_addr = smem_base + Int32(88064)
        tcnt_addr = scalars_addr + Int32(16)
        bcnt_addr = scalars_addr + Int32(24)

        tx_raw, _, _ = cute.arch.thread_idx()
        grp_raw, part_raw, _ = cute.arch.block_idx()
        tx = Int32(tx_raw)
        grp = Int64(grp_raw)
        part_id = Int64(part_raw)
        r0 = grp * Int64(2)

        pad_sent = u32_as_f32(Uint32(_PAD_SENTINEL_BITS))
        neg_inf = u32_as_f32(Uint32(_NEG_INF_BITS))
        pos_max = u32_as_f32(Uint32(_POS_MAX_BITS))
        pos_inf = u32_as_f32(Uint32(_POS_INF_BITS))

        cap = pt_width * Int64(self.page_size)
        len_addr = Int64(lengths_ptr.toint())
        len0 = Int64(_ld_global_nc_i32(len_addr + r0 * Int64(4)))
        len1 = Int64(_ld_global_nc_i32(len_addr + (r0 + Int64(1)) * Int64(4)))
        if len0 < Int64(0):
            len0 = Int64(0)
        if len0 > cap:
            len0 = cap
        if len1 < Int64(0):
            len1 = Int64(0)
        if len1 > cap:
            len1 = cap
        max_len = len0 if len0 > len1 else len1

        # Device-side block merge length: 0 for rows <= 16384 (avoids wasted 8192-tie merges!).
        if part_id == Int64(0) and tx < Int32(2):
            li_m = len0 if tx == Int32(0) else len1
            ml_w = Int32(self.num_parts * 2048) if li_m > Int64(16384) else Int32(0)
            _st_global_i32(Int64(blk_mlen_ptr.toint()) + (r0 + Int64(tx)) * Int64(4), ml_w)

        pv_base = Int64(pv_ptr.toint())
        pi_base = Int64(pi_ptr.toint())
        pbv_base = Int64(pbv_ptr.toint())
        pbi_base = Int64(pbi_ptr.toint())
        pages_base = Int64(pages_ptr.toint())

        num_tiles = (max_len + Int64(63)) // Int64(64)
        q_div = num_tiles // Int64(self.num_parts)
        rem = num_tiles - q_div * Int64(self.num_parts)
        min_pr = part_id if part_id < rem else rem
        t_begin = part_id * q_div + min_pr
        t_end = t_begin + q_div + (Int64(1) if part_id < rem else Int64(0))

        is_short_bypass = self.short_ctx_bypass and (max_len <= Int64(512))
        if is_short_bypass:
            if part_id == Int64(0):
                l_page = Int64(tx) // Int64(self.page_size)
                in_pt_s = l_page < pt_width
                for qi in cutlass.range_constexpr(2):
                    ri = r0 + Int64(qi)
                    li = len0 if qi == 0 else len1
                    t_in = Int64(tx) < li
                    p_s = (
                        _ld_global_nc_i32(pages_base + (ri * pt_s0 + l_page * pt_s1) * Int64(4))
                        if (t_in and in_pt_s)
                        else Int32(-1)
                    )
                    v_ok = t_in and in_pt_s and (p_s >= Int32(0)) and (Int64(p_s) < num_pages)
                    off = (ri * pv_s0 + Int64(tx)) * Int64(4)
                    _st_global_f32(pv_base + off, Float32(0.0) if v_ok else pad_sent)
                    _st_global_i32(pi_base + off, tx if v_ok else Int32(-1))
                for s in cutlass.range_constexpr(4):
                    bi = tx + Int32(s * 512)
                    for qi in cutlass.range_constexpr(2):
                        ri = r0 + Int64(qi)
                        li = len0 if qi == 0 else len1
                        nb = (li + Int64(7)) // Int64(8)
                        off_b = (ri * pb_s0 + Int64(bi)) * Int64(4)
                        _st_global_f32(
                            pbv_base + off_b, Float32(0.0) if Int64(bi) < nb else pad_sent
                        )
                        _st_global_i32(pbi_base + off_b, bi if Int64(bi) < nb else Int32(-1))
            else:
                for qi in cutlass.range_constexpr(2):
                    off = ((r0 + Int64(qi)) * pv_s0 + part_id * pv_s1 + Int64(tx)) * Int64(4)
                    _st_global_f32(pv_base + off, pad_sent)
                    _st_global_i32(pi_base + off, Int32(-1))
                for s in cutlass.range_constexpr(4):
                    bi = tx + Int32(s * 512)
                    for qi in cutlass.range_constexpr(2):
                        off_b = ((r0 + Int64(qi)) * pb_s0 + part_id * pb_s1 + Int64(bi)) * Int64(4)
                        _st_global_f32(pbv_base + off_b, pad_sent)
                        _st_global_i32(pbi_base + off_b, Int32(-1))
        elif t_begin >= t_end:
            for qi in cutlass.range_constexpr(2):
                off = ((r0 + Int64(qi)) * pv_s0 + part_id * pv_s1 + Int64(tx)) * Int64(4)
                _st_global_f32(pv_base + off, pad_sent)
                _st_global_i32(pi_base + off, Int32(-1))
            for s in cutlass.range_constexpr(4):
                bi = tx + Int32(s * 512)
                for qi in cutlass.range_constexpr(2):
                    off_b = ((r0 + Int64(qi)) * pb_s0 + part_id * pb_s1 + Int64(bi)) * Int64(4)
                    _st_global_f32(pbv_base + off_b, pad_sent)
                    _st_global_i32(pbi_base + off_b, Int32(-1))
        else:
            # 16 warps = 2 queries x 2 head-halves x 4 key-tiles (16 keys each -> 2 MMAs/warp, <=128 regs!)
            warp = tx >> Int32(5)
            lane = tx & Int32(31)
            q_i = warp >> Int32(3)            # 0..1
            h_half = (warp >> Int32(2)) & Int32(1)  # 0..1
            n_tile = warp & Int32(3)          # 0..3 (16 keys each)
            gid = lane >> Int32(2)
            tig = lane & Int32(3)

            q_base = Int64(q_ptr.toint())
            h0 = h_half * Int32(16) + gid
            h1 = h0 + Int32(8)
            q_row_addr0 = q_base + ((r0 + Int64(q_i)) * q_s0 + Int64(h0) * q_s1) * Int64(2)
            q_row_addr1 = q_base + ((r0 + Int64(q_i)) * q_s0 + Int64(h1) * q_s1) * Int64(2)
            q_a0 = cute.make_rmem_tensor((8,), Uint32)
            q_a1 = cute.make_rmem_tensor((8,), Uint32)
            q_a2 = cute.make_rmem_tensor((8,), Uint32)
            q_a3 = cute.make_rmem_tensor((8,), Uint32)
            for ks in cutlass.range_constexpr(8):
                col0 = Int64(ks * 16) + Int64(tig * 2)
                col2 = col0 + Int64(8)
                q_a0[ks] = ld_global_nc_u32(q_row_addr0 + col0 * Int64(2))
                q_a1[ks] = ld_global_nc_u32(q_row_addr1 + col0 * Int64(2))
                q_a2[ks] = ld_global_nc_u32(q_row_addr0 + col2 * Int64(2))
                q_a3[ks] = ld_global_nc_u32(q_row_addr1 + col2 * Int64(2))

            w_base = Int64(w_ptr.toint())
            w_h0 = _load_weight_f32(w_base, r0 + Int64(q_i), h0, w_s0, w_s1, self.w_is_f32)
            w_h1 = _load_weight_f32(w_base, r0 + Int64(q_i), h1, w_s0, w_s1, self.w_is_f32)

            if tx < Int32(2):
                st_shared_i32(tcnt_addr + tx * Int32(4), Int32(0))
                st_shared_i32(bcnt_addr + tx * Int32(4), Int32(0))
            tcut0 = Uint32(0)
            tcut1 = Uint32(0)
            ttr0 = Int32(0)
            ttr1 = Int32(0)
            bcut0 = Uint32(0)
            bcut1 = Uint32(0)
            btr0 = Int32(0)
            btr1 = Int32(0)
            need_blk0 = len0 > Int64(16384)
            need_blk1 = len1 > Int64(16384)
            cute.arch.sync_threads()

            cache_base = Int64(cache_ptr.toint())
            k_row_a = tx >> Int32(4)        # 0..31
            k_row_b = k_row_a + Int32(32)   # 32..63
            k_vec = tx & Int32(15)
            k_off_a = k_row_a * Int32(256) + (k_vec ^ (k_row_a & Int32(7))) * Int32(16)
            k_off_b = k_row_b * Int32(256) + (k_vec ^ (k_row_b & Int32(7))) * Int32(16)

            k_row0 = n_tile * Int32(16) + gid
            k_row1 = k_row0 + Int32(8)
            swz0 = k_row0 & Int32(7)
            swz1 = k_row1 & Int32(7)

            tile = t_begin
            stage = Int32(0)
            t0_start = tile * Int64(64)
            lp0 = t0_start // Int64(self.page_size)
            lt0 = t0_start - lp0 * Int64(self.page_size)
            in_pt0 = lp0 < pt_width
            cur_p0 = (
                _ld_global_nc_i32(pages_base + (r0 * pt_s0 + lp0 * pt_s1) * Int64(4))
                if (in_pt0 and t0_start < len0)
                else Int32(-1)
            )
            cur_p1 = (
                _ld_global_nc_i32(pages_base + ((r0 + Int64(1)) * pt_s0 + lp0 * pt_s1) * Int64(4))
                if (in_pt0 and t0_start < len1)
                else Int32(-1)
            )
            cur_ok0 = (cur_p0 >= Int32(0)) and (Int64(cur_p0) < num_pages)
            cur_ok1 = (cur_p1 >= Int32(0)) and (Int64(cur_p1) < num_pages)
            cur_ref_p = cur_p0 if cur_ok0 else cur_p1
            cur_all_shared = (cur_ok0 or cur_ok1) and ((not cur_ok0) or (not cur_ok1) or (cur_p0 == cur_p1))
            if cur_all_shared:
                vlen0 = Int64(0)
                if cur_ok0 and len0 > vlen0:
                    vlen0 = len0
                if cur_ok1 and len1 > vlen0:
                    vlen0 = len1
                pa0 = Int32(1) if (t0_start + Int64(k_row_a) < vlen0) else Int32(0)
                pb0 = Int32(1) if (t0_start + Int64(k_row_b) < vlen0) else Int32(0)
                ga0 = (
                    cache_base
                    + (Int64(cur_ref_p) * cache_page_stride + (lt0 + Int64(k_row_a)) * Int64(128))
                    * Int64(2)
                    + Int64(k_vec * 16)
                )
                gb0 = (
                    cache_base
                    + (Int64(cur_ref_p) * cache_page_stride + (lt0 + Int64(k_row_b)) * Int64(128))
                    * Int64(2)
                    + Int64(k_vec * 16)
                )
                _cp_async_cg_16_pred(k_smem0 + k_off_a, ga0, pa0)
                _cp_async_cg_16_pred(k_smem0 + k_off_b, gb0, pb0)
            _cp_async_commit()

            while tile < t_end:
                tile_start = tile * Int64(64)
                cur_lt = tile_start - (tile_start // Int64(self.page_size)) * Int64(self.page_size)
                next_tile = tile + Int64(1)
                next_stage = Int32(1) - stage
                np0 = Int32(-1)
                np1 = Int32(-1)
                nok0 = False
                nok1 = False
                n_all_shared = False
                if next_tile < t_end:
                    nt_start = next_tile * Int64(64)
                    nlp = nt_start // Int64(self.page_size)
                    nlt = nt_start - nlp * Int64(self.page_size)
                    nin_pt = nlp < pt_width
                    np0 = (
                        _ld_global_nc_i32(pages_base + (r0 * pt_s0 + nlp * pt_s1) * Int64(4))
                        if (nin_pt and nt_start < len0)
                        else Int32(-1)
                    )
                    np1 = (
                        _ld_global_nc_i32(
                            pages_base + ((r0 + Int64(1)) * pt_s0 + nlp * pt_s1) * Int64(4)
                        )
                        if (nin_pt and nt_start < len1)
                        else Int32(-1)
                    )
                    nok0 = (np0 >= Int32(0)) and (Int64(np0) < num_pages)
                    nok1 = (np1 >= Int32(0)) and (Int64(np1) < num_pages)
                    nref = np0 if nok0 else np1
                    n_all_shared = (nok0 or nok1) and ((not nok0) or (not nok1) or (np0 == np1))
                    if n_all_shared:
                        nvlen = Int64(0)
                        if nok0 and len0 > nvlen:
                            nvlen = len0
                        if nok1 and len1 > nvlen:
                            nvlen = len1
                        npa = Int32(1) if (nt_start + Int64(k_row_a) < nvlen) else Int32(0)
                        npb = Int32(1) if (nt_start + Int64(k_row_b) < nvlen) else Int32(0)
                        nga = (
                            cache_base
                            + (
                                Int64(nref) * cache_page_stride
                                + (nlt + Int64(k_row_a)) * Int64(128)
                            )
                            * Int64(2)
                            + Int64(k_vec * 16)
                        )
                        ngb = (
                            cache_base
                            + (
                                Int64(nref) * cache_page_stride
                                + (nlt + Int64(k_row_b)) * Int64(128)
                            )
                            * Int64(2)
                            + Int64(k_vec * 16)
                        )
                        dst_k = k_smem0 + next_stage * Int32(16384)
                        _cp_async_cg_16_pred(dst_k + k_off_a, nga, npa)
                        _cp_async_cg_16_pred(dst_k + k_off_b, ngb, npb)
                    _cp_async_commit()
                    _cp_async_wait_1()
                else:
                    _cp_async_wait_0()
                cute.arch.sync_threads()

                cur_k_smem = k_smem0 + stage * Int32(16384)
                if cur_all_shared:
                    d0 = Float32(0.0)
                    d1 = Float32(0.0)
                    d2 = Float32(0.0)
                    d3 = Float32(0.0)
                    e0 = Float32(0.0)
                    e1 = Float32(0.0)
                    e2 = Float32(0.0)
                    e3 = Float32(0.0)
                    for ks in cutlass.range_constexpr(8):
                        ch0_0 = Int32(2 * ks) ^ swz0
                        ch1_0 = Int32(2 * ks + 1) ^ swz0
                        ch0_1 = Int32(2 * ks) ^ swz1
                        ch1_1 = Int32(2 * ks + 1) ^ swz1
                        in_ch = tig * Int32(4)
                        b00 = ld_shared_u32(
                            cur_k_smem + k_row0 * Int32(256) + ch0_0 * Int32(16) + in_ch
                        )
                        b01 = ld_shared_u32(
                            cur_k_smem + k_row0 * Int32(256) + ch1_0 * Int32(16) + in_ch
                        )
                        b10 = ld_shared_u32(
                            cur_k_smem + k_row1 * Int32(256) + ch0_1 * Int32(16) + in_ch
                        )
                        b11 = ld_shared_u32(
                            cur_k_smem + k_row1 * Int32(256) + ch1_1 * Int32(16) + in_ch
                        )
                        a0 = Uint32(q_a0[ks])
                        a1 = Uint32(q_a1[ks])
                        a2 = Uint32(q_a2[ks])
                        a3 = Uint32(q_a3[ks])
                        d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                            d0, d1, d2, d3, a0, a1, a2, a3, b00, b01
                        )
                        e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                            e0, e1, e2, e3, a0, a1, a2, a3, b10, b11
                        )
                    sk0 = _relu_f32(d0) * w_h0 + _relu_f32(d2) * w_h1
                    sk1 = _relu_f32(d1) * w_h0 + _relu_f32(d3) * w_h1
                    sk2 = _relu_f32(e0) * w_h0 + _relu_f32(e2) * w_h1
                    sk3 = _relu_f32(e1) * w_h0 + _relu_f32(e3) * w_h1
                    sk0 = sk0 + cute.arch.shuffle_sync_bfly(sk0, 16)
                    sk1 = sk1 + cute.arch.shuffle_sync_bfly(sk1, 16)
                    sk2 = sk2 + cute.arch.shuffle_sync_bfly(sk2, 16)
                    sk3 = sk3 + cute.arch.shuffle_sync_bfly(sk3, 16)
                    sk0 = sk0 + cute.arch.shuffle_sync_bfly(sk0, 8)
                    sk1 = sk1 + cute.arch.shuffle_sync_bfly(sk1, 8)
                    sk2 = sk2 + cute.arch.shuffle_sync_bfly(sk2, 8)
                    sk3 = sk3 + cute.arch.shuffle_sync_bfly(sk3, 8)
                    sk0 = sk0 + cute.arch.shuffle_sync_bfly(sk0, 4)
                    sk1 = sk1 + cute.arch.shuffle_sync_bfly(sk1, 4)
                    sk2 = sk2 + cute.arch.shuffle_sync_bfly(sk2, 4)
                    sk3 = sk3 + cute.arch.shuffle_sync_bfly(sk3, 4)
                    if gid == Int32(0):
                        base_sc = (
                            sc_smem
                            + (q_i * Int32(128) + h_half * Int32(64) + n_tile * Int32(16))
                            * Int32(4)
                        )
                        st_shared_f32(base_sc + (tig * Int32(2)) * Int32(4), sk0)
                        st_shared_f32(base_sc + (tig * Int32(2) + Int32(1)) * Int32(4), sk1)
                        st_shared_f32(base_sc + (Int32(8) + tig * Int32(2)) * Int32(4), sk2)
                        st_shared_f32(
                            base_sc + (Int32(8) + tig * Int32(2) + Int32(1)) * Int32(4), sk3
                        )
                    cute.arch.sync_threads()
                else:
                    for mq in cutlass.range_constexpr(2):
                        mp = cur_p0 if mq == 0 else cur_p1
                        mok = cur_ok0 if mq == 0 else cur_ok1
                        mlen = len0 if mq == 0 else len1
                        if mok:
                            if tile_start + Int64(k_row_a) < mlen:
                                mga = (
                                    cache_base
                                    + (
                                        Int64(mp) * cache_page_stride
                                        + (cur_lt + Int64(k_row_a)) * Int64(128)
                                    )
                                    * Int64(2)
                                    + Int64(k_vec * 16)
                                )
                                v0, v1, v2, v3 = ld_global_cs_v4_u32(mga)
                                st_shared_v4_u32(cur_k_smem + k_off_a, v0, v1, v2, v3)
                            else:
                                st_shared_v4_u32(
                                    cur_k_smem + k_off_a, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                                )
                            if tile_start + Int64(k_row_b) < mlen:
                                mgb = (
                                    cache_base
                                    + (
                                        Int64(mp) * cache_page_stride
                                        + (cur_lt + Int64(k_row_b)) * Int64(128)
                                    )
                                    * Int64(2)
                                    + Int64(k_vec * 16)
                                )
                                v0, v1, v2, v3 = ld_global_cs_v4_u32(mgb)
                                st_shared_v4_u32(cur_k_smem + k_off_b, v0, v1, v2, v3)
                            else:
                                st_shared_v4_u32(
                                    cur_k_smem + k_off_b, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                                )
                            cute.arch.sync_threads()
                            if q_i == Int32(mq):
                                d0 = Float32(0.0)
                                d1 = Float32(0.0)
                                d2 = Float32(0.0)
                                d3 = Float32(0.0)
                                e0 = Float32(0.0)
                                e1 = Float32(0.0)
                                e2 = Float32(0.0)
                                e3 = Float32(0.0)
                                for ks in cutlass.range_constexpr(8):
                                    ch0_0 = Int32(2 * ks) ^ swz0
                                    ch1_0 = Int32(2 * ks + 1) ^ swz0
                                    ch0_1 = Int32(2 * ks) ^ swz1
                                    ch1_1 = Int32(2 * ks + 1) ^ swz1
                                    in_ch = tig * Int32(4)
                                    b00 = ld_shared_u32(
                                        cur_k_smem + k_row0 * Int32(256) + ch0_0 * Int32(16) + in_ch
                                    )
                                    b01 = ld_shared_u32(
                                        cur_k_smem + k_row0 * Int32(256) + ch1_0 * Int32(16) + in_ch
                                    )
                                    b10 = ld_shared_u32(
                                        cur_k_smem + k_row1 * Int32(256) + ch0_1 * Int32(16) + in_ch
                                    )
                                    b11 = ld_shared_u32(
                                        cur_k_smem + k_row1 * Int32(256) + ch1_1 * Int32(16) + in_ch
                                    )
                                    a0 = Uint32(q_a0[ks])
                                    a1 = Uint32(q_a1[ks])
                                    a2 = Uint32(q_a2[ks])
                                    a3 = Uint32(q_a3[ks])
                                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                        d0, d1, d2, d3, a0, a1, a2, a3, b00, b01
                                    )
                                    e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                                        e0, e1, e2, e3, a0, a1, a2, a3, b10, b11
                                    )
                                sk0 = _relu_f32(d0) * w_h0 + _relu_f32(d2) * w_h1
                                sk1 = _relu_f32(d1) * w_h0 + _relu_f32(d3) * w_h1
                                sk2 = _relu_f32(e0) * w_h0 + _relu_f32(e2) * w_h1
                                sk3 = _relu_f32(e1) * w_h0 + _relu_f32(e3) * w_h1
                                sk0 = sk0 + cute.arch.shuffle_sync_bfly(sk0, 16)
                                sk1 = sk1 + cute.arch.shuffle_sync_bfly(sk1, 16)
                                sk2 = sk2 + cute.arch.shuffle_sync_bfly(sk2, 16)
                                sk3 = sk3 + cute.arch.shuffle_sync_bfly(sk3, 16)
                                sk0 = sk0 + cute.arch.shuffle_sync_bfly(sk0, 8)
                                sk1 = sk1 + cute.arch.shuffle_sync_bfly(sk1, 8)
                                sk2 = sk2 + cute.arch.shuffle_sync_bfly(sk2, 8)
                                sk3 = sk3 + cute.arch.shuffle_sync_bfly(sk3, 8)
                                sk0 = sk0 + cute.arch.shuffle_sync_bfly(sk0, 4)
                                sk1 = sk1 + cute.arch.shuffle_sync_bfly(sk1, 4)
                                sk2 = sk2 + cute.arch.shuffle_sync_bfly(sk2, 4)
                                sk3 = sk3 + cute.arch.shuffle_sync_bfly(sk3, 4)
                                if gid == Int32(0):
                                    base_sc = (
                                        sc_smem
                                        + (q_i * Int32(128) + h_half * Int32(64) + n_tile * Int32(16))
                                        * Int32(4)
                                    )
                                    st_shared_f32(base_sc + (tig * Int32(2)) * Int32(4), sk0)
                                    st_shared_f32(base_sc + (tig * Int32(2) + Int32(1)) * Int32(4), sk1)
                                    st_shared_f32(base_sc + (Int32(8) + tig * Int32(2)) * Int32(4), sk2)
                                    st_shared_f32(
                                        base_sc + (Int32(8) + tig * Int32(2) + Int32(1)) * Int32(4),
                                        sk3,
                                    )
                            cute.arch.sync_threads()

                # 2 warps (tx < 64): 1 warp per query does BOTH token filter AND 8-block filter!
                if tx < Int32(64):
                    qi = tx >> Int32(5)
                    ln = tx & Int32(31)
                    li = len0 if qi == Int32(0) else len1
                    oki = cur_ok0 if qi == Int32(0) else cur_ok1
                    tcut_i = tcut0 if qi == Int32(0) else tcut1
                    ttri = ttr0 if qi == Int32(0) else ttr1
                    bcut_i = bcut0 if qi == Int32(0) else bcut1
                    btri = btr0 if qi == Int32(0) else btr1
                    need_bi = need_blk0 if qi == Int32(0) else need_blk1

                    t_pos0 = tile_start + Int64(ln)
                    t_pos1 = tile_start + Int64(32) + Int64(ln)
                    v0_ok = oki and (t_pos0 < li)
                    v1_ok = oki and (t_pos1 < li)
                    sc0 = neg_inf
                    sc1 = neg_inf
                    pass0 = Int32(0)
                    pass1 = Int32(0)
                    if v0_ok:
                        sa0 = ld_shared_f32(sc_smem + (qi * Int32(128) + ln) * Int32(4))
                        sb0 = ld_shared_f32(
                            sc_smem + (qi * Int32(128) + Int32(64) + ln) * Int32(4)
                        )
                        sc0 = _sanitize_tok_score(sa0 + sb0, neg_inf)
                        if (ttri == Int32(0)) or (_convert_to_uint32(sc0) > tcut_i):
                            pass0 = Int32(1)
                    if v1_ok:
                        sa1 = ld_shared_f32(
                            sc_smem + (qi * Int32(128) + Int32(32) + ln) * Int32(4)
                        )
                        sb1 = ld_shared_f32(
                            sc_smem + (qi * Int32(128) + Int32(96) + ln) * Int32(4)
                        )
                        sc1 = _sanitize_tok_score(sa1 + sb1, neg_inf)
                        if (ttri == Int32(0)) or (_convert_to_uint32(sc1) > tcut_i):
                            pass1 = Int32(1)

                    lmask = _lane_mask_lt()
                    m0 = _ballot_sync_i32(pass0)
                    c0_w = _popc_u32(m0)
                    r0_w = _popc_u32(m0 & lmask)
                    m1 = _ballot_sync_i32(pass1)
                    c1_w = _popc_u32(m1)
                    r1_w = _popc_u32(m1 & lmask)

                    t_base_l0 = ld_shared_i32(tcnt_addr + qi * Int32(4)) if ln == Int32(0) else Int32(0)
                    t_base_cnt = cute.arch.shuffle_sync(t_base_l0, 0)
                    if ln == Int32(0):
                        st_shared_i32(tcnt_addr + qi * Int32(4), t_base_cnt + c0_w + c1_w)
                    if pass0 != Int32(0):
                        p_out = t_base_cnt + r0_w
                        st_shared_f32(tok_v_base + (qi * Int32(1024) + p_out) * Int32(4), sc0)
                        st_shared_i32(
                            tok_i_base + (qi * Int32(1024) + p_out) * Int32(4), Int32(t_pos0)
                        )
                    if pass1 != Int32(0):
                        p_out = t_base_cnt + c0_w + r1_w
                        st_shared_f32(tok_v_base + (qi * Int32(1024) + p_out) * Int32(4), sc1)
                        st_shared_i32(
                            tok_i_base + (qi * Int32(1024) + p_out) * Int32(4), Int32(t_pos1)
                        )

                    if need_bi:
                        bm0 = sc0
                        bm1 = sc1
                        bm0 = fmax_f32(bm0, cute.arch.shuffle_sync_bfly(bm0, 4))
                        bm1 = fmax_f32(bm1, cute.arch.shuffle_sync_bfly(bm1, 4))
                        bm0 = fmax_f32(bm0, cute.arch.shuffle_sync_bfly(bm0, 2))
                        bm1 = fmax_f32(bm1, cute.arch.shuffle_sync_bfly(bm1, 2))
                        bm0 = fmax_f32(bm0, cute.arch.shuffle_sync_bfly(bm0, 1))
                        bm1 = fmax_f32(bm1, cute.arch.shuffle_sync_bfly(bm1, 1))
                        nb_i = (li + Int64(7)) // Int64(8)
                        newest_i = (li - Int64(1)) // Int64(8)
                        is_blk_lane = (ln & Int32(7)) == Int32(0)
                        b0_id = (tile_start >> Int64(3)) + Int64(ln >> Int32(3))
                        b1_id = b0_id + Int64(4)
                        val_b0 = (
                            pos_inf
                            if (b0_id == newest_i)
                            else _sanitize_blk_score(bm0, neg_inf, pos_max)
                        )
                        val_b1 = (
                            pos_inf
                            if (b1_id == newest_i)
                            else _sanitize_blk_score(bm1, neg_inf, pos_max)
                        )
                        bp0 = (
                            Int32(1)
                            if (
                                is_blk_lane
                                and b0_id < nb_i
                                and ((btri == Int32(0)) or (_convert_to_uint32(val_b0) > bcut_i))
                            )
                            else Int32(0)
                        )
                        bp1 = (
                            Int32(1)
                            if (
                                is_blk_lane
                                and b1_id < nb_i
                                and ((btri == Int32(0)) or (_convert_to_uint32(val_b1) > bcut_i))
                            )
                            else Int32(0)
                        )
                        mb0 = _ballot_sync_i32(bp0)
                        cb0 = _popc_u32(mb0)
                        rb0 = _popc_u32(mb0 & lmask)
                        mb1 = _ballot_sync_i32(bp1)
                        cb1 = _popc_u32(mb1)
                        rb1 = _popc_u32(mb1 & lmask)
                        b_base_l0 = (
                            ld_shared_i32(bcnt_addr + qi * Int32(4)) if ln == Int32(0) else Int32(0)
                        )
                        b_base_cnt = cute.arch.shuffle_sync(b_base_l0, 0)
                        if ln == Int32(0):
                            st_shared_i32(bcnt_addr + qi * Int32(4), b_base_cnt + cb0 + cb1)
                        if bp0 != Int32(0):
                            pb_out = b_base_cnt + rb0
                            st_shared_f32(
                                blk_v_base + (qi * Int32(2304) + pb_out) * Int32(4), val_b0
                            )
                            st_shared_i32(
                                blk_i_base + (qi * Int32(2304) + pb_out) * Int32(4), Int32(b0_id)
                            )
                        if bp1 != Int32(0):
                            pb_out = b_base_cnt + cb0 + rb1
                            st_shared_f32(
                                blk_v_base + (qi * Int32(2304) + pb_out) * Int32(4), val_b1
                            )
                            st_shared_i32(
                                blk_i_base + (qi * Int32(2304) + pb_out) * Int32(4), Int32(b1_id)
                            )
                cute.arch.sync_threads()

                # Token trims (959 + 64 = 1023 < 1024)
                tc0 = ld_shared_i32(tcnt_addr)
                if tc0 >= Int32(960):
                    tcut0 = _radix_select_exact_f32_stable_smem(
                        tok_v_base, tok_i_base, tc0, 512, 1024, 512, tx, hist_addr, scalars_addr
                    )
                    ttr0 = Int32(1)
                    if tx == Int32(0):
                        st_shared_i32(tcnt_addr, Int32(512))
                    cute.arch.sync_threads()
                tc1 = ld_shared_i32(tcnt_addr + Int32(4))
                if tc1 >= Int32(960):
                    tcut1 = _radix_select_exact_f32_stable_smem(
                        tok_v_base + Int32(4096),
                        tok_i_base + Int32(4096),
                        tc1,
                        512,
                        1024,
                        512,
                        tx,
                        hist_addr,
                        scalars_addr,
                    )
                    ttr1 = Int32(1)
                    if tx == Int32(0):
                        st_shared_i32(tcnt_addr + Int32(4), Int32(512))
                    cute.arch.sync_threads()

                # Block trims (2295 + 8 = 2303 < 2304 -> zero overflow!)
                bc0 = ld_shared_i32(bcnt_addr)
                if bc0 >= Int32(2296):
                    bcut0 = _radix_select_exact_f32_stable_smem(
                        blk_v_base, blk_i_base, bc0, 2048, 2304, 512, tx, hist_addr, scalars_addr
                    )
                    btr0 = Int32(1)
                    if tx == Int32(0):
                        st_shared_i32(bcnt_addr, Int32(2048))
                    cute.arch.sync_threads()
                bc1 = ld_shared_i32(bcnt_addr + Int32(4))
                if bc1 >= Int32(2296):
                    bcut1 = _radix_select_exact_f32_stable_smem(
                        blk_v_base + Int32(9216),
                        blk_i_base + Int32(9216),
                        bc1,
                        2048,
                        2304,
                        512,
                        tx,
                        hist_addr,
                        scalars_addr,
                    )
                    btr1 = Int32(1)
                    if tx == Int32(0):
                        st_shared_i32(bcnt_addr + Int32(4), Int32(2048))
                    cute.arch.sync_threads()

                tile = next_tile
                stage = next_stage
                cur_p0 = np0
                cur_p1 = np1
                cur_ok0 = nok0
                cur_ok1 = nok1
                cur_all_shared = n_all_shared

            # Final token & block trims + global stores (strictly ascending ID order!).
            for qi in cutlass.range_constexpr(2):
                cn = ld_shared_i32(tcnt_addr + Int32(qi * 4))
                if cn > Int32(512):
                    _radix_select_exact_f32_stable_smem(
                        tok_v_base + Int32(qi * 4096),
                        tok_i_base + Int32(qi * 4096),
                        cn,
                        512,
                        1024,
                        512,
                        tx,
                        hist_addr,
                        scalars_addr,
                    )
                    cn = Int32(512)
                off = ((r0 + Int64(qi)) * pv_s0 + part_id * pv_s1 + Int64(tx)) * Int64(4)
                if tx < cn:
                    _st_global_f32(
                        pv_base + off,
                        ld_shared_f32(tok_v_base + Int32(qi * 4096) + tx * Int32(4)),
                    )
                    _st_global_i32(
                        pi_base + off,
                        ld_shared_i32(tok_i_base + Int32(qi * 4096) + tx * Int32(4)),
                    )
                else:
                    _st_global_f32(pv_base + off, pad_sent)
                    _st_global_i32(pi_base + off, Int32(-1))

                need_bi = need_blk0 if qi == 0 else need_blk1
                li = len0 if qi == 0 else len1
                if not need_bi:
                    nb = (li + Int64(7)) // Int64(8)
                    for s in cutlass.range_constexpr(4):
                        bi = tx + Int32(s * 512)
                        off_b = ((r0 + Int64(qi)) * pb_s0 + part_id * pb_s1 + Int64(bi)) * Int64(4)
                        if part_id == Int64(0) and Int64(bi) < nb:
                            _st_global_f32(pbv_base + off_b, Float32(0.0))
                            _st_global_i32(pbi_base + off_b, bi)
                        else:
                            _st_global_f32(pbv_base + off_b, pad_sent)
                            _st_global_i32(pbi_base + off_b, Int32(-1))
                else:
                    bcn = ld_shared_i32(bcnt_addr + Int32(qi * 4))
                    if bcn > Int32(2048):
                        _radix_select_exact_f32_stable_smem(
                            blk_v_base + Int32(qi * 9216),
                            blk_i_base + Int32(qi * 9216),
                            bcn,
                            2048,
                            2304,
                            512,
                            tx,
                            hist_addr,
                            scalars_addr,
                        )
                        bcn = Int32(2048)
                    for s in cutlass.range_constexpr(4):
                        bi = tx + Int32(s * 512)
                        off_b = ((r0 + Int64(qi)) * pb_s0 + part_id * pb_s1 + Int64(bi)) * Int64(4)
                        if bi < bcn:
                            _st_global_f32(
                                pbv_base + off_b,
                                ld_shared_f32(blk_v_base + Int32(qi * 9216) + bi * Int32(4)),
                            )
                            _st_global_i32(
                                pbi_base + off_b,
                                ld_shared_i32(blk_i_base + Int32(qi * 9216) + bi * Int32(4)),
                            )
                        else:
                            _st_global_f32(pbv_base + off_b, pad_sent)
                            _st_global_i32(pbi_base + off_b, Int32(-1))


# =============================================================================
# Kernel 3: Q_TILE=1 General Fused BF16 Indexer (Any rows, any page_size, optional blocks)
# =============================================================================


class BF16Q1FusedScanKernel:
    """512-thread SM120 CuTeDSL Q_TILE=1 BF16 indexer supporting any rows/page_size."""

    def __init__(
        self,
        *,
        num_parts: int,
        page_size: int,
        w_is_f32: bool,
        short_ctx_bypass: bool,
        produce_blocks: bool,
    ):
        self.num_parts = int(num_parts)
        self.page_size = int(page_size)
        self.w_is_f32 = bool(w_is_f32)
        self.short_ctx_bypass = bool(short_ctx_bypass)
        self.produce_blocks = bool(produce_blocks)
        self.page_aligned_64 = (self.page_size >= 64) and (self.page_size % 64 == 0)
        # SMEM:
        #   K_smem[2]: 32,768 B (offset 0)
        #   sc_smem:      512 B (offset 32,768)
        #   tok_v:      4,096 B (offset 33,280)
        #   tok_i:      4,096 B (offset 37,376)
        #   hist:       1,024 B (offset 41,472)
        #   scalars:      128 B (offset 42,496) -> 42,624 B (<= 49.5 KiB -> 2 CTAs/SM!)
        #   if produce_blocks:
        #     blk_v:    9,216 B (offset 42,624)
        #     blk_i:    9,216 B (offset 51,840) -> 61,056 B (59.6 KiB <= 99 KiB!)
        self.smem_bytes = 61056 if self.produce_blocks else 42624

    @cute.jit
    def __call__(
        self,
        q_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        cache_ptr: cute.Pointer,
        pages_ptr: cute.Pointer,
        lengths_ptr: cute.Pointer,
        pv_ptr: cute.Pointer,
        pi_ptr: cute.Pointer,
        pbv_ptr: cute.Pointer,
        pbi_ptr: cute.Pointer,
        blk_mlen_ptr: cute.Pointer,
        q_s0: Int64,
        q_s1: Int64,
        w_s0: Int64,
        w_s1: Int64,
        cache_page_stride: Int64,
        num_pages: Int64,
        pt_s0: Int64,
        pt_s1: Int64,
        pt_width: Int64,
        pv_s0: Int64,
        pv_s1: Int64,
        pb_s0: Int64,
        pb_s1: Int64,
        num_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q_ptr,
            w_ptr,
            cache_ptr,
            pages_ptr,
            lengths_ptr,
            pv_ptr,
            pi_ptr,
            pbv_ptr,
            pbi_ptr,
            blk_mlen_ptr,
            q_s0,
            q_s1,
            w_s0,
            w_s1,
            cache_page_stride,
            num_pages,
            pt_s0,
            pt_s1,
            pt_width,
            pv_s0,
            pv_s1,
            pb_s0,
            pb_s1,
        ).launch(
            grid=(num_rows, Int32(self.num_parts), 1),
            block=(512, 1, 1),
            smem=self.smem_bytes,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        cache_ptr: cute.Pointer,
        pages_ptr: cute.Pointer,
        lengths_ptr: cute.Pointer,
        pv_ptr: cute.Pointer,
        pi_ptr: cute.Pointer,
        pbv_ptr: cute.Pointer,
        pbi_ptr: cute.Pointer,
        blk_mlen_ptr: cute.Pointer,
        q_s0: Int64,
        q_s1: Int64,
        w_s0: Int64,
        w_s1: Int64,
        cache_page_stride: Int64,
        num_pages: Int64,
        pt_s0: Int64,
        pt_s1: Int64,
        pt_width: Int64,
        pv_s0: Int64,
        pv_s1: Int64,
        pb_s0: Int64,
        pb_s1: Int64,
    ):
        smem = cutlass.memory.SmemAllocator()
        smem_buf = smem.allocate_tensor(
            cutlass.Uint32, cute.make_layout((self.smem_bytes // 4,)), 16
        )
        smem_base = shared_ptr_to_u32(smem_buf.iterator)

        k_smem0 = smem_base
        sc_smem = smem_base + Int32(32768)
        tok_v_base = smem_base + Int32(33280)
        tok_i_base = smem_base + Int32(37376)
        hist_addr = smem_base + Int32(41472)
        scalars_addr = smem_base + Int32(42496)
        tcnt_addr = scalars_addr + Int32(16)
        bcnt_addr = scalars_addr + Int32(20)
        blk_v_base = smem_base + Int32(42624)
        blk_i_base = smem_base + Int32(51840)

        tx_raw, _, _ = cute.arch.thread_idx()
        row_raw, part_raw, _ = cute.arch.block_idx()
        tx = Int32(tx_raw)
        row = Int64(row_raw)
        part_id = Int64(part_raw)

        pad_sent = u32_as_f32(Uint32(_PAD_SENTINEL_BITS))
        neg_inf = u32_as_f32(Uint32(_NEG_INF_BITS))
        pos_max = u32_as_f32(Uint32(_POS_MAX_BITS))
        pos_inf = u32_as_f32(Uint32(_POS_INF_BITS))

        cap = pt_width * Int64(self.page_size)
        cache_len = Int64(_ld_global_nc_i32(Int64(lengths_ptr.toint()) + row * Int64(4)))
        if cache_len < Int64(0):
            cache_len = Int64(0)
        if cache_len > cap:
            cache_len = cap

        if cutlass.const_expr(self.produce_blocks):
            if part_id == Int64(0) and tx == Int32(0):
                ml_w = Int32(self.num_parts * 2048) if cache_len > Int64(16384) else Int32(0)
                _st_global_i32(Int64(blk_mlen_ptr.toint()) + row * Int64(4), ml_w)

        pv_base = Int64(pv_ptr.toint())
        pi_base = Int64(pi_ptr.toint())
        pbv_base = Int64(pbv_ptr.toint())
        pbi_base = Int64(pbi_ptr.toint())
        pages_base = Int64(pages_ptr.toint())

        num_tiles = (cache_len + Int64(63)) // Int64(64)
        q_div = num_tiles // Int64(self.num_parts)
        rem = num_tiles - q_div * Int64(self.num_parts)
        min_pr = part_id if part_id < rem else rem
        t_begin = part_id * q_div + min_pr
        t_end = t_begin + q_div + (Int64(1) if part_id < rem else Int64(0))

        is_short_bypass = self.short_ctx_bypass and (cache_len <= Int64(512))
        if is_short_bypass:
            if part_id == Int64(0):
                t_in = Int64(tx) < cache_len
                l_page = Int64(tx) // Int64(self.page_size)
                in_pt_s = l_page < pt_width
                p_s = (
                    _ld_global_nc_i32(pages_base + (row * pt_s0 + l_page * pt_s1) * Int64(4))
                    if (t_in and in_pt_s)
                    else Int32(-1)
                )
                v_ok = t_in and in_pt_s and (p_s >= Int32(0)) and (Int64(p_s) < num_pages)
                off = (row * pv_s0 + Int64(tx)) * Int64(4)
                _st_global_f32(pv_base + off, Float32(0.0) if v_ok else pad_sent)
                _st_global_i32(pi_base + off, tx if v_ok else Int32(-1))
                if cutlass.const_expr(self.produce_blocks):
                    nb = (cache_len + Int64(7)) // Int64(8)
                    for s in cutlass.range_constexpr(4):
                        bi = tx + Int32(s * 512)
                        off_b = (row * pb_s0 + Int64(bi)) * Int64(4)
                        _st_global_f32(
                            pbv_base + off_b, Float32(0.0) if Int64(bi) < nb else pad_sent
                        )
                        _st_global_i32(pbi_base + off_b, bi if Int64(bi) < nb else Int32(-1))
            else:
                off = (row * pv_s0 + part_id * pv_s1 + Int64(tx)) * Int64(4)
                _st_global_f32(pv_base + off, pad_sent)
                _st_global_i32(pi_base + off, Int32(-1))
                if cutlass.const_expr(self.produce_blocks):
                    for s in cutlass.range_constexpr(4):
                        bi = tx + Int32(s * 512)
                        off_b = (row * pb_s0 + part_id * pb_s1 + Int64(bi)) * Int64(4)
                        _st_global_f32(pbv_base + off_b, pad_sent)
                        _st_global_i32(pbi_base + off_b, Int32(-1))
        elif t_begin >= t_end:
            off = (row * pv_s0 + part_id * pv_s1 + Int64(tx)) * Int64(4)
            _st_global_f32(pv_base + off, pad_sent)
            _st_global_i32(pi_base + off, Int32(-1))
            if cutlass.const_expr(self.produce_blocks):
                for s in cutlass.range_constexpr(4):
                    bi = tx + Int32(s * 512)
                    off_b = (row * pb_s0 + part_id * pb_s1 + Int64(bi)) * Int64(4)
                    _st_global_f32(pbv_base + off_b, pad_sent)
                    _st_global_i32(pbi_base + off_b, Int32(-1))
        else:
            # 16 warps = 2 head-halves x 8 key-tiles (8 keys each)
            warp = tx >> Int32(5)
            lane = tx & Int32(31)
            h_half = warp >> Int32(3)
            n_tile = warp & Int32(7)
            gid = lane >> Int32(2)
            tig = lane & Int32(3)

            q_base = Int64(q_ptr.toint())
            h0 = h_half * Int32(16) + gid
            h1 = h0 + Int32(8)
            q_row_addr0 = q_base + (row * q_s0 + Int64(h0) * q_s1) * Int64(2)
            q_row_addr1 = q_base + (row * q_s0 + Int64(h1) * q_s1) * Int64(2)
            q_a0 = cute.make_rmem_tensor((8,), Uint32)
            q_a1 = cute.make_rmem_tensor((8,), Uint32)
            q_a2 = cute.make_rmem_tensor((8,), Uint32)
            q_a3 = cute.make_rmem_tensor((8,), Uint32)
            for ks in cutlass.range_constexpr(8):
                col0 = Int64(ks * 16) + Int64(tig * 2)
                col2 = col0 + Int64(8)
                q_a0[ks] = ld_global_nc_u32(q_row_addr0 + col0 * Int64(2))
                q_a1[ks] = ld_global_nc_u32(q_row_addr1 + col0 * Int64(2))
                q_a2[ks] = ld_global_nc_u32(q_row_addr0 + col2 * Int64(2))
                q_a3[ks] = ld_global_nc_u32(q_row_addr1 + col2 * Int64(2))

            w_base = Int64(w_ptr.toint())
            w_h0 = _load_weight_f32(w_base, row, h0, w_s0, w_s1, self.w_is_f32)
            w_h1 = _load_weight_f32(w_base, row, h1, w_s0, w_s1, self.w_is_f32)

            if tx == Int32(0):
                st_shared_i32(tcnt_addr, Int32(0))
                st_shared_i32(bcnt_addr, Int32(0))
            tcut = Uint32(0)
            ttr = Int32(0)
            bcut = Uint32(0)
            btr = Int32(0)
            need_blk = self.produce_blocks and (cache_len > Int64(16384))
            cute.arch.sync_threads()

            cache_base = Int64(cache_ptr.toint())
            k_row_a = tx >> Int32(4)          # 0..31
            k_row_b = k_row_a + Int32(32)     # 32..63
            k_vec = tx & Int32(15)
            k_off_a = k_row_a * Int32(256) + (k_vec ^ (k_row_a & Int32(7))) * Int32(16)
            k_off_b = k_row_b * Int32(256) + (k_vec ^ (k_row_b & Int32(7))) * Int32(16)

            k_row = n_tile * Int32(8) + gid
            swz_k = k_row & Int32(7)

            tile = t_begin
            stage = Int32(0)
            t0_start = tile * Int64(64)
            if cutlass.const_expr(self.page_aligned_64):
                lp0 = t0_start // Int64(self.page_size)
                lt0 = t0_start - lp0 * Int64(self.page_size)
                p0 = (
                    _ld_global_nc_i32(pages_base + (row * pt_s0 + lp0 * pt_s1) * Int64(4))
                    if (lp0 < pt_width)
                    else Int32(-1)
                )
                cur_p_ok = (p0 >= Int32(0)) and (Int64(p0) < num_pages)
                pa = Int32(1) if (cur_p_ok and (t0_start + Int64(k_row_a) < cache_len)) else Int32(0)
                pb = Int32(1) if (cur_p_ok and (t0_start + Int64(k_row_b) < cache_len)) else Int32(0)
                sp = Int64(p0 if cur_p_ok else Int32(0))
                ga = (
                    cache_base
                    + (sp * cache_page_stride + (lt0 + Int64(k_row_a)) * Int64(128)) * Int64(2)
                    + Int64(k_vec * 16)
                )
                gb = (
                    cache_base
                    + (sp * cache_page_stride + (lt0 + Int64(k_row_b)) * Int64(128)) * Int64(2)
                    + Int64(k_vec * 16)
                )
                _cp_async_cg_16_pred(k_smem0 + k_off_a, ga, pa)
                _cp_async_cg_16_pred(k_smem0 + k_off_b, gb, pb)
            else:
                cur_p_ok = True
                ta = t0_start + Int64(k_row_a)
                tb = t0_start + Int64(k_row_b)
                lpa = ta // Int64(self.page_size)
                lta = ta - lpa * Int64(self.page_size)
                ppa = (
                    _ld_global_nc_i32(pages_base + (row * pt_s0 + lpa * pt_s1) * Int64(4))
                    if (ta < cache_len and lpa < pt_width)
                    else Int32(-1)
                )
                oka = (ta < cache_len) and (ppa >= Int32(0)) and (Int64(ppa) < num_pages)
                ga = (
                    cache_base
                    + (Int64(ppa if oka else Int32(0)) * cache_page_stride + lta * Int64(128))
                    * Int64(2)
                    + Int64(k_vec * 16)
                )
                _cp_async_cg_16_pred(k_smem0 + k_off_a, ga, Int32(1) if oka else Int32(0))
                lpb = tb // Int64(self.page_size)
                ltb = tb - lpb * Int64(self.page_size)
                ppb = (
                    _ld_global_nc_i32(pages_base + (row * pt_s0 + lpb * pt_s1) * Int64(4))
                    if (tb < cache_len and lpb < pt_width)
                    else Int32(-1)
                )
                okb = (tb < cache_len) and (ppb >= Int32(0)) and (Int64(ppb) < num_pages)
                gb = (
                    cache_base
                    + (Int64(ppb if okb else Int32(0)) * cache_page_stride + ltb * Int64(128))
                    * Int64(2)
                    + Int64(k_vec * 16)
                )
                _cp_async_cg_16_pred(k_smem0 + k_off_b, gb, Int32(1) if okb else Int32(0))
            _cp_async_commit()

            while tile < t_end:
                tile_start = tile * Int64(64)
                next_tile = tile + Int64(1)
                next_stage = Int32(1) - stage
                next_p_ok = False
                if next_tile < t_end:
                    nt_start = next_tile * Int64(64)
                    dst_k = k_smem0 + next_stage * Int32(16384)
                    if cutlass.const_expr(self.page_aligned_64):
                        nlp = nt_start // Int64(self.page_size)
                        nlt = nt_start - nlp * Int64(self.page_size)
                        np = (
                            _ld_global_nc_i32(pages_base + (row * pt_s0 + nlp * pt_s1) * Int64(4))
                            if (nlp < pt_width)
                            else Int32(-1)
                        )
                        next_p_ok = (np >= Int32(0)) and (Int64(np) < num_pages)
                        npa = (
                            Int32(1)
                            if (next_p_ok and (nt_start + Int64(k_row_a) < cache_len))
                            else Int32(0)
                        )
                        npb = (
                            Int32(1)
                            if (next_p_ok and (nt_start + Int64(k_row_b) < cache_len))
                            else Int32(0)
                        )
                        nsp = Int64(np if next_p_ok else Int32(0))
                        nga = (
                            cache_base
                            + (nsp * cache_page_stride + (nlt + Int64(k_row_a)) * Int64(128))
                            * Int64(2)
                            + Int64(k_vec * 16)
                        )
                        ngb = (
                            cache_base
                            + (nsp * cache_page_stride + (nlt + Int64(k_row_b)) * Int64(128))
                            * Int64(2)
                            + Int64(k_vec * 16)
                        )
                        _cp_async_cg_16_pred(dst_k + k_off_a, nga, npa)
                        _cp_async_cg_16_pred(dst_k + k_off_b, ngb, npb)
                    else:
                        next_p_ok = True
                        nta = nt_start + Int64(k_row_a)
                        ntb = nt_start + Int64(k_row_b)
                        nlpa = nta // Int64(self.page_size)
                        nlta = nta - nlpa * Int64(self.page_size)
                        nppa = (
                            _ld_global_nc_i32(pages_base + (row * pt_s0 + nlpa * pt_s1) * Int64(4))
                            if (nta < cache_len and nlpa < pt_width)
                            else Int32(-1)
                        )
                        noka = (nta < cache_len) and (nppa >= Int32(0)) and (Int64(nppa) < num_pages)
                        nga = (
                            cache_base
                            + (
                                Int64(nppa if noka else Int32(0)) * cache_page_stride
                                + nlta * Int64(128)
                            )
                            * Int64(2)
                            + Int64(k_vec * 16)
                        )
                        _cp_async_cg_16_pred(dst_k + k_off_a, nga, Int32(1) if noka else Int32(0))
                        nlpb = ntb // Int64(self.page_size)
                        nltb = ntb - nlpb * Int64(self.page_size)
                        nppb = (
                            _ld_global_nc_i32(pages_base + (row * pt_s0 + nlpb * pt_s1) * Int64(4))
                            if (ntb < cache_len and nlpb < pt_width)
                            else Int32(-1)
                        )
                        nokb = (ntb < cache_len) and (nppb >= Int32(0)) and (Int64(nppb) < num_pages)
                        ngb = (
                            cache_base
                            + (
                                Int64(nppb if nokb else Int32(0)) * cache_page_stride
                                + nltb * Int64(128)
                            )
                            * Int64(2)
                            + Int64(k_vec * 16)
                        )
                        _cp_async_cg_16_pred(dst_k + k_off_b, ngb, Int32(1) if nokb else Int32(0))
                    _cp_async_commit()
                    _cp_async_wait_1()
                else:
                    _cp_async_wait_0()
                cute.arch.sync_threads()

                cur_k_smem = k_smem0 + stage * Int32(16384)
                d0 = Float32(0.0)
                d1 = Float32(0.0)
                d2 = Float32(0.0)
                d3 = Float32(0.0)
                for ks in cutlass.range_constexpr(8):
                    ch0 = Int32(2 * ks) ^ swz_k
                    ch1 = Int32(2 * ks + 1) ^ swz_k
                    in_ch = tig * Int32(4)
                    b0 = ld_shared_u32(
                        cur_k_smem + k_row * Int32(256) + ch0 * Int32(16) + in_ch
                    )
                    b1 = ld_shared_u32(
                        cur_k_smem + k_row * Int32(256) + ch1 * Int32(16) + in_ch
                    )
                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        d0,
                        d1,
                        d2,
                        d3,
                        Uint32(q_a0[ks]),
                        Uint32(q_a1[ks]),
                        Uint32(q_a2[ks]),
                        Uint32(q_a3[ks]),
                        b0,
                        b1,
                    )
                sk0 = _relu_f32(d0) * w_h0 + _relu_f32(d2) * w_h1
                sk1 = _relu_f32(d1) * w_h0 + _relu_f32(d3) * w_h1
                sk0 = sk0 + cute.arch.shuffle_sync_bfly(sk0, 16)
                sk1 = sk1 + cute.arch.shuffle_sync_bfly(sk1, 16)
                sk0 = sk0 + cute.arch.shuffle_sync_bfly(sk0, 8)
                sk1 = sk1 + cute.arch.shuffle_sync_bfly(sk1, 8)
                sk0 = sk0 + cute.arch.shuffle_sync_bfly(sk0, 4)
                sk1 = sk1 + cute.arch.shuffle_sync_bfly(sk1, 4)
                if gid == Int32(0):
                    base_sc = sc_smem + (h_half * Int32(64) + n_tile * Int32(8)) * Int32(4)
                    st_shared_f32(base_sc + (tig * Int32(2)) * Int32(4), sk0)
                    st_shared_f32(base_sc + (tig * Int32(2) + Int32(1)) * Int32(4), sk1)
                cute.arch.sync_threads()

                if tx < Int32(32):
                    ln = tx
                    t_pos0 = tile_start + Int64(ln)
                    t_pos1 = tile_start + Int64(32) + Int64(ln)
                    if cutlass.const_expr(self.page_aligned_64):
                        v0_ok = cur_p_ok and (t_pos0 < cache_len)
                        v1_ok = cur_p_ok and (t_pos1 < cache_len)
                    else:
                        lp_c0 = t_pos0 // Int64(self.page_size)
                        pp_c0 = (
                            _ld_global_nc_i32(pages_base + (row * pt_s0 + lp_c0 * pt_s1) * Int64(4))
                            if (t_pos0 < cache_len and lp_c0 < pt_width)
                            else Int32(-1)
                        )
                        v0_ok = (t_pos0 < cache_len) and (pp_c0 >= Int32(0)) and (Int64(pp_c0) < num_pages)
                        lp_c1 = t_pos1 // Int64(self.page_size)
                        pp_c1 = (
                            _ld_global_nc_i32(pages_base + (row * pt_s0 + lp_c1 * pt_s1) * Int64(4))
                            if (t_pos1 < cache_len and lp_c1 < pt_width)
                            else Int32(-1)
                        )
                        v1_ok = (t_pos1 < cache_len) and (pp_c1 >= Int32(0)) and (Int64(pp_c1) < num_pages)

                    sc0 = neg_inf
                    sc1 = neg_inf
                    pass0 = Int32(0)
                    pass1 = Int32(0)
                    if v0_ok:
                        s0_raw = ld_shared_f32(sc_smem + ln * Int32(4)) + ld_shared_f32(
                            sc_smem + (Int32(64) + ln) * Int32(4)
                        )
                        sc0 = _sanitize_tok_score(s0_raw, neg_inf)
                        if (ttr == Int32(0)) or (_convert_to_uint32(sc0) > tcut):
                            pass0 = Int32(1)
                    if v1_ok:
                        s1_raw = ld_shared_f32(
                            sc_smem + (Int32(32) + ln) * Int32(4)
                        ) + ld_shared_f32(sc_smem + (Int32(96) + ln) * Int32(4))
                        sc1 = _sanitize_tok_score(s1_raw, neg_inf)
                        if (ttr == Int32(0)) or (_convert_to_uint32(sc1) > tcut):
                            pass1 = Int32(1)

                    lmask = _lane_mask_lt()
                    m0 = _ballot_sync_i32(pass0)
                    c0_w = _popc_u32(m0)
                    r0_w = _popc_u32(m0 & lmask)
                    m1 = _ballot_sync_i32(pass1)
                    c1_w = _popc_u32(m1)
                    r1_w = _popc_u32(m1 & lmask)

                    t_base_l0 = ld_shared_i32(tcnt_addr) if ln == Int32(0) else Int32(0)
                    t_base_cnt = cute.arch.shuffle_sync(t_base_l0, 0)
                    if ln == Int32(0):
                        st_shared_i32(tcnt_addr, t_base_cnt + c0_w + c1_w)
                    if pass0 != Int32(0):
                        p_out = t_base_cnt + r0_w
                        st_shared_f32(tok_v_base + p_out * Int32(4), sc0)
                        st_shared_i32(tok_i_base + p_out * Int32(4), Int32(t_pos0))
                    if pass1 != Int32(0):
                        p_out = t_base_cnt + c0_w + r1_w
                        st_shared_f32(tok_v_base + p_out * Int32(4), sc1)
                        st_shared_i32(tok_i_base + p_out * Int32(4), Int32(t_pos1))

                    if cutlass.const_expr(self.produce_blocks):
                        if need_blk:
                            bm0 = sc0
                            bm1 = sc1
                            bm0 = fmax_f32(bm0, cute.arch.shuffle_sync_bfly(bm0, 4))
                            bm1 = fmax_f32(bm1, cute.arch.shuffle_sync_bfly(bm1, 4))
                            bm0 = fmax_f32(bm0, cute.arch.shuffle_sync_bfly(bm0, 2))
                            bm1 = fmax_f32(bm1, cute.arch.shuffle_sync_bfly(bm1, 2))
                            bm0 = fmax_f32(bm0, cute.arch.shuffle_sync_bfly(bm0, 1))
                            bm1 = fmax_f32(bm1, cute.arch.shuffle_sync_bfly(bm1, 1))
                            nb_i = (cache_len + Int64(7)) // Int64(8)
                            newest_i = (cache_len - Int64(1)) // Int64(8)
                            is_blk_lane = (ln & Int32(7)) == Int32(0)
                            b0_id = (tile_start >> Int64(3)) + Int64(ln >> Int32(3))
                            b1_id = b0_id + Int64(4)
                            val_b0 = (
                                pos_inf
                                if (b0_id == newest_i)
                                else _sanitize_blk_score(bm0, neg_inf, pos_max)
                            )
                            val_b1 = (
                                pos_inf
                                if (b1_id == newest_i)
                                else _sanitize_blk_score(bm1, neg_inf, pos_max)
                            )
                            bp0 = (
                                Int32(1)
                                if (
                                    is_blk_lane
                                    and b0_id < nb_i
                                    and ((btr == Int32(0)) or (_convert_to_uint32(val_b0) > bcut))
                                )
                                else Int32(0)
                            )
                            bp1 = (
                                Int32(1)
                                if (
                                    is_blk_lane
                                    and b1_id < nb_i
                                    and ((btr == Int32(0)) or (_convert_to_uint32(val_b1) > bcut))
                                )
                                else Int32(0)
                            )
                            mb0 = _ballot_sync_i32(bp0)
                            cb0 = _popc_u32(mb0)
                            rb0 = _popc_u32(mb0 & lmask)
                            mb1 = _ballot_sync_i32(bp1)
                            cb1 = _popc_u32(mb1)
                            rb1 = _popc_u32(mb1 & lmask)
                            b_base_l0 = ld_shared_i32(bcnt_addr) if ln == Int32(0) else Int32(0)
                            b_base_cnt = cute.arch.shuffle_sync(b_base_l0, 0)
                            if ln == Int32(0):
                                st_shared_i32(bcnt_addr, b_base_cnt + cb0 + cb1)
                            if bp0 != Int32(0):
                                pb_out = b_base_cnt + rb0
                                st_shared_f32(blk_v_base + pb_out * Int32(4), val_b0)
                                st_shared_i32(blk_i_base + pb_out * Int32(4), Int32(b0_id))
                            if bp1 != Int32(0):
                                pb_out = b_base_cnt + cb0 + rb1
                                st_shared_f32(blk_v_base + pb_out * Int32(4), val_b1)
                                st_shared_i32(blk_i_base + pb_out * Int32(4), Int32(b1_id))
                cute.arch.sync_threads()

                tc = ld_shared_i32(tcnt_addr)
                if tc >= Int32(960):
                    tcut = _radix_select_exact_f32_stable_smem(
                        tok_v_base, tok_i_base, tc, 512, 1024, 512, tx, hist_addr, scalars_addr
                    )
                    ttr = Int32(1)
                    if tx == Int32(0):
                        st_shared_i32(tcnt_addr, Int32(512))
                    cute.arch.sync_threads()

                if cutlass.const_expr(self.produce_blocks):
                    bc = ld_shared_i32(bcnt_addr)
                    if bc >= Int32(2296):
                        bcut = _radix_select_exact_f32_stable_smem(
                            blk_v_base,
                            blk_i_base,
                            bc,
                            2048,
                            2304,
                            512,
                            tx,
                            hist_addr,
                            scalars_addr,
                        )
                        btr = Int32(1)
                        if tx == Int32(0):
                            st_shared_i32(bcnt_addr, Int32(2048))
                        cute.arch.sync_threads()

                tile = next_tile
                stage = next_stage
                cur_p_ok = next_p_ok

            cn = ld_shared_i32(tcnt_addr)
            if cn > Int32(512):
                _radix_select_exact_f32_stable_smem(
                    tok_v_base, tok_i_base, cn, 512, 1024, 512, tx, hist_addr, scalars_addr
                )
                cn = Int32(512)
            off = (row * pv_s0 + part_id * pv_s1 + Int64(tx)) * Int64(4)
            if tx < cn:
                _st_global_f32(pv_base + off, ld_shared_f32(tok_v_base + tx * Int32(4)))
                _st_global_i32(pi_base + off, ld_shared_i32(tok_i_base + tx * Int32(4)))
            else:
                _st_global_f32(pv_base + off, pad_sent)
                _st_global_i32(pi_base + off, Int32(-1))

            if cutlass.const_expr(self.produce_blocks):
                if not need_blk:
                    nb = (cache_len + Int64(7)) // Int64(8)
                    for s in cutlass.range_constexpr(4):
                        bi = tx + Int32(s * 512)
                        off_b = (row * pb_s0 + part_id * pb_s1 + Int64(bi)) * Int64(4)
                        if part_id == Int64(0) and Int64(bi) < nb:
                            _st_global_f32(pbv_base + off_b, Float32(0.0))
                            _st_global_i32(pbi_base + off_b, bi)
                        else:
                            _st_global_f32(pbv_base + off_b, pad_sent)
                            _st_global_i32(pbi_base + off_b, Int32(-1))
                else:
                    bcn = ld_shared_i32(bcnt_addr)
                    if bcn > Int32(2048):
                        _radix_select_exact_f32_stable_smem(
                            blk_v_base,
                            blk_i_base,
                            bcn,
                            2048,
                            2304,
                            512,
                            tx,
                            hist_addr,
                            scalars_addr,
                        )
                        bcn = Int32(2048)
                    for s in cutlass.range_constexpr(4):
                        bi = tx + Int32(s * 512)
                        off_b = (row * pb_s0 + part_id * pb_s1 + Int64(bi)) * Int64(4)
                        if bi < bcn:
                            _st_global_f32(
                                pbv_base + off_b, ld_shared_f32(blk_v_base + bi * Int32(4))
                            )
                            _st_global_i32(
                                pbi_base + off_b, ld_shared_i32(blk_i_base + bi * Int32(4))
                            )
                        else:
                            _st_global_f32(pbv_base + off_b, pad_sent)
                            _st_global_i32(pbi_base + off_b, Int32(-1))


# =============================================================================
# Preparation Contract, Compilation, and Custom Ops (ignition export + standalone)
# =============================================================================


def select_bf16_cute_schedule(
    *,
    rows: int,
    pt_width: int,
    page_size: int,
    produce_candidates: bool,
    consume_candidates: bool,
) -> tuple[str, int]:
    """Choose the SM120 CuTeDSL kernel variant and partition count."""
    if consume_candidates:
        return "consume", 1

    page_aligned_64 = page_size >= 64 and page_size % 64 == 0
    max_blocks = (pt_width * page_size + 7) // 8

    if not produce_candidates:
        if page_aligned_64 and rows >= 4 and rows % 4 == 0:
            if rows <= 8:
                parts = 64
            elif rows <= 16:
                parts = 32
            elif rows <= 32:
                parts = 16
            elif rows <= 128:
                parts = 4
            else:
                parts = 1
            return "q4_tok", parts
        if rows <= 2:
            parts = 64
        elif rows <= 6:
            parts = 32
        elif rows <= 16:
            parts = 16
        elif rows <= 128:
            parts = 4
        else:
            parts = 1
        return "q1_tok", parts

    # produce_candidates=True (L20)
    if page_aligned_64 and rows >= 4 and rows % 4 == 0 and rows * max_blocks <= _FLAT_BLK_ELEM_LIMIT:
        if rows <= 8:
            parts = 64
        elif rows <= 16:
            parts = 32
        elif rows <= 32:
            parts = 16
        else:
            parts = 4
        return "q4_flat_blk", parts

    if page_aligned_64 and rows >= 2 and rows % 2 == 0:
        if rows >= 256:
            parts = 1
        elif rows >= 64:
            parts = 4
        elif rows >= 16:
            parts = 8
        else:
            parts = 16
        return "q2_blk", parts

    if rows <= 2:
        parts = 32
    elif rows <= 8:
        parts = 16
    elif rows <= 64:
        parts = 4
    else:
        parts = 1
    return "q1_blk", parts


@dataclass(frozen=True)
class BF16CuteIndexerQuery:
    variant: str  # "consume" | "q4_tok" | "q4_flat_blk" | "q2_blk" | "q1_tok" | "q1_blk"
    num_parts: int
    page_size: int
    w_is_f32: bool
    short_ctx_bypass: bool
    topk: int = 512


BF16_CUTE_INDEXER_CONTRACT = native_contract(
    component_id="flare.bf16_dsa_indexer_cute",
    query_type=BF16CuteIndexerQuery,
    tactics=lambda q: ("sm120_cute",),
    semantic_version=2,
)


def _compile_row_topk_launcher(
    ordinal: int,
    *,
    topk: int,
    has_gather: bool,
    write_values: bool = True,
    stable_ties: bool = True,
):
    from torch._subclasses.fake_tensor import FakeTensorMode

    device = torch.device("cuda", ordinal)
    launchers: dict[tuple[object, ...], object] = {}
    width = max(topk, 4096)
    with torch.cuda.device(device), FakeTensorMode(), compile_only_launches():
        scores = torch.empty((4, width), dtype=torch.float32, device=device)
        lengths = torch.empty((4,), dtype=torch.int32, device=device)
        gather = torch.empty((4, width), dtype=torch.int32, device=device) if has_gather else None
        out_v = torch.empty((4, topk), dtype=torch.float32, device=device)
        out_i = torch.empty((4, topk), dtype=torch.int32, device=device)
        run_row_topk(
            row_logits=scores,
            lengths=lengths,
            topk=topk,
            output_values=out_v,
            output_indices=out_i,
            output_gather_table=gather,
            write_values=write_values,
            stable_ties=stable_ties,
            launcher_sink=launchers,
        )
    key = ("row", bool(has_gather), bool(write_values), False, bool(stable_ties))
    return launchers[key]


@program_cache(scope="preparation")
def compile_bf16_cute_indexer(payload, tactic, ordinal):
    del tactic
    q = BF16CuteIndexerQuery(**dict(payload))
    programs: dict[str, object] = {}
    p16 = lambda t: make_ptr(t, 256, cute.AddressSpace.gmem, assumed_align=16)
    p4 = lambda t: make_ptr(t, 256, cute.AddressSpace.gmem, assumed_align=4)
    w_ct = Float32 if q.w_is_f32 else BFloat16
    w_align = 4 if q.w_is_f32 else 2
    pw = make_ptr(w_ct, 256, cute.AddressSpace.gmem, assumed_align=w_align)

    with torch.cuda.device(ordinal):
        stream = current_cuda_stream()
        if q.variant == "consume":
            programs["tok_topk"] = _compile_row_topk_launcher(
                ordinal, topk=q.topk, has_gather=True, write_values=True, stable_ties=True
            )
            return programs

        if q.variant in ("q4_tok", "q4_flat_blk"):
            write_flat_blk = q.variant == "q4_flat_blk"
            kern = BF16Q4FusedScanKernel(
                num_parts=q.num_parts,
                page_size=q.page_size,
                w_is_f32=q.w_is_f32,
                short_ctx_bypass=q.short_ctx_bypass,
                write_flat_blocks=write_flat_blk,
            )
            key = (q.variant, q.num_parts, q.page_size, q.w_is_f32, q.short_ctx_bypass)
            programs["scan"] = b12x_compile(
                kern,
                p16(BFloat16),
                pw,
                p16(BFloat16),
                p4(Int32),
                p4(Int32),
                p4(Float32),
                p4(Int32),
                p4(Float32),
                p4(Int32),
                Int64(4096),
                Int64(128),
                Int64(32),
                Int64(1),
                Int64(8192),
                Int64(64),
                Int64(64),
                Int64(1),
                Int64(64),
                Int64(q.num_parts * 512),
                Int64(512),
                Int64(512),
                Int32(1),
                stream,
                compile_spec=KernelCompileSpec.from_key("flare.bf16_indexer_q4", 5, key),
            )
            if q.num_parts > 1:
                programs["tok_topk"] = _compile_row_topk_launcher(
                    ordinal, topk=q.topk, has_gather=True, write_values=True, stable_ties=True
                )
            if write_flat_blk:
                programs["blk_topk"] = _compile_row_topk_launcher(
                    ordinal, topk=2048, has_gather=False, write_values=True, stable_ties=True
                )
            return programs

        if q.variant == "q2_blk":
            kern = BF16Q2BlockScanKernel(
                num_parts=q.num_parts,
                page_size=q.page_size,
                w_is_f32=q.w_is_f32,
                short_ctx_bypass=q.short_ctx_bypass,
            )
            key = (q.variant, q.num_parts, q.page_size, q.w_is_f32, q.short_ctx_bypass)
            programs["scan"] = b12x_compile(
                kern,
                p16(BFloat16),
                pw,
                p16(BFloat16),
                p4(Int32),
                p4(Int32),
                p4(Float32),
                p4(Int32),
                p4(Float32),
                p4(Int32),
                p4(Int32),
                Int64(4096),
                Int64(128),
                Int64(32),
                Int64(1),
                Int64(8192),
                Int64(64),
                Int64(64),
                Int64(1),
                Int64(64),
                Int64(q.num_parts * 512),
                Int64(512),
                Int64(q.num_parts * 2048),
                Int64(2048),
                Int32(1),
                stream,
                compile_spec=KernelCompileSpec.from_key("flare.bf16_indexer_q2blk", 5, key),
            )
            if q.num_parts > 1:
                programs["tok_topk"] = _compile_row_topk_launcher(
                    ordinal, topk=q.topk, has_gather=True, write_values=True, stable_ties=True
                )
                programs["blk_topk"] = _compile_row_topk_launcher(
                    ordinal, topk=2048, has_gather=True, write_values=True, stable_ties=True
                )
            return programs

        # q1_tok or q1_blk
        prod_blk = q.variant == "q1_blk"
        kern = BF16Q1FusedScanKernel(
            num_parts=q.num_parts,
            page_size=q.page_size,
            w_is_f32=q.w_is_f32,
            short_ctx_bypass=q.short_ctx_bypass,
            produce_blocks=prod_blk,
        )
        key = (q.variant, q.num_parts, q.page_size, q.w_is_f32, q.short_ctx_bypass)
        programs["scan"] = b12x_compile(
            kern,
            p16(BFloat16),
            pw,
            p16(BFloat16),
            p4(Int32),
            p4(Int32),
            p4(Float32),
            p4(Int32),
            p4(Float32),
            p4(Int32),
            p4(Int32),
            Int64(4096),
            Int64(128),
            Int64(32),
            Int64(1),
            Int64(8192),
            Int64(64),
            Int64(64),
            Int64(1),
            Int64(64),
            Int64(q.num_parts * 512),
            Int64(512),
            Int64(q.num_parts * 2048),
            Int64(2048),
            Int32(1),
            stream,
            compile_spec=KernelCompileSpec.from_key("flare.bf16_indexer_q1", 5, key),
        )
        if q.num_parts > 1:
            programs["tok_topk"] = _compile_row_topk_launcher(
                ordinal, topk=q.topk, has_gather=True, write_values=True, stable_ties=True
            )
            if prod_blk:
                programs["blk_topk"] = _compile_row_topk_launcher(
                    ordinal, topk=2048, has_gather=True, write_values=True, stable_ties=True
                )
        return programs


def _check_runtime_ptr(tensor: torch.Tensor, align: int, label: str) -> None:
    if tensor.data_ptr() % align != 0:
        raise ValueError(
            f"BF16 CuTe indexer requires {align}-byte aligned {label}, got ptr={tensor.data_ptr():#x}"
        )


@dataclass(frozen=True)
class BF16CuteIndexerState:
    query: BF16CuteIndexerQuery
    programs: dict[str, object]

    def run_scan_q4(
        self,
        q: torch.Tensor,
        w: torch.Tensor,
        cache_bf16: torch.Tensor,
        pages: torch.Tensor,
        lengths: torch.Tensor,
        pv: torch.Tensor,
        pi: torch.Tensor,
        blk_sc: torch.Tensor,
        blk_len: torch.Tensor,
    ) -> None:
        w_ct = Float32 if self.query.w_is_f32 else BFloat16
        w_align = 4 if self.query.w_is_f32 else 2
        same_operand_device(
            q, w, cache_bf16, pages, lengths, pv, pi, blk_sc, blk_len,
            op_name="BF16 CuTe indexer",
            require_cuda=True,
        )
        _check_runtime_ptr(q, 16, "query")
        _check_runtime_ptr(w, w_align, "weights")
        _check_runtime_ptr(cache_bf16, 16, "index_k_cache")
        _check_runtime_ptr(pages, 4, "page_table")
        with cuda_device_context(q.device, tensor=q):
            run_compiled(
                self.programs["scan"],
                (
                    make_ptr(BFloat16, q.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                    make_ptr(w_ct, w.data_ptr(), cute.AddressSpace.gmem, assumed_align=w_align),
                    make_ptr(
                        BFloat16, cache_bf16.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                    ),
                    make_ptr(Int32, pages.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(Int32, lengths.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(Float32, pv.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(Int32, pi.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(Float32, blk_sc.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(Int32, blk_len.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                    Int64(q.stride(0)),
                    Int64(q.stride(1)),
                    Int64(w.stride(0)),
                    Int64(w.stride(1)),
                    Int64(cache_bf16.stride(0)),
                    Int64(cache_bf16.shape[0]),
                    Int64(pages.stride(0)),
                    Int64(pages.stride(1)),
                    Int64(pages.shape[1]),
                    Int64(pv.stride(0)),
                    Int64(pv.stride(1)),
                    Int64(blk_sc.stride(0)) if blk_sc.ndim == 2 else Int64(0),
                    Int32(q.shape[0] // 4),
                    current_cuda_stream(),
                ),
            )

    def run_scan_q2_or_q1(
        self,
        q: torch.Tensor,
        w: torch.Tensor,
        cache_bf16: torch.Tensor,
        pages: torch.Tensor,
        lengths: torch.Tensor,
        pv: torch.Tensor,
        pi: torch.Tensor,
        pbv: torch.Tensor,
        pbi: torch.Tensor,
        blk_mlen: torch.Tensor,
    ) -> None:
        w_ct = Float32 if self.query.w_is_f32 else BFloat16
        w_align = 4 if self.query.w_is_f32 else 2
        same_operand_device(
            q, w, cache_bf16, pages, lengths, pv, pi, pbv, pbi, blk_mlen,
            op_name="BF16 CuTe indexer",
            require_cuda=True,
        )
        _check_runtime_ptr(q, 16, "query")
        _check_runtime_ptr(w, w_align, "weights")
        _check_runtime_ptr(cache_bf16, 16, "index_k_cache")
        _check_runtime_ptr(pages, 4, "page_table")
        grid_x = q.shape[0] // 2 if self.query.variant == "q2_blk" else q.shape[0]
        with cuda_device_context(q.device, tensor=q):
            run_compiled(
                self.programs["scan"],
                (
                    make_ptr(BFloat16, q.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                    make_ptr(w_ct, w.data_ptr(), cute.AddressSpace.gmem, assumed_align=w_align),
                    make_ptr(
                        BFloat16, cache_bf16.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                    ),
                    make_ptr(Int32, pages.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(Int32, lengths.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(Float32, pv.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(Int32, pi.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(Float32, pbv.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(Int32, pbi.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(Int32, blk_mlen.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                    Int64(q.stride(0)),
                    Int64(q.stride(1)),
                    Int64(w.stride(0)),
                    Int64(w.stride(1)),
                    Int64(cache_bf16.stride(0)),
                    Int64(cache_bf16.shape[0]),
                    Int64(pages.stride(0)),
                    Int64(pages.stride(1)),
                    Int64(pages.shape[1]),
                    Int64(pv.stride(0)),
                    Int64(pv.stride(1)),
                    Int64(pbv.stride(0)) if pbv.ndim >= 2 else Int64(0),
                    Int64(pbv.stride(1)) if pbv.ndim >= 3 else Int64(0),
                    Int32(grid_x),
                    current_cuda_stream(),
                ),
            )

    def run_row_topk_op(
        self,
        which: str,
        scores: torch.Tensor,
        lengths: torch.Tensor,
        gather_table: torch.Tensor | None,
        out_v: torch.Tensor,
        out_i: torch.Tensor,
        topk: int,
    ) -> None:
        if which not in ("tok_topk", "blk_topk") or which not in self.programs:
            raise ValueError(
                f"BF16 CuTe indexer state ({self.query.variant}) has no prepared launcher {which!r}"
            )
        expected_k = 2048 if which == "blk_topk" else self.query.topk
        if int(topk) != int(expected_k):
            raise ValueError(
                f"BF16 CuTe indexer {which} expected topk={expected_k}, got {topk}"
            )
        expected_gather = not (which == "blk_topk" and self.query.variant == "q4_flat_blk")
        if (gather_table is not None) != expected_gather:
            raise ValueError(
                f"BF16 CuTe indexer {which} gather mismatch: expected {expected_gather}"
            )
        same_operand_device(
            scores, lengths, gather_table, out_v, out_i,
            op_name="BF16 CuTe indexer",
            require_cuda=True,
        )
        with cuda_device_context(scores.device, tensor=scores):
            run_row_topk(
                row_logits=scores,
                lengths=lengths,
                topk=topk,
                output_values=out_v,
                output_indices=out_i,
                output_gather_table=gather_table,
                write_values=True,
                stable_ties=True,
                launcher=self.programs[which],
            )


def get_standalone_state(query: BF16CuteIndexerQuery, device: torch.device) -> BF16CuteIndexerState:
    resolved = torch.device(device)
    ordinal = torch.cuda.current_device() if resolved.index is None else int(resolved.index)
    key = (query, ordinal)
    with _STANDALONE_LOCK:
        state = _STANDALONE_CACHE.get(key)
        if state is None:
            raise_if_kernel_resolution_frozen(
                "cute.compile", target=compile_bf16_cute_indexer, cache_key=key
            )
            payload = BF16_CUTE_INDEXER_CONTRACT.encode_query(query)
            with torch.cuda.device(ordinal):
                programs = compile_bf16_cute_indexer(payload, "sm120_cute", ordinal)
                load_programs(programs)
            state = attach_programs(BF16CuteIndexerState(query, programs), *programs.values())
            _STANDALONE_CACHE[key] = state
        return state


def _resolve_state(
    handle: int,
    device: torch.device,
    variant: str,
    num_parts: int,
    page_size: int,
    w_is_f32: bool,
    short_ctx_bypass: bool,
    query_topk: int,
) -> BF16CuteIndexerState:
    expected = BF16CuteIndexerQuery(
        variant=variant,
        num_parts=num_parts,
        page_size=page_size,
        w_is_f32=w_is_f32,
        short_ctx_bypass=short_ctx_bypass,
        topk=query_topk,
    )
    if handle >= 0:
        plan = plan_from_handle(handle)
        state = require_prepared(plan, BF16_CUTE_INDEXER_CONTRACT.component_id, device)
        if state.query != expected:
            raise ValueError(
                f"BF16 CuTe indexer plan query mismatch: prepared {state.query}, requested {expected}"
            )
        return state
    return get_standalone_state(expected, device)


def create_bf16_cute_plan(
    query: BF16CuteIndexerQuery,
    *,
    device: torch.device,
    session,
    name: str,
):
    """Create and declare a prepared ``custom_plan`` when ``session`` supports preparation."""
    if session is None or not (
        isinstance(session, RecordedPreparationSession)
        or callable(getattr(session, "prepare", None))
    ):
        return None
    resolved = torch.device(device)
    ordinal = torch.cuda.current_device() if resolved.index is None else int(resolved.index)
    payload = BF16_CUTE_INDEXER_CONTRACT.encode_query(query)

    def materialize(selection, detected):
        with torch.cuda.device(detected.ordinal):
            programs = compile_bf16_cute_indexer(payload, selection.config.tactic, detected.ordinal)
            load_programs(programs)
        return attach_programs(BF16CuteIndexerState(query, programs), *programs.values())

    plan = custom_plan(
        contract=BF16_CUTE_INDEXER_CONTRACT,
        query=query,
        compile_jobs=lambda config, detected: (
            CompileJob.create(
                "hyperflare_recipes.components._bf16_indexer_cute:compile_bf16_cute_indexer",
                payload,
                config.tactic,
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        memory_requirements=lambda config, detected: MemoryRequirements(),
        materialize=materialize,
        device=torch.device("cuda", ordinal),
    )
    declare(
        session,
        (
            plan.request(
                name=name,
                prepare_call=lambda state: PreparedCall(run=lambda: None, owners=()),
            ),
        ),
    )
    return plan


# =============================================================================
# torch.library.custom_op Wrappers (torch.compile / CUDAGraph / export safe)
# =============================================================================


@torch.library.custom_op(
    "flare::bf16_indexer_cute_scan_q4",
    mutates_args=("pv", "pi", "blk_sc", "blk_len"),
)
def op_scan_q4(
    q: torch.Tensor,
    w: torch.Tensor,
    cache_bf16: torch.Tensor,
    pages: torch.Tensor,
    lengths: torch.Tensor,
    pv: torch.Tensor,
    pi: torch.Tensor,
    blk_sc: torch.Tensor,
    blk_len: torch.Tensor,
    handle: int,
    variant: str,
    num_parts: int,
    page_size: int,
    w_is_f32: bool,
    short_ctx_bypass: bool,
    query_topk: int,
) -> None:
    state = _resolve_state(
        handle, q.device, variant, num_parts, page_size, w_is_f32, short_ctx_bypass, query_topk
    )
    state.run_scan_q4(q, w, cache_bf16, pages, lengths, pv, pi, blk_sc, blk_len)


@op_scan_q4.register_fake
def _fake_scan_q4(
    q, w, cache_bf16, pages, lengths, pv, pi, blk_sc, blk_len,
    handle, variant, num_parts, page_size, w_is_f32, short_ctx_bypass, query_topk,
) -> None:
    return None


@torch.library.custom_op(
    "flare::bf16_indexer_cute_scan_q21",
    mutates_args=("pv", "pi", "pbv", "pbi", "blk_mlen"),
)
def op_scan_q21(
    q: torch.Tensor,
    w: torch.Tensor,
    cache_bf16: torch.Tensor,
    pages: torch.Tensor,
    lengths: torch.Tensor,
    pv: torch.Tensor,
    pi: torch.Tensor,
    pbv: torch.Tensor,
    pbi: torch.Tensor,
    blk_mlen: torch.Tensor,
    handle: int,
    variant: str,
    num_parts: int,
    page_size: int,
    w_is_f32: bool,
    short_ctx_bypass: bool,
    query_topk: int,
) -> None:
    state = _resolve_state(
        handle, q.device, variant, num_parts, page_size, w_is_f32, short_ctx_bypass, query_topk
    )
    state.run_scan_q2_or_q1(q, w, cache_bf16, pages, lengths, pv, pi, pbv, pbi, blk_mlen)


@op_scan_q21.register_fake
def _fake_scan_q21(
    q, w, cache_bf16, pages, lengths, pv, pi, pbv, pbi, blk_mlen,
    handle, variant, num_parts, page_size, w_is_f32, short_ctx_bypass, query_topk,
) -> None:
    return None


@torch.library.custom_op(
    "flare::bf16_indexer_cute_row_topk_gather",
    mutates_args=("out_v", "out_i"),
)
def op_row_topk_gather(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    gather_table: torch.Tensor,
    out_v: torch.Tensor,
    out_i: torch.Tensor,
    handle: int,
    which: str,
    variant: str,
    num_parts: int,
    page_size: int,
    w_is_f32: bool,
    short_ctx_bypass: bool,
    query_topk: int,
    topk: int,
) -> None:
    state = _resolve_state(
        handle,
        scores.device,
        variant,
        num_parts,
        page_size,
        w_is_f32,
        short_ctx_bypass,
        query_topk,
    )
    state.run_row_topk_op(which, scores, lengths, gather_table, out_v, out_i, topk)


@op_row_topk_gather.register_fake
def _fake_row_topk_gather(
    scores, lengths, gather_table, out_v, out_i,
    handle, which, variant, num_parts, page_size, w_is_f32, short_ctx_bypass, query_topk, topk,
) -> None:
    return None


@torch.library.custom_op(
    "flare::bf16_indexer_cute_row_topk_direct",
    mutates_args=("out_v", "out_i"),
)
def op_row_topk_direct(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    out_v: torch.Tensor,
    out_i: torch.Tensor,
    handle: int,
    which: str,
    variant: str,
    num_parts: int,
    page_size: int,
    w_is_f32: bool,
    short_ctx_bypass: bool,
    query_topk: int,
    topk: int,
) -> None:
    state = _resolve_state(
        handle,
        scores.device,
        variant,
        num_parts,
        page_size,
        w_is_f32,
        short_ctx_bypass,
        query_topk,
    )
    state.run_row_topk_op(which, scores, lengths, None, out_v, out_i, topk)


@op_row_topk_direct.register_fake
def _fake_row_topk_direct(
    scores, lengths, out_v, out_i,
    handle, which, variant, num_parts, page_size, w_is_f32, short_ctx_bypass, query_topk, topk,
) -> None:
    return None
