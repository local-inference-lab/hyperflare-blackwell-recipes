# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted from local-inference-lab/flashinfer commit 52fc207a4342840f2422349f9f7cbba14054195e
# with local ABI 15 64-bit sequence extensions (paired with local-inference-lab/flashinfer#349;
# flashinfer/experimental/b12x/comm/roce).

"""CuTe DSL kernel fusing RoCE one-shot all-reduce with lagged mHC post-Y RMSNorm.

One launch replaces a standalone ``RoceOneshotAllReduce`` (with optional BF16
input addend) followed by ``ClusterMhcPostYNorm`` (with optional bit-exact
MXFP8 quantization and SM90+ programmatic dependent launch), eliminating the
second kernel launch and the intermediate ``[tokens, hidden]`` BF16 HBM
round-trip while speaking the unchanged ABI-15 RoCE wire protocol
(``KIND_ONESHOT = 0``):

1. stage: each CTA stages its assigned token rows (``row = bidx, bidx + gdim, ...``)
   of ``x`` (or ``bf16(fp32(x) + fp32(addend))`` when ``has_addend`` is set)
   into ``send[seq & 1]`` in pinned host memory;
2. doorbell: the last arriving CTA publishes per-slot ``nbytes`` and
   ``kind = 0`` (``KIND_ONESHOT``), fences at system scope, and rings
   ``ctrl[0] = seq``; single-block launches (``tokens == 1``) execute one
   ``fence.sc.sys`` and skip cross-block arrival atomics;
3. wait: block 0 polls ``flag[peer][seq & 1][rail] == seq`` with polite PTX
   ``nanosleep.u32`` backoff on poll misses. When ``wait_sinkhorn_flag=True``
   and the NIC poll did not poison the runtime, block 0 thread 0 then acquires
   ``sinkhorn_done_flag == 1`` in GPU L2 via bounded ``ld.acquire.gpu.global.u32``
   (with polite ``nanosleep.u32`` backoff and a ``spin_limit``-derived timeout
   bound): on match it resets ``sinkhorn_done_flag`` to ``0`` via
   ``st.release.gpu.global.u32``; on timeout it leaves ``sinkhorn_done_flag``
   unchanged and latches ``ERROR_KIND_SINKHORN_TIMEOUT`` into ``ctrl_base`` and
   ``poison_ptr``. Block 0 always wakes peer blocks through GPU-L2
   ``ready_ptr`` when ``grid_x > 1`` regardless of NIC or Sinkhorn timeout so
   multi-block launches never hang. This lets a concurrent auxiliary-stream
   Sinkhorn kernel run during the RoCE poll RTT without a stream join before
   step 4. ``sinkhorn_done_flag`` is non-recoverable across a poisoned runtime:
   once ``poison_ptr`` is latched, subsequent launches exit immediately without
   clearing ``sinkhorn_done_flag`` (a concurrent auxiliary producer may still
   write ``1``), so callers must never reset ``poison_ptr`` in place without
   also resetting ``sinkhorn_done_flag`` to ``0``;
4. fused reduce + mHC post-Y + RMSNorm (+ optional MXFP8): for each assigned
   row, each CTA sums GPU-cached local ``x`` (plus optional ``addend``) with all
   peers' ``recv[peer][seq & 1]`` packs in fixed rank order ``0 .. world_size - 1``
   in FP32, rounds to BF16 in registers, applies the four-stream residual
   update ``out[row, s] = bf16(p_s * x + sum_k prev_comb[row, k, s] * res[row, k])``,
   contracts the updated BF16 streams with ``pre_mix[row]``, runs CTA-local
   sum-of-squares reduction (no DSM cluster barrier), stores normalized BF16
   ``y[row]``, and optionally emits row-major MXFP8 ``(a_values, a_scales)``;
5. epoch and PDL: the last finishing CTA checks GPU-local ``poison_ptr`` and
   advances ``epoch_ptr`` to ``seq`` (skipping cross-block tail atomics and GPU
   fences when ``grid_x == 1``). When ``use_pdl=True`` (SM90+, enabled by
   default on SM120+), the launch sets CUDA programmatic dependent launch and
   waits on predecessors via ``griddepcontrol_wait`` at kernel entry; when
   ``release_dependents=True`` (effective only with ``use_pdl=True``), every CTA
   synchronizes and executes ``griddepcontrol_launch_dependents`` after the
   epoch update.

Grid co-residency invariant: multi-block launches (``grid_x > 1``) synchronize
all ``grid_x`` CTAs across ``stage_counter``, ``ready_ptr``, and
``tail_counter``, so every CTA in the grid must be co-resident on compute SMs
simultaneously. The Python launcher enforces ``grid_x`` against available
compute SMs via ``require_min_compute_sms``.
"""

from __future__ import annotations

from collections.abc import Callable
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from b12x._lib.compile_plan import attach_programs, planning
from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    shared_ptr_to_u32,
    st_global_v2_u32,
)
from b12x._lib.program_cache import program_cache, register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, require_min_compute_sms
from b12x._lib.utils.pointers import make_ptr

from hyperflare_recipes.components._l2_prefetch_cute import (
    PREFETCH_CHUNK_BYTES,
    cp_async_bulk_prefetch_l2,
    globaltimer_u64,
    ld_acquire_cta_shared_u32,
    ld_acquire_gpu_u64,
    st_release_cta_shared_u32,
)

from ignition.components.roce._cute_intrinsics import (
    atomic_add_relaxed_gpu_u32,
    fence_sc_gpu,
    fence_sc_sys,
    ld_global_v4_u32,
    ld_relaxed_gpu_u64,
    ld_relaxed_sys_v4_u32,
    spin_until_eq_acquire_gpu_u64,
    spin_until_eq_acquire_sys_u64,
    st_global_v4_u32,
    st_release_gpu_u64,
    st_relaxed_sys_u32,
    st_relaxed_sys_u64,
    u32_as_f32,
)
from ignition.components.roce._oneshot_cute import (
    GPU_WAKE_SLEEP_NS,
    HOST_POLL_SLEEP_NS,
    PACK_BYTES,
)

_SmemAllocator = (
    cutlass.memory.SmemAllocator
    if hasattr(getattr(cutlass, "memory", None), "SmemAllocator")
    else cutlass.utils.SmemAllocator
)

MAX_FUSED_THREADS = 512
ERROR_KIND_SINKHORN_TIMEOUT = 2
_SINKHORN_SPIN_SCALE = (
    max(1, int(HOST_POLL_SLEEP_NS) // int(GPU_WAKE_SLEEP_NS))
    if int(GPU_WAKE_SLEEP_NS) > 0
    else 1
)
_NORM_DTYPE_NAMES = {
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    "bfloat16": "bfloat16",
    "float32": "float32",
}
_PREPARED_LAUNCHERS: dict[tuple[object, ...], object] = {}
register_program_cache(_PREPARED_LAUNCHERS)


@dsl_user_op
def _pack_bf16_pair(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """Round two float32 values into a packed bf16 pair (lo in low 16 bits)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(lo).ir_value(loc=loc, ip=ip),
                Float32(hi).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _spin_until_eq_acquire_gpu_u32(
    addr: Int64,
    expected: Uint32,
    limit: Uint32,
    *,
    sleep_ns: int = 0,
    loc=None,
    ip=None,
) -> Uint32:
    """Spin in GPU L2 until ``*addr == expected`` (GPU scope), returning 0 on match or 1 on timeout."""
    sleep_ns_int = int(sleep_ns)
    if sleep_ns_int == 0:
        ptx = """
        {
            .reg .pred pending, expired;
            .reg .b32 seen, polls;
            mov.u32 polls, 0;
            mov.u32 $0, 0;
        mhc_flag_wait:
            ld.acquire.gpu.global.u32 seen, [$1];
            setp.ne.u32 pending, seen, $2;
            @!pending bra mhc_flag_done;
            add.u32 polls, polls, 1;
            setp.ge.u32 expired, polls, $3;
            @!expired bra mhc_flag_wait;
            mov.u32 $0, 1;
        mhc_flag_done:
        }
        """
    else:
        ptx = f"""
        {{
            .reg .pred pending, expired;
            .reg .b32 seen, polls;
            mov.u32 polls, 0;
            mov.u32 $0, 0;
        mhc_flag_wait:
            ld.acquire.gpu.global.u32 seen, [$1];
            setp.ne.u32 pending, seen, $2;
            @!pending bra mhc_flag_done;
            add.u32 polls, polls, 1;
            setp.ge.u32 expired, polls, $3;
            @expired bra mhc_flag_timeout;
            nanosleep.u32 {sleep_ns_int};
            bra mhc_flag_wait;
        mhc_flag_timeout:
            mov.u32 $0, 1;
        mhc_flag_done:
        }}
        """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(expected).ir_value(loc=loc, ip=ip),
                Uint32(limit).ir_value(loc=loc, ip=ip),
            ],
            ptx,
            "=&r,l,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_release_gpu_u32(
    addr: Int64, value: Uint32, *, loc=None, ip=None
) -> None:
    """GPU-scope release 32-bit store."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.release.gpu.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _warp_allreduce_sum(value: Float32) -> Float32:
    """Butterfly sum across all 32 lanes of a warp."""
    for shift in cutlass.range_constexpr(5):
        value = Float32(value + cute.arch.shuffle_sync_bfly(value, offset=1 << shift))
    return value


@cute.jit
def _prefetch_range_until_shared_flag(
    base: Int64,
    nbytes: Int64,
    worker_id: Int32,
    total_workers: Int32,
    phase: Int64,
    pace_ns: Uint64,
    poll_done_addr: Int32,
    t_last: Uint64,
    has_issued: Int32,
    done: Int32,
) -> tuple[Int64, Uint64, Int32, Int32]:
    """Issue paced 16 KiB TMA L2 prefetches until ``*poll_done_addr != 0``."""
    if done == Int32(0) and nbytes >= Int64(16):
        aligned_base = ((base + Int64(15)) >> Int64(4)) << Int64(4)
        aligned_nbytes = (base + nbytes) - aligned_base
        if aligned_nbytes >= Int64(16):
            chunks = (aligned_nbytes + Int64(PREFETCH_CHUNK_BYTES - 1)) // Int64(
                PREFETCH_CHUNK_BYTES
            )
            w64 = Int64(total_workers)
            idx = Int64(worker_id) - (phase % w64)
            if idx < Int64(0):
                idx = idx + w64
            while idx < chunks and done == Int32(0):
                if has_issued != Int32(0):
                    waiting = Int32(1)
                    while waiting != Int32(0):
                        if ld_acquire_cta_shared_u32(poll_done_addr) != Uint32(0):
                            done = Int32(1)
                            waiting = Int32(0)
                        elif (globaltimer_u64() - t_last) >= pace_ns:
                            waiting = Int32(0)
                if done == Int32(0):
                    if ld_acquire_cta_shared_u32(poll_done_addr) != Uint32(0):
                        done = Int32(1)
                    else:
                        off = idx * Int64(PREFETCH_CHUNK_BYTES)
                        rem = aligned_nbytes - off
                        sz = (
                            Int64(PREFETCH_CHUNK_BYTES)
                            if rem > Int64(PREFETCH_CHUNK_BYTES)
                            else rem
                        )
                        sz = (sz >> Int64(4)) << Int64(4)
                        if sz > Int64(0):
                            t_last = globaltimer_u64()
                            cp_async_bulk_prefetch_l2(aligned_base + off, Uint32(sz))
                            has_issued = Int32(1)
                        idx = idx + w64
            phase = phase + chunks
    return phase, t_last, has_issued, done


@cute.jit
def _prefetch_range_until_ready_seq(
    base: Int64,
    nbytes: Int64,
    worker_id: Int32,
    total_workers: Int32,
    phase: Int64,
    pace_ns: Uint64,
    ready_ptr: Int64,
    seq: Uint64,
    t_last: Uint64,
    has_issued: Int32,
    done: Int32,
) -> tuple[Int64, Uint64, Int32, Int32]:
    """Issue paced 16 KiB TMA L2 prefetches until ``*ready_ptr == seq``."""
    if done == Int32(0) and nbytes >= Int64(16):
        aligned_base = ((base + Int64(15)) >> Int64(4)) << Int64(4)
        aligned_nbytes = (base + nbytes) - aligned_base
        if aligned_nbytes >= Int64(16):
            chunks = (aligned_nbytes + Int64(PREFETCH_CHUNK_BYTES - 1)) // Int64(
                PREFETCH_CHUNK_BYTES
            )
            w64 = Int64(total_workers)
            idx = Int64(worker_id) - (phase % w64)
            if idx < Int64(0):
                idx = idx + w64
            while idx < chunks and done == Int32(0):
                if has_issued != Int32(0):
                    waiting = Int32(1)
                    while waiting != Int32(0):
                        if ld_acquire_gpu_u64(ready_ptr) == seq:
                            done = Int32(1)
                            waiting = Int32(0)
                        else:
                            now_t = globaltimer_u64()
                            if (now_t - t_last) >= pace_ns:
                                t_last = now_t
                                waiting = Int32(0)
                else:
                    if ld_acquire_gpu_u64(ready_ptr) == seq:
                        done = Int32(1)
                    else:
                        t_last = globaltimer_u64()
                if done == Int32(0):
                    off = idx * Int64(PREFETCH_CHUNK_BYTES)
                    rem = aligned_nbytes - off
                    sz = (
                        Int64(PREFETCH_CHUNK_BYTES)
                        if rem > Int64(PREFETCH_CHUNK_BYTES)
                        else rem
                    )
                    sz = (sz >> Int64(4)) << Int64(4)
                    if sz > Int64(0):
                        cp_async_bulk_prefetch_l2(aligned_base + off, Uint32(sz))
                        has_issued = Int32(1)
                    idx = idx + w64
            phase = phase + chunks
    return phase, t_last, has_issued, done


def _mhc_launch_geometry(
    hidden: int, world_size: int, hca_count: int
) -> tuple[int, int, int]:
    """Return ``(packs_per_thread, pass_packs, threads)`` for one CTA-per-row launch.

    ``pass_packs`` is a multiple of 32 (and therefore 4) so every four
    consecutive warp lanes own four consecutive 16-byte packs (32 BF16 values,
    matching one MXFP8 scale block) in every pass.
    """
    hidden_i = int(hidden)
    if hidden_i <= 0 or hidden_i % 32 != 0:
        raise ValueError(
            f"fused RoCE mHC PostYNorm requires positive hidden divisible by 32, got {hidden}"
        )
    packs = hidden_i // 8
    packs_per_thread = (packs + MAX_FUSED_THREADS - 1) // MAX_FUSED_THREADS
    raw_pass_packs = (packs + packs_per_thread - 1) // packs_per_thread
    pass_packs = ((raw_pass_packs + 31) // 32) * 32
    min_wait_threads = ((int(world_size) * int(hca_count) + 31) // 32) * 32
    threads = max(pass_packs, min_wait_threads)
    if threads > 1024:
        raise ValueError(
            f"fused RoCE mHC PostYNorm requires threads <= 1024, got {threads} for hidden={hidden}"
        )
    return packs_per_thread, pass_packs, threads


def _mhc_grid_blocks(
    tokens: int,
    max_blocks: int,
    *,
    has_l2_prefetch: bool = False,
) -> int:
    """Smallest power-of-two CTA count >= ``min(tokens, max_pow2)``, at least 1.

    Rounding up to a power of two gives non-power-of-two verify shapes (such as
    ``tokens = 3, 5, 7``) one row per CTA instead of serializing two rows on the
    low-index CTAs, while staying compatible with power-of-two arrival counters;
    CTAs with ``bidx >= tokens`` skip data loops and participate only in arrival
    barriers (and paced TMA L2 weight prefetch when ``has_l2_prefetch`` is set,
    expanding small-token launches up to ``min(8, max_pow2)`` blocks so 7 peer
    CTAs stream upcoming weights into L2 during the RoCE RTT).
    """
    max_pow2 = 1 << (max(1, int(max_blocks)).bit_length() - 1)
    limit = min(max(1, int(tokens)), max_pow2)
    if has_l2_prefetch and max_pow2 >= 2:
        limit = max(limit, min(8, max_pow2))
    return 1 << (limit - 1).bit_length()


class RoceOneshotMhcPostYNormLaunch:
    """Fused ABI-15 RoCE one-shot all-reduce + lagged mHC post-Y RMSNorm [+ MXFP8]."""

    def __init__(
        self,
        world_size: int,
        rank: int,
        hidden: int,
        norm_eps: float,
        norm_is_bf16: bool,
        slots: int,
        flag_stride: int,
        hca_count: int,
        *,
        has_addend: bool = False,
        emit_mxfp8: bool = False,
        release_dependents: bool = False,
        use_pdl: bool = True,
        wait_sinkhorn_flag: bool = False,
        has_l2_prefetch: bool = False,
    ) -> None:
        self._world_size = int(world_size)
        self._rank = int(rank)
        if not 2 <= self._world_size <= 16:
            raise ValueError(
                f"fused RoCE mHC PostYNorm requires world_size in 2..16, got {world_size}"
            )
        if not 0 <= self._rank < self._world_size:
            raise ValueError(
                f"fused RoCE mHC PostYNorm requires rank in 0..{self._world_size - 1}, got {rank}"
            )
        self._hidden = int(hidden)
        self._packs = self._hidden // 8
        self._groups_k = self._hidden // 32
        self._norm_eps = float(norm_eps)
        if not math.isfinite(self._norm_eps) or self._norm_eps < 0.0:
            raise ValueError(
                f"fused RoCE mHC PostYNorm requires finite non-negative norm_eps, got {norm_eps}"
            )
        self._norm_is_bf16 = bool(norm_is_bf16)
        self._slots = int(slots)
        if self._slots != 2:
            raise ValueError(
                f"fused RoCE mHC PostYNorm requires ABI-15 slots == 2, got {slots}"
            )
        self._flag_stride = int(flag_stride)
        if self._flag_stride <= 0:
            raise ValueError(
                f"fused RoCE mHC PostYNorm requires positive flag_stride, got {flag_stride}"
            )
        self._hca_count = int(hca_count)
        if self._hca_count <= 0:
            raise ValueError(
                f"fused RoCE mHC PostYNorm requires positive hca_count, got {hca_count}"
            )
        self._has_addend = bool(has_addend)
        self._emit_mxfp8 = bool(emit_mxfp8)
        self._use_pdl = bool(use_pdl)
        self._release_dependents = bool(release_dependents) and self._use_pdl
        self._wait_sinkhorn_flag = bool(wait_sinkhorn_flag)
        self._has_l2_prefetch = bool(has_l2_prefetch)
        self._packs_per_thread, self._pass_packs, self._threads = _mhc_launch_geometry(
            self._hidden, self._world_size, self._hca_count
        )
        self._num_warps = self._threads // 32
        self._poll_warps = (self._world_size * self._hca_count + 31) // 32
        self._m1_prefetch_workers = (
            min(8, max(0, self._num_warps - 1)) if self._poll_warps == 1 else 0
        )

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post_ptr: cute.Pointer,
        prev_comb_ptr: cute.Pointer,
        pre_mix_ptr: cute.Pointer,
        norm_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32_ptr: cute.Pointer,
        a_scales_ptr: cute.Pointer,
        tokens: Int32,
        nbytes: Int32,
        recv_base: Int64,
        flag_base: Int64,
        send_base: Int64,
        ctrl_base: Int64,
        slot_bytes: Int64,
        epoch_ptr: Int64,
        stage_counter_ptr: Int64,
        tail_counter_ptr: Int64,
        ready_ptr: Int64,
        poison_ptr: Int64,
        sinkhorn_done_flag_ptr: Int64,
        pf0_ptr: cute.Pointer,
        pf0_nbytes: Int64,
        pf1_ptr: cute.Pointer,
        pf1_nbytes: Int64,
        pf2_ptr: cute.Pointer,
        pf2_nbytes: Int64,
        spin_limit: Uint32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        """Host entry: launch the fused RoCE all-reduce + mHC post-Y norm kernel."""
        self.kernel(
            x_ptr,
            addend_ptr,
            res_ptr,
            cute.make_tensor(prev_post_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(prev_comb_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(pre_mix_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            norm_ptr,
            cute.make_tensor(norm_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            out_ptr,
            y_ptr,
            cute.make_tensor(
                a_values_u32_ptr, cute.make_layout((Int64(1) << Int64(30),))
            ),
            cute.make_tensor(a_scales_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            tokens,
            nbytes,
            recv_base,
            flag_base,
            send_base,
            ctrl_base,
            slot_bytes,
            epoch_ptr,
            stage_counter_ptr,
            tail_counter_ptr,
            ready_ptr,
            poison_ptr,
            sinkhorn_done_flag_ptr,
            pf0_ptr,
            pf0_nbytes,
            pf1_ptr,
            pf1_nbytes,
            pf2_ptr,
            pf2_nbytes,
            spin_limit,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self._threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self._use_pdl,
        )

    @cute.jit
    def _reduce_and_post_y_norm_row(
        self,
        row: Int32,
        tidx: Int32,
        lane: Int32,
        warp: Int32,
        slot: Int64,
        slot_bytes: Int64,
        x_base: Int64,
        addend_base: Int64,
        recv_base: Int64,
        row_bytes: Int64,
        res_base_all: Int64,
        out_base_all: Int64,
        y_base_all: Int64,
        norm_base: Int64,
        norm_t: cute.Tensor,
        prev_post: cute.Tensor,
        prev_comb: cute.Tensor,
        pre_mix: cute.Tensor,
        a_values_u32: cute.Tensor,
        a_scales: cute.Tensor,
        warp_sq: cute.Tensor,
        cta_sq: cute.Tensor,
        coeff_smem: cute.Tensor,
    ) -> None:
        """Reduce one row across ranks and execute mHC post-Y + RMSNorm (+ MXFP8)."""
        row_i64 = Int64(row)
        row4 = row_i64 * Int64(4)
        res_base = res_base_all + row4 * row_bytes
        out_base = out_base_all + row4 * row_bytes
        y_base = y_base_all + row_i64 * row_bytes
        row_pack_base = row_i64 * Int64(self._packs)

        # Stage the 24 CTA-uniform per-row mHC coefficients in shared memory:
        # [0..15] = prev_comb[row], [16..19] = prev_post[row], [20..23] = pre_mix[row].
        if tidx < Int32(16):
            coeff_smem[tidx] = Float32(prev_comb[row_i64 * Int64(16) + Int64(tidx)])
        elif tidx < Int32(20):
            coeff_smem[tidx] = Float32(prev_post[row4 + Int64(tidx - Int32(16))])
        elif tidx < Int32(24):
            coeff_smem[tidx] = Float32(pre_mix[row4 + Int64(tidx - Int32(20))])
        cute.arch.sync_threads()

        y_reg = cute.make_rmem_tensor((self._packs_per_thread, 4), Uint32)
        sq_y = Float32(0.0)

        for p in cutlass.range_constexpr(self._packs_per_thread):
            pack = Int32(p * self._pass_packs) + tidx
            active = (tidx < Int32(self._pass_packs)) and (pack < Int32(self._packs))
            if active:
                boff = Int64(pack) * Int64(PACK_BYTES)
                msg_off = (row_pack_base + Int64(pack)) * Int64(PACK_BYTES)

                # Canonical rank-order FP32 all-reduce rounded to BF16 in registers.
                # Keep the local rank on GPU-cached x (+ addend) instead of flushed
                # pinned host send_slot; y is written only in the second pass after
                # all x/addend packs for this row have been read, preserving aliasing.
                acc = cute.make_rmem_tensor((8,), Float32)
                for source in cutlass.range_constexpr(self._world_size):
                    if cutlass.const_expr(source == self._rank):
                        if cutlass.const_expr(self._has_addend):
                            in_w = ld_global_v4_u32(x_base + msg_off)
                            add_w = ld_global_v4_u32(addend_base + msg_off)
                            eff_w = cute.make_rmem_tensor((4,), Uint32)
                            for wd in cutlass.range_constexpr(4):
                                a_lo = u32_as_f32(in_w[wd] << Uint32(16))
                                a_hi = u32_as_f32(in_w[wd] & Uint32(0xFFFF0000))
                                b_lo = u32_as_f32(add_w[wd] << Uint32(16))
                                b_hi = u32_as_f32(add_w[wd] & Uint32(0xFFFF0000))
                                eff_w[wd] = _pack_bf16_pair(a_lo + b_lo, a_hi + b_hi)
                            words = (eff_w[0], eff_w[1], eff_w[2], eff_w[3])
                        else:
                            words = ld_global_v4_u32(x_base + msg_off)
                    else:
                        peer_slot = (
                            recv_base
                            + (Int64(source) * Int64(self._slots) + slot) * slot_bytes
                        )
                        words = ld_relaxed_sys_v4_u32(peer_slot + msg_off)
                    for wd in cutlass.range_constexpr(4):
                        lo = u32_as_f32(words[wd] << Uint32(16))
                        hi = u32_as_f32(words[wd] & Uint32(0xFFFF0000))
                        if cutlass.const_expr(source == 0):
                            acc[wd * 2] = lo
                            acc[wd * 2 + 1] = hi
                        else:
                            acc[wd * 2] = acc[wd * 2] + lo
                            acc[wd * 2 + 1] = acc[wd * 2 + 1] + hi

                xw = cute.make_rmem_tensor((4,), Uint32)
                for wd in cutlass.range_constexpr(4):
                    xw[wd] = _pack_bf16_pair(acc[wd * 2], acc[wd * 2 + 1])

                rw0 = ld_global_v4_u32(res_base + Int64(0) * row_bytes + boff)
                rw1 = ld_global_v4_u32(res_base + Int64(1) * row_bytes + boff)
                rw2 = ld_global_v4_u32(res_base + Int64(2) * row_bytes + boff)
                rw3 = ld_global_v4_u32(res_base + Int64(3) * row_bytes + boff)

                # Compute and store one output residual stream at a time while
                # accumulating contracted y in exact left-to-right FP32 order,
                # keeping peak register pressure low with zero stack spills.
                y_acc = cute.make_rmem_tensor((8,), Float32)
                for s in cutlass.range_constexpr(4):
                    cs0 = coeff_smem[s]
                    cs1 = coeff_smem[s + 4]
                    cs2 = coeff_smem[s + 8]
                    cs3 = coeff_smem[s + 12]
                    ps = coeff_smem[16 + s]
                    ins = coeff_smem[20 + s]
                    os_words = cute.make_rmem_tensor((4,), Uint32)
                    for wd in cutlass.range_constexpr(4):
                        r0_lo = u32_as_f32(rw0[wd] << Uint32(16))
                        r0_hi = u32_as_f32(rw0[wd] & Uint32(0xFFFF0000))
                        r1_lo = u32_as_f32(rw1[wd] << Uint32(16))
                        r1_hi = u32_as_f32(rw1[wd] & Uint32(0xFFFF0000))
                        r2_lo = u32_as_f32(rw2[wd] << Uint32(16))
                        r2_hi = u32_as_f32(rw2[wd] & Uint32(0xFFFF0000))
                        r3_lo = u32_as_f32(rw3[wd] << Uint32(16))
                        r3_hi = u32_as_f32(rw3[wd] & Uint32(0xFFFF0000))
                        xv_lo = u32_as_f32(xw[wd] << Uint32(16))
                        xv_hi = u32_as_f32(xw[wd] & Uint32(0xFFFF0000))

                        o_u32 = _pack_bf16_pair(
                            ps * xv_lo
                            + cs0 * r0_lo
                            + cs1 * r1_lo
                            + cs2 * r2_lo
                            + cs3 * r3_lo,
                            ps * xv_hi
                            + cs0 * r0_hi
                            + cs1 * r1_hi
                            + cs2 * r2_hi
                            + cs3 * r3_hi,
                        )
                        os_words[wd] = o_u32
                        nr_lo = u32_as_f32(o_u32 << Uint32(16))
                        nr_hi = u32_as_f32(o_u32 & Uint32(0xFFFF0000))
                        if cutlass.const_expr(s == 0):
                            y_acc[wd * 2] = ins * nr_lo
                            y_acc[wd * 2 + 1] = ins * nr_hi
                        else:
                            y_acc[wd * 2] = y_acc[wd * 2] + ins * nr_lo
                            y_acc[wd * 2 + 1] = y_acc[wd * 2 + 1] + ins * nr_hi
                    st_global_v4_u32(
                        out_base + Int64(s) * row_bytes + boff,
                        os_words[0],
                        os_words[1],
                        os_words[2],
                        os_words[3],
                    )

                for wd in cutlass.range_constexpr(4):
                    y_u32 = _pack_bf16_pair(y_acc[wd * 2], y_acc[wd * 2 + 1])
                    y_reg[p, wd] = y_u32
                    yl = u32_as_f32(y_u32 << Uint32(16))
                    yh = u32_as_f32(y_u32 & Uint32(0xFFFF0000))
                    sq_y = sq_y + yl * yl + yh * yh

        # CTA-local RMSNorm reduction (all 32 lanes execute butterfly uniformly).
        wsum = _warp_allreduce_sum(sq_y)
        if lane == Int32(0):
            warp_sq[warp] = wsum
        cute.arch.sync_threads()
        if warp == Int32(0):
            ct = warp_sq[lane] if lane < Int32(self._num_warps) else Float32(0.0)
            ct = _warp_allreduce_sum(ct)
            if lane == Int32(0):
                cta_sq[0] = ct
        cute.arch.sync_threads()
        tot = cta_sq[0]
        inv = cute.math.rsqrt(
            tot / Float32(self._hidden) + Float32(self._norm_eps), fastmath=True
        )

        norm_aligned = (norm_base & Int64(15)) == Int64(0)
        for p in cutlass.range_constexpr(self._packs_per_thread):
            pack = Int32(p * self._pass_packs) + tidx
            active = (tidx < Int32(self._pass_packs)) and (pack < Int32(self._packs))
            outw = cute.make_rmem_tensor((4,), Uint32)
            max_abs = Float32(0.0)
            if active:
                boff = Int64(pack) * Int64(PACK_BYTES)
                if norm_aligned:
                    if cutlass.const_expr(self._norm_is_bf16):
                        ww = ld_global_v4_u32(norm_base + boff)
                        for wd in cutlass.range_constexpr(4):
                            yw = y_reg[p, wd]
                            v0 = u32_as_f32(yw << Uint32(16))
                            v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                            w0 = u32_as_f32(ww[wd] << Uint32(16))
                            w1 = u32_as_f32(ww[wd] & Uint32(0xFFFF0000))
                            outw[wd] = _pack_bf16_pair(v0 * inv * w0, v1 * inv * w1)
                    else:
                        wlo = ld_global_v4_u32(norm_base + Int64(pack) * Int64(32))
                        for wd in cutlass.range_constexpr(2):
                            yw = y_reg[p, wd]
                            v0 = u32_as_f32(yw << Uint32(16))
                            v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                            outw[wd] = _pack_bf16_pair(
                                v0 * inv * u32_as_f32(wlo[wd * 2]),
                                v1 * inv * u32_as_f32(wlo[wd * 2 + 1]),
                            )
                        whi = ld_global_v4_u32(
                            norm_base + Int64(pack) * Int64(32) + Int64(16)
                        )
                        for wd in cutlass.range_constexpr(2):
                            yw = y_reg[p, wd + 2]
                            v0 = u32_as_f32(yw << Uint32(16))
                            v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                            outw[wd + 2] = _pack_bf16_pair(
                                v0 * inv * u32_as_f32(whi[wd * 2]),
                                v1 * inv * u32_as_f32(whi[wd * 2 + 1]),
                            )
                else:
                    col_base = Int64(pack) * Int64(8)
                    for wd in cutlass.range_constexpr(4):
                        yw = y_reg[p, wd]
                        v0 = u32_as_f32(yw << Uint32(16))
                        v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                        w0 = Float32(norm_t[col_base + Int64(wd * 2)])
                        w1 = Float32(norm_t[col_base + Int64(wd * 2 + 1)])
                        outw[wd] = _pack_bf16_pair(v0 * inv * w0, v1 * inv * w1)
                st_global_v4_u32(y_base + boff, outw[0], outw[1], outw[2], outw[3])
                if cutlass.const_expr(self._emit_mxfp8):
                    for wd in cutlass.range_constexpr(4):
                        lo_abs = fabs_f32(u32_as_f32(outw[wd] << Uint32(16)))
                        hi_abs = fabs_f32(u32_as_f32(outw[wd] & Uint32(0xFFFF0000)))
                        if cutlass.const_expr(wd == 0):
                            max_abs = fmax_f32(lo_abs, hi_abs)
                        else:
                            max_abs = fmax_f32(max_abs, fmax_f32(lo_abs, hi_abs))

            if cutlass.const_expr(self._emit_mxfp8):
                # Uniform across all 32 lanes (4 consecutive lanes = 32 BF16 elements).
                max_abs = fmax_f32(
                    max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=1)
                )
                max_abs = fmax_f32(
                    max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=2)
                )
                if active:
                    _, scale_byte = pow2_ceil_ue8m0(
                        max_abs * Float32(1.0 / FLOAT8_E4M3_MAX)
                    )
                    if max_abs == Float32(0.0):
                        scale_byte = Uint32(127)
                    inv_sc = ue8m0_to_output_scale(scale_byte)
                    word_base = row_i64 * Int64(self._hidden // 4) + Int64(pack * 2)
                    w_lo = cvt_f32x4_to_e4m3x4(
                        u32_as_f32(outw[0] << Uint32(16)) * inv_sc,
                        u32_as_f32(outw[0] & Uint32(0xFFFF0000)) * inv_sc,
                        u32_as_f32(outw[1] << Uint32(16)) * inv_sc,
                        u32_as_f32(outw[1] & Uint32(0xFFFF0000)) * inv_sc,
                    )
                    w_hi = cvt_f32x4_to_e4m3x4(
                        u32_as_f32(outw[2] << Uint32(16)) * inv_sc,
                        u32_as_f32(outw[2] & Uint32(0xFFFF0000)) * inv_sc,
                        u32_as_f32(outw[3] << Uint32(16)) * inv_sc,
                        u32_as_f32(outw[3] & Uint32(0xFFFF0000)) * inv_sc,
                    )
                    st_global_v2_u32(
                        get_ptr_as_int64(a_values_u32, word_base), w_lo, w_hi
                    )
                    if (lane & Int32(3)) == Int32(0):
                        a_scales[
                            row_i64 * Int64(self._groups_k) + Int64(pack >> Int32(2))
                        ] = scale_byte.to(Uint8)

    @cute.jit
    def _poll_rdma_flags(
        self,
        tidx: Int32,
        slot: Int64,
        seq: Uint64,
        flag_base: Int64,
        ctrl_base: Int64,
        poison_ptr: Int64,
        spin_limit: Uint32,
    ) -> None:
        """Poll per-peer/per-HCA host RDMA arrival flags and latch timeout poison."""
        if tidx < Int32(self._world_size * self._hca_count):
            peer = tidx // Int32(self._hca_count)
            hca = tidx - peer * Int32(self._hca_count)
            if peer != Int32(self._rank):
                flag_addr = flag_base + (
                    (Int64(peer) * Int64(self._slots) + slot)
                    * Int64(self._hca_count)
                    + Int64(hca)
                ) * Int64(self._flag_stride)
                timed_out = spin_until_eq_acquire_sys_u64(
                    flag_addr, seq, spin_limit, sleep_ns=HOST_POLL_SLEEP_NS
                )
                if timed_out != Uint32(0):
                    st_relaxed_sys_u32(ctrl_base + Int64(0x0030), Uint32(peer))
                    st_relaxed_sys_u32(ctrl_base + Int64(0x0034), Uint32(hca))
                    st_relaxed_sys_u32(ctrl_base + Int64(0x0038), Uint32(0))
                    fence_sc_sys()
                    st_relaxed_sys_u64(ctrl_base + Int64(0x0008), seq)
                    st_release_gpu_u64(poison_ptr, seq)

    @cute.jit
    def _wait_sinkhorn_done(
        self,
        seq: Uint64,
        ctrl_base: Int64,
        poison_ptr: Int64,
        sinkhorn_done_flag_ptr: Int64,
        spin_limit: Uint32,
    ) -> None:
        """Wait for the side-stream Sinkhorn done flag on thread 0 and latch timeout poison."""
        if ld_relaxed_gpu_u64(poison_ptr) == Uint64(0):
            sinkhorn_limit = spin_limit
            if cutlass.const_expr(_SINKHORN_SPIN_SCALE > 1):
                max_unscaled = Uint32(0xFFFFFFFF // _SINKHORN_SPIN_SCALE)
                if spin_limit > max_unscaled:
                    sinkhorn_limit = Uint32(0xFFFFFFFF)
                else:
                    sinkhorn_limit = spin_limit * Uint32(_SINKHORN_SPIN_SCALE)
            sinkhorn_timed_out = _spin_until_eq_acquire_gpu_u32(
                sinkhorn_done_flag_ptr,
                Uint32(1),
                sinkhorn_limit,
                sleep_ns=GPU_WAKE_SLEEP_NS,
            )
            if sinkhorn_timed_out == Uint32(0):
                _st_release_gpu_u32(sinkhorn_done_flag_ptr, Uint32(0))
            else:
                st_relaxed_sys_u32(ctrl_base + Int64(0x0030), Uint32(self._rank))
                st_relaxed_sys_u32(ctrl_base + Int64(0x0034), Uint32(0xFFFFFFFF))
                st_relaxed_sys_u32(
                    ctrl_base + Int64(0x0038),
                    Uint32(ERROR_KIND_SINKHORN_TIMEOUT),
                )
                fence_sc_sys()
                st_relaxed_sys_u64(ctrl_base + Int64(0x0008), seq)
                st_release_gpu_u64(poison_ptr, seq)

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post: cute.Tensor,
        prev_comb: cute.Tensor,
        pre_mix: cute.Tensor,
        norm_ptr: cute.Pointer,
        norm_t: cute.Tensor,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32: cute.Tensor,
        a_scales: cute.Tensor,
        tokens: Int32,
        nbytes: Int32,
        recv_base: Int64,
        flag_base: Int64,
        send_base: Int64,
        ctrl_base: Int64,
        slot_bytes: Int64,
        epoch_ptr: Int64,
        stage_counter_ptr: Int64,
        tail_counter_ptr: Int64,
        ready_ptr: Int64,
        poison_ptr: Int64,
        sinkhorn_done_flag_ptr: Int64,
        pf0_ptr: cute.Pointer,
        pf0_nbytes: Int64,
        pf1_ptr: cute.Pointer,
        pf1_nbytes: Int64,
        pf2_ptr: cute.Pointer,
        pf2_nbytes: Int64,
        spin_limit: Uint32,
    ) -> None:
        """Device kernel: RoCE one-shot all-reduce fused with mHC post-Y RMSNorm."""
        if cutlass.const_expr(self._use_pdl):
            cute.arch.griddepcontrol_wait()
        tidx_raw, _, _ = cute.arch.thread_idx()
        bidx_raw, _, _ = cute.arch.block_idx()
        gdim_raw, _, _ = cute.arch.grid_dim()
        tidx = Int32(tidx_raw)
        bidx = Int32(bidx_raw)
        gdim = Int32(gdim_raw)
        lane = tidx % Int32(32)
        warp = tidx // Int32(32)

        smem = _SmemAllocator()
        warp_sq = smem.allocate_tensor(Float32, cute.make_layout((32,)), 16)
        cta_sq = smem.allocate_tensor(Float32, cute.make_layout((1,)), 16)
        coeff_smem = smem.allocate_tensor(Float32, cute.make_layout((24,)), 16)
        if cutlass.const_expr(self._has_l2_prefetch):
            poll_done_smem = smem.allocate_tensor(Uint32, cute.make_layout((1,)), 16)
            poll_done_addr = shared_ptr_to_u32(poll_done_smem.iterator)

        x_base = Int64(x_ptr.toint())
        addend_base = Int64(addend_ptr.toint())
        res_base_all = Int64(res_ptr.toint())
        out_base_all = Int64(out_ptr.toint())
        y_base_all = Int64(y_ptr.toint())
        norm_base = Int64(norm_ptr.toint())

        epoch = ld_relaxed_gpu_u64(epoch_ptr)
        seq = epoch + Uint64(1)
        slot = Int64(seq & Uint64(1))
        send_slot = send_base + slot * slot_bytes

        poisoned = ld_relaxed_gpu_u64(poison_ptr)
        if poisoned == Uint64(0):
            # 1. Stage local rows of x (+ optional addend) into send[slot].
            row = bidx
            while row < tokens:
                row_pack_base = Int64(row) * Int64(self._packs)
                for p in cutlass.range_constexpr(self._packs_per_thread):
                    pack = Int32(p * self._pass_packs) + tidx
                    if tidx < Int32(self._pass_packs) and pack < Int32(self._packs):
                        offset = (row_pack_base + Int64(pack)) * Int64(PACK_BYTES)
                        in_words = ld_global_v4_u32(x_base + offset)
                        if cutlass.const_expr(self._has_addend):
                            add_words = ld_global_v4_u32(addend_base + offset)
                            eff = cute.make_rmem_tensor((4,), Uint32)
                            for wd in cutlass.range_constexpr(4):
                                a_lo = u32_as_f32(in_words[wd] << Uint32(16))
                                a_hi = u32_as_f32(in_words[wd] & Uint32(0xFFFF0000))
                                b_lo = u32_as_f32(add_words[wd] << Uint32(16))
                                b_hi = u32_as_f32(add_words[wd] & Uint32(0xFFFF0000))
                                eff[wd] = _pack_bf16_pair(a_lo + b_lo, a_hi + b_hi)
                            st_global_v4_u32(
                                send_slot + offset, eff[0], eff[1], eff[2], eff[3]
                            )
                        else:
                            st_global_v4_u32(
                                send_slot + offset,
                                in_words[0],
                                in_words[1],
                                in_words[2],
                                in_words[3],
                            )
                row += gdim
            if cutlass.const_expr(self._has_l2_prefetch):
                if tidx == Int32(0):
                    st_release_cta_shared_u32(poll_done_addr, Uint32(0))
            cute.arch.sync_threads()

            # 2. Last arriving block writes per-slot metadata and rings doorbell.
            if tidx == Int32(0):
                last_stager = gdim == Int32(1)
                if gdim != Int32(1):
                    fence_sc_sys()
                    prior = atomic_add_relaxed_gpu_u32(stage_counter_ptr, Uint32(1))
                    last_stager = (prior + Uint32(1)) % Uint32(gdim) == Uint32(0)
                if last_stager:
                    st_relaxed_sys_u32(
                        ctrl_base + Int64(0x0010) + slot * Int64(4), Uint32(nbytes)
                    )
                    st_relaxed_sys_u32(
                        ctrl_base + Int64(0x0018) + slot * Int64(4), Uint32(0)
                    )
                    fence_sc_sys()
                    st_relaxed_sys_u64(ctrl_base, seq)

            # 3. Block 0 polls host stripe flags with polite nanosleep, then
            #    wakes peer blocks through GPU-L2 ready_ptr. When
            #    has_l2_prefetch is enabled, idle warps (gdim == 1) or peer
            #    blocks (gdim >= 2) issue paced 16 KiB TMA L2 weight prefetches
            #    during the poll RTT and exit as soon as RDMA (+ Sinkhorn) ends.
            if cutlass.const_expr(not self._has_l2_prefetch):
                if bidx == Int32(0):
                    self._poll_rdma_flags(
                        tidx, slot, seq, flag_base, ctrl_base, poison_ptr, spin_limit
                    )
                    cute.arch.sync_threads()
                    if cutlass.const_expr(self._wait_sinkhorn_flag):
                        if tidx == Int32(0):
                            self._wait_sinkhorn_done(
                                seq,
                                ctrl_base,
                                poison_ptr,
                                sinkhorn_done_flag_ptr,
                                spin_limit,
                            )
                            if gdim != Int32(1):
                                st_release_gpu_u64(ready_ptr, seq)
                        cute.arch.sync_threads()
                    elif gdim != Int32(1):
                        if tidx == Int32(0):
                            st_release_gpu_u64(ready_ptr, seq)
                else:
                    if tidx == Int32(0):
                        spin_until_eq_acquire_gpu_u64(
                            ready_ptr, seq, sleep_ns=GPU_WAKE_SLEEP_NS
                        )
                    cute.arch.sync_threads()
            else:
                pf0_base = Int64(pf0_ptr.toint())
                pf1_base = Int64(pf1_ptr.toint())
                pf2_base = Int64(pf2_ptr.toint())
                if gdim == Int32(1):
                    if cutlass.const_expr(self._m1_prefetch_workers > 0):
                        if warp == Int32(0):
                            self._poll_rdma_flags(
                                tidx,
                                slot,
                                seq,
                                flag_base,
                                ctrl_base,
                                poison_ptr,
                                spin_limit,
                            )
                            cute.arch.sync_warp()
                            if cutlass.const_expr(self._wait_sinkhorn_flag):
                                if tidx == Int32(0):
                                    self._wait_sinkhorn_done(
                                        seq,
                                        ctrl_base,
                                        poison_ptr,
                                        sinkhorn_done_flag_ptr,
                                        spin_limit,
                                    )
                            if tidx == Int32(0):
                                st_release_cta_shared_u32(poll_done_addr, Uint32(1))
                        else:
                            if lane == Int32(0) and warp <= Int32(
                                self._m1_prefetch_workers
                            ):
                                worker_id = warp - Int32(1)
                                total_workers = Int32(self._m1_prefetch_workers)
                                pace_ns = Uint64(
                                    max(64, int(self._m1_prefetch_workers * 62))
                                )
                                t_last = Uint64(0)
                                has_issued = Int32(0)
                                pf_done = Int32(0)
                                phase = Int64(0)
                                phase, t_last, has_issued, pf_done = (
                                    _prefetch_range_until_shared_flag(
                                        pf0_base,
                                        pf0_nbytes,
                                        worker_id,
                                        total_workers,
                                        phase,
                                        pace_ns,
                                        poll_done_addr,
                                        t_last,
                                        has_issued,
                                        pf_done,
                                    )
                                )
                                phase, t_last, has_issued, pf_done = (
                                    _prefetch_range_until_shared_flag(
                                        pf1_base,
                                        pf1_nbytes,
                                        worker_id,
                                        total_workers,
                                        phase,
                                        pace_ns,
                                        poll_done_addr,
                                        t_last,
                                        has_issued,
                                        pf_done,
                                    )
                                )
                                phase, t_last, has_issued, pf_done = (
                                    _prefetch_range_until_shared_flag(
                                        pf2_base,
                                        pf2_nbytes,
                                        worker_id,
                                        total_workers,
                                        phase,
                                        pace_ns,
                                        poll_done_addr,
                                        t_last,
                                        has_issued,
                                        pf_done,
                                    )
                                )
                        cute.arch.sync_threads()
                    else:
                        self._poll_rdma_flags(
                            tidx, slot, seq, flag_base, ctrl_base, poison_ptr, spin_limit
                        )
                        cute.arch.sync_threads()
                        if cutlass.const_expr(self._wait_sinkhorn_flag):
                            if tidx == Int32(0):
                                self._wait_sinkhorn_done(
                                    seq,
                                    ctrl_base,
                                    poison_ptr,
                                    sinkhorn_done_flag_ptr,
                                    spin_limit,
                                )
                            cute.arch.sync_threads()
                elif bidx == Int32(0):
                    self._poll_rdma_flags(
                        tidx, slot, seq, flag_base, ctrl_base, poison_ptr, spin_limit
                    )
                    cute.arch.sync_threads()
                    if cutlass.const_expr(self._wait_sinkhorn_flag):
                        if tidx == Int32(0):
                            self._wait_sinkhorn_done(
                                seq,
                                ctrl_base,
                                poison_ptr,
                                sinkhorn_done_flag_ptr,
                                spin_limit,
                            )
                            st_release_gpu_u64(ready_ptr, seq)
                        cute.arch.sync_threads()
                    else:
                        if tidx == Int32(0):
                            st_release_gpu_u64(ready_ptr, seq)
                else:
                    active_ctas = gdim - Int32(1)
                    warps_per_cta = Int32(8) // active_ctas
                    if warps_per_cta < Int32(1):
                        warps_per_cta = Int32(1)
                    if warps_per_cta > Int32(self._num_warps):
                        warps_per_cta = Int32(self._num_warps)
                    if lane == Int32(0) and warp < warps_per_cta:
                        worker_id = (bidx - Int32(1)) * warps_per_cta + warp
                        total_workers = active_ctas * warps_per_cta
                        pace_raw = Int64(total_workers) * Int64(62)
                        pace_ns = Uint64(
                            Int64(64) if pace_raw < Int64(64) else pace_raw
                        )
                        t_last = Uint64(0)
                        has_issued = Int32(0)
                        pf_done = Int32(0)
                        phase = Int64(0)
                        phase, t_last, has_issued, pf_done = (
                            _prefetch_range_until_ready_seq(
                                pf0_base,
                                pf0_nbytes,
                                worker_id,
                                total_workers,
                                phase,
                                pace_ns,
                                ready_ptr,
                                seq,
                                t_last,
                                has_issued,
                                pf_done,
                            )
                        )
                        phase, t_last, has_issued, pf_done = (
                            _prefetch_range_until_ready_seq(
                                pf1_base,
                                pf1_nbytes,
                                worker_id,
                                total_workers,
                                phase,
                                pace_ns,
                                ready_ptr,
                                seq,
                                t_last,
                                has_issued,
                                pf_done,
                            )
                        )
                        phase, t_last, has_issued, pf_done = (
                            _prefetch_range_until_ready_seq(
                                pf2_base,
                                pf2_nbytes,
                                worker_id,
                                total_workers,
                                phase,
                                pace_ns,
                                ready_ptr,
                                seq,
                                t_last,
                                has_issued,
                                pf_done,
                            )
                        )
                    if tidx == Int32(0):
                        spin_until_eq_acquire_gpu_u64(
                            ready_ptr, seq, sleep_ns=GPU_WAKE_SLEEP_NS
                        )
                    cute.arch.sync_threads()

            # 4. Fused reduction + mHC post-Y + RMSNorm (+ optional MXFP8).
            failed = ld_relaxed_gpu_u64(poison_ptr)
            if failed == Uint64(0):
                row_bytes = Int64(self._hidden * 2)
                row = bidx
                while row < tokens:
                    self._reduce_and_post_y_norm_row(
                        row,
                        tidx,
                        lane,
                        warp,
                        slot,
                        slot_bytes,
                        x_base,
                        addend_base,
                        recv_base,
                        row_bytes,
                        res_base_all,
                        out_base_all,
                        y_base_all,
                        norm_base,
                        norm_t,
                        prev_post,
                        prev_comb,
                        pre_mix,
                        a_values_u32,
                        a_scales,
                        warp_sq,
                        cta_sq,
                        coeff_smem,
                    )
                    cute.arch.sync_threads()
                    row += gdim

            # 5. Epilogue: advance epoch from last finishing CTA using GPU-local poison.
            if gdim != Int32(1):
                fence_sc_gpu()
            cute.arch.sync_threads()
            if tidx == Int32(0):
                last_finisher = gdim == Int32(1)
                if gdim != Int32(1):
                    prior = atomic_add_relaxed_gpu_u32(tail_counter_ptr, Uint32(1))
                    last_finisher = (prior + Uint32(1)) % Uint32(gdim) == Uint32(0)
                    if last_finisher:
                        fence_sc_gpu()
                if last_finisher:
                    if ld_relaxed_gpu_u64(poison_ptr) == Uint64(0):
                        st_release_gpu_u64(epoch_ptr, seq)

        if cutlass.const_expr(self._release_dependents):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


def _normalize_norm_dtype(norm_dtype: str | torch.dtype) -> str:
    try:
        return _NORM_DTYPE_NAMES[norm_dtype]
    except KeyError:
        raise ValueError(
            f"unsupported RoCE fused mHC norm dtype {norm_dtype!r}"
        ) from None


def _process_key(
    world_size: int,
    rank: int,
    hidden: int,
    norm_eps: float,
    norm_dtype_name: str,
    slots: int,
    flag_stride: int,
    hca_count: int,
    has_addend: bool,
    emit_mxfp8: bool,
    release_dependents: bool,
    use_pdl: bool,
    wait_sinkhorn_flag: bool,
    has_l2_prefetch: bool,
    device_index: int,
) -> tuple[object, ...]:
    return (
        int(world_size),
        int(rank),
        int(hidden),
        float(norm_eps),
        str(norm_dtype_name),
        int(slots),
        int(flag_stride),
        int(hca_count),
        bool(has_addend),
        bool(emit_mxfp8),
        bool(release_dependents) and bool(use_pdl),
        bool(use_pdl),
        bool(wait_sinkhorn_flag),
        bool(has_l2_prefetch),
        int(device_index),
    )


def launcher_process_key(
    world_size: int,
    rank: int,
    hidden: int,
    norm_eps: float,
    norm_dtype: str | torch.dtype,
    slots: int,
    flag_stride: int,
    hca_count: int,
    device_index: int,
    *,
    has_addend: bool = False,
    emit_mxfp8: bool = False,
    release_dependents: bool = False,
    use_pdl: bool = True,
    wait_sinkhorn_flag: bool = False,
    has_l2_prefetch: bool = False,
) -> tuple[object, ...]:
    """Return the process-local cache key matching ``get_launcher`` arguments."""
    return _process_key(
        world_size,
        rank,
        hidden,
        norm_eps,
        _normalize_norm_dtype(norm_dtype),
        slots,
        flag_stride,
        hca_count,
        has_addend,
        emit_mxfp8,
        release_dependents,
        use_pdl,
        wait_sinkhorn_flag,
        has_l2_prefetch,
        device_index,
    )


def is_launcher_prepared(
    world_size: int,
    rank: int,
    hidden: int,
    norm_eps: float,
    norm_dtype: str | torch.dtype,
    slots: int,
    flag_stride: int,
    hca_count: int,
    device_index: int,
    *,
    has_addend: bool = False,
    emit_mxfp8: bool = False,
    release_dependents: bool = False,
    use_pdl: bool = True,
    wait_sinkhorn_flag: bool = False,
    has_l2_prefetch: bool = False,
) -> bool:
    """Return whether this exact process-local fused mHC launcher is loaded."""
    return (
        launcher_process_key(
            world_size,
            rank,
            hidden,
            norm_eps,
            norm_dtype,
            slots,
            flag_stride,
            hca_count,
            device_index,
            has_addend=has_addend,
            emit_mxfp8=emit_mxfp8,
            release_dependents=release_dependents,
            use_pdl=use_pdl,
            wait_sinkhorn_flag=wait_sinkhorn_flag,
            has_l2_prefetch=has_l2_prefetch,
        )
        in _PREPARED_LAUNCHERS
    )


@program_cache
def get_launcher(
    world_size: int,
    rank: int,
    hidden: int,
    norm_eps: float,
    norm_dtype: str | torch.dtype,
    slots: int,
    flag_stride: int,
    hca_count: int,
    device_index: int,
    *,
    has_addend: bool = False,
    emit_mxfp8: bool = False,
    release_dependents: bool = False,
    use_pdl: bool = True,
    wait_sinkhorn_flag: bool = False,
    has_l2_prefetch: bool = False,
) -> Callable[..., None]:
    """Compile and cache one fused RoCE one-shot + mHC post-Y RMSNorm launcher.

    ``use_pdl`` enables SM90+ CUDA programmatic dependent launch and entry
    ``griddepcontrol_wait``; ``release_dependents`` (effective only when
    ``use_pdl=True``) emits ``griddepcontrol_launch_dependents`` after the
    final CTA advances ``epoch_ptr``; ``wait_sinkhorn_flag`` waits on and
    resets a caller-owned 32-bit GPU-L2 semaphore written by a concurrent
    Sinkhorn kernel before entering step 4; ``has_l2_prefetch`` overlaps
    paced 16 KiB hardware TMA L2 prefetches for up to three weight ranges
    during step 3's poll RTT.
    """
    norm_dtype_name = _normalize_norm_dtype(norm_dtype)
    norm_is_bf16 = norm_dtype_name == "bfloat16"
    use_pdl_b = bool(use_pdl)
    release_b = bool(release_dependents) and use_pdl_b
    wait_sinkhorn_b = bool(wait_sinkhorn_flag)
    has_l2_prefetch_b = bool(has_l2_prefetch)
    process_key = launcher_process_key(
        world_size,
        rank,
        hidden,
        norm_eps,
        norm_dtype_name,
        slots,
        flag_stride,
        hca_count,
        device_index,
        has_addend=has_addend,
        emit_mxfp8=emit_mxfp8,
        release_dependents=release_b,
        use_pdl=use_pdl_b,
        wait_sinkhorn_flag=wait_sinkhorn_b,
        has_l2_prefetch=has_l2_prefetch_b,
    )
    del device_index
    launch = RoceOneshotMhcPostYNormLaunch(
        world_size,
        rank,
        hidden,
        norm_eps,
        norm_is_bf16,
        slots,
        flag_stride,
        hca_count,
        has_addend=has_addend,
        emit_mxfp8=emit_mxfp8,
        release_dependents=release_b,
        use_pdl=use_pdl_b,
        wait_sinkhorn_flag=wait_sinkhorn_b,
        has_l2_prefetch=has_l2_prefetch_b,
    )
    cache_key = (
        int(world_size),
        int(rank),
        int(hidden),
        float(norm_eps),
        norm_dtype_name,
        int(slots),
        int(flag_stride),
        int(hca_count),
        bool(has_addend),
        bool(emit_mxfp8),
        release_b,
        use_pdl_b,
        wait_sinkhorn_b,
        int(HOST_POLL_SLEEP_NS),
        int(GPU_WAKE_SLEEP_NS),
        has_l2_prefetch_b,
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=launch, cache_key=cache_key
    )
    norm_cute_dt = BFloat16 if norm_is_bf16 else Float32
    raw = b12x_compile(
        launch,
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(norm_cute_dt, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        Int32(1),
        Int32(int(hidden) * 2),
        Int64(16),
        Int64(16),
        Int64(16),
        Int64(16),
        Int64(4096),
        Int64(16),
        Int64(16),
        Int64(16),
        Int64(16),
        Int64(16),
        Int64(16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        Int64(0),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        Int64(0),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        Int64(0),
        Uint32(1),
        Int32(1),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "comm.roce.oneshot_mhc_post_y_norm", 6, cache_key
        ),
    )

    def run(
        x_address: int,
        res_address: int,
        prev_post_address: int,
        prev_comb_address: int,
        pre_mix_address: int,
        norm_address: int,
        out_address: int,
        y_address: int,
        tokens: int,
        nbytes: int,
        recv_base: int,
        flag_base: int,
        send_base: int,
        ctrl_base: int,
        slot_bytes: int,
        epoch_address: int,
        stage_counter_address: int,
        tail_counter_address: int,
        ready_address: int,
        poison_address: int,
        spin_limit: int,
        grid_x: int,
        *,
        addend_address: int = 0,
        a_values_address: int = 0,
        a_scales_address: int = 0,
        sinkhorn_done_flag_address: int = 0,
        pf0_address: int = 0,
        pf0_nbytes: int = 0,
        pf1_address: int = 0,
        pf1_nbytes: int = 0,
        pf2_address: int = 0,
        pf2_nbytes: int = 0,
    ) -> None:
        """Launch the compiled fused kernel with runtime addresses and scalars.

        Multi-block launches (``grid_x > 1``) require all ``grid_x`` CTAs to be
        co-resident simultaneously across grid-wide arrival barriers, verified
        below via ``require_min_compute_sms``. When ``wait_sinkhorn_flag=True``,
        requires at least ``grid_x + 1`` compute SMs so a concurrent non-cooperative
        Sinkhorn producer always makes forward progress.
        """
        tokens_i = int(tokens)
        nbytes_i = int(nbytes)
        grid_x_i = int(grid_x)
        if tokens_i < 1:
            raise ValueError(
                f"RoCE fused mHC launch requires tokens >= 1, got {tokens}"
            )
        expected_nbytes = tokens_i * int(hidden) * 2
        if nbytes_i != expected_nbytes:
            raise ValueError(
                f"RoCE fused mHC launch requires nbytes == {expected_nbytes}, got {nbytes}"
            )
        if grid_x_i < 1 or (grid_x_i & (grid_x_i - 1)) != 0:
            raise ValueError(
                f"RoCE fused mHC launch requires power-of-two grid_x >= 1, got {grid_x}"
            )
        if grid_x_i > 1 and int(ready_address) == 0:
            raise ValueError(
                "RoCE fused mHC multi-block launch requires a non-zero ready_address"
            )
        if has_addend and int(addend_address) == 0:
            raise ValueError(
                "RoCE fused mHC launcher compiled with has_addend=True requires addend_address"
            )
        if not has_addend and int(addend_address) != 0:
            raise ValueError(
                "RoCE fused mHC launcher compiled with has_addend=False does not accept addend_address"
            )
        if emit_mxfp8 and (int(a_values_address) == 0 or int(a_scales_address) == 0):
            raise ValueError(
                "RoCE fused mHC launcher compiled with emit_mxfp8=True requires a_values and a_scales addresses"
            )
        if not emit_mxfp8 and (int(a_values_address) != 0 or int(a_scales_address) != 0):
            raise ValueError(
                "RoCE fused mHC launcher compiled with emit_mxfp8=False does not accept a_values or a_scales addresses"
            )
        flag_addr_i = int(sinkhorn_done_flag_address)
        if wait_sinkhorn_b:
            if flag_addr_i == 0 or flag_addr_i % 4 != 0:
                raise ValueError(
                    "RoCE fused mHC launcher compiled with wait_sinkhorn_flag=True requires a non-zero 4-byte aligned sinkhorn_done_flag_address"
                )
        elif flag_addr_i != 0:
            raise ValueError(
                "RoCE fused mHC launcher compiled with wait_sinkhorn_flag=False does not accept sinkhorn_done_flag_address"
            )
        pf0_addr_i, pf0_nb_i = int(pf0_address), int(pf0_nbytes)
        pf1_addr_i, pf1_nb_i = int(pf1_address), int(pf1_nbytes)
        pf2_addr_i, pf2_nb_i = int(pf2_address), int(pf2_nbytes)
        if not has_l2_prefetch_b:
            if any(
                v != 0
                for v in (
                    pf0_addr_i,
                    pf0_nb_i,
                    pf1_addr_i,
                    pf1_nb_i,
                    pf2_addr_i,
                    pf2_nb_i,
                )
            ):
                raise ValueError(
                    "RoCE fused mHC launcher compiled with has_l2_prefetch=False does not accept prefetch ranges"
                )
        else:
            for slot_idx, (p_addr, p_nb) in enumerate(
                ((pf0_addr_i, pf0_nb_i), (pf1_addr_i, pf1_nb_i), (pf2_addr_i, pf2_nb_i))
            ):
                if p_nb < 0 or (p_nb > 0 and p_addr == 0):
                    raise ValueError(
                        f"RoCE fused mHC prefetch range {slot_idx} requires non-zero address when nbytes > 0, got ({p_addr}, {p_nb})"
                    )
        launch_stream = current_cuda_stream()
        require_min_compute_sms(
            grid_x_i + (1 if wait_sinkhorn_b else 0),
            stream=launch_stream,
            owner="RoCE oneshot mHC PostYNorm",
        )
        eff_addend = int(addend_address) if has_addend else int(x_address)
        eff_a_vals = int(a_values_address) if emit_mxfp8 else int(y_address)
        eff_a_scales = int(a_scales_address) if emit_mxfp8 else int(y_address)
        eff_flag = flag_addr_i if wait_sinkhorn_b else int(poison_address)
        eff_pf0 = pf0_addr_i if (has_l2_prefetch_b and pf0_nb_i > 0) else int(x_address)
        eff_pf1 = pf1_addr_i if (has_l2_prefetch_b and pf1_nb_i > 0) else int(x_address)
        eff_pf2 = pf2_addr_i if (has_l2_prefetch_b and pf2_nb_i > 0) else int(x_address)
        eff_pf0_nb = pf0_nb_i if (has_l2_prefetch_b and pf0_nb_i > 0) else 0
        eff_pf1_nb = pf1_nb_i if (has_l2_prefetch_b and pf1_nb_i > 0) else 0
        eff_pf2_nb = pf2_nb_i if (has_l2_prefetch_b and pf2_nb_i > 0) else 0
        raw(
            make_ptr(BFloat16, int(x_address), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(
                BFloat16, eff_addend, cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                BFloat16, int(res_address), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Float32, int(prev_post_address), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Float32, int(prev_comb_address), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Float32, int(pre_mix_address), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                norm_cute_dt, int(norm_address), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                BFloat16, int(out_address), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(BFloat16, int(y_address), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint32, eff_a_vals, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, eff_a_scales, cute.AddressSpace.gmem, assumed_align=16),
            Int32(int(tokens)),
            Int32(int(nbytes)),
            Int64(int(recv_base)),
            Int64(int(flag_base)),
            Int64(int(send_base)),
            Int64(int(ctrl_base)),
            Int64(int(slot_bytes)),
            Int64(int(epoch_address)),
            Int64(int(stage_counter_address)),
            Int64(int(tail_counter_address)),
            Int64(int(ready_address)),
            Int64(int(poison_address)),
            Int64(eff_flag),
            make_ptr(Uint8, eff_pf0, cute.AddressSpace.gmem, assumed_align=16),
            Int64(eff_pf0_nb),
            make_ptr(Uint8, eff_pf1, cute.AddressSpace.gmem, assumed_align=16),
            Int64(eff_pf1_nb),
            make_ptr(Uint8, eff_pf2, cute.AddressSpace.gmem, assumed_align=16),
            Int64(eff_pf2_nb),
            Uint32(int(spin_limit)),
            Int32(int(grid_x)),
            launch_stream,
        )

    run._process_key = process_key
    if not planning():
        _PREPARED_LAUNCHERS[process_key] = raw
    return attach_programs(run, raw)


__all__ = [
    "ERROR_KIND_SINKHORN_TIMEOUT",
    "MAX_FUSED_THREADS",
    "RoceOneshotMhcPostYNormLaunch",
    "_mhc_grid_blocks",
    "_mhc_launch_geometry",
    "get_launcher",
    "is_launcher_prepared",
    "launcher_process_key",
]
