# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Paced Blackwell/Hopper TMA L2 weight prefetch kernels and side-stream helper.

Provides:
- Shared CuTe DSL PTX intrinsics for 16 KiB ``cp.async.bulk.prefetch.L2.global``
  issuance, ``%globaltimer`` pacing, GPU-scope acquire loads, and CTA-scope
  shared-memory acquire/release synchronization (also reused by
  ``_roce_mhc_post_y_norm_cute.py`` during RoCE one-shot poll RTT).
- ``L2WeightPrefetchLaunch``: a standalone 4-CTA, ``250 ns``-paced,
  ``max_ns``-bounded TMA L2 prefetch kernel that accepts up to three relocatable
  ``torch.Tensor`` buffers through ``flare::l2_prefetch_tma`` without baking raw
  device addresses into compiled graphs.
- ``PreparedL2Prefetch``: a ``side_streams.register``-based wrapper that forks a
  bounded TMA prefetch onto a dedicated low-priority side stream (defaulting to
  ``l2-prefetch``) and joins it before the consumer projection executes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from b12x._lib.compile_plan import attach_programs, planning
from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.program_cache import program_cache, register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

from hyperflare_recipes.components import side_streams
from hyperflare_recipes.components.collectives import order_barrier
from ignition.preparation.tuning import register_finalizer

PREFETCH_CHUNK_BYTES = 16384
DEFAULT_SIDE_GRID_X = 4
DEFAULT_SIDE_PACE_NS = 250
L2_PREFETCH_STREAM_PURPOSE = "l2-prefetch"

_PREPARED_PREFETCH_LAUNCHERS: dict[tuple[object, ...], object] = {}
register_program_cache(_PREPARED_PREFETCH_LAUNCHERS)


@dsl_user_op
def cp_async_bulk_prefetch_l2(
    addr: Int64, nbytes: Uint32, *, loc=None, ip=None
) -> None:
    """Issue one hardware TMA L2 prefetch for ``[addr, addr + nbytes)``."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(nbytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def globaltimer_u64(*, loc=None, ip=None) -> Uint64:
    """Read the 64-bit GPU ``%globaltimer`` counter in nanoseconds."""
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [],
            "mov.u64 $0, %globaltimer;",
            "=l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_acquire_gpu_u64(addr: Int64, *, loc=None, ip=None) -> Uint64:
    """GPU-scope acquire 64-bit global load."""
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.acquire.gpu.global.u64 $0, [$1];",
            "=l,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_acquire_cta_shared_u32(smem_addr: Int32, *, loc=None, ip=None) -> Uint32:
    """CTA-scope acquire 32-bit shared-memory load."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "ld.acquire.cta.shared::cta.u32 $0, [$1];",
            "=r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_release_cta_shared_u32(
    smem_addr: Int32, value: Uint32, *, loc=None, ip=None
) -> None:
    """CTA-scope release 32-bit shared-memory store."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.release.cta.shared::cta.u32 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def prefetch_range_paced_bounded(
    base: Int64,
    nbytes: Int64,
    worker_id: Int32,
    total_workers: Int32,
    phase: Int64,
    pace_ns: Uint64,
    t_start: Uint64,
    max_ns: Uint64,
    t_last: Uint64,
    has_issued: Int32,
    done: Int32,
) -> tuple[Int64, Uint64, Int32, Int32]:
    """Issue paced 16 KiB TMA L2 prefetches across ``[base, base + nbytes)`` until ``max_ns``."""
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
                if has_issued != Int32(0) and pace_ns > Uint64(0):
                    waiting = Int32(1)
                    while waiting != Int32(0):
                        now = globaltimer_u64()
                        if max_ns > Uint64(0) and (now - t_start) >= max_ns:
                            done = Int32(1)
                            waiting = Int32(0)
                        elif (now - t_last) >= pace_ns:
                            waiting = Int32(0)
                if done == Int32(0):
                    now = globaltimer_u64()
                    if max_ns > Uint64(0) and (now - t_start) >= max_ns:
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
                            t_last = now
                            cp_async_bulk_prefetch_l2(aligned_base + off, Uint32(sz))
                            has_issued = Int32(1)
                        idx = idx + w64
            phase = phase + chunks
    return phase, t_last, has_issued, done


class L2WeightPrefetchLaunch:
    """Standalone paced TMA L2 weight prefetch kernel for up to three buffers."""

    @cute.jit
    def __call__(
        self,
        pf0_ptr: cute.Pointer,
        pf0_nbytes: Int64,
        pf1_ptr: cute.Pointer,
        pf1_nbytes: Int64,
        pf2_ptr: cute.Pointer,
        pf2_nbytes: Int64,
        pace_ns: Uint64,
        max_ns: Uint64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            pf0_ptr,
            pf0_nbytes,
            pf1_ptr,
            pf1_nbytes,
            pf2_ptr,
            pf2_nbytes,
            pace_ns,
            max_ns,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(32, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        pf0_ptr: cute.Pointer,
        pf0_nbytes: Int64,
        pf1_ptr: cute.Pointer,
        pf1_nbytes: Int64,
        pf2_ptr: cute.Pointer,
        pf2_nbytes: Int64,
        pace_ns: Uint64,
        max_ns: Uint64,
    ) -> None:
        tidx_raw, _, _ = cute.arch.thread_idx()
        if Int32(tidx_raw) == Int32(0):
            bidx_raw, _, _ = cute.arch.block_idx()
            gdim_raw, _, _ = cute.arch.grid_dim()
            worker_id = Int32(bidx_raw)
            total_workers = Int32(gdim_raw)
            t_start = globaltimer_u64()
            t_last = t_start
            has_issued = Int32(0)
            done = Int32(0)
            phase = Int64(0)

            phase, t_last, has_issued, done = prefetch_range_paced_bounded(
                Int64(pf0_ptr.toint()),
                pf0_nbytes,
                worker_id,
                total_workers,
                phase,
                pace_ns,
                t_start,
                max_ns,
                t_last,
                has_issued,
                done,
            )
            phase, t_last, has_issued, done = prefetch_range_paced_bounded(
                Int64(pf1_ptr.toint()),
                pf1_nbytes,
                worker_id,
                total_workers,
                phase,
                pace_ns,
                t_start,
                max_ns,
                t_last,
                has_issued,
                done,
            )
            phase, t_last, has_issued, done = prefetch_range_paced_bounded(
                Int64(pf2_ptr.toint()),
                pf2_nbytes,
                worker_id,
                total_workers,
                phase,
                pace_ns,
                t_start,
                max_ns,
                t_last,
                has_issued,
                done,
            )


def l2_prefetch_process_key(device_index: int) -> tuple[object, ...]:
    return ("l2_prefetch_tma", int(device_index))


@program_cache
def get_l2_prefetch_launcher(device_index: int) -> Callable[..., None]:
    """Compile and cache the standalone paced TMA L2 weight prefetch launcher."""
    if isinstance(device_index, bool) or int(device_index) < 0:
        raise ValueError(f"l2_prefetch_tma requires a non-negative CUDA device index, got {device_index!r}")
    ordinal = int(device_index)
    process_key = l2_prefetch_process_key(ordinal)
    launch = L2WeightPrefetchLaunch()
    cache_key = ("l2_prefetch_tma", PREFETCH_CHUNK_BYTES)
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=launch, cache_key=cache_key
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            launch,
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            Int64(0),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            Int64(0),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            Int64(0),
            Uint64(DEFAULT_SIDE_PACE_NS),
            Uint64(0),
            Int32(DEFAULT_SIDE_GRID_X),
            current_cuda_stream(ordinal),
            compile_spec=KernelCompileSpec.from_key("comm.l2_prefetch_tma", 1, cache_key),
        )

    def run(
        pf0_address: int,
        pf0_nbytes: int,
        *,
        pf1_address: int = 0,
        pf1_nbytes: int = 0,
        pf2_address: int = 0,
        pf2_nbytes: int = 0,
        pace_ns: int = DEFAULT_SIDE_PACE_NS,
        max_ns: int = 0,
        grid_x: int = DEFAULT_SIDE_GRID_X,
    ) -> None:
        pf0_addr_i = int(pf0_address)
        pf0_nb_i = int(pf0_nbytes)
        pf1_addr_i = int(pf1_address)
        pf1_nb_i = int(pf1_nbytes)
        pf2_addr_i = int(pf2_address)
        pf2_nb_i = int(pf2_nbytes)
        pace_i = int(pace_ns)
        max_i = int(max_ns)
        grid_i = int(grid_x)
        if pf0_addr_i == 0 or pf0_nb_i < 0:
            raise ValueError(
                f"l2_prefetch_tma requires non-zero pf0_address and non-negative pf0_nbytes, got ({pf0_addr_i}, {pf0_nb_i})"
            )
        if pf1_nb_i < 0 or (pf1_nb_i > 0 and pf1_addr_i == 0):
            raise ValueError(
                f"l2_prefetch_tma requires non-zero pf1_address when pf1_nbytes > 0, got ({pf1_addr_i}, {pf1_nb_i})"
            )
        if pf2_nb_i < 0 or (pf2_nb_i > 0 and pf2_addr_i == 0):
            raise ValueError(
                f"l2_prefetch_tma requires non-zero pf2_address when pf2_nbytes > 0, got ({pf2_addr_i}, {pf2_nb_i})"
            )
        if pace_i < 0 or max_i < 0 or grid_i < 1:
            raise ValueError(
                f"l2_prefetch_tma requires pace_ns >= 0, max_ns >= 0, grid_x >= 1, got ({pace_i}, {max_i}, {grid_i})"
            )
        if pf0_nb_i == 0 and pf1_nb_i == 0 and pf2_nb_i == 0:
            return
        eff_pf1 = pf1_addr_i if pf1_nb_i > 0 else pf0_addr_i
        eff_pf2 = pf2_addr_i if pf2_nb_i > 0 else pf0_addr_i
        with torch.cuda.device(ordinal):
            raw(
                make_ptr(Uint8, pf0_addr_i, cute.AddressSpace.gmem, assumed_align=16),
                Int64(pf0_nb_i),
                make_ptr(Uint8, eff_pf1, cute.AddressSpace.gmem, assumed_align=16),
                Int64(pf1_nb_i),
                make_ptr(Uint8, eff_pf2, cute.AddressSpace.gmem, assumed_align=16),
                Int64(pf2_nb_i),
                Uint64(pace_i),
                Uint64(max_i),
                Int32(grid_i),
                current_cuda_stream(ordinal),
            )

    run._process_key = process_key
    if not planning():
        _PREPARED_PREFETCH_LAUNCHERS[process_key] = raw
    return attach_programs(run, raw)


def prepare_l2_prefetch(device: torch.device) -> Callable[..., None]:
    """Compile and load the standalone TMA L2 prefetch kernel onto ``device``."""
    from b12x.preparation import load_programs

    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"prepare_l2_prefetch requires a CUDA device, got {dev!r}")
    ordinal = int(torch.cuda.current_device() if dev.index is None else dev.index)
    with torch.cuda.device(ordinal):
        launcher = get_l2_prefetch_launcher(ordinal)
        load_programs(launcher)
    return launcher


def launch_l2_prefetch_tma(
    pf0: torch.Tensor,
    pf1: torch.Tensor | None = None,
    pf2: torch.Tensor | None = None,
    *,
    max_ns: int = 0,
    pace_ns: int = DEFAULT_SIDE_PACE_NS,
    grid_x: int = DEFAULT_SIDE_GRID_X,
    launcher: Callable[..., None] | None = None,
) -> None:
    """Launch paced TMA L2 weight prefetch on the current CUDA stream."""
    if not pf0.is_cuda:
        raise ValueError(f"l2_prefetch_tma requires CUDA tensors, got {pf0.device}")
    for extra in (pf1, pf2):
        if extra is not None and extra.device != pf0.device:
            raise ValueError(
                f"l2_prefetch_tma tensors must share device {pf0.device}, got {extra.device}"
            )
    ordinal = int(torch.cuda.current_device() if pf0.device.index is None else pf0.device.index)
    if launcher is None:
        with torch.cuda.device(ordinal):
            launcher = get_l2_prefetch_launcher(ordinal)
    else:
        launcher_key = getattr(launcher, "_process_key", None)
        expected_key = l2_prefetch_process_key(ordinal)
        if launcher_key is not None and launcher_key != expected_key:
            raise ValueError(
                f"l2_prefetch_tma launcher prepared for {launcher_key} cannot run on cuda:{ordinal}"
            )
    launcher(
        int(pf0.data_ptr()),
        int(pf0.nbytes),
        pf1_address=0 if pf1 is None else int(pf1.data_ptr()),
        pf1_nbytes=0 if pf1 is None else int(pf1.nbytes),
        pf2_address=0 if pf2 is None else int(pf2.data_ptr()),
        pf2_nbytes=0 if pf2 is None else int(pf2.nbytes),
        pace_ns=int(pace_ns),
        max_ns=int(max_ns),
        grid_x=int(grid_x),
    )


@torch.library.custom_op("flare::l2_prefetch_tma", mutates_args=())
def _l2_prefetch_tma_op(
    pf0: torch.Tensor,
    pf1: torch.Tensor | None,
    pf2: torch.Tensor | None,
    max_ns: int = 0,
    pace_ns: int = DEFAULT_SIDE_PACE_NS,
    grid_x: int = DEFAULT_SIDE_GRID_X,
) -> None:
    launch_l2_prefetch_tma(
        pf0, pf1, pf2, max_ns=int(max_ns), pace_ns=int(pace_ns), grid_x=int(grid_x)
    )


@_l2_prefetch_tma_op.register_fake
def _fake_l2_prefetch_tma_op(
    pf0,
    pf1,
    pf2,
    max_ns=0,
    pace_ns=DEFAULT_SIDE_PACE_NS,
    grid_x=DEFAULT_SIDE_GRID_X,
) -> None:
    if pf0.device.type != "cuda":
        raise ValueError(f"l2_prefetch_tma requires CUDA tensors, got {pf0.device}")


def l2_prefetch_tma(
    pf0: torch.Tensor,
    pf1: torch.Tensor | None = None,
    pf2: torch.Tensor | None = None,
    *,
    max_ns: int = 0,
    pace_ns: int = DEFAULT_SIDE_PACE_NS,
    grid_x: int = DEFAULT_SIDE_GRID_X,
) -> None:
    """Traced custom-op entry point for standalone paced TMA L2 weight prefetch."""
    _l2_prefetch_tma_op(pf0, pf1, pf2, int(max_ns), int(pace_ns), int(grid_x))


def contiguous_storage_view(tensor: torch.Tensor | None) -> torch.Tensor | None:
    """Return a zero-copy contiguous view over ``tensor``'s storage, or ``None`` if non-dense."""
    if not isinstance(tensor, torch.Tensor) or int(tensor.nbytes) < 16:
        return None
    if tensor.is_contiguous():
        return tensor
    if tensor.ndim == 6:
        # Inverse of b12x dense_scale_view_from_storage ([32, 4, m_tiles, 4, k_tiles, L]).
        view = tensor.permute(5, 2, 4, 0, 1, 3)
        if view.is_contiguous():
            return view.view(torch.uint8)
    if tensor.ndim == 3:
        # Physical [L, M, K] backing for MXFP8Rows.values logical [M, K, L].
        view = tensor.permute(2, 0, 1)
        if view.is_contiguous():
            return view
    if tensor.ndim >= 2:
        order = sorted(range(tensor.ndim), key=lambda d: (-int(tensor.stride(d)), -int(tensor.shape[d])))
        view = tensor.permute(*order)
        if view.is_contiguous():
            return view
    return None


def extract_linear_prefetch_tensors(weight: object) -> tuple[torch.Tensor, ...]:
    """Extract contiguous persistent weight tensors (values, scale_mma) for TMA L2 prefetch."""
    if weight is None:
        return ()
    if isinstance(weight, torch.Tensor):
        view = contiguous_storage_view(weight)
        return () if view is None else (view,)
    inner = getattr(weight, "weight", None)
    if inner is not None and hasattr(inner, "values"):
        candidates = (
            getattr(inner, "values", None),
            getattr(inner, "scale_mma", None),
        )
    elif hasattr(weight, "values"):
        candidates = (
            getattr(weight, "values", None),
            getattr(weight, "scale_mma", None),
        )
    else:
        return ()
    result: list[torch.Tensor] = []
    for tensor in candidates:
        view = contiguous_storage_view(tensor)
        if view is not None:
            result.append(view)
    return tuple(result)


def extract_wo_prefetch_tensors(output_weight: object) -> tuple[torch.Tensor, ...]:
    """Extract contiguous persistent WO-A / WO-B weight tensors for TMA L2 prefetch."""
    if output_weight is None:
        return ()
    if isinstance(output_weight, dict):
        candidates = (output_weight.get("wo_a"), output_weight.get("wo_b"))
    elif hasattr(output_weight, "wo_a") and hasattr(output_weight, "wo_b"):
        wo_a = output_weight.wo_a
        wo_b = output_weight.wo_b
        candidates = (
            getattr(wo_a, "values", None),
            getattr(wo_b, "values", None),
            getattr(wo_b, "scale_mma", None),
        )
    else:
        return ()
    result: list[torch.Tensor] = []
    for tensor in candidates:
        view = contiguous_storage_view(tensor)
        if view is not None:
            result.append(view)
    return tuple(result)


def collect_prefetch_tensors(
    candidates: Sequence[torch.Tensor | None],
    *,
    device: torch.device,
    max_count: int = 3,
) -> tuple[torch.Tensor, ...]:
    """Filter persistent dense tensor candidates on ``device`` (up to ``max_count``)."""
    dev = torch.device(device)
    out: list[torch.Tensor] = []
    seen_ids: set[int | tuple[int, int]] = set()
    for tensor in candidates:
        view = contiguous_storage_view(tensor)
        if view is None or view.device != dev:
            continue
        ptr = 0 if view.device.type == "meta" else int(view.data_ptr())
        tid: int | tuple[int, int] = (
            id(view.untyped_storage()) if ptr == 0 else (ptr, int(view.nbytes))
        )
        if tid in seen_ids:
            continue
        seen_ids.add(tid)
        out.append(view)
        if len(out) >= max_count:
            break
    return tuple(out)


class PreparedL2Prefetch:
    """Side-stream TMA L2 prefetch helper registered on a low-priority side stream."""

    PURPOSE = L2_PREFETCH_STREAM_PURPOSE

    def __init__(
        self,
        tensors: Sequence[torch.Tensor | None],
        *,
        device: torch.device,
        max_ns: int,
        pace_ns: int = DEFAULT_SIDE_PACE_NS,
        grid_x: int = DEFAULT_SIDE_GRID_X,
        purpose: str = L2_PREFETCH_STREAM_PURPOSE,
        low_priority: bool = True,
        session=None,
    ) -> None:
        self.device = torch.device(device)
        self.tensors = collect_prefetch_tensors(tensors, device=self.device, max_count=3)
        self.max_ns = int(max_ns)
        self.pace_ns = int(pace_ns)
        self.grid_x = int(grid_x)
        self.purpose = str(purpose)
        self.low_priority = bool(low_priority)
        self._launcher: Callable[..., None] | None = None
        self.task: side_streams.Task | None = None
        if self.tensors and self.device.type == "cuda":
            self.task = side_streams.register(
                self._run,
                self.purpose,
                self.device,
                low_priority=self.low_priority,
            )
            if session is not None:
                register_finalizer(session, self._finalize)
            else:
                self._finalize()

    @property
    def active(self) -> bool:
        return self.task is not None and bool(self.tensors)

    def _finalize(self) -> None:
        if self.active and self._launcher is None:
            self._launcher = prepare_l2_prefetch(self.device)

    def _run(self, inputs, outputs) -> None:
        del outputs
        if not inputs:
            return
        launcher = self._launcher
        if launcher is None:
            launcher = prepare_l2_prefetch(self.device)
            self._launcher = launcher
        pf0 = inputs[0]
        pf1 = inputs[1] if len(inputs) > 1 else None
        pf2 = inputs[2] if len(inputs) > 2 else None
        launch_l2_prefetch_tma(
            pf0,
            pf1,
            pf2,
            max_ns=self.max_ns,
            pace_ns=self.pace_ns,
            grid_x=self.grid_x,
            launcher=launcher,
        )

    def start(self, anchor: torch.Tensor) -> torch.Tensor | None:
        """Fork the bounded TMA prefetch onto the side stream before the overlapped op."""
        if not self.active:
            return None
        token = torch.empty((1,), dtype=torch.uint8, device=anchor.device)
        self.task.launch(anchor, self.tensors, [token])
        order_barrier(anchor, [token])
        return token

    def finish(
        self,
        token: torch.Tensor | None,
        dependency: torch.Tensor,
        consumer_anchors: Sequence[torch.Tensor] = (),
    ) -> None:
        """Join the side-stream prefetch before any consumer of ``consumer_anchors`` runs."""
        if token is None or not self.active:
            return
        outs = [token]
        seen = {id(token), id(dependency), *(id(t) for t in self.tensors)}
        for anchor in consumer_anchors:
            if isinstance(anchor, torch.Tensor) and id(anchor) not in seen:
                seen.add(id(anchor))
                outs.append(anchor)
        self.task.join(dependency, self.tensors, outs)


__all__ = [
    "DEFAULT_SIDE_GRID_X",
    "DEFAULT_SIDE_PACE_NS",
    "L2_PREFETCH_STREAM_PURPOSE",
    "L2WeightPrefetchLaunch",
    "PREFETCH_CHUNK_BYTES",
    "PreparedL2Prefetch",
    "collect_prefetch_tensors",
    "contiguous_storage_view",
    "cp_async_bulk_prefetch_l2",
    "extract_linear_prefetch_tensors",
    "extract_wo_prefetch_tensors",
    "get_l2_prefetch_launcher",
    "globaltimer_u64",
    "l2_prefetch_process_key",
    "l2_prefetch_tma",
    "launch_l2_prefetch_tma",
    "ld_acquire_cta_shared_u32",
    "ld_acquire_gpu_u64",
    "prefetch_range_paced_bounded",
    "prepare_l2_prefetch",
    "st_release_cta_shared_u32",
]
