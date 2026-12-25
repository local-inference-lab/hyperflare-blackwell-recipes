# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rank-agnostic TorchDynamo/Ignition AOT runtime operators for GLM-5.4 Pure DCP=9.

All rank-dependent addresses, ranks, and pointers remain strictly inside opaque
weak-referenced owner handles or persistent 1-element device tensors so Ignition's
single-graph rank broadcast produces 100% identical traced graphs on all 9 ranks:

  1. ``Dcp9HeadExchange``:
     - Portable ``DcpAllToAll`` (``PCIeDCPA2A``) 64-head (8 + 8*7 padded into
       72 equal-shard heads) Query AllGather with async ``aux``-stream overlap
       (``start_q_ag`` / ``finish_q_ag``) to hide Q_AG behind full-indexer compute.
     - Zero-copy fused SparseMLA -> ``DcpAllToAll.lse_reduce_scatter`` over
       base-2 or natural-log LSE.
  2. ``PreparedPdlKvBv``:
     - 128-CTA ``W_v`` register-preloaded BMM (``PdlKvBvBmmKernel``) with inline
       fire-and-forget 1D Bulk TMA ``o_proj`` L2 prefetch.
  3. ``dcp9_filter_global_topk_op``:
     - Single-launch Triton compaction kernel filtering global top-2048 indices
       to rank-owned ``g % 9 == dcp_rank`` physical 64-record cache slots.
  4. ``PreparedGlm54DcpReconstruct``:
     - Dynamic-``end_sp`` SM-P2P prefill history reconstructor over
       ``PCIeDCPKVReconstruct`` supporting both 656 B AoS latent pages
       (``planar_index=0``) and 132 B planar FP8 index pages (``planar_index=2``),
       executing 0 PCIe iterations when ``end_sp == 0`` (``prefix == 0``).
"""

from __future__ import annotations

from contextlib import contextmanager, suppress
from dataclasses import dataclass
import itertools
import weakref

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import (
    StreamEventSlot,
    _EVENTS,
    _capture_accepts_stream,
    _runtime_in_capture_context,
    enter_runtime_capture,
    stream_event_wait,
)
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.triton import warmup_triton

from .contract import INDEX_RECORD_BYTES, LATENT_RECORD_BYTES, PAGE_RECORDS
from .indexer import INDEX_TOPK

_HEAD_EX_OWNERS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_HEAD_EX_HANDLES = itertools.count(1)
_PDL_KV_B_V_OWNERS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_PDL_KV_B_V_HANDLES = itertools.count(1)
_RECON_OWNERS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_RECON_HANDLES = itertools.count(1)


@triton.jit(do_not_specialize=("num_seqs", "global_stride", "max_blocks", "table_stride", "out_stride"))
def _dcp9_filter_global_topk_kernel(
    global_topk_ptr,
    positions_ptr,
    requests_ptr,
    block_table_ptr,
    dcp_rank_ptr,
    out_phys_ptr,
    out_lengths_ptr,
    num_seqs,
    global_stride,
    max_blocks,
    table_stride,
    out_stride,
    DCP_SIZE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TOPK: tl.constexpr,
):
    """Filter global top-2048 token IDs to rank-owned physical 64-record slots and compact."""
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, TOPK)
    rank = tl.load(dcp_rank_ptr).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int64)
    req = tl.load(requests_ptr + row).to(tl.int64)
    out_row = out_phys_ptr + row * out_stride
    valid_req = (req >= 0) & (req < num_seqs)

    g = tl.load(global_topk_ptr + row * global_stride + k).to(tl.int64)
    owned = valid_req & (pos >= 0) & (g >= 0) & (g <= pos) & ((g % DCP_SIZE) == rank)
    local = tl.where(owned, g // DCP_SIZE, 0)
    blk = local // PAGE_SIZE
    off = local - blk * PAGE_SIZE
    in_bounds = owned & (blk < max_blocks)
    safe_blk = tl.where(in_bounds, blk, 0)
    safe_req = tl.where(valid_req, req, 0)
    phys_page = tl.load(block_table_ptr + safe_req * table_stride + safe_blk, mask=in_bounds, other=-1).to(tl.int64)
    live = in_bounds & (phys_page >= 0)
    phys_slot = (phys_page * PAGE_SIZE + off).to(tl.int32)

    dst = tl.cumsum(live.to(tl.int32), 0) - 1
    count = tl.sum(live.to(tl.int32), 0)
    tl.store(out_row + k, tl.full((TOPK,), -1, dtype=tl.int32))
    tl.debug_barrier()
    tl.store(out_row + dst, phys_slot, mask=live)
    tl.store(out_lengths_ptr + row, count)


@torch.library.custom_op(
    "flare::glm54_dcp9_filter_topk",
    mutates_args=("out_phys", "out_lengths"),
)
def dcp9_filter_global_topk_op(
    global_topk: torch.Tensor,
    positions: torch.Tensor,
    requests: torch.Tensor,
    block_table: torch.Tensor,
    dcp_rank: torch.Tensor,
    out_phys: torch.Tensor,
    out_lengths: torch.Tensor,
    dcp_size: int = 9,
) -> None:
    rows = int(global_topk.shape[0])
    if rows <= 0:
        return
    with torch.cuda.device(global_topk.device):
        _dcp9_filter_global_topk_kernel[(rows,)](
            global_topk,
            positions,
            requests,
            block_table,
            dcp_rank,
            out_phys,
            out_lengths,
            int(block_table.shape[0]),
            int(global_topk.stride(0)),
            int(block_table.shape[1]),
            int(block_table.stride(0)),
            int(out_phys.stride(0)),
            DCP_SIZE=int(dcp_size),
            PAGE_SIZE=PAGE_RECORDS,
            TOPK=INDEX_TOPK,
            num_warps=8,
        )


@dcp9_filter_global_topk_op.register_fake
def _dcp9_filter_global_topk_fake(
    global_topk, positions, requests, block_table, dcp_rank, out_phys, out_lengths, dcp_size=9
) -> None:
    return None


def warmup_dcp9_filter_topk(device: torch.device, *, dcp_size: int = 9) -> None:
    g = torch.full((1, INDEX_TOPK), -1, dtype=torch.int32, device=device)
    pos = torch.zeros((1,), dtype=torch.int64, device=device)
    req = torch.zeros((1,), dtype=torch.int32, device=device)
    bt = torch.zeros((1, 1), dtype=torch.int32, device=device)
    rk = torch.zeros((1,), dtype=torch.int64, device=device)
    op = torch.full((1, INDEX_TOPK), -1, dtype=torch.int32, device=device)
    ol = torch.zeros((1,), dtype=torch.int32, device=device)
    with torch.cuda.device(device):
        warmup_triton(
            _dcp9_filter_global_topk_kernel,
            (g, pos, req, bt, rk, op, ol, 1, INDEX_TOPK, 1, 1, INDEX_TOPK),
            (1,),
            DCP_SIZE=int(dcp_size),
            PAGE_SIZE=PAGE_RECORDS,
            TOPK=INDEX_TOPK,
            num_warps=8,
        )


@torch.library.custom_op("flare::glm54_pdl_l2_fill", mutates_args=("anchors",))
def _pdl_l2_fill_op(
    t0: torch.Tensor | None,
    t1: torch.Tensor | None,
    t2: torch.Tensor | None,
    anchors: list[torch.Tensor],
    max_b0: int,
    max_b1: int,
    max_b2: int,
    ctas: int = 96,
) -> None:
    """Early-PDL mandatory GDDR7->L2 weight fill on idle SMs with tail griddepcontrol.wait."""
    del anchors
    from b12x.gemm.pdl_bmm_cute import run_pdl_l2_fill

    run_pdl_l2_fill(
        (t0, t1, t2),
        max_bytes=(int(max_b0), int(max_b1), int(max_b2)),
        ctas=int(ctas),
        threads=256,
        use_pdl=True,
        wait_pdl=True,
        launch_dependents=False,
    )


@_pdl_l2_fill_op.register_fake
def _pdl_l2_fill_fake(t0, t1, t2, anchors, max_b0, max_b1, max_b2, ctas=96) -> None:
    return None


def pdl_l2_fill(
    t0: torch.Tensor | None,
    t1: torch.Tensor | None,
    anchors: list[torch.Tensor] | tuple[torch.Tensor, ...],
    *,
    t2: torch.Tensor | None = None,
    max_b0: int = 32 << 20,
    max_b1: int = 16 << 20,
    max_b2: int = 8 << 20,
    ctas: int = 96,
) -> None:
    if t0 is None and t1 is None and t2 is None:
        return
    _pdl_l2_fill_op(t0, t1, t2, list(anchors), int(max_b0), int(max_b1), int(max_b2), int(ctas))


@torch.library.custom_op("flare::glm54_dcp9_q_ag", mutates_args=("out_q",))
def _dcp9_q_ag_op(
    local_q: torch.Tensor,
    out_q: torch.Tensor,
    dependencies: list[torch.Tensor],
    handle: int,
    prefetch_weight: torch.Tensor | None = None,
) -> None:
    del dependencies
    _HEAD_EX_OWNERS[handle]._run_q_ag(local_q, out_q, prefetch_weight=prefetch_weight)


@_dcp9_q_ag_op.register_fake
def _dcp9_q_ag_fake(local_q, out_q, dependencies, handle, prefetch_weight=None) -> None:
    return None


@torch.library.custom_op("flare::glm54_dcp9_q_ag_async", mutates_args=("out_q",))
def _dcp9_q_ag_async_op(
    local_q: torch.Tensor,
    out_q: torch.Tensor,
    dependencies: list[torch.Tensor],
    handle: int,
    stream: int,
    handoff_ev: int,
    done_ev: int,
    prefetch_weight: torch.Tensor | None = None,
) -> None:
    del dependencies
    main = torch.cuda.current_stream(local_q.device)
    aux = torch.cuda.ExternalStream(stream, device=local_q.device)
    if handoff_ev >= 0:
        ev = _EVENTS[handoff_ev].get()
        ev.record(main)
        aux.wait_event(ev)
    with torch.cuda.stream(aux):
        _HEAD_EX_OWNERS[handle]._run_q_ag(local_q, out_q, prefetch_weight=prefetch_weight)
        if done_ev >= 0:
            _EVENTS[done_ev].get().record(aux)


@_dcp9_q_ag_async_op.register_fake
def _dcp9_q_ag_async_fake(
    local_q, out_q, dependencies, handle, stream, handoff_ev, done_ev, prefetch_weight=None
) -> None:
    return None


@torch.library.custom_op("flare::glm54_dcp9_lse_rs", mutates_args=("out_attended",))
def _dcp9_lse_rs_op(
    partial_out: torch.Tensor,
    partial_lse: torch.Tensor,
    out_attended: torch.Tensor,
    dependencies: list[torch.Tensor],
    handle: int,
    natural_log: bool = False,
) -> None:
    del dependencies
    _HEAD_EX_OWNERS[handle]._run_lse_rs(partial_out, partial_lse, out_attended, natural_log=natural_log)


@_dcp9_lse_rs_op.register_fake
def _dcp9_lse_rs_fake(partial_out, partial_lse, out_attended, dependencies, handle, natural_log=False) -> None:
    return None


@torch.library.custom_op(
    "flare::glm54_sparse_mla_dcp9_lse_rs",
    mutates_args=("out_attended", "scratch"),
)
def _sparse_mla_dcp9_lse_rs_op(
    query: torch.Tensor,
    cache: torch.Tensor,
    selected: torch.Tensor,
    lengths: torch.Tensor,
    selected_lengths: torch.Tensor,
    sink: torch.Tensor | None,
    out_attended: torch.Tensor,
    scratch: torch.Tensor,
    mla_handle: int,
    dcp_handle: int,
    natural_log: bool = False,
) -> None:
    from b12x.attention import sparse_mla
    from b12x.preparation import plan_from_handle

    binding = sparse_mla.bind(
        plan_from_handle(mla_handle),
        scratch=scratch,
        q=query,
        kv_cache=cache,
        selected_indices=selected,
        cache_lengths=lengths,
        selected_lengths=selected_lengths,
        attention_sink=sink,
    )
    result = sparse_mla.run(binding)
    p_out = result[0] if result[0].is_contiguous() else result[0].contiguous()
    p_lse = result[1] if result[1].is_contiguous() else result[1].contiguous()
    _HEAD_EX_OWNERS[dcp_handle]._run_lse_rs(p_out, p_lse, out_attended, natural_log=natural_log)


@_sparse_mla_dcp9_lse_rs_op.register_fake
def _sparse_mla_dcp9_lse_rs_fake(
    query, cache, selected, lengths, selected_lengths, sink, out_attended, scratch,
    mla_handle, dcp_handle, natural_log=False,
) -> None:
    return None


@torch.library.custom_op(
    "flare::glm54_sparse_mla_dual_dcp9_lse_rs",
    mutates_args=("out_attended", "scratch"),
)
def _sparse_mla_dual_dcp9_lse_rs_op(
    query: torch.Tensor,
    cache: torch.Tensor,
    selected: torch.Tensor,
    lengths: torch.Tensor,
    selected_lengths: torch.Tensor,
    extra_cache: torch.Tensor,
    extra_selected: torch.Tensor,
    extra_selected_lengths: torch.Tensor,
    sink: torch.Tensor | None,
    out_attended: torch.Tensor,
    scratch: torch.Tensor,
    mla_handle: int,
    dcp_handle: int,
    natural_log: bool = False,
) -> None:
    from b12x.attention import sparse_mla
    from b12x.preparation import plan_from_handle

    binding = sparse_mla.bind(
        plan_from_handle(mla_handle),
        scratch=scratch,
        q=query,
        kv_cache=cache,
        selected_indices=selected,
        cache_lengths=lengths,
        selected_lengths=selected_lengths,
        extra_kv_cache=extra_cache,
        extra_selected_indices=extra_selected,
        extra_selected_lengths=extra_selected_lengths,
        attention_sink=sink,
    )
    result = sparse_mla.run(binding)
    p_out = result[0] if result[0].is_contiguous() else result[0].contiguous()
    p_lse = result[1] if result[1].is_contiguous() else result[1].contiguous()
    _HEAD_EX_OWNERS[dcp_handle]._run_lse_rs(p_out, p_lse, out_attended, natural_log=natural_log)


@_sparse_mla_dual_dcp9_lse_rs_op.register_fake
def _sparse_mla_dual_dcp9_lse_rs_fake(
    query, cache, selected, lengths, selected_lengths,
    extra_cache, extra_selected, extra_selected_lengths, sink, out_attended, scratch,
    mla_handle, dcp_handle, natural_log=False,
) -> None:
    return None


@torch.library.custom_op("flare::glm54_pdl_kv_b_v", mutates_args=("out_expanded",))
def _pdl_kv_b_v_op(
    attended: torch.Tensor,
    expand_weights: torch.Tensor,
    out_expanded: torch.Tensor,
    prefetch_weight: torch.Tensor | None,
    prefetch_extra: list[torch.Tensor],
    handle: int,
) -> None:
    _PDL_KV_B_V_OWNERS[handle]._run(attended, expand_weights, out_expanded, prefetch_weight, prefetch_extra)


@_pdl_kv_b_v_op.register_fake
def _pdl_kv_b_v_fake(attended, expand_weights, out_expanded, prefetch_weight, prefetch_extra, handle) -> None:
    return None


@torch.library.custom_op("flare::glm54_dcp9_reconstruct_slab", mutates_args=("dst",))
def _dcp9_reconstruct_slab_op(
    cache: torch.Tensor,
    page_table: torch.Tensor,
    dst: torch.Tensor,
    start_sp: torch.Tensor,
    end_sp: torch.Tensor,
    dependencies: list[torch.Tensor],
    handle: int,
    planar_index: int = 0,
) -> None:
    del dependencies
    op = _RECON_OWNERS[handle]
    op._run(cache, page_table, dst, start_sp, end_sp, planar_index=planar_index)


@_dcp9_reconstruct_slab_op.register_fake
def _dcp9_reconstruct_slab_fake(
    cache, page_table, dst, start_sp, end_sp, dependencies, handle, planar_index=0
) -> None:
    return None


class Dcp9HeadExchange:
    """TP=9 64-head Query AllGather + LSE Reduce-Scatter over portable ``DcpAllToAll``."""

    def __init__(
        self,
        *,
        group: dist.ProcessGroup,
        device: torch.device,
        max_rows: int,
        ipc=None,
    ) -> None:
        from b12x.comm.pcie import DcpAllToAll

        self.group = group
        self.rank = dist.get_rank(group=group)
        self.world_size = dist.get_world_size(group=group)
        if self.world_size != 9:
            raise ValueError(f"Dcp9HeadExchange requires world_size == 9, got {self.world_size}")
        self.device = torch.device(device)
        self.max_rows = max(8, int(max_rows))
        self._closed = False
        self._a2a = DcpAllToAll.from_exchange_group(
            exchange_group=group,
            device=self.device,
            max_batch_size=self.max_rows,
            total_heads=72,
            head_dim=512,
            query_head_dim=576,
            stream_affine=False,
            ipc=ipc,
        )
        self._gathered_72 = torch.empty(
            (self.max_rows, 72, 576), dtype=torch.bfloat16, device=self.device
        )
        self._pad_partial_72 = torch.zeros(
            (self.max_rows, 72, 512), dtype=torch.bfloat16, device=self.device
        )
        self._pad_lse_72 = torch.full(
            (self.max_rows, 72), float("-inf"), dtype=torch.float32, device=self.device
        )
        self._ag_plans: dict[int, object] = {}
        self._lse_plans: dict[tuple[int, bool], object] = {}
        cap_fn = getattr(self._a2a, "capture", None)
        self._accepts_stream = _capture_accepts_stream(cap_fn) if callable(cap_fn) else False

        self._async_handoff = StreamEventSlot()
        self._async_done = StreamEventSlot()
        self.handle = next(_HEAD_EX_HANDLES)
        _HEAD_EX_OWNERS[self.handle] = self

    def _run_q_ag(
        self,
        local_q: torch.Tensor,
        out_q: torch.Tensor,
        *,
        prefetch_weight: torch.Tensor | None = None,
    ) -> None:
        del prefetch_weight
        rows = int(local_q.shape[0])
        if not 0 < rows <= self.max_rows:
            raise ValueError(f"Dcp9HeadExchange Q_AG rows ({rows}) out of bounds [1, {self.max_rows}]")
        gathered_72 = self._gathered_72[:rows]
        plan = self._ag_plans.get(rows)
        if plan is None:
            from b12x.comm import pcie

            q = pcie.query_from_runtime(
                self._a2a,
                surface="DcpAllToAll.all_gather_heads",
                call={"local_input": local_q, "out": gathered_72},
            )
            plan = pcie.plan(q, runtime=self._a2a)
            self._ag_plans[rows] = plan
        cap = getattr(self._a2a, "capture", None)
        if (
            local_q.is_cuda
            and torch.cuda.is_current_stream_capturing()
            and callable(cap)
            and not _runtime_in_capture_context(self._a2a)
        ):
            with enter_runtime_capture(
                self._a2a,
                stream=torch.cuda.current_stream(local_q.device),
                accepts_stream=self._accepts_stream,
            ):
                self._a2a.all_gather_heads(local_q, out=gathered_72, plan=plan)
        else:
            self._a2a.all_gather_heads(local_q, out=gathered_72, plan=plan)
        out_q[:, 0:8, :].copy_(gathered_72[:, 0:8, :])
        for r in range(1, 9):
            dst0 = 8 + 7 * (r - 1)
            out_q[:, dst0 : dst0 + 7, :].copy_(gathered_72[:, r * 8 : r * 8 + 7, :])

    def _run_lse_rs(
        self,
        partial_out: torch.Tensor,
        partial_lse: torch.Tensor,
        out_attended: torch.Tensor,
        *,
        natural_log: bool = False,
    ) -> None:
        rows = int(partial_out.shape[0])
        if not 0 < rows <= self.max_rows:
            raise ValueError(f"Dcp9HeadExchange LseRS rows ({rows}) out of bounds [1, {self.max_rows}]")
        pad_out = self._pad_partial_72[:rows]
        pad_lse = self._pad_lse_72[:rows]
        pad_out[:, 0:8, :].copy_(partial_out[:, 0:8, :])
        pad_lse[:, 0:8].copy_(partial_lse[:, 0:8])
        for r in range(1, 9):
            src0 = 8 + 7 * (r - 1)
            pad_out[:, r * 8 : r * 8 + 7, :].copy_(partial_out[:, src0 : src0 + 7, :])
            pad_lse[:, r * 8 : r * 8 + 7].copy_(partial_lse[:, src0 : src0 + 7])
        key = (rows, bool(natural_log))
        plan = self._lse_plans.get(key)
        if plan is None:
            from b12x.comm import pcie

            q = pcie.query_from_runtime(
                self._a2a,
                surface="DcpAllToAll.lse_reduce_scatter",
                call={
                    "partial_output": pad_out,
                    "partial_lse": pad_lse,
                    "out": out_attended,
                    "is_lse_base_on_e": bool(natural_log),
                },
            )
            plan = pcie.plan(q, runtime=self._a2a)
            self._lse_plans[key] = plan
        cap = getattr(self._a2a, "capture", None)
        if (
            partial_out.is_cuda
            and torch.cuda.is_current_stream_capturing()
            and callable(cap)
            and not _runtime_in_capture_context(self._a2a)
        ):
            with enter_runtime_capture(
                self._a2a,
                stream=torch.cuda.current_stream(partial_out.device),
                accepts_stream=self._accepts_stream,
            ):
                self._a2a.lse_reduce_scatter(
                    pad_out,
                    pad_lse,
                    out=out_attended,
                    plan=plan,
                    is_lse_base_on_e=bool(natural_log),
                )
        else:
            self._a2a.lse_reduce_scatter(
                pad_out,
                pad_lse,
                out=out_attended,
                plan=plan,
                is_lse_base_on_e=bool(natural_log),
            )

    def q_ag(
        self,
        local_q: torch.Tensor,
        *,
        dependencies: tuple[torch.Tensor, ...] = (),
        prefetch_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rows = int(local_q.shape[0])
        out_q = torch.empty((rows, 64, 576), dtype=local_q.dtype, device=local_q.device)
        _dcp9_q_ag_op(local_q.contiguous(), out_q, list(dependencies), self.handle, prefetch_weight)
        return out_q

    def start_q_ag(
        self,
        local_q: torch.Tensor,
        *,
        stream_handle: int,
        dependencies: tuple[torch.Tensor, ...] = (),
        prefetch_weight: torch.Tensor | None = None,
    ) -> tuple[int, torch.Tensor, torch.Tensor]:
        rows = int(local_q.shape[0])
        src = local_q.contiguous()
        out_q = torch.empty((rows, 64, 576), dtype=src.dtype, device=src.device)
        handoff_ev = self._async_handoff.handle
        done_ev = self._async_done.handle
        _dcp9_q_ag_async_op(
            src,
            out_q,
            list(dependencies),
            self.handle,
            stream_handle,
            handoff_ev,
            done_ev,
            prefetch_weight,
        )
        return (done_ev, src, out_q)

    @staticmethod
    def finish_q_ag(
        pending: tuple[int, torch.Tensor, torch.Tensor],
        dependency: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
    ) -> torch.Tensor:
        done_ev, src, out_q = pending
        extra = list(dependency) if isinstance(dependency, (tuple, list)) else [dependency]
        stream_event_wait([out_q], [src, *extra], done_ev)
        return out_q

    def lse_reduce_scatter(
        self,
        partial_out: torch.Tensor,
        partial_lse: torch.Tensor,
        *,
        natural_log: bool = False,
        dependencies: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        rows = int(partial_out.shape[0])
        out_attended = torch.empty((rows, 8, 512), dtype=partial_out.dtype, device=partial_out.device)
        _dcp9_lse_rs_op(
            partial_out.contiguous(),
            partial_lse.contiguous(),
            out_attended,
            list(dependencies),
            self.handle,
            bool(natural_log),
        )
        return out_attended

    def attend_and_lse_reduce_scatter(
        self,
        attention,
        query: torch.Tensor,
        selected: torch.Tensor,
        cache_lengths: torch.Tensor,
        selected_lengths: torch.Tensor,
        *,
        cache: torch.Tensor | None = None,
        extra_cache: torch.Tensor | None = None,
        extra_selected: torch.Tensor | None = None,
        extra_selected_lengths: torch.Tensor | None = None,
        natural_log: bool = False,
    ) -> torch.Tensor:
        """Zero-copy fused SparseMLA -> DcpAllToAll LSE reduce-scatter directly from L2-hot scratch."""
        if attention.output is not None or not attention.return_lse:
            raise RuntimeError("attend_and_lse_reduce_scatter requires functional sparse MLA with return_lse=True")
        rows = int(query.shape[0])
        out_attended = torch.empty((rows, 8, 512), dtype=query.dtype, device=query.device)
        scratch, = (
            torch.empty(s_shape, dtype=s_dtype, device=query.device)
            for s_shape, s_dtype in attention.scratch_layout
        )
        resolved_cache = attention.inputs["kv_cache"] if cache is None else cache
        if attention.has_extra_cache:
            if extra_selected is None or extra_selected_lengths is None:
                raise ValueError("dual-bank attend_and_lse_reduce_scatter requires extra_selected and extra_selected_lengths")
            resolved_extra_cache = attention.inputs["extra_kv_cache"] if extra_cache is None else extra_cache
            _sparse_mla_dual_dcp9_lse_rs_op(
                query,
                resolved_cache,
                selected,
                cache_lengths,
                selected_lengths,
                resolved_extra_cache,
                extra_selected,
                extra_selected_lengths,
                attention.inputs["attention_sink"],
                out_attended,
                scratch,
                attention.plan.handle,
                self.handle,
                bool(natural_log),
            )
        else:
            _sparse_mla_dcp9_lse_rs_op(
                query,
                resolved_cache,
                selected,
                cache_lengths,
                selected_lengths,
                attention.inputs["attention_sink"],
                out_attended,
                scratch,
                attention.plan.handle,
                self.handle,
                bool(natural_log),
            )
        return out_attended

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with suppress(Exception):
            self._a2a.close()


class PreparedPdlKvBv:
    """Rank-agnostic ``W_v`` BMM + inline 1D Bulk TMA ``o_proj`` L2 prefetch."""

    def __init__(
        self,
        *,
        max_rows: int,
        device: torch.device,
        prefetch_max_bytes: int = 24 << 20,
        use_pdl: bool = False,
        launch_dependents: bool = False,
    ) -> None:
        from b12x.gemm.pdl_bmm_cute import _compile_pdl_kv_b_v

        self.max_rows = max(8, ((int(max_rows) + 7) // 8) * 8)
        self.device = torch.device(device)
        self.prefetch_max_bytes = int(prefetch_max_bytes)
        self.use_pdl = bool(use_pdl)
        self.launch_dependents = bool(launch_dependents)
        # Uniform heads=8, real_heads=8 across all 9 ranks guarantees identical AOT cubins;
        # Ranks 1..8 slot 7 is already 0 in both attended and expand_weights.
        with torch.cuda.device(self.device):
            _compile_pdl_kv_b_v(
                heads=8,
                real_heads=8,
                n=256,
                k=512,
                max_rows=self.max_rows,
                use_pdl=self.use_pdl,
                launch_dependents=self.launch_dependents,
            )
        self.handle = next(_PDL_KV_B_V_HANDLES)
        _PDL_KV_B_V_OWNERS[self.handle] = self

    def _run(
        self,
        attended: torch.Tensor,
        expand_weights: torch.Tensor,
        out_expanded: torch.Tensor,
        prefetch_weight: torch.Tensor | None,
        prefetch_extra: list[torch.Tensor],
    ) -> None:
        from b12x.gemm.pdl_bmm_cute import run_pdl_kv_b_v

        run_pdl_kv_b_v(
            attended,
            expand_weights,
            out_expanded,
            real_heads=8,
            prefetch_tensor=prefetch_weight,
            prefetch_max_bytes=self.prefetch_max_bytes if prefetch_weight is not None else 0,
            prefetch_extra=tuple(prefetch_extra),
            use_pdl=self.use_pdl,
            launch_dependents=self.launch_dependents,
        )

    def __call__(
        self,
        attended: torch.Tensor,
        expand_weights: torch.Tensor,
        *,
        prefetch_weight: torch.Tensor | None = None,
        prefetch_extra: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        rows = int(attended.shape[0])
        out = torch.empty((rows, 8, 256), dtype=attended.dtype, device=attended.device)
        _pdl_kv_b_v_op(attended, expand_weights, out, prefetch_weight, list(prefetch_extra), self.handle)
        return out


class PreparedGlm54DcpReconstruct:
    """Dynamic ``[0, end_sp)`` SM-P2P prefill slab reconstructor (656 B AoS latent + 132 B FP8 index)."""

    def __init__(
        self,
        *,
        runtime,
        max_superpages: int,
        device: torch.device,
    ) -> None:
        self.runtime = runtime
        self.world_size = int(runtime.world_size)
        self.max_superpages = int(max_superpages)
        self.device = torch.device(device)
        self._zero_i32 = persistent_copy(torch.zeros((1,), dtype=torch.int32, device=self.device))
        cap_fn = getattr(runtime, "capture", None)
        self._accepts_stream = _capture_accepts_stream(cap_fn) if callable(cap_fn) else False
        # Pre-compile both latent (planar_index=0) and FP8 planar index (planar_index=2) launchers.
        runtime.prepare_kernel(bounds_i64=False, planar_index=0)
        runtime.prepare_kernel(bounds_i64=False, planar_index=2)
        self.handle = next(_RECON_HANDLES)
        _RECON_OWNERS[self.handle] = self

    def _run(
        self,
        cache: torch.Tensor,
        page_table: torch.Tensor,
        dst: torch.Tensor,
        start_sp: torch.Tensor,
        end_sp: torch.Tensor,
        *,
        planar_index: int = 0,
    ) -> None:
        if planar_index == 2:
            local_page_bytes = PAGE_RECORDS * INDEX_RECORD_BYTES  # 8,448
            group_bytes = INDEX_RECORD_BYTES  # 132
        else:
            local_page_bytes = PAGE_RECORDS * LATENT_RECORD_BYTES  # 41,984
            group_bytes = LATENT_RECORD_BYTES  # 656
        flat_cache = cache.view(cache.shape[0], local_page_bytes)
        flat_dst = dst.view(self.max_superpages * self.world_size, local_page_bytes)
        kwargs = dict(
            max_superpages=self.max_superpages,
            local_page_bytes=local_page_bytes,
            group_bytes=group_bytes,
            planar_index=int(planar_index),
        )
        capture = getattr(self.runtime, "capture", None)
        if (
            flat_cache.is_cuda
            and torch.cuda.is_current_stream_capturing()
            and callable(capture)
            and not _runtime_in_capture_context(self.runtime)
        ):
            with enter_runtime_capture(
                self.runtime,
                stream=torch.cuda.current_stream(flat_cache.device),
                accepts_stream=self._accepts_stream,
            ):
                self.runtime.reconstruct(flat_cache, page_table, flat_dst, start_sp, end_sp, **kwargs)
        else:
            self.runtime.reconstruct(flat_cache, page_table, flat_dst, start_sp, end_sp, **kwargs)

    def reconstruct_latent(
        self,
        cache: torch.Tensor,
        page_table: torch.Tensor,
        end_sp: torch.Tensor,
        dst: torch.Tensor,
        *,
        dependencies: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        _dcp9_reconstruct_slab_op(
            cache,
            page_table[:1].contiguous(),
            dst,
            self._zero_i32,
            end_sp.to(torch.int32).view(1).contiguous(),
            [*dependencies, cache, page_table, self._zero_i32, end_sp],
            self.handle,
            0,
        )
        return dst

    def reconstruct_index(
        self,
        cache: torch.Tensor,
        page_table: torch.Tensor,
        end_sp: torch.Tensor,
        dst: torch.Tensor,
        *,
        dependencies: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        _dcp9_reconstruct_slab_op(
            cache,
            page_table[:1].contiguous(),
            dst,
            self._zero_i32,
            end_sp.to(torch.int32).view(1).contiguous(),
            [*dependencies, cache, page_table, self._zero_i32, end_sp],
            self.handle,
            2,
        )
        return dst


class _ReconCaptureAdapter:
    def __init__(self, runtime):
        self.runtime = runtime
        cap_fn = getattr(runtime, "capture", None)
        self._accepts_stream = _capture_accepts_stream(cap_fn) if callable(cap_fn) else False

    @contextmanager
    def capture(self, stream=None):
        with enter_runtime_capture(self.runtime, stream=stream, accepts_stream=self._accepts_stream):
            yield self.runtime


@dataclass(frozen=True)
class Glm54DcpContext:
    """Shared Pure DCP=9 runtime resources for one GLM-5.4 rank."""

    dcp_size: int
    rank: int
    rank_tensor: torch.Tensor  # persistent_copy int64 [1]
    rank_i32_tensor: torch.Tensor  # persistent_copy int32 [1]
    max_superpages: int
    head_exchange: Dcp9HeadExchange
    topk_owner: object  # PCIeDCPTopKOwnerExchange(topk=2048)
    topk_allgather: object  # SmP2PAllGather for raw int32 owner top-2048 broadcast
    kv_reconstruct_runtime: object  # PCIeDCPKVReconstruct
    kv_reconstruct: PreparedGlm54DcpReconstruct
    identity_page_table: torch.Tensor  # persistent_copy int32 [1, max_superpages * 9]
    coordinator: object
    examples: dict

    @classmethod
    def create(
        cls,
        *,
        group: dist.ProcessGroup,
        device: torch.device,
        max_decode_rows: int,
        max_superpages: int,
        coordinator,
        ipc=None,
    ) -> Glm54DcpContext:
        from b12x.comm.pcie.pcie_dcp_kv_reconstruct import PCIeDCPKVReconstruct
        from b12x.comm.pcie.pcie_dcp_topk import PCIeDCPTopKOwnerExchange
        from hyperflare_recipes.components.collectives import create_sm_all_gather_runtime

        rank = dist.get_rank(group=group)
        world_size = dist.get_world_size(group=group)
        if world_size != 9:
            raise ValueError(f"GLM-5.4 Pure DCP=9 requires world_size == 9, got {world_size}")

        rank_t = persistent_copy(torch.tensor([rank], dtype=torch.int64, device=device))
        rank_i32_t = persistent_copy(torch.tensor([rank], dtype=torch.int32, device=device))
        id_pt = persistent_copy(
            torch.arange(max_superpages * world_size, dtype=torch.int32, device=device).unsqueeze(0)
        )
        head_ex = Dcp9HeadExchange(
            group=group,
            device=device,
            max_rows=max(8, int(max_decode_rows)),
            ipc=ipc,
        )
        topk_owner = PCIeDCPTopKOwnerExchange.from_exchange_group(
            exchange_group=group,
            device=device,
            max_rows=max(8, int(max_decode_rows)),
            topk=INDEX_TOPK,
            stream_affine=False,
            ipc=ipc,
        )
        max_owner_rows = -(-max(8, int(max_decode_rows)) // world_size)
        topk_ag_bytes = max_owner_rows * INDEX_TOPK * 4 * world_size
        topk_allgather = create_sm_all_gather_runtime(
            group,
            device,
            max_bytes=topk_ag_bytes,
            ipc=ipc,
            block_limit=16,
            stream_affine=False,
        )
        kv_recon_rt = PCIeDCPKVReconstruct.from_exchange_group(
            exchange_group=group,
            device=device,
            max_shard_bytes=8 << 20,
            block_limit=64,
            ipc=ipc,
            stream_affine=False,
        )
        kv_recon = PreparedGlm54DcpReconstruct(
            runtime=kv_recon_rt,
            max_superpages=max_superpages,
            device=device,
        )
        warmup_dcp9_filter_topk(device, dcp_size=world_size)
        from .dcp import warmup_dcp_kernels

        warmup_dcp_kernels(device, dcp_size=world_size)
        return cls(
            dcp_size=world_size,
            rank=rank,
            rank_tensor=rank_t,
            rank_i32_tensor=rank_i32_t,
            max_superpages=int(max_superpages),
            head_exchange=head_ex,
            topk_owner=topk_owner,
            topk_allgather=topk_allgather,
            kv_reconstruct_runtime=kv_recon_rt,
            kv_reconstruct=kv_recon,
            identity_page_table=id_pt,
            coordinator=coordinator,
            examples={},
        )

    def capture_collectives(self) -> tuple[object, ...]:
        return (_ReconCaptureAdapter(self.kv_reconstruct_runtime),)

    def close_resources(self) -> tuple[object, ...]:
        return (
            self.head_exchange,
            self.topk_owner,
            self.topk_allgather,
            self.kv_reconstruct_runtime,
        )


__all__ = [
    "Dcp9HeadExchange",
    "Glm54DcpContext",
    "PreparedGlm54DcpReconstruct",
    "PreparedPdlKvBv",
    "dcp9_filter_global_topk_op",
    "pdl_l2_fill",
    "warmup_dcp9_filter_topk",
]
