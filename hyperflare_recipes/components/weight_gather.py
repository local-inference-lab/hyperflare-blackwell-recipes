# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""On-the-fly ZeRO-3 weight all-gather for row-sharded prefill without weight replication.

Keeps encoder attention weights (``wq_b``, ``wo_a``, ``wo_b``) sharded 1/W across tensor-parallel
ranks (identical to decode storage) and gathers each layer's full-head MXFP8 weights on demand
into transient forward-local buffers reused across layers via Inductor's flat memory pool.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import itertools
import math
import weakref

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch._subclasses.functional_tensor import FunctionalTensor
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import (
    _EVENTS as _COLLECTIVE_EVENTS,
    PreparedGatherShards,
    StreamEventSlot,
    _roce,
    _roce_reserve_sms,
    _row_shard_capacity_bytes,
    order_barrier,
    stream_event_wait,
)
from ignition.preparation.aot import rebase_view
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import register_finalizer

# All DS41 MXFP8 value and F8_128x4 scale tensors are exact multiples of 512 bytes (256 BF16 elements).
_PACK_ROW_BYTES = 512
_PACK_ROW_BF16 = _PACK_ROW_BYTES // 2


@dataclass(frozen=True)
class WeightGatherPolicy:
    """Typed scheduling policy for zero-replication attention weight all-gather.

    Scheduling precedence: when ``wg_decouple_wob=True`` (the default), decoupled ``wo_a``
    staging takes precedence over ``wg_woa_views3`` (even though both default to ``True``),
    because ``woa_views3`` holds IPC scratch until unpack completes and would block ``wo_b``
    DMA overlap. Set ``wg_decouple_wob=False`` to activate ``wg_woa_views3`` direct unpack.
    """

    weight_prepack: bool = True
    phased_wg_l1_19: bool = True
    asym_wg_dma: bool = True
    asym_wob_phased: bool = True
    wg_scratch_views: bool = True
    wg_segmented_dma: bool = True
    wg_woa_views3: bool = True
    wg_decouple_wob: bool = True
    wob_double_buf: bool = True
    vec_unpack_views3: bool = True
    direct_dst_wg: bool = False
    precompact_wob_mode: str = "off"
    unpack_evict_first: bool = False

    def __post_init__(self) -> None:
        _precompact_wob_config(self.precompact_wob_mode, 0)

    @classmethod
    def from_policy(cls, policy=None) -> "WeightGatherPolicy":
        """Extract weight-gather settings from a typed ``WeightGatherPolicy``, ``PrefillSchedulePolicy``, or ``DeepSeek41TP3Policy``."""
        if policy is None:
            return cls()
        if isinstance(policy, cls):
            return policy
        source = policy.prefill if hasattr(policy, "prefill") else policy
        missing = [f.name for f in fields(cls) if not hasattr(source, f.name)]
        if missing:
            raise TypeError(
                f"policy {type(source).__name__} is missing required WeightGatherPolicy fields: "
                + ", ".join(missing)
            )
        return cls(
            weight_prepack=bool(source.weight_prepack),
            phased_wg_l1_19=bool(source.phased_wg_l1_19),
            asym_wg_dma=bool(source.asym_wg_dma),
            asym_wob_phased=bool(source.asym_wob_phased),
            wg_scratch_views=bool(source.wg_scratch_views),
            wg_segmented_dma=bool(source.wg_segmented_dma),
            wg_woa_views3=bool(source.wg_woa_views3),
            wg_decouple_wob=bool(source.wg_decouple_wob),
            wob_double_buf=bool(source.wob_double_buf),
            vec_unpack_views3=bool(source.vec_unpack_views3),
            direct_dst_wg=bool(source.direct_dst_wg),
            precompact_wob_mode=str(source.precompact_wob_mode),
            unpack_evict_first=bool(source.unpack_evict_first),
        )


def _precompact_wob_config(mode: str, n_layers: int) -> tuple[frozenset[int], bool]:
    """Resolve ``precompact_wob_mode`` into ``(static_precompact_layers, hiprio_compact_fallback)``."""
    raw = str(mode).strip().lower()
    if raw in ("", "off"):
        return frozenset(), False
    if raw == "l0":
        return (frozenset({0}) if n_layers > 0 else frozenset()), True
    if raw == "hiprio":
        return frozenset(), True
    if raw == "all":
        return frozenset(range(max(0, int(n_layers)))), False
    raise ValueError(f"invalid precompact_wob_mode: {mode!r}")


@dataclass(frozen=True)
class WeightGatherCapabilities:
    """Explicitly resolved runtime DMA capabilities surfaced at preparation time."""

    asym_all_gather: bool = False
    scratch_views: bool = False
    segmented_all_gather: bool = False
    all_gather_to_dst: bool = False
    direct_dst_targets: bool = False


def _resolve_runtime_capabilities(runtime, *, is_roce: bool = False) -> WeightGatherCapabilities:
    """Inspect explicit runtime methods without signature sniffing or exception swallowing."""
    if runtime is None or is_roce:
        return WeightGatherCapabilities()
    scratch_views = bool(
        callable(getattr(runtime, "all_gather_to_scratch", None))
        and callable(getattr(runtime, "release_all_gather_scratch", None))
    )
    seg_probe = getattr(runtime, "supports_segmented_all_gather", None)
    seg_supported = bool(seg_probe()) if callable(seg_probe) else (seg_probe is True)
    segmented = bool(seg_supported and callable(getattr(runtime, "all_gather_segments_to_scratch", None)))
    to_dst = bool(callable(getattr(runtime, "all_gather_to_dst", None)))
    direct_dst_targets = bool(callable(getattr(runtime, "all_gather_to_dst_targets", None)))
    asym = bool(
        scratch_views
        or segmented
        or to_dst
        or direct_dst_targets
        or getattr(runtime, "supports_asym_all_gather", False) is True
    )
    return WeightGatherCapabilities(
        asym_all_gather=asym,
        scratch_views=scratch_views,
        segmented_all_gather=segmented,
        all_gather_to_dst=to_dst,
        direct_dst_targets=direct_dst_targets,
    )


_WEIGHT_OPS = weakref.WeakValueDictionary()
_WEIGHT_OP_HANDLES = itertools.count()


class _WeightGatherOp:
    """Registry wrapper around a PreparedGatherShards plan for AOT handle rebinding."""

    def __init__(
        self,
        gather: PreparedGatherShards,
        src_shape: tuple[int, ...],
        dst_shape: tuple[int, ...],
        *,
        shard_bytes_per_rank: tuple[int, ...] | None = None,
        compact_spec: tuple | None = None,
        use_segmented_dma: bool = False,
        use_all_gather_to_dst: bool = False,
        precompacted_src: torch.Tensor | None = None,
        hiprio_compact: bool = False,
        direct_dst_wg: bool = False,
        unpack_evict_first: bool = False,
        vec_unpack_views3: bool = True,
    ):
        self.gather = gather
        self.src_shape = src_shape
        self.dst_shape = dst_shape
        self.shard_bytes_per_rank = shard_bytes_per_rank
        self.compact_spec = compact_spec
        self.use_segmented_dma = bool(
            use_segmented_dma and compact_spec is not None and compact_spec[0] == "pair_prefix"
        )
        self.use_all_gather_to_dst = bool(use_all_gather_to_dst)
        self.precompacted_src = precompacted_src
        self.hiprio_compact = bool(hiprio_compact)
        self.direct_dst_wg = bool(direct_dst_wg)
        self.unpack_evict_first = bool(unpack_evict_first)
        self.vec_unpack_views3 = bool(vec_unpack_views3)
        self._compact_in_ev: StreamEventSlot | None = StreamEventSlot() if self.hiprio_compact else None
        self._compact_done_ev: StreamEventSlot | None = StreamEventSlot() if self.hiprio_compact else None
        self._pending_dma_views = None
        self.handle = next(_WEIGHT_OP_HANDLES)
        _WEIGHT_OPS[self.handle] = self


def _weight_order_after(targets: list[torch.Tensor], dependencies: list[torch.Tensor]) -> None:
    """Order subsequent readers of every tensor in ``targets`` after ``dependencies`` via ``flare::order_barrier``."""
    for target in targets:
        order_barrier(target, dependencies)


def _weight_event_wait(outputs: list[torch.Tensor], dependencies: list[torch.Tensor], ev_handle: int) -> None:
    """Wait on the main stream for an auxiliary completion event via ``flare::stream_event_wait``."""
    if outputs and outputs[0].is_cuda:
        stream_event_wait(outputs, dependencies, ev_handle)


@triton.jit
def _compact_wob_last_rank_kernel(
    SRC,
    DST,
    HIDDEN: tl.constexpr,
    LOCAL_COLS_I32: tl.constexpr,
    LAST_COLS_I32: tl.constexpr,
    M_TILES: tl.constexpr,
    LOCAL_KTILES: tl.constexpr,
    LAST_KTILES: tl.constexpr,
    FULL_VALS_I32: tl.constexpr,
    LAST_VALS_I32: tl.constexpr,
    BLOCK_I32: tl.constexpr,
):
    """Compact last rank's padded wo_b [HIDDEN, LOCAL_COLS] + scales into dense prefix."""
    pid = tl.program_id(0).to(tl.int64)
    if pid < HIDDEN:
        row = pid
        src_base = row * LOCAL_COLS_I32
        dst_base = row * LAST_COLS_I32
        for off in tl.static_range(0, LAST_COLS_I32, BLOCK_I32):
            idx = off + tl.arange(0, BLOCK_I32)
            mask = idx < LAST_COLS_I32
            v = tl.load(SRC + src_base + idx, mask=mask, eviction_policy="evict_first")
            tl.store(DST + dst_base + idx, v, mask=mask)
    else:
        tile = pid - HIDDEN
        if tile < M_TILES:
            local_sc_i32: tl.constexpr = LOCAL_KTILES * 128
            last_sc_i32: tl.constexpr = LAST_KTILES * 128
            src_base = FULL_VALS_I32 + tile * local_sc_i32
            dst_base = LAST_VALS_I32 + tile * last_sc_i32
            for off in tl.static_range(0, last_sc_i32, BLOCK_I32):
                idx = off + tl.arange(0, BLOCK_I32)
                mask = idx < last_sc_i32
                v = tl.load(SRC + src_base + idx, mask=mask, eviction_policy="evict_first")
                tl.store(DST + dst_base + idx, v, mask=mask)


def _compact_last_rank_source(
    source: torch.Tensor, compact_buf: torch.Tensor, compact_spec: tuple
) -> torch.Tensor:
    """Compact Rank-(W-1)'s live weight prefix into ``compact_buf`` for asymmetric AllGather."""
    kind = compact_spec[0]
    src_u8 = source.contiguous().view(torch.uint8).reshape(-1)
    src_nbytes = src_u8.numel()
    dst_u8 = compact_buf.view(torch.uint8).reshape(-1)
    if kind == "pair_prefix":
        _, last_v_bytes, full_v_bytes, last_s_bytes = compact_spec
        if last_v_bytes == 0:
            if last_s_bytes > 0:
                dst_u8[:last_s_bytes].copy_(src_u8[full_v_bytes:full_v_bytes + last_s_bytes])
        elif last_s_bytes == 0:
            dst_u8[:last_v_bytes].copy_(src_u8[:last_v_bytes])
        else:
            _pack_pair_into(
                src_u8[:last_v_bytes],
                src_u8[full_v_bytes:full_v_bytes + last_s_bytes],
                dst_u8[:last_v_bytes + last_s_bytes],
            )
    elif kind == "wob":
        _, hidden_size, local_o_cols, last_o_cols, wo_b_m_tiles, local_k_tiles, last_k_tiles = compact_spec
        full_v_bytes = hidden_size * local_o_cols
        last_v_bytes = hidden_size * last_o_cols
        last_s_bytes = wo_b_m_tiles * last_k_tiles * 512
        if source.is_cuda and local_o_cols % 4 == 0 and last_o_cols % 4 == 0:
            grid = (hidden_size + wo_b_m_tiles,)
            _compact_wob_last_rank_kernel[grid](
                src_u8.view(torch.int32),
                dst_u8.view(torch.int32),
                HIDDEN=hidden_size,
                LOCAL_COLS_I32=local_o_cols // 4,
                LAST_COLS_I32=last_o_cols // 4,
                M_TILES=wo_b_m_tiles,
                LOCAL_KTILES=local_k_tiles,
                LAST_KTILES=last_k_tiles,
                FULL_VALS_I32=full_v_bytes // 4,
                LAST_VALS_I32=last_v_bytes // 4,
                BLOCK_I32=512,
                num_warps=4,
            )
        else:
            src_v = src_u8[:full_v_bytes].view(hidden_size, local_o_cols)
            dst_u8[:last_v_bytes].view(hidden_size, last_o_cols).copy_(src_v[:, :last_o_cols])
            src_s = src_u8[full_v_bytes:].view(wo_b_m_tiles, local_k_tiles, 512)
            dst_u8[last_v_bytes:last_v_bytes + last_s_bytes].view(
                wo_b_m_tiles, last_k_tiles, 512
            ).copy_(src_s[:, :last_k_tiles, :])
    else:
        raise ValueError(f"unknown asymmetric weight compaction kind: {kind!r}")
    return dst_u8[:src_nbytes]


def _precompact_wob_last_rank(source: torch.Tensor, compact_spec: tuple) -> torch.Tensor:
    """Statically pre-compact frozen Rank-(W-1) ``wo_b`` values+scales into exact live byte prefix."""
    if compact_spec[0] != "wob":
        raise ValueError(f"expected 'wob' compact_spec, got {compact_spec[0]!r}")
    _, hidden_size, _, last_o_cols, wo_b_m_tiles, _, last_k_tiles = compact_spec
    last_bytes = hidden_size * last_o_cols + wo_b_m_tiles * last_k_tiles * 512
    dst_u8 = persistent_empty((last_bytes,), torch.uint8, source.device, alignment=_PACK_ROW_BYTES)
    _compact_last_rank_source(source, dst_u8, compact_spec)
    return dst_u8


def _compact_last_rank_source_for_op(
    op: _WeightGatherOp,
    source: torch.Tensor,
    compact_buf: torch.Tensor,
    compact_spec: tuple,
) -> torch.Tensor:
    """Run last-rank compaction, optionally dispatching on high-priority ``ds41-wgather-unpack`` stream."""
    if op.hiprio_compact and source.is_cuda:
        from hyperflare_recipes.components import side_streams as _side_streams

        cur = torch.cuda.current_stream(source.device)
        hiprio = _side_streams.side_stream(
            source.device,
            "ds41-wgather-unpack",
            high_priority=True,
        )
        if hiprio != cur:
            if op._compact_in_ev is None:
                op._compact_in_ev = StreamEventSlot()
                op._compact_done_ev = StreamEventSlot()
            in_ev = op._compact_in_ev.get()
            done_ev = op._compact_done_ev.get()
            in_ev.record(cur)
            hiprio.wait_event(in_ev)
            with torch.cuda.stream(hiprio):
                compacted = _compact_last_rank_source(source, compact_buf, compact_spec)
                done_ev.record(hiprio)
            cur.wait_event(done_ev)
            return compacted
    return _compact_last_rank_source(source, compact_buf, compact_spec)


def _is_byte_aligned(tensor: torch.Tensor, alignment: int) -> bool:
    """Return True when ``tensor`` starts on an ``alignment``-byte boundary."""
    if torch.compiler.is_compiling():
        return True
    offset = tensor.storage_offset()
    if isinstance(offset, torch.SymInt):
        return False
    if (offset * tensor.element_size()) % alignment != 0:
        return False
    if isinstance(tensor, (FakeTensor, FunctionalTensor)) or torch._is_functional_tensor(tensor):
        return True
    if tensor.numel() == 0:
        return True
    return (tensor.data_ptr() % alignment) == 0


def _slice_dst_for_op(op: _WeightGatherOp, dst: torch.Tensor) -> torch.Tensor:
    if not dst.is_contiguous():
        raise ValueError("weight gather destination buffer must be contiguous")
    if not _is_byte_aligned(dst, 2):
        raise ValueError("weight gather destination buffer must be 2-byte aligned")
    dst_n = 1
    for d in op.dst_shape:
        dst_n *= d
    need_bytes = dst_n * 2
    dst_bytes = dst.numel() * dst.element_size()
    if dst_bytes < need_bytes:
        raise ValueError(
            f"weight gather destination buffer ({dst_bytes} B) smaller than required ({need_bytes} B)"
        )
    return dst.view(-1).view(torch.uint8)[:need_bytes].view(torch.bfloat16).view(op.dst_shape)


def _pair_prefix_segments(source: torch.Tensor, compact_spec: tuple) -> tuple[torch.Tensor, ...]:
    """Build disjoint contiguous ``(vals_prefix, scales_prefix)`` byte segments for segmented PCIe DMA."""
    _, last_v_bytes, full_v_bytes, last_s_bytes = compact_spec
    src_u8 = source.contiguous().view(torch.uint8).reshape(-1)
    segs: list[torch.Tensor] = []
    if last_v_bytes > 0:
        segs.append(src_u8[:last_v_bytes])
    if last_s_bytes > 0:
        segs.append(src_u8[full_v_bytes:full_v_bytes + last_s_bytes])
    return tuple(segs)


def _exec_gather(
    op: _WeightGatherOp,
    source: torch.Tensor,
    dst: torch.Tensor,
    compact_buf: torch.Tensor | None = None,
) -> None:
    segments = None
    if op.precompacted_src is not None:
        segments = (op.precompacted_src,)
    elif op.use_segmented_dma and op.compact_spec is not None:
        segments = _pair_prefix_segments(source, op.compact_spec)
    elif op.compact_spec is not None:
        if compact_buf is None:
            raise RuntimeError("asymmetric weight gather requires compact_buf on last rank")
        source = _compact_last_rank_source_for_op(op, source, compact_buf, op.compact_spec)
    src_bf16 = source.view(torch.bfloat16).reshape(op.src_shape)
    staged_dst: torch.Tensor | None = None
    need_bytes = math.prod(op.dst_shape) * 2
    if _is_byte_aligned(dst, 2):
        dst_bf16 = _slice_dst_for_op(op, dst)
    else:
        if not dst.is_contiguous():
            raise ValueError("weight gather destination buffer must be contiguous")
        dst_bytes = dst.numel() * dst.element_size()
        if dst_bytes < need_bytes:
            raise ValueError(
                f"weight gather destination buffer ({dst_bytes} B) smaller than required ({need_bytes} B)"
            )
        if dst.is_cuda:
            with torch.cuda.device(dst.device):
                if torch.cuda.is_current_stream_capturing():
                    raise ValueError(
                        "weight gather destination buffer must be 2-byte aligned"
                    )
        staged_dst = torch.empty(op.dst_shape, dtype=torch.bfloat16, device=dst.device)
        dst_bf16 = staged_dst
    g = op.gather
    if g.single:
        dst_bf16.copy_(src_bf16)
    elif getattr(g, "dma", False) or getattr(g, "pcie", False):
        ag_kw = {} if op.shard_bytes_per_rank is None else {"shard_bytes_per_rank": op.shard_bytes_per_rank}
        if segments is not None:
            ag_kw["segments"] = segments
        dst_out = dst_bf16.view(g.runtime.world_size, *src_bf16.shape)
        ag_to_dst = getattr(g.runtime, "all_gather_to_dst", None) if op.use_all_gather_to_dst else None
        if callable(ag_to_dst):
            ag_to_dst(src_bf16, out=dst_out, plan=g.plan, **ag_kw)
        else:
            g.runtime.all_gather(src_bf16, out=dst_out, plan=g.plan, **ag_kw)
    else:
        g.runtime.gather_shards(src_bf16, out=dst_bf16, plan=g.plan)
    if staged_dst is not None:
        dst.view(-1).view(torch.uint8)[:need_bytes].copy_(
            staged_dst.view(torch.uint8).reshape(-1)
        )


def _exec_gather_to_scratch(
    op: _WeightGatherOp, source: torch.Tensor, compact_buf: torch.Tensor | None = None
) -> tuple[torch.Tensor, ...]:
    g = op.gather
    if op.precompacted_src is not None:
        return g.runtime.all_gather_segments_to_scratch(
            (op.precompacted_src,),
            shard_shape=op.src_shape,
            dtype=torch.bfloat16,
            plan=g.plan,
            shard_bytes_per_rank=op.shard_bytes_per_rank,
            local_view=op.precompacted_src,
        )
    if op.use_segmented_dma and op.compact_spec is not None:
        segs = _pair_prefix_segments(source, op.compact_spec)
        src_bf16 = source.view(torch.bfloat16).reshape(op.src_shape)
        return g.runtime.all_gather_segments_to_scratch(
            segs,
            shard_shape=op.src_shape,
            dtype=torch.bfloat16,
            plan=g.plan,
            shard_bytes_per_rank=op.shard_bytes_per_rank,
            local_view=src_bf16,
        )
    if op.compact_spec is not None:
        if compact_buf is None:
            raise RuntimeError("asymmetric scratch-views weight gather requires compact_buf on last rank")
        source = _compact_last_rank_source_for_op(op, source, compact_buf, op.compact_spec)
    src_bf16 = source.view(torch.bfloat16).reshape(op.src_shape)
    ag_kw = {} if op.shard_bytes_per_rank is None else {"shard_bytes_per_rank": op.shard_bytes_per_rank}
    return g.runtime.all_gather_to_scratch(src_bf16, plan=g.plan, **ag_kw)


def _release_gather_scratch(op: _WeightGatherOp) -> None:
    op.gather.runtime.release_all_gather_scratch(plan=op.gather.plan)


def _qb_direct_dst_targets(
    qb_vals_out: torch.Tensor,
    qb_sc_out: torch.Tensor,
    *,
    world: int,
    full_q_rows: int,
    local_q_rows: int,
    q_lora_rank: int,
    full_q_m_tiles: int,
    local_q_m_tiles: int,
    q_k_tiles: int,
    asym_last_rank: bool = False,
) -> tuple[
    tuple[torch.Tensor, tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    tuple[torch.Tensor, tuple[int, ...], tuple[int, ...], tuple[int, ...]],
]:
    """Compute 2-target ``(vals, scales)`` direct-dst specs for ``qb`` (zero transpose)."""
    v_bytes = local_q_rows * q_lora_rank
    last_q_rows = max(0, full_q_rows - (world - 1) * local_q_rows)
    last_q_m_tiles = max(0, full_q_m_tiles - (world - 1) * local_q_m_tiles)
    last_v_bytes = (last_q_rows * q_lora_rank) if asym_last_rank else v_bytes
    v_src_offs: list[int] = []
    v_dst_offs: list[int] = []
    v_nbytes: list[int] = []
    s_src_offs: list[int] = []
    s_dst_offs: list[int] = []
    s_nbytes: list[int] = []
    for r in range(world):
        is_last = asym_last_rank and (r == world - 1)
        rv_rows = last_q_rows if is_last else local_q_rows
        rt_tiles = last_q_m_tiles if is_last else local_q_m_tiles
        r0 = r * local_q_rows
        r1 = min(r0 + rv_rows, full_q_rows)
        t0 = r * local_q_m_tiles
        t1 = min(t0 + rt_tiles, full_q_m_tiles)
        v_src_offs.append(0)
        v_dst_offs.append(r0 * q_lora_rank)
        v_nbytes.append(max(0, r1 - r0) * q_lora_rank)
        s_src_offs.append(last_v_bytes if is_last else v_bytes)
        s_dst_offs.append(t0 * q_k_tiles * 512)
        s_nbytes.append(max(0, t1 - t0) * q_k_tiles * 512)
    return (
        (qb_vals_out, tuple(v_src_offs), tuple(v_dst_offs), tuple(v_nbytes)),
        (qb_sc_out, tuple(s_src_offs), tuple(s_dst_offs), tuple(s_nbytes)),
    )


def _woa_direct_dst_targets(
    woa_vals_out: torch.Tensor,
    woa_sc_out: torch.Tensor,
    *,
    world: int,
    o_groups: int,
    local_groups: int,
    o_lora_rank: int,
    group_width: int,
    wo_a_m_tiles: int,
    wo_a_k_tiles: int,
    asym_last_rank: bool = False,
) -> tuple[
    tuple[torch.Tensor, tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    tuple[torch.Tensor, tuple[int, ...], tuple[int, ...], tuple[int, ...]],
]:
    """Compute 2-target ``(vals, scales)`` direct-dst specs for ``woa`` (zero transpose)."""
    g_v_bytes = o_lora_rank * group_width
    g_s_bytes = wo_a_m_tiles * wo_a_k_tiles * 512
    v_bytes = local_groups * g_v_bytes
    last_groups = max(0, o_groups - (world - 1) * local_groups)
    last_v_bytes = (last_groups * g_v_bytes) if asym_last_rank else v_bytes
    v_src_offs: list[int] = []
    v_dst_offs: list[int] = []
    v_nbytes: list[int] = []
    s_src_offs: list[int] = []
    s_dst_offs: list[int] = []
    s_nbytes: list[int] = []
    for r in range(world):
        is_last = asym_last_rank and (r == world - 1)
        r_groups = last_groups if is_last else local_groups
        g0 = r * local_groups
        g1 = min(g0 + r_groups, o_groups)
        rg = max(0, g1 - g0)
        v_src_offs.append(0)
        v_dst_offs.append(g0 * g_v_bytes)
        v_nbytes.append(rg * g_v_bytes)
        s_src_offs.append(last_v_bytes if is_last else v_bytes)
        s_dst_offs.append(g0 * g_s_bytes)
        s_nbytes.append(rg * g_s_bytes)
    return (
        (woa_vals_out, tuple(v_src_offs), tuple(v_dst_offs), tuple(v_nbytes)),
        (woa_sc_out, tuple(s_src_offs), tuple(s_dst_offs), tuple(s_nbytes)),
    )


def _exec_gather_direct_dst_targets(
    op: _WeightGatherOp,
    source: torch.Tensor,
    compact_buf: torch.Tensor | None,
    dst_targets,
) -> None:
    g = op.gather
    if op.use_segmented_dma and op.compact_spec is not None:
        segs = _pair_prefix_segments(source, op.compact_spec)
        g.runtime.all_gather_to_dst_targets(
            None,
            dst_targets,
            plan=g.plan,
            shard_bytes_per_rank=op.shard_bytes_per_rank,
            segments=segs,
            shard_shape=op.src_shape,
            dtype=torch.bfloat16,
        )
        return
    if op.compact_spec is not None:
        if compact_buf is None:
            raise RuntimeError("asymmetric direct-dst weight gather requires compact_buf on last rank")
        source = _compact_last_rank_source_for_op(op, source, compact_buf, op.compact_spec)
    src_bf16 = source.view(torch.bfloat16).reshape(op.src_shape)
    g.runtime.all_gather_to_dst_targets(
        src_bf16,
        dst_targets,
        plan=g.plan,
        shard_bytes_per_rank=op.shard_bytes_per_rank,
    )


def _run_on_aux_direct_dst_targets(
    op: _WeightGatherOp,
    source: torch.Tensor,
    compact_buf: torch.Tensor | None,
    dst_targets,
    stream_handle: int,
    handoff_ev: int,
    done_ev: int,
) -> None:
    if not source.is_cuda or stream_handle == 0:
        _exec_gather_direct_dst_targets(op, source, compact_buf, dst_targets)
        return
    main = torch.cuda.current_stream(source.device)
    aux = torch.cuda.ExternalStream(stream_handle, device=source.device)
    if handoff_ev >= 0:
        ev = _COLLECTIVE_EVENTS[handoff_ev].get()
        ev.record(main)
        aux.wait_event(ev)
    with torch.cuda.stream(aux):
        _exec_gather_direct_dst_targets(op, source, compact_buf, dst_targets)
        if done_ev >= 0:
            _COLLECTIVE_EVENTS[done_ev].get().record(aux)


@torch.library.custom_op("flare::weight_gather_slice", mutates_args=("output", "channel_token"))
def _weight_gather_slice(
    source: torch.Tensor,
    output: torch.Tensor,
    channel_token: torch.Tensor,
    op_handle: int,
) -> None:
    """Run a synchronous weight shard gather on the current stream with total channel ordering."""
    op = _WEIGHT_OPS[op_handle]
    _exec_gather(op, source, output)


@_weight_gather_slice.register_fake
def _fake_weight_gather_slice(source, output, channel_token, op_handle):
    pass


@torch.library.custom_op(
    "flare::weight_dma_gather_slice",
    mutates_args=("compact_buf", "output", "channel_token"),
)
def _weight_dma_gather_slice(
    source: torch.Tensor,
    compact_buf: torch.Tensor | None,
    output: torch.Tensor,
    channel_token: torch.Tensor,
    dependencies: list[torch.Tensor],
    op_handle: int,
    stream_handle: int,
    handoff_ev: int,
    done_ev: int,
) -> None:
    """Run an asynchronous weight shard gather on the auxiliary stream (with optional ``compact_buf``).

    When ``handoff_ev >= 0``, atomically records a main->aux event handoff inside this op so
    Inductor cannot insert main-stream work (or alias a freed flat-pool buffer) between the
    handoff and the auxiliary write. ``channel_token`` enforces identical collective order
    across ranks.
    """
    del channel_token, dependencies
    op = _WEIGHT_OPS[op_handle]
    if not source.is_cuda or stream_handle == 0:
        _exec_gather(op, source, output, compact_buf)
        return
    main = torch.cuda.current_stream(source.device)
    aux = torch.cuda.ExternalStream(stream_handle, device=source.device)
    if handoff_ev >= 0:
        ev = _COLLECTIVE_EVENTS[handoff_ev].get()
        ev.record(main)
        aux.wait_event(ev)
    with torch.cuda.stream(aux):
        _exec_gather(op, source, output, compact_buf)
        if done_ev >= 0:
            _COLLECTIVE_EVENTS[done_ev].get().record(aux)


@_weight_dma_gather_slice.register_fake
def _fake_weight_dma_gather_slice(
    source, compact_buf, output, channel_token, dependencies, op_handle, stream_handle, handoff_ev, done_ev,
):
    pass


@triton.jit
def _pack_pair_u32_kernel(
    SRC0, SRC1, DST,
    N0_I32: tl.constexpr,
    N1_I32: tl.constexpr,
    BLOCK_I32: tl.constexpr,
):
    """Concatenate two 4-byte-aligned flat int32 buffers into ``DST`` in one kernel launch."""
    pid = tl.program_id(0).to(tl.int64)
    off = pid * BLOCK_I32 + tl.arange(0, BLOCK_I32)
    total = N0_I32 + N1_I32
    in0 = off < N0_I32
    in1 = (off >= N0_I32) & (off < total)
    v0 = tl.load(SRC0 + off, mask=in0, other=0)
    v1 = tl.load(SRC1 + (off - N0_I32), mask=in1, other=0)
    tl.store(DST + off, tl.where(in0, v0, v1), mask=off < total)


def _pack_pair_into(src_vals: torch.Tensor, src_sc: torch.Tensor, pack_buf: torch.Tensor) -> None:
    v_bytes = src_vals.numel() * src_vals.element_size()
    s_bytes = src_sc.numel() * src_sc.element_size()
    if pack_buf.is_cuda and v_bytes % 4 == 0 and s_bytes % 4 == 0:
        n0 = v_bytes // 4
        n1 = s_bytes // 4
        block = 1024
        grid = (triton.cdiv(n0 + n1, block),)
        _pack_pair_u32_kernel[grid](
            src_vals.contiguous().view(torch.uint8).reshape(-1).view(torch.int32),
            src_sc.contiguous().view(torch.uint8).reshape(-1).view(torch.int32),
            pack_buf.view(torch.uint8).reshape(-1).view(torch.int32),
            N0_I32=n0,
            N1_I32=n1,
            BLOCK_I32=block,
            num_warps=4,
        )
        return
    dst_u8 = pack_buf.view(torch.uint8).reshape(-1)
    dst_u8[:v_bytes].copy_(src_vals.contiguous().view(torch.uint8).reshape(-1))
    dst_u8[v_bytes:v_bytes + s_bytes].copy_(src_sc.contiguous().view(torch.uint8).reshape(-1))


@torch.library.custom_op(
    "flare::weight_dma_gather_packed",
    mutates_args=("pack_buf", "compact_buf", "output", "channel_token"),
)
def _weight_dma_gather_packed(
    src_vals: torch.Tensor,
    src_sc: torch.Tensor,
    pack_buf: torch.Tensor,
    compact_buf: torch.Tensor | None,
    output: torch.Tensor,
    channel_token: torch.Tensor,
    dependencies: list[torch.Tensor],
    op_handle: int,
    stream_handle: int,
    handoff_ev: int,
    done_ev: int,
) -> None:
    """Coalesce a values+scales shard pair into ``pack_buf`` and run one DMA all-gather on ``aux``."""
    del channel_token, dependencies
    op = _WEIGHT_OPS[op_handle]
    if not src_vals.is_cuda or stream_handle == 0:
        _pack_pair_into(src_vals, src_sc, pack_buf)
        _exec_gather(op, pack_buf, output, compact_buf)
        return
    main = torch.cuda.current_stream(src_vals.device)
    aux = torch.cuda.ExternalStream(stream_handle, device=src_vals.device)
    if handoff_ev >= 0:
        ev = _COLLECTIVE_EVENTS[handoff_ev].get()
        ev.record(main)
        aux.wait_event(ev)
    with torch.cuda.stream(aux):
        _pack_pair_into(src_vals, src_sc, pack_buf)
        _exec_gather(op, pack_buf, output, compact_buf)
        if done_ev >= 0:
            _COLLECTIVE_EVENTS[done_ev].get().record(aux)


@_weight_dma_gather_packed.register_fake
def _fake_weight_dma_gather_packed(
    src_vals, src_sc, pack_buf, compact_buf, output, channel_token, dependencies, op_handle, stream_handle, handoff_ev, done_ev,
):
    pass


@triton.jit
def _fused_unpack_wob_kernel(
    SRC_VALS,
    SRC_SC,
    DST_VALS,
    DST_SC,
    WORLD: tl.constexpr,
    HIDDEN: tl.constexpr,
    LOCAL_COLS_I32: tl.constexpr,
    LAST_COLS_I32: tl.constexpr,
    FULL_COLS_I32: tl.constexpr,
    M_TILES: tl.constexpr,
    LOCAL_KTILES: tl.constexpr,
    LAST_KTILES: tl.constexpr,
    FULL_KTILES: tl.constexpr,
    RANK_VALS_STRIDE_I32: tl.constexpr,
    RANK_SC_STRIDE_I32: tl.constexpr,
    SC_LAST_DELTA_I32: tl.constexpr,
    BLOCK_I32: tl.constexpr,
):
    """Single-kernel transpose-unpack of ``wo_b`` values and F8_128x4 scales across ``WORLD`` ranks."""
    pid = tl.program_id(0).to(tl.int64)
    if pid < HIDDEN:
        row = pid
        for r in tl.static_range(WORLD):
            c0 = r * LOCAL_COLS_I32
            dst_base = row * FULL_COLS_I32 + c0
            if r == WORLD - 1:
                src_base = r * RANK_VALS_STRIDE_I32 + row * LAST_COLS_I32
                for off in tl.static_range(0, LAST_COLS_I32, BLOCK_I32):
                    idx = off + tl.arange(0, BLOCK_I32)
                    mask = (idx < LAST_COLS_I32) & ((c0 + idx) < FULL_COLS_I32)
                    v = tl.load(SRC_VALS + src_base + idx, mask=mask, eviction_policy="evict_first")
                    tl.store(DST_VALS + dst_base + idx, v, mask=mask)
            else:
                src_base = r * RANK_VALS_STRIDE_I32 + row * LOCAL_COLS_I32
                for off in tl.static_range(0, LOCAL_COLS_I32, BLOCK_I32):
                    idx = off + tl.arange(0, BLOCK_I32)
                    mask = (idx < LOCAL_COLS_I32) & ((c0 + idx) < FULL_COLS_I32)
                    v = tl.load(SRC_VALS + src_base + idx, mask=mask, eviction_policy="evict_first")
                    tl.store(DST_VALS + dst_base + idx, v, mask=mask)
    else:
        tile = pid - HIDDEN
        if tile < M_TILES:
            local_sc_i32: tl.constexpr = LOCAL_KTILES * 128
            last_sc_i32: tl.constexpr = LAST_KTILES * 128
            full_sc_i32: tl.constexpr = FULL_KTILES * 128
            for r in tl.static_range(WORLD):
                k0_i32 = r * local_sc_i32
                dst_base = tile * full_sc_i32 + k0_i32
                if r == WORLD - 1:
                    src_base = r * RANK_SC_STRIDE_I32 + SC_LAST_DELTA_I32 + tile * last_sc_i32
                    for off in tl.static_range(0, last_sc_i32, BLOCK_I32):
                        idx = off + tl.arange(0, BLOCK_I32)
                        mask = (idx < last_sc_i32) & ((k0_i32 + idx) < full_sc_i32)
                        v = tl.load(SRC_SC + src_base + idx, mask=mask, eviction_policy="evict_first")
                        tl.store(DST_SC + dst_base + idx, v, mask=mask)
                else:
                    src_base = r * RANK_SC_STRIDE_I32 + tile * local_sc_i32
                    for off in tl.static_range(0, local_sc_i32, BLOCK_I32):
                        idx = off + tl.arange(0, BLOCK_I32)
                        mask = (idx < local_sc_i32) & ((k0_i32 + idx) < full_sc_i32)
                        v = tl.load(SRC_SC + src_base + idx, mask=mask, eviction_policy="evict_first")
                        tl.store(DST_SC + dst_base + idx, v, mask=mask)


@triton.jit
def _fused_unpack_woa_kernel(
    W1_VALS,
    W1_SC,
    W2_VALS,
    W2_SC,
    DST_VALS,
    DST_SC,
    WORLD: tl.constexpr,
    O_GROUPS: tl.constexpr,
    LOCAL_GROUPS: tl.constexpr,
    W1_GROUPS: tl.constexpr,
    O_RANK: tl.constexpr,
    GROUP_WIDTH_I32: tl.constexpr,
    M_TILES: tl.constexpr,
    K_TILES: tl.constexpr,
    W1_VALS_STRIDE_I32: tl.constexpr,
    W1_SC_STRIDE_I32: tl.constexpr,
    W2_VALS_STRIDE_I32: tl.constexpr,
    W2_SC_STRIDE_I32: tl.constexpr,
    W1_SC_LAST_DELTA_I32: tl.constexpr,
    W2_SC_LAST_DELTA_I32: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_I32: tl.constexpr,
):
    """Single-kernel unpack of Window-1 + Window-2 ``wo_a`` values and F8_128x4 scales on ``aux``."""
    pid = tl.program_id(0).to(tl.int64)
    vals_ctas_per_group: tl.constexpr = O_RANK // ROWS_PER_CTA
    vals_ctas: tl.constexpr = O_GROUPS * vals_ctas_per_group
    group_vals_i32: tl.constexpr = O_RANK * GROUP_WIDTH_I32
    group_sc_i32: tl.constexpr = M_TILES * K_TILES * 128
    if pid < vals_ctas:
        g = pid // vals_ctas_per_group
        r_blk = pid - g * vals_ctas_per_group
        row0 = r_blk * ROWS_PER_CTA
        rank = g // LOCAL_GROUPS
        lg = g - rank * LOCAL_GROUPS
        dst_base = g * group_vals_i32 + row0 * GROUP_WIDTH_I32
        total_i32: tl.constexpr = ROWS_PER_CTA * GROUP_WIDTH_I32
        if lg < W1_GROUPS:
            src_base = rank * W1_VALS_STRIDE_I32 + lg * group_vals_i32 + row0 * GROUP_WIDTH_I32
            for off in tl.static_range(0, total_i32, BLOCK_I32):
                idx = off + tl.arange(0, BLOCK_I32)
                mask = idx < total_i32
                v = tl.load(W1_VALS + src_base + idx, mask=mask, eviction_policy="evict_first")
                tl.store(DST_VALS + dst_base + idx, v, mask=mask)
        else:
            lg2 = lg - W1_GROUPS
            src_base = rank * W2_VALS_STRIDE_I32 + lg2 * group_vals_i32 + row0 * GROUP_WIDTH_I32
            for off in tl.static_range(0, total_i32, BLOCK_I32):
                idx = off + tl.arange(0, BLOCK_I32)
                mask = idx < total_i32
                v = tl.load(W2_VALS + src_base + idx, mask=mask, eviction_policy="evict_first")
                tl.store(DST_VALS + dst_base + idx, v, mask=mask)
    else:
        sc_idx = pid - vals_ctas
        g = sc_idx // M_TILES
        mt = sc_idx - g * M_TILES
        if g < O_GROUPS:
            rank = g // LOCAL_GROUPS
            lg = g - rank * LOCAL_GROUPS
            tile_i32: tl.constexpr = K_TILES * 128
            dst_base = g * group_sc_i32 + mt * tile_i32
            is_last = rank == (WORLD - 1)
            if lg < W1_GROUPS:
                delta = tl.where(is_last, W1_SC_LAST_DELTA_I32, 0)
                src_base = rank * W1_SC_STRIDE_I32 + delta + lg * group_sc_i32 + mt * tile_i32
                for off in tl.static_range(0, tile_i32, BLOCK_I32):
                    idx = off + tl.arange(0, BLOCK_I32)
                    mask = idx < tile_i32
                    v = tl.load(W1_SC + src_base + idx, mask=mask, eviction_policy="evict_first")
                    tl.store(DST_SC + dst_base + idx, v, mask=mask)
            else:
                lg2 = lg - W1_GROUPS
                delta = tl.where(is_last, W2_SC_LAST_DELTA_I32, 0)
                src_base = rank * W2_SC_STRIDE_I32 + delta + lg2 * group_sc_i32 + mt * tile_i32
                for off in tl.static_range(0, tile_i32, BLOCK_I32):
                    idx = off + tl.arange(0, BLOCK_I32)
                    mask = idx < tile_i32
                    v = tl.load(W2_SC + src_base + idx, mask=mask, eviction_policy="evict_first")
                    tl.store(DST_SC + dst_base + idx, v, mask=mask)


@triton.jit
def _fused_unpack_qb_kernel(
    SRC_PACKED,
    DST_VALS,
    DST_SC,
    WORLD: tl.constexpr,
    FULL_Q_ROWS: tl.constexpr,
    LOCAL_Q_ROWS: tl.constexpr,
    Q_K_I32: tl.constexpr,
    FULL_Q_MTILES: tl.constexpr,
    LOCAL_Q_MTILES: tl.constexpr,
    Q_KTILES: tl.constexpr,
    VALS_I32_PER_RANK: tl.constexpr,
    LAST_VALS_I32: tl.constexpr,
    RANK_STRIDE_I32: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_I32: tl.constexpr,
):
    """Single-kernel unpack of coalesced ``wq_b`` values+scales buffer on ``aux``."""
    pid = tl.program_id(0).to(tl.int64)
    vals_ctas: tl.constexpr = FULL_Q_ROWS // ROWS_PER_CTA
    if pid < vals_ctas:
        row0 = pid * ROWS_PER_CTA
        for dr in tl.static_range(ROWS_PER_CTA):
            row = row0 + dr
            rank = row // LOCAL_Q_ROWS
            lrow = row - rank * LOCAL_Q_ROWS
            src_base = rank * RANK_STRIDE_I32 + lrow * Q_K_I32
            dst_base = row * Q_K_I32
            for off in tl.static_range(0, Q_K_I32, BLOCK_I32):
                idx = off + tl.arange(0, BLOCK_I32)
                mask = idx < Q_K_I32
                v = tl.load(SRC_PACKED + src_base + idx, mask=mask, eviction_policy="evict_first")
                tl.store(DST_VALS + dst_base + idx, v, mask=mask)
    else:
        mt = pid - vals_ctas
        if mt < FULL_Q_MTILES:
            rank = mt // LOCAL_Q_MTILES
            lmt = mt - rank * LOCAL_Q_MTILES
            tile_i32: tl.constexpr = Q_KTILES * 128
            vals_off = tl.where(rank == (WORLD - 1), LAST_VALS_I32, VALS_I32_PER_RANK)
            src_base = rank * RANK_STRIDE_I32 + vals_off + lmt * tile_i32
            dst_base = mt * tile_i32
            for off in tl.static_range(0, tile_i32, BLOCK_I32):
                idx = off + tl.arange(0, BLOCK_I32)
                mask = idx < tile_i32
                v = tl.load(SRC_PACKED + src_base + idx, mask=mask, eviction_policy="evict_first")
                tl.store(DST_SC + dst_base + idx, v, mask=mask)


@triton.jit
def _fused_unpack_qb_views3_kernel(
    V0,
    V1,
    V2,
    DST_VALS,
    DST_SC,
    FULL_Q_ROWS: tl.constexpr,
    LOCAL_Q_ROWS: tl.constexpr,
    Q_K_I32: tl.constexpr,
    FULL_Q_MTILES: tl.constexpr,
    LOCAL_Q_MTILES: tl.constexpr,
    Q_KTILES: tl.constexpr,
    VALS_I32_PER_RANK: tl.constexpr,
    LAST_VALS_I32: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_I32: tl.constexpr,
    EVICT_FIRST: tl.constexpr = False,
):
    """Unpack ``wq_b`` directly from 3 non-adjacent DMA scratch views."""
    EVICT: tl.constexpr = "evict_first" if EVICT_FIRST else ""
    pid = tl.program_id(0).to(tl.int64)
    vals_ctas: tl.constexpr = FULL_Q_ROWS // ROWS_PER_CTA
    if pid < vals_ctas:
        row0 = pid * ROWS_PER_CTA
        if LOCAL_Q_ROWS % ROWS_PER_CTA == 0:
            # All ROWS_PER_CTA rows belong to a single rank and form one contiguous slab;
            # hoist rank selection outside the inner loop for clean 128-bit v4.b32 vectorization.
            rank = row0 // LOCAL_Q_ROWS
            lrow0 = row0 - rank * LOCAL_Q_ROWS
            src_base = lrow0 * Q_K_I32
            dst_base = row0 * Q_K_I32
            total_i32: tl.constexpr = ROWS_PER_CTA * Q_K_I32
            if rank == 0:
                for off in tl.static_range(0, total_i32, BLOCK_I32):
                    idx = off + tl.arange(0, BLOCK_I32)
                    if total_i32 % BLOCK_I32 == 0:
                        v = tl.load(V0 + src_base + idx, eviction_policy=EVICT)
                        tl.store(DST_VALS + dst_base + idx, v)
                    else:
                        mask = idx < total_i32
                        v = tl.load(V0 + src_base + idx, mask=mask, eviction_policy=EVICT)
                        tl.store(DST_VALS + dst_base + idx, v, mask=mask)
            elif rank == 1:
                for off in tl.static_range(0, total_i32, BLOCK_I32):
                    idx = off + tl.arange(0, BLOCK_I32)
                    if total_i32 % BLOCK_I32 == 0:
                        v = tl.load(V1 + src_base + idx, eviction_policy=EVICT)
                        tl.store(DST_VALS + dst_base + idx, v)
                    else:
                        mask = idx < total_i32
                        v = tl.load(V1 + src_base + idx, mask=mask, eviction_policy=EVICT)
                        tl.store(DST_VALS + dst_base + idx, v, mask=mask)
            else:
                for off in tl.static_range(0, total_i32, BLOCK_I32):
                    idx = off + tl.arange(0, BLOCK_I32)
                    if total_i32 % BLOCK_I32 == 0:
                        v = tl.load(V2 + src_base + idx, eviction_policy=EVICT)
                        tl.store(DST_VALS + dst_base + idx, v)
                    else:
                        mask = idx < total_i32
                        v = tl.load(V2 + src_base + idx, mask=mask, eviction_policy=EVICT)
                        tl.store(DST_VALS + dst_base + idx, v, mask=mask)
        else:
            for dr in tl.static_range(ROWS_PER_CTA):
                row = row0 + dr
                rank = row // LOCAL_Q_ROWS
                lrow = row - rank * LOCAL_Q_ROWS
                src_off = lrow * Q_K_I32
                dst_base = row * Q_K_I32
                if rank == 0:
                    for off in tl.static_range(0, Q_K_I32, BLOCK_I32):
                        idx = off + tl.arange(0, BLOCK_I32)
                        mask = idx < Q_K_I32
                        v = tl.load(V0 + src_off + idx, mask=mask, eviction_policy=EVICT)
                        tl.store(DST_VALS + dst_base + idx, v, mask=mask)
                elif rank == 1:
                    for off in tl.static_range(0, Q_K_I32, BLOCK_I32):
                        idx = off + tl.arange(0, BLOCK_I32)
                        mask = idx < Q_K_I32
                        v = tl.load(V1 + src_off + idx, mask=mask, eviction_policy=EVICT)
                        tl.store(DST_VALS + dst_base + idx, v, mask=mask)
                else:
                    for off in tl.static_range(0, Q_K_I32, BLOCK_I32):
                        idx = off + tl.arange(0, BLOCK_I32)
                        mask = idx < Q_K_I32
                        v = tl.load(V2 + src_off + idx, mask=mask, eviction_policy=EVICT)
                        tl.store(DST_VALS + dst_base + idx, v, mask=mask)
    else:
        mt = pid - vals_ctas
        if mt < FULL_Q_MTILES:
            rank = mt // LOCAL_Q_MTILES
            lmt = mt - rank * LOCAL_Q_MTILES
            tile_i32: tl.constexpr = Q_KTILES * 128
            dst_base = mt * tile_i32
            if rank == 0:
                for off in tl.static_range(0, tile_i32, BLOCK_I32):
                    idx = off + tl.arange(0, BLOCK_I32)
                    if tile_i32 % BLOCK_I32 == 0:
                        v = tl.load(V0 + VALS_I32_PER_RANK + lmt * tile_i32 + idx, eviction_policy=EVICT)
                        tl.store(DST_SC + dst_base + idx, v)
                    else:
                        mask = idx < tile_i32
                        v = tl.load(V0 + VALS_I32_PER_RANK + lmt * tile_i32 + idx, mask=mask, eviction_policy=EVICT)
                        tl.store(DST_SC + dst_base + idx, v, mask=mask)
            elif rank == 1:
                for off in tl.static_range(0, tile_i32, BLOCK_I32):
                    idx = off + tl.arange(0, BLOCK_I32)
                    if tile_i32 % BLOCK_I32 == 0:
                        v = tl.load(V1 + VALS_I32_PER_RANK + lmt * tile_i32 + idx, eviction_policy=EVICT)
                        tl.store(DST_SC + dst_base + idx, v)
                    else:
                        mask = idx < tile_i32
                        v = tl.load(V1 + VALS_I32_PER_RANK + lmt * tile_i32 + idx, mask=mask, eviction_policy=EVICT)
                        tl.store(DST_SC + dst_base + idx, v, mask=mask)
            else:
                for off in tl.static_range(0, tile_i32, BLOCK_I32):
                    idx = off + tl.arange(0, BLOCK_I32)
                    if tile_i32 % BLOCK_I32 == 0:
                        v = tl.load(V2 + LAST_VALS_I32 + lmt * tile_i32 + idx, eviction_policy=EVICT)
                        tl.store(DST_SC + dst_base + idx, v)
                    else:
                        mask = idx < tile_i32
                        v = tl.load(V2 + LAST_VALS_I32 + lmt * tile_i32 + idx, mask=mask, eviction_policy=EVICT)
                        tl.store(DST_SC + dst_base + idx, v, mask=mask)


@triton.jit
def _fused_unpack_woa_views3_kernel(
    V0,
    V1,
    V2,
    DST_VALS,
    DST_SC,
    O_GROUPS: tl.constexpr,
    LOCAL_GROUPS: tl.constexpr,
    O_RANK: tl.constexpr,
    GROUP_WIDTH_I32: tl.constexpr,
    M_TILES: tl.constexpr,
    K_TILES: tl.constexpr,
    VALS_I32_PER_RANK: tl.constexpr,
    LAST_VALS_I32: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_I32: tl.constexpr,
    EVICT_FIRST: tl.constexpr = False,
):
    """Unpack full packed ``wo_a`` directly from 3 non-adjacent DMA scratch views."""
    EVICT: tl.constexpr = "evict_first" if EVICT_FIRST else ""
    pid = tl.program_id(0).to(tl.int64)
    vals_ctas_per_group: tl.constexpr = O_RANK // ROWS_PER_CTA
    vals_ctas: tl.constexpr = O_GROUPS * vals_ctas_per_group
    group_vals_i32: tl.constexpr = O_RANK * GROUP_WIDTH_I32
    group_sc_i32: tl.constexpr = M_TILES * K_TILES * 128
    if pid < vals_ctas:
        g = pid // vals_ctas_per_group
        r_blk = pid - g * vals_ctas_per_group
        row0 = r_blk * ROWS_PER_CTA
        rank = g // LOCAL_GROUPS
        lg = g - rank * LOCAL_GROUPS
        src_off = lg * group_vals_i32 + row0 * GROUP_WIDTH_I32
        dst_base = g * group_vals_i32 + row0 * GROUP_WIDTH_I32
        total_i32: tl.constexpr = ROWS_PER_CTA * GROUP_WIDTH_I32
        if rank == 0:
            for off in tl.static_range(0, total_i32, BLOCK_I32):
                idx = off + tl.arange(0, BLOCK_I32)
                if total_i32 % BLOCK_I32 == 0:
                    v = tl.load(V0 + src_off + idx, eviction_policy=EVICT)
                    tl.store(DST_VALS + dst_base + idx, v)
                else:
                    mask = idx < total_i32
                    v = tl.load(V0 + src_off + idx, mask=mask, eviction_policy=EVICT)
                    tl.store(DST_VALS + dst_base + idx, v, mask=mask)
        elif rank == 1:
            for off in tl.static_range(0, total_i32, BLOCK_I32):
                idx = off + tl.arange(0, BLOCK_I32)
                if total_i32 % BLOCK_I32 == 0:
                    v = tl.load(V1 + src_off + idx, eviction_policy=EVICT)
                    tl.store(DST_VALS + dst_base + idx, v)
                else:
                    mask = idx < total_i32
                    v = tl.load(V1 + src_off + idx, mask=mask, eviction_policy=EVICT)
                    tl.store(DST_VALS + dst_base + idx, v, mask=mask)
        else:
            for off in tl.static_range(0, total_i32, BLOCK_I32):
                idx = off + tl.arange(0, BLOCK_I32)
                if total_i32 % BLOCK_I32 == 0:
                    v = tl.load(V2 + src_off + idx, eviction_policy=EVICT)
                    tl.store(DST_VALS + dst_base + idx, v)
                else:
                    mask = idx < total_i32
                    v = tl.load(V2 + src_off + idx, mask=mask, eviction_policy=EVICT)
                    tl.store(DST_VALS + dst_base + idx, v, mask=mask)
    else:
        sc_idx = pid - vals_ctas
        g = sc_idx // M_TILES
        mt = sc_idx - g * M_TILES
        if g < O_GROUPS:
            rank = g // LOCAL_GROUPS
            lg = g - rank * LOCAL_GROUPS
            tile_i32: tl.constexpr = K_TILES * 128
            dst_base = g * group_sc_i32 + mt * tile_i32
            sc_rel = lg * group_sc_i32 + mt * tile_i32
            if rank == 0:
                for off in tl.static_range(0, tile_i32, BLOCK_I32):
                    idx = off + tl.arange(0, BLOCK_I32)
                    mask = idx < tile_i32
                    v = tl.load(V0 + VALS_I32_PER_RANK + sc_rel + idx, mask=mask, eviction_policy=EVICT)
                    tl.store(DST_SC + dst_base + idx, v, mask=mask)
            elif rank == 1:
                for off in tl.static_range(0, tile_i32, BLOCK_I32):
                    idx = off + tl.arange(0, BLOCK_I32)
                    mask = idx < tile_i32
                    v = tl.load(V1 + VALS_I32_PER_RANK + sc_rel + idx, mask=mask, eviction_policy=EVICT)
                    tl.store(DST_SC + dst_base + idx, v, mask=mask)
            else:
                for off in tl.static_range(0, tile_i32, BLOCK_I32):
                    idx = off + tl.arange(0, BLOCK_I32)
                    mask = idx < tile_i32
                    v = tl.load(V2 + LAST_VALS_I32 + sc_rel + idx, mask=mask, eviction_policy=EVICT)
                    tl.store(DST_SC + dst_base + idx, v, mask=mask)


@triton.jit
def _fused_unpack_wob_views3_kernel(
    V0,
    V1,
    V2,
    DST_VALS,
    DST_SC,
    HIDDEN: tl.constexpr,
    LOCAL_COLS_I32: tl.constexpr,
    LAST_COLS_I32: tl.constexpr,
    FULL_COLS_I32: tl.constexpr,
    M_TILES: tl.constexpr,
    LOCAL_KTILES: tl.constexpr,
    LAST_KTILES: tl.constexpr,
    FULL_KTILES: tl.constexpr,
    VALS_I32_PER_RANK: tl.constexpr,
    LAST_VALS_I32: tl.constexpr,
    BLOCK_I32: tl.constexpr,
    EVICT_FIRST: tl.constexpr = False,
):
    """Transpose-unpack ``wo_b`` directly from 3 non-adjacent DMA scratch views."""
    EVICT: tl.constexpr = "evict_first" if EVICT_FIRST else ""
    pid = tl.program_id(0).to(tl.int64)
    if pid < HIDDEN:
        row = pid
        # Rank 0
        dst0 = row * FULL_COLS_I32
        src0 = row * LOCAL_COLS_I32
        for off in tl.static_range(0, LOCAL_COLS_I32, BLOCK_I32):
            idx = off + tl.arange(0, BLOCK_I32)
            mask = (idx < LOCAL_COLS_I32) & (idx < FULL_COLS_I32)
            v = tl.load(V0 + src0 + idx, mask=mask, eviction_policy=EVICT)
            tl.store(DST_VALS + dst0 + idx, v, mask=mask)
        # Rank 1
        c1: tl.constexpr = LOCAL_COLS_I32
        dst1 = row * FULL_COLS_I32 + c1
        for off in tl.static_range(0, LOCAL_COLS_I32, BLOCK_I32):
            idx = off + tl.arange(0, BLOCK_I32)
            mask = (idx < LOCAL_COLS_I32) & ((c1 + idx) < FULL_COLS_I32)
            v = tl.load(V1 + src0 + idx, mask=mask, eviction_policy=EVICT)
            tl.store(DST_VALS + dst1 + idx, v, mask=mask)
        # Rank 2 (last rank)
        c2: tl.constexpr = 2 * LOCAL_COLS_I32
        dst2 = row * FULL_COLS_I32 + c2
        src2 = row * LAST_COLS_I32
        for off in tl.static_range(0, LAST_COLS_I32, BLOCK_I32):
            idx = off + tl.arange(0, BLOCK_I32)
            mask = (idx < LAST_COLS_I32) & ((c2 + idx) < FULL_COLS_I32)
            v = tl.load(V2 + src2 + idx, mask=mask, eviction_policy=EVICT)
            tl.store(DST_VALS + dst2 + idx, v, mask=mask)
    else:
        tile = pid - HIDDEN
        if tile < M_TILES:
            local_sc_i32: tl.constexpr = LOCAL_KTILES * 128
            last_sc_i32: tl.constexpr = LAST_KTILES * 128
            full_sc_i32: tl.constexpr = FULL_KTILES * 128
            # Rank 0
            dst0 = tile * full_sc_i32
            src0 = VALS_I32_PER_RANK + tile * local_sc_i32
            for off in tl.static_range(0, local_sc_i32, BLOCK_I32):
                idx = off + tl.arange(0, BLOCK_I32)
                mask = (idx < local_sc_i32) & (idx < full_sc_i32)
                v = tl.load(V0 + src0 + idx, mask=mask, eviction_policy=EVICT)
                tl.store(DST_SC + dst0 + idx, v, mask=mask)
            # Rank 1
            k1: tl.constexpr = local_sc_i32
            dst1 = tile * full_sc_i32 + k1
            for off in tl.static_range(0, local_sc_i32, BLOCK_I32):
                idx = off + tl.arange(0, BLOCK_I32)
                mask = (idx < local_sc_i32) & ((k1 + idx) < full_sc_i32)
                v = tl.load(V1 + src0 + idx, mask=mask, eviction_policy=EVICT)
                tl.store(DST_SC + dst1 + idx, v, mask=mask)
            # Rank 2 (last rank)
            k2: tl.constexpr = 2 * local_sc_i32
            dst2 = tile * full_sc_i32 + k2
            src2 = LAST_VALS_I32 + tile * last_sc_i32
            for off in tl.static_range(0, last_sc_i32, BLOCK_I32):
                idx = off + tl.arange(0, BLOCK_I32)
                mask = (idx < last_sc_i32) & ((k2 + idx) < full_sc_i32)
                v = tl.load(V2 + src2 + idx, mask=mask, eviction_policy=EVICT)
                tl.store(DST_SC + dst2 + idx, v, mask=mask)


def _copy_unpack_qb_views(
    rank_views: tuple[torch.Tensor, ...],
    qb_vals_out: torch.Tensor,
    qb_sc_out: torch.Tensor,
    *,
    world: int,
    full_q_rows: int,
    local_q_rows: int,
    q_lora_rank: int,
    full_q_m_tiles: int,
    local_q_m_tiles: int,
    q_k_tiles: int,
    asym_last_rank: bool = False,
    last_sc_offset_bytes: int | None = None,
    evict_first: bool = False,
    vec_unpack_views3: bool = True,
) -> None:
    v_bytes = local_q_rows * q_lora_rank
    s_bytes = local_q_m_tiles * q_k_tiles * 512
    last_q_rows = max(0, full_q_rows - (world - 1) * local_q_rows)
    last_q_m_tiles = max(0, full_q_m_tiles - (world - 1) * local_q_m_tiles)
    last_v_bytes = (last_q_rows * q_lora_rank) if asym_last_rank else v_bytes
    last_sc_off = last_v_bytes if last_sc_offset_bytes is None else int(last_sc_offset_bytes)
    last_s_bytes = (last_q_m_tiles * q_k_tiles * 512) if asym_last_rank else s_bytes
    if (
        qb_vals_out.is_cuda
        and qb_vals_out.is_contiguous()
        and qb_sc_out.is_contiguous()
        and _is_byte_aligned(qb_vals_out, 4)
        and _is_byte_aligned(qb_sc_out, 4)
        and world == 3
        and len(rank_views) == 3
        and full_q_rows % 32 == 0
        and q_lora_rank % 4 == 0
    ):
        rows_per_cta = 32
        block_i32 = 512 if vec_unpack_views3 else 256
        grid = (full_q_rows // rows_per_cta + full_q_m_tiles,)
        _fused_unpack_qb_views3_kernel[grid](
            rank_views[0].view(torch.uint8).reshape(-1).view(torch.int32),
            rank_views[1].view(torch.uint8).reshape(-1).view(torch.int32),
            rank_views[2].view(torch.uint8).reshape(-1).view(torch.int32),
            qb_vals_out.view(torch.uint8).reshape(-1).view(torch.int32),
            qb_sc_out.view(torch.uint8).reshape(-1).view(torch.int32),
            FULL_Q_ROWS=full_q_rows,
            LOCAL_Q_ROWS=local_q_rows,
            Q_K_I32=q_lora_rank // 4,
            FULL_Q_MTILES=full_q_m_tiles,
            LOCAL_Q_MTILES=local_q_m_tiles,
            Q_KTILES=q_k_tiles,
            VALS_I32_PER_RANK=v_bytes // 4,
            LAST_VALS_I32=last_sc_off // 4,
            ROWS_PER_CTA=rows_per_cta,
            BLOCK_I32=block_i32,
            EVICT_FIRST=bool(evict_first),
            num_warps=4,
        )
        return
    dst_v = qb_vals_out.view(torch.uint8)
    for r in range(world):
        view_u8 = rank_views[r].view(torch.uint8).reshape(-1)
        is_last = asym_last_rank and (r == world - 1)
        rv_bytes = last_v_bytes if is_last else v_bytes
        rs_off = last_sc_off if is_last else v_bytes
        rs_bytes = last_s_bytes if is_last else s_bytes
        rv_rows = last_q_rows if is_last else local_q_rows
        rt_tiles = last_q_m_tiles if is_last else local_q_m_tiles
        r0 = r * local_q_rows
        r1 = min(r0 + rv_rows, full_q_rows)
        if r1 > r0:
            dst_v[r0:r1].copy_(view_u8[:rv_bytes].view(rv_rows, q_lora_rank)[:r1 - r0])
        t0 = r * local_q_m_tiles
        t1 = min(t0 + rt_tiles, full_q_m_tiles)
        if t1 > t0:
            qb_sc_out[0, t0:t1].copy_(view_u8[rs_off:rs_off + rs_bytes].view(rt_tiles, q_k_tiles, 32, 4, 4)[:t1 - t0])


def _copy_unpack_woa_views(
    rank_views: tuple[torch.Tensor, ...],
    woa_vals_out: torch.Tensor,
    woa_sc_out: torch.Tensor,
    *,
    world: int,
    o_groups: int,
    local_groups: int,
    o_lora_rank: int,
    group_width: int,
    wo_a_m_tiles: int,
    wo_a_k_tiles: int,
    asym_last_rank: bool = False,
    last_sc_offset_bytes: int | None = None,
    evict_first: bool = False,
    vec_unpack_views3: bool = True,
) -> None:
    g_v_bytes = o_lora_rank * group_width
    g_s_bytes = wo_a_m_tiles * wo_a_k_tiles * 512
    v_bytes = local_groups * g_v_bytes
    last_groups = max(0, o_groups - (world - 1) * local_groups)
    last_v_bytes = (last_groups * g_v_bytes) if asym_last_rank else v_bytes
    last_sc_off = last_v_bytes if last_sc_offset_bytes is None else int(last_sc_offset_bytes)
    if (
        woa_vals_out.is_cuda
        and woa_vals_out.is_contiguous()
        and woa_sc_out.is_contiguous()
        and _is_byte_aligned(woa_vals_out, 4)
        and _is_byte_aligned(woa_sc_out, 4)
        and world == 3
        and len(rank_views) == 3
        and o_lora_rank % 16 == 0
        and group_width % 4 == 0
    ):
        rows_per_cta = 16
        block_i32 = 512 if vec_unpack_views3 else 256
        grid = (o_groups * (o_lora_rank // rows_per_cta) + o_groups * wo_a_m_tiles,)
        _fused_unpack_woa_views3_kernel[grid](
            rank_views[0].view(torch.uint8).reshape(-1).view(torch.int32),
            rank_views[1].view(torch.uint8).reshape(-1).view(torch.int32),
            rank_views[2].view(torch.uint8).reshape(-1).view(torch.int32),
            woa_vals_out.view(torch.uint8).reshape(-1).view(torch.int32),
            woa_sc_out.view(torch.uint8).reshape(-1).view(torch.int32),
            O_GROUPS=o_groups,
            LOCAL_GROUPS=local_groups,
            O_RANK=o_lora_rank,
            GROUP_WIDTH_I32=group_width // 4,
            M_TILES=wo_a_m_tiles,
            K_TILES=wo_a_k_tiles,
            VALS_I32_PER_RANK=v_bytes // 4,
            LAST_VALS_I32=last_sc_off // 4,
            ROWS_PER_CTA=rows_per_cta,
            BLOCK_I32=block_i32,
            EVICT_FIRST=bool(evict_first),
            num_warps=4,
        )
        return
    dst_v = woa_vals_out.view(torch.uint8)
    for g in range(o_groups):
        r = g // local_groups
        lg = g - r * local_groups
        view_u8 = rank_views[r].view(torch.uint8).reshape(-1)
        r_sc_off = last_sc_off if (asym_last_rank and r == world - 1) else v_bytes
        v_off = lg * g_v_bytes
        s_off = r_sc_off + lg * g_s_bytes
        dst_v[g].copy_(view_u8[v_off:v_off + g_v_bytes].view(o_lora_rank, group_width))
        woa_sc_out[g].copy_(view_u8[s_off:s_off + g_s_bytes].view(wo_a_m_tiles, wo_a_k_tiles, 32, 4, 4))


def _copy_unpack_wob_views(
    rank_views: tuple[torch.Tensor, ...],
    wob_vals_out: torch.Tensor,
    wob_sc_out: torch.Tensor,
    *,
    world: int,
    hidden_size: int,
    local_o_cols: int,
    full_o_cols: int,
    wo_b_m_tiles: int,
    local_wo_b_k_tiles: int,
    full_wo_b_k_tiles: int,
    asym_last_rank: bool = False,
    evict_first: bool = False,
    vec_unpack_views3: bool = True,
) -> None:
    last_o_cols = max(0, full_o_cols - (world - 1) * local_o_cols) if asym_last_rank else local_o_cols
    last_k_tiles = (
        max(0, full_wo_b_k_tiles - (world - 1) * local_wo_b_k_tiles)
        if asym_last_rank else local_wo_b_k_tiles
    )
    v_bytes = hidden_size * local_o_cols
    last_v_bytes = hidden_size * last_o_cols
    if (
        wob_vals_out.is_cuda
        and wob_vals_out.is_contiguous()
        and wob_sc_out.is_contiguous()
        and _is_byte_aligned(wob_vals_out, 4)
        and _is_byte_aligned(wob_sc_out, 4)
        and world == 3
        and len(rank_views) == 3
        and local_o_cols % 4 == 0
        and last_o_cols % 4 == 0
        and full_o_cols % 4 == 0
    ):
        block_i32 = 512 if vec_unpack_views3 else 256
        grid = (hidden_size + wo_b_m_tiles,)
        _fused_unpack_wob_views3_kernel[grid](
            rank_views[0].view(torch.uint8).reshape(-1).view(torch.int32),
            rank_views[1].view(torch.uint8).reshape(-1).view(torch.int32),
            rank_views[2].view(torch.uint8).reshape(-1).view(torch.int32),
            wob_vals_out.view(torch.uint8).reshape(-1).view(torch.int32),
            wob_sc_out.view(torch.uint8).reshape(-1).view(torch.int32),
            HIDDEN=hidden_size,
            LOCAL_COLS_I32=local_o_cols // 4,
            LAST_COLS_I32=last_o_cols // 4,
            FULL_COLS_I32=full_o_cols // 4,
            M_TILES=wo_b_m_tiles,
            LOCAL_KTILES=local_wo_b_k_tiles,
            LAST_KTILES=last_k_tiles,
            FULL_KTILES=full_wo_b_k_tiles,
            VALS_I32_PER_RANK=v_bytes // 4,
            LAST_VALS_I32=last_v_bytes // 4,
            BLOCK_I32=block_i32,
            EVICT_FIRST=bool(evict_first),
            num_warps=4,
        )
        return
    s_bytes = wo_b_m_tiles * local_wo_b_k_tiles * 512
    last_s_bytes = wo_b_m_tiles * last_k_tiles * 512
    dst_v = wob_vals_out.view(torch.uint8)
    for r in range(world):
        view_u8 = rank_views[r].view(torch.uint8).reshape(-1)
        is_last = asym_last_rank and (r == world - 1)
        rv_bytes = last_v_bytes if is_last else v_bytes
        rs_bytes = last_s_bytes if is_last else s_bytes
        r_cols = last_o_cols if is_last else local_o_cols
        r_kt = last_k_tiles if is_last else local_wo_b_k_tiles
        c0 = r * local_o_cols
        c1 = min(c0 + r_cols, full_o_cols)
        if c1 > c0:
            dst_v[:, c0:c1].copy_(view_u8[:rv_bytes].view(hidden_size, r_cols)[:, :c1 - c0])
        k0 = r * local_wo_b_k_tiles
        k1 = min(k0 + r_kt, full_wo_b_k_tiles)
        if k1 > k0:
            wob_sc_out[0, :, k0:k1].copy_(
                view_u8[rv_bytes:rv_bytes + rs_bytes].view(wo_b_m_tiles, r_kt, 32, 4, 4)[:, :k1 - k0]
            )


def _run_on_aux_scratch_views(
    op: _WeightGatherOp,
    source: torch.Tensor,
    compact_buf: torch.Tensor | None,
    unpack_fn,
    stream_handle: int,
    handoff_ev: int,
    done_ev: int,
    pre_unpack_wait_ev: int = -1,
    unpack_stream_handle: int = 0,
    dma_done_ev: int = -1,
) -> None:
    def _body(stream=None):
        views = _exec_gather_to_scratch(op, source, compact_buf)
        try:
            if stream is not None and pre_unpack_wait_ev >= 0:
                stream.wait_event(_COLLECTIVE_EVENTS[pre_unpack_wait_ev].get())
            if stream is not None and unpack_stream_handle != 0 and source.is_cuda:
                if unpack_stream_handle in (-2, 2):
                    from hyperflare_recipes.components import side_streams as _side_streams

                    unpack_s = _side_streams.side_stream(
                        source.device, "ds41-wgather-unpack", high_priority=True
                    )
                else:
                    unpack_s = torch.cuda.ExternalStream(unpack_stream_handle, device=source.device)
                if dma_done_ev >= 0:
                    dma_ev = _COLLECTIVE_EVENTS[dma_done_ev].get()
                else:
                    dma_ev = torch.cuda.Event()
                dma_ev.record(stream)
                unpack_s.wait_event(dma_ev)
                with torch.cuda.stream(unpack_s):
                    unpack_fn(views)
                    u_done = _COLLECTIVE_EVENTS[done_ev].get() if done_ev >= 0 else torch.cuda.Event()
                    u_done.record(unpack_s)
                stream.wait_event(u_done)
            else:
                unpack_fn(views)
        finally:
            _release_gather_scratch(op)

    if not source.is_cuda or stream_handle == 0:
        _body()
        return
    main = torch.cuda.current_stream(source.device)
    aux = torch.cuda.ExternalStream(stream_handle, device=source.device)
    if handoff_ev >= 0:
        ev = _COLLECTIVE_EVENTS[handoff_ev].get()
        ev.record(main)
        aux.wait_event(ev)
    with torch.cuda.stream(aux):
        _body(aux)
        if done_ev >= 0 and unpack_stream_handle == 0:
            _COLLECTIVE_EVENTS[done_ev].get().record(aux)


@torch.library.custom_op(
    "flare::weight_dma_gather_unpack_qb_views",
    mutates_args=("compact_buf", "qb_vals_out", "qb_sc_out", "channel_token"),
)
def _weight_dma_gather_unpack_qb_views(
    source: torch.Tensor,
    compact_buf: torch.Tensor | None,
    qb_vals_out: torch.Tensor,
    qb_sc_out: torch.Tensor,
    channel_token: torch.Tensor,
    dependencies: list[torch.Tensor],
    op_handle: int,
    world: int,
    full_q_rows: int,
    local_q_rows: int,
    q_lora_rank: int,
    full_q_m_tiles: int,
    local_q_m_tiles: int,
    q_k_tiles: int,
    stream_handle: int,
    handoff_ev: int,
    done_ev: int,
    asym_last_rank: bool = False,
) -> None:
    del channel_token, dependencies
    op = _WEIGHT_OPS[op_handle]
    if op.direct_dst_wg and source.is_cuda:
        targets = _qb_direct_dst_targets(
            qb_vals_out, qb_sc_out,
            world=world, full_q_rows=full_q_rows, local_q_rows=local_q_rows,
            q_lora_rank=q_lora_rank, full_q_m_tiles=full_q_m_tiles,
            local_q_m_tiles=local_q_m_tiles, q_k_tiles=q_k_tiles,
            asym_last_rank=asym_last_rank,
        )
        _run_on_aux_direct_dst_targets(op, source, compact_buf, targets, stream_handle, handoff_ev, done_ev)
        return
    # On rank W-1, _exec_gather_to_scratch passes uncompacted local_view=src_bf16 (scales at
    # compact_spec[2] == full_v_bytes); peer ranks have compact_spec=None and read compacted scratch.
    last_sc_off = op.compact_spec[2] if (op.use_segmented_dma and op.compact_spec is not None) else None
    _run_on_aux_scratch_views(
        op, source, compact_buf,
        lambda views: _copy_unpack_qb_views(
            views, qb_vals_out, qb_sc_out,
            world=world, full_q_rows=full_q_rows, local_q_rows=local_q_rows,
            q_lora_rank=q_lora_rank, full_q_m_tiles=full_q_m_tiles,
            local_q_m_tiles=local_q_m_tiles, q_k_tiles=q_k_tiles,
            asym_last_rank=asym_last_rank, last_sc_offset_bytes=last_sc_off,
            evict_first=op.unpack_evict_first,
            vec_unpack_views3=op.vec_unpack_views3,
        ),
        stream_handle, handoff_ev, done_ev,
    )


@_weight_dma_gather_unpack_qb_views.register_fake
def _fake_weight_dma_gather_unpack_qb_views(
    source, compact_buf, qb_vals_out, qb_sc_out, channel_token, dependencies, op_handle,
    world, full_q_rows, local_q_rows, q_lora_rank, full_q_m_tiles, local_q_m_tiles, q_k_tiles,
    stream_handle, handoff_ev, done_ev, asym_last_rank=False,
):
    pass


@torch.library.custom_op(
    "flare::weight_dma_gather_unpack_woa_views",
    mutates_args=("compact_buf", "woa_vals_out", "woa_sc_out", "channel_token"),
)
def _weight_dma_gather_unpack_woa_views(
    source: torch.Tensor,
    compact_buf: torch.Tensor | None,
    woa_vals_out: torch.Tensor,
    woa_sc_out: torch.Tensor,
    channel_token: torch.Tensor,
    dependencies: list[torch.Tensor],
    op_handle: int,
    world: int,
    o_groups: int,
    local_groups: int,
    o_lora_rank: int,
    group_width: int,
    wo_a_m_tiles: int,
    wo_a_k_tiles: int,
    stream_handle: int,
    handoff_ev: int,
    done_ev: int,
    asym_last_rank: bool = False,
    unpack_stream_handle: int = 0,
    dma_done_ev: int = -1,
) -> None:
    del channel_token, dependencies
    op = _WEIGHT_OPS[op_handle]
    if op.direct_dst_wg and source.is_cuda:
        targets = _woa_direct_dst_targets(
            woa_vals_out, woa_sc_out,
            world=world, o_groups=o_groups, local_groups=local_groups,
            o_lora_rank=o_lora_rank, group_width=group_width,
            wo_a_m_tiles=wo_a_m_tiles, wo_a_k_tiles=wo_a_k_tiles,
            asym_last_rank=asym_last_rank,
        )
        _run_on_aux_direct_dst_targets(op, source, compact_buf, targets, stream_handle, handoff_ev, done_ev)
        return
    # On rank W-1, _exec_gather_to_scratch passes uncompacted local_view=src_bf16 (scales at
    # compact_spec[2] == full_v_bytes); peer ranks have compact_spec=None and read compacted scratch.
    last_sc_off = op.compact_spec[2] if (op.use_segmented_dma and op.compact_spec is not None) else None
    _run_on_aux_scratch_views(
        op, source, compact_buf,
        lambda views: _copy_unpack_woa_views(
            views, woa_vals_out, woa_sc_out,
            world=world, o_groups=o_groups, local_groups=local_groups,
            o_lora_rank=o_lora_rank, group_width=group_width,
            wo_a_m_tiles=wo_a_m_tiles, wo_a_k_tiles=wo_a_k_tiles,
            asym_last_rank=asym_last_rank, last_sc_offset_bytes=last_sc_off,
            evict_first=op.unpack_evict_first,
            vec_unpack_views3=op.vec_unpack_views3,
        ),
        stream_handle, handoff_ev, done_ev,
        unpack_stream_handle=unpack_stream_handle,
        dma_done_ev=dma_done_ev,
    )


@_weight_dma_gather_unpack_woa_views.register_fake
def _fake_weight_dma_gather_unpack_woa_views(
    source, compact_buf, woa_vals_out, woa_sc_out, channel_token, dependencies, op_handle,
    world, o_groups, local_groups, o_lora_rank, group_width, wo_a_m_tiles, wo_a_k_tiles,
    stream_handle, handoff_ev, done_ev, asym_last_rank=False,
    unpack_stream_handle=0, dma_done_ev=-1,
):
    pass


@torch.library.custom_op(
    "flare::weight_dma_gather_unpack_wob_views",
    mutates_args=("compact_buf", "wob_vals_out", "wob_sc_out", "channel_token"),
)
def _weight_dma_gather_unpack_wob_views(
    source: torch.Tensor,
    compact_buf: torch.Tensor | None,
    wob_vals_out: torch.Tensor,
    wob_sc_out: torch.Tensor,
    channel_token: torch.Tensor,
    dependencies: list[torch.Tensor],
    op_handle: int,
    world: int,
    hidden_size: int,
    local_o_cols: int,
    full_o_cols: int,
    wo_b_m_tiles: int,
    local_wo_b_k_tiles: int,
    full_wo_b_k_tiles: int,
    stream_handle: int,
    handoff_ev: int,
    done_ev: int,
    asym_last_rank: bool = False,
    pre_unpack_wait_ev: int = -1,
) -> None:
    del channel_token, dependencies
    op = _WEIGHT_OPS[op_handle]
    _run_on_aux_scratch_views(
        op, source, compact_buf,
        lambda views: _copy_unpack_wob_views(
            views, wob_vals_out, wob_sc_out,
            world=world, hidden_size=hidden_size, local_o_cols=local_o_cols,
            full_o_cols=full_o_cols, wo_b_m_tiles=wo_b_m_tiles,
            local_wo_b_k_tiles=local_wo_b_k_tiles, full_wo_b_k_tiles=full_wo_b_k_tiles,
            asym_last_rank=asym_last_rank,
            evict_first=op.unpack_evict_first,
            vec_unpack_views3=op.vec_unpack_views3,
        ),
        stream_handle, handoff_ev, done_ev, pre_unpack_wait_ev=pre_unpack_wait_ev,
    )


@_weight_dma_gather_unpack_wob_views.register_fake
def _fake_weight_dma_gather_unpack_wob_views(
    source, compact_buf, wob_vals_out, wob_sc_out, channel_token, dependencies, op_handle,
    world, hidden_size, local_o_cols, full_o_cols, wo_b_m_tiles, local_wo_b_k_tiles, full_wo_b_k_tiles,
    stream_handle, handoff_ev, done_ev, asym_last_rank=False, pre_unpack_wait_ev=-1,
):
    pass


def _run_on_aux_scratch_views_dma_only(
    op: _WeightGatherOp,
    source: torch.Tensor,
    compact_buf: torch.Tensor | None,
    stream_handle: int,
    handoff_ev: int,
) -> None:
    """Enqueue only ``wo_b`` P2P DMA into IPC scratch on ``aux`` without launching unpack yet."""
    if op._pending_dma_views is not None:
        raise RuntimeError(
            "weight_dma_gather_wob_views_dma_only invoked while prior deferred DMA scratch views are still pending"
        )
    if not source.is_cuda or stream_handle == 0:
        op._pending_dma_views = _exec_gather_to_scratch(op, source, compact_buf)
        return
    main = torch.cuda.current_stream(source.device)
    aux = torch.cuda.ExternalStream(stream_handle, device=source.device)
    if handoff_ev >= 0:
        ev = _COLLECTIVE_EVENTS[handoff_ev].get()
        ev.record(main)
        aux.wait_event(ev)
    else:
        aux.wait_stream(main)
    with torch.cuda.stream(aux):
        op._pending_dma_views = _exec_gather_to_scratch(op, source, compact_buf)


@torch.library.custom_op(
    "flare::weight_dma_gather_wob_views_dma_only",
    mutates_args=("compact_buf", "channel_token"),
)
def _weight_dma_gather_wob_views_dma_only(
    source: torch.Tensor,
    compact_buf: torch.Tensor | None,
    channel_token: torch.Tensor,
    dependencies: list[torch.Tensor],
    op_handle: int,
    stream_handle: int,
    handoff_ev: int,
) -> None:
    del channel_token, dependencies
    op = _WEIGHT_OPS[op_handle]
    _run_on_aux_scratch_views_dma_only(op, source, compact_buf, stream_handle, handoff_ev)


@_weight_dma_gather_wob_views_dma_only.register_fake
def _fake_weight_dma_gather_wob_views_dma_only(
    source, compact_buf, channel_token, dependencies, op_handle, stream_handle, handoff_ev,
):
    pass


@torch.library.custom_op(
    "flare::weight_dma_unpack_wob_views_on_aux",
    mutates_args=("wob_vals_out", "wob_sc_out", "channel_token"),
)
def _weight_dma_unpack_wob_views_on_aux(
    source: torch.Tensor,
    wob_vals_out: torch.Tensor,
    wob_sc_out: torch.Tensor,
    channel_token: torch.Tensor,
    dependencies: list[torch.Tensor],
    op_handle: int,
    world: int,
    hidden_size: int,
    local_o_cols: int,
    full_o_cols: int,
    wo_b_m_tiles: int,
    local_wo_b_k_tiles: int,
    full_wo_b_k_tiles: int,
    stream_handle: int,
    handoff_ev: int,
    done_ev: int,
    asym_last_rank: bool = False,
) -> None:
    """Gate ``_fused_unpack_wob_views3_kernel`` on ``aux`` after ``attn_hc(B)`` on ``main``."""
    del channel_token, dependencies
    op = _WEIGHT_OPS[op_handle]

    def _run_unpack():
        views = op._pending_dma_views
        op._pending_dma_views = None
        if views is None:
            raise RuntimeError(
                "weight_dma_unpack_wob_views_on_aux requires pending DMA scratch views from "
                "weight_dma_gather_wob_views_dma_only"
            )
        try:
            _copy_unpack_wob_views(
                views,
                wob_vals_out,
                wob_sc_out,
                world=world,
                hidden_size=hidden_size,
                local_o_cols=local_o_cols,
                full_o_cols=full_o_cols,
                wo_b_m_tiles=wo_b_m_tiles,
                local_wo_b_k_tiles=local_wo_b_k_tiles,
                full_wo_b_k_tiles=full_wo_b_k_tiles,
                asym_last_rank=asym_last_rank,
                evict_first=op.unpack_evict_first,
                vec_unpack_views3=op.vec_unpack_views3,
            )
        finally:
            _release_gather_scratch(op)

    if not source.is_cuda or stream_handle == 0:
        _run_unpack()
        return
    main = torch.cuda.current_stream(source.device)
    aux = torch.cuda.ExternalStream(stream_handle, device=source.device)
    if handoff_ev >= 0:
        ev = _COLLECTIVE_EVENTS[handoff_ev].get()
        ev.record(main)
        aux.wait_event(ev)
    else:
        aux.wait_stream(main)
    with torch.cuda.stream(aux):
        _run_unpack()
        if done_ev >= 0:
            _COLLECTIVE_EVENTS[done_ev].get().record(aux)


@_weight_dma_unpack_wob_views_on_aux.register_fake
def _fake_weight_dma_unpack_wob_views_on_aux(
    source, wob_vals_out, wob_sc_out, channel_token, dependencies, op_handle,
    world, hidden_size, local_o_cols, full_o_cols, wo_b_m_tiles, local_wo_b_k_tiles, full_wo_b_k_tiles,
    stream_handle, handoff_ev, done_ev, asym_last_rank=False,
):
    pass


def _split_packed_pair(packed_buf: torch.Tensor, world: int, v_bytes: int, s_bytes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """View a coalesced ``[world, v_bytes + s_bytes]`` buffer as per-rank value and scale slices."""
    total = world * (v_bytes + s_bytes)
    per_rank = packed_buf.view(torch.uint8).reshape(-1)[:total].view(world, v_bytes + s_bytes)
    return per_rank[:, :v_bytes], per_rank[:, v_bytes:v_bytes + s_bytes]


def _copy_unpack_qb_packed(
    qb_packed_buf: torch.Tensor,
    qb_vals_out: torch.Tensor,
    qb_sc_out: torch.Tensor,
    *,
    world: int,
    full_q_rows: int,
    local_q_rows: int,
    q_lora_rank: int,
    full_q_m_tiles: int,
    local_q_m_tiles: int,
    q_k_tiles: int,
    asym_last_rank: bool = False,
) -> None:
    v_bytes = local_q_rows * q_lora_rank
    s_bytes = local_q_m_tiles * q_k_tiles * 512
    last_q_rows = max(0, full_q_rows - (world - 1) * local_q_rows)
    last_q_m_tiles = max(0, full_q_m_tiles - (world - 1) * local_q_m_tiles)
    last_v_bytes = (last_q_rows * q_lora_rank) if asym_last_rank else v_bytes
    last_s_bytes = (last_q_m_tiles * q_k_tiles * 512) if asym_last_rank else s_bytes
    if (
        qb_vals_out.is_cuda
        and qb_vals_out.is_contiguous()
        and qb_sc_out.is_contiguous()
        and _is_byte_aligned(qb_vals_out, 4)
        and _is_byte_aligned(qb_sc_out, 4)
        and full_q_rows % 32 == 0
        and q_lora_rank % 4 == 0
    ):
        rows_per_cta = 32
        grid = (full_q_rows // rows_per_cta + full_q_m_tiles,)
        _fused_unpack_qb_kernel[grid](
            qb_packed_buf.view(torch.uint8).reshape(-1).view(torch.int32),
            qb_vals_out.view(torch.uint8).reshape(-1).view(torch.int32),
            qb_sc_out.view(torch.uint8).reshape(-1).view(torch.int32),
            WORLD=world,
            FULL_Q_ROWS=full_q_rows,
            LOCAL_Q_ROWS=local_q_rows,
            Q_K_I32=q_lora_rank // 4,
            FULL_Q_MTILES=full_q_m_tiles,
            LOCAL_Q_MTILES=local_q_m_tiles,
            Q_KTILES=q_k_tiles,
            VALS_I32_PER_RANK=v_bytes // 4,
            LAST_VALS_I32=last_v_bytes // 4,
            RANK_STRIDE_I32=(v_bytes + s_bytes) // 4,
            ROWS_PER_CTA=rows_per_cta,
            BLOCK_I32=512,
            num_warps=4,
        )
        return
    per_rank = qb_packed_buf.view(torch.uint8).view(world, v_bytes + s_bytes)
    dst_v = qb_vals_out.view(torch.uint8)
    for r in range(world):
        is_last = asym_last_rank and (r == world - 1)
        rv_bytes = last_v_bytes if is_last else v_bytes
        rs_bytes = last_s_bytes if is_last else s_bytes
        rv_rows = last_q_rows if is_last else local_q_rows
        rt_tiles = last_q_m_tiles if is_last else local_q_m_tiles
        r0 = r * local_q_rows
        r1 = min(r0 + rv_rows, full_q_rows)
        if r1 > r0:
            v_slice = per_rank[r, :rv_bytes].view(rv_rows, q_lora_rank)
            dst_v[r0:r1].copy_(v_slice[:r1 - r0])
        t0 = r * local_q_m_tiles
        t1 = min(t0 + rt_tiles, full_q_m_tiles)
        if t1 > t0:
            s_slice = per_rank[r, rv_bytes:rv_bytes + rs_bytes].view(rt_tiles, q_k_tiles, 32, 4, 4)
            qb_sc_out[0, t0:t1].copy_(s_slice[:t1 - t0])


@torch.library.custom_op("flare::weight_dma_unpack_qb", mutates_args=("qb_vals_out", "qb_sc_out"))
def _weight_dma_unpack_qb(
    qb_packed_buf: torch.Tensor,
    qb_vals_out: torch.Tensor,
    qb_sc_out: torch.Tensor,
    world: int,
    full_q_rows: int,
    local_q_rows: int,
    q_lora_rank: int,
    full_q_m_tiles: int,
    local_q_m_tiles: int,
    q_k_tiles: int,
    stream_handle: int,
    done_ev: int,
    asym_last_rank: bool = False,
) -> None:
    """Unpack coalesced ``wq_b`` values+scales on ``aux`` before recording ``done_ev``."""
    kw = dict(
        world=world,
        full_q_rows=full_q_rows,
        local_q_rows=local_q_rows,
        q_lora_rank=q_lora_rank,
        full_q_m_tiles=full_q_m_tiles,
        local_q_m_tiles=local_q_m_tiles,
        q_k_tiles=q_k_tiles,
        asym_last_rank=asym_last_rank,
    )
    if not qb_vals_out.is_cuda or stream_handle == 0:
        _copy_unpack_qb_packed(qb_packed_buf, qb_vals_out, qb_sc_out, **kw)
        return
    aux = torch.cuda.ExternalStream(stream_handle, device=qb_vals_out.device)
    with torch.cuda.stream(aux):
        _copy_unpack_qb_packed(qb_packed_buf, qb_vals_out, qb_sc_out, **kw)
        if done_ev >= 0:
            _COLLECTIVE_EVENTS[done_ev].get().record(aux)


@_weight_dma_unpack_qb.register_fake
def _fake_weight_dma_unpack_qb(
    qb_packed_buf, qb_vals_out, qb_sc_out,
    world, full_q_rows, local_q_rows, q_lora_rank,
    full_q_m_tiles, local_q_m_tiles, q_k_tiles,
    stream_handle, done_ev, asym_last_rank=False,
):
    pass


def _copy_unpack_wo_a(
    w1_vals_bufs: list[torch.Tensor] | tuple[torch.Tensor, ...],
    w1_sc_bufs: list[torch.Tensor] | tuple[torch.Tensor, ...],
    w2_vals_bufs: list[torch.Tensor] | tuple[torch.Tensor, ...],
    w2_sc_bufs: list[torch.Tensor] | tuple[torch.Tensor, ...],
    woa_vals_out: torch.Tensor,
    woa_sc_out: torch.Tensor,
    *,
    world: int,
    o_groups: int,
    local_groups: int,
    w1_groups: int,
    w2_groups: int,
    o_lora_rank: int,
    group_width: int,
    wo_a_m_tiles: int,
    wo_a_k_tiles: int,
    w1_packed: bool = False,
    w2_packed: bool = False,
    asym_last_rank: bool = False,
    vec_unpack_views3: bool = True,
) -> None:
    w1_sc_in_w2 = (not w1_packed) and w2_packed and (len(w1_sc_bufs) == 0)
    single_w1 = len(w1_vals_bufs) == 1 and (w1_packed or w1_sc_in_w2 or len(w1_sc_bufs) == 1)
    single_w2 = (w2_groups == 0) or (len(w2_vals_bufs) == 1 and (w2_packed or len(w2_sc_bufs) == 1))
    last_groups = max(0, o_groups - (world - 1) * local_groups)
    last_w1_groups = min(last_groups, w1_groups)
    last_w2_groups = max(0, last_groups - w1_groups)
    if (
        woa_vals_out.is_cuda
        and woa_vals_out.is_contiguous()
        and woa_sc_out.is_contiguous()
        and _is_byte_aligned(woa_vals_out, 4)
        and _is_byte_aligned(woa_sc_out, 4)
        and single_w1
        and single_w2
        and o_lora_rank % 16 == 0
        and group_width % 4 == 0
    ):
        w1_v_i32 = (w1_groups * o_lora_rank * group_width) // 4
        w1_s_i32 = (w1_groups * wo_a_m_tiles * wo_a_k_tiles * 512) // 4
        w1_v_ptr = w1_vals_bufs[0].view(torch.uint8).reshape(-1).view(torch.int32)
        w1_sc_last_delta = 0
        w2_sc_last_delta = 0
        if w2_groups > 0:
            w2_v_i32 = (w2_groups * o_lora_rank * group_width) // 4
            w2_s_i32 = (w2_groups * wo_a_m_tiles * wo_a_k_tiles * 512) // 4
            w2_v_ptr = w2_vals_bufs[0].view(torch.uint8).reshape(-1).view(torch.int32)
            if w1_sc_in_w2:
                w1_s_ptr = w2_v_ptr[w2_v_i32:]
                w2_s_ptr = w2_v_ptr[w2_v_i32 + w1_s_i32:]
                w1_v_stride = w1_v_i32
                w2_v_stride = w1_s_stride = w2_s_stride = w2_v_i32 + w1_s_i32 + w2_s_i32
                if asym_last_rank:
                    last_w2_v_i32 = (last_w2_groups * o_lora_rank * group_width) // 4
                    last_w1_s_i32 = (last_w1_groups * wo_a_m_tiles * wo_a_k_tiles * 512) // 4
                    w1_sc_last_delta = last_w2_v_i32 - w2_v_i32
                    w2_sc_last_delta = (last_w2_v_i32 + last_w1_s_i32) - (w2_v_i32 + w1_s_i32)
            else:
                if w1_packed:
                    w1_s_ptr = w1_v_ptr[w1_v_i32:]
                    w1_v_stride = w1_s_stride = w1_v_i32 + w1_s_i32
                    if asym_last_rank:
                        last_w1_v_i32 = (last_w1_groups * o_lora_rank * group_width) // 4
                        w1_sc_last_delta = last_w1_v_i32 - w1_v_i32
                else:
                    w1_s_ptr = w1_sc_bufs[0].view(torch.uint8).reshape(-1).view(torch.int32)
                    w1_v_stride, w1_s_stride = w1_v_i32, w1_s_i32
                if w2_packed:
                    w2_s_ptr = w2_v_ptr[w2_v_i32:]
                    w2_v_stride = w2_s_stride = w2_v_i32 + w2_s_i32
                    if asym_last_rank:
                        last_w2_v_i32 = (last_w2_groups * o_lora_rank * group_width) // 4
                        w2_sc_last_delta = last_w2_v_i32 - w2_v_i32
                else:
                    w2_s_ptr = w2_sc_bufs[0].view(torch.uint8).reshape(-1).view(torch.int32)
                    w2_v_stride, w2_s_stride = w2_v_i32, w2_s_i32
        else:
            if w1_packed:
                w1_s_ptr = w1_v_ptr[w1_v_i32:]
                w1_v_stride = w1_s_stride = w1_v_i32 + w1_s_i32
                if asym_last_rank:
                    last_w1_v_i32 = (last_w1_groups * o_lora_rank * group_width) // 4
                    w1_sc_last_delta = last_w1_v_i32 - w1_v_i32
            else:
                w1_s_ptr = w1_sc_bufs[0].view(torch.uint8).reshape(-1).view(torch.int32)
                w1_v_stride, w1_s_stride = w1_v_i32, w1_s_i32
            w2_v_ptr, w2_s_ptr = w1_v_ptr, w1_s_ptr
            w2_v_stride, w2_s_stride = w1_v_stride, w1_s_stride
        rows_per_cta = 16
        block_i32 = 512 if vec_unpack_views3 else 256
        grid = (o_groups * (o_lora_rank // rows_per_cta) + o_groups * wo_a_m_tiles,)
        _fused_unpack_woa_kernel[grid](
            w1_v_ptr,
            w1_s_ptr,
            w2_v_ptr,
            w2_s_ptr,
            woa_vals_out.view(torch.uint8).reshape(-1).view(torch.int32),
            woa_sc_out.view(torch.uint8).reshape(-1).view(torch.int32),
            WORLD=world,
            O_GROUPS=o_groups,
            LOCAL_GROUPS=local_groups,
            W1_GROUPS=w1_groups,
            O_RANK=o_lora_rank,
            GROUP_WIDTH_I32=group_width // 4,
            M_TILES=wo_a_m_tiles,
            K_TILES=wo_a_k_tiles,
            W1_VALS_STRIDE_I32=w1_v_stride,
            W1_SC_STRIDE_I32=w1_s_stride,
            W2_VALS_STRIDE_I32=w2_v_stride,
            W2_SC_STRIDE_I32=w2_s_stride,
            W1_SC_LAST_DELTA_I32=w1_sc_last_delta,
            W2_SC_LAST_DELTA_I32=w2_sc_last_delta,
            ROWS_PER_CTA=rows_per_cta,
            BLOCK_I32=block_i32,
            num_warps=4,
        )
        return

    def _window_views(v_bufs, s_bufs, n_groups, packed):
        if n_groups == 0:
            return None, None
        if packed:
            vb = n_groups * o_lora_rank * group_width
            sb = n_groups * wo_a_m_tiles * wo_a_k_tiles * 512
            sv, ss = _split_packed_pair(v_bufs[0], world, vb, sb)
            return sv.view(world, n_groups, o_lora_rank, group_width), ss.view(world, n_groups, wo_a_m_tiles, wo_a_k_tiles, 32, 4, 4)
        if len(v_bufs) == 1:
            v = v_bufs[0].view(torch.uint8).view(world, n_groups, o_lora_rank, group_width)
        else:
            v = torch.cat([b.view(torch.uint8).view(world, -1, group_width) for b in v_bufs], dim=1).reshape(
                world, n_groups, o_lora_rank, group_width
            )
        if len(s_bufs) == 1:
            s = s_bufs[0].view(torch.uint8).view(world, n_groups, wo_a_m_tiles, wo_a_k_tiles, 32, 4, 4)
        else:
            s = torch.cat([b.view(torch.uint8).view(world, -1, wo_a_k_tiles, 32, 4, 4) for b in s_bufs], dim=1).reshape(
                world, n_groups, wo_a_m_tiles, wo_a_k_tiles, 32, 4, 4
            )
        return v, s

    dst_v_dtype = woa_vals_out.dtype
    g_v_bytes = o_lora_rank * group_width
    g_s_bytes = wo_a_m_tiles * wo_a_k_tiles * 512
    if w1_sc_in_w2:
        w1_v = w1_vals_bufs[0].view(torch.uint8).view(world, w1_groups, o_lora_rank, group_width)
        w2_vb = w2_groups * g_v_bytes
        w1_sb = w1_groups * g_s_bytes
        w2_sb = w2_groups * g_s_bytes
        per_rank = w2_vals_bufs[0].view(torch.uint8).view(world, w2_vb + w1_sb + w2_sb)
        for g in range(o_groups):
            r = g // local_groups
            lg = g - r * local_groups
            is_last = asym_last_rank and (r == world - 1)
            r_w2_vb = last_w2_groups * g_v_bytes if is_last else w2_vb
            r_w1_sb = last_w1_groups * g_s_bytes if is_last else w1_sb
            if lg < w1_groups:
                woa_vals_out[g].copy_(w1_v[r, lg].view(dst_v_dtype))
                off = r_w2_vb + lg * g_s_bytes
                woa_sc_out[g].copy_(per_rank[r, off:off + g_s_bytes].view(wo_a_m_tiles, wo_a_k_tiles, 32, 4, 4))
            else:
                lg2 = lg - w1_groups
                v_off = lg2 * g_v_bytes
                s_off = r_w2_vb + r_w1_sb + lg2 * g_s_bytes
                woa_vals_out[g].copy_(per_rank[r, v_off:v_off + g_v_bytes].view(o_lora_rank, group_width).view(dst_v_dtype))
                woa_sc_out[g].copy_(per_rank[r, s_off:s_off + g_s_bytes].view(wo_a_m_tiles, wo_a_k_tiles, 32, 4, 4))
        return
    if asym_last_rank and w2_groups == 0 and w1_packed:
        full_vb = w1_groups * g_v_bytes
        full_sb = w1_groups * g_s_bytes
        total = world * (full_vb + full_sb)
        per_rank = w1_vals_bufs[0].view(torch.uint8).reshape(-1)[:total].view(world, full_vb + full_sb)
        for g in range(o_groups):
            r = g // local_groups
            lg = g - r * local_groups
            r_vb = (last_w1_groups * g_v_bytes) if (r == world - 1) else full_vb
            v_off = lg * g_v_bytes
            s_off = r_vb + lg * g_s_bytes
            woa_vals_out[g].copy_(per_rank[r, v_off:v_off + g_v_bytes].view(o_lora_rank, group_width).view(dst_v_dtype))
            woa_sc_out[g].copy_(per_rank[r, s_off:s_off + g_s_bytes].view(wo_a_m_tiles, wo_a_k_tiles, 32, 4, 4))
        return
    w1_v, w1_s = _window_views(w1_vals_bufs, w1_sc_bufs, w1_groups, w1_packed)
    w2_v, w2_s = _window_views(w2_vals_bufs, w2_sc_bufs, w2_groups, w2_packed)
    for g in range(o_groups):
        r = g // local_groups
        lg = g - r * local_groups
        if lg < w1_groups:
            woa_vals_out[g].copy_(w1_v[r, lg].view(dst_v_dtype))
            woa_sc_out[g].copy_(w1_s[r, lg])
        else:
            woa_vals_out[g].copy_(w2_v[r, lg - w1_groups].view(dst_v_dtype))
            woa_sc_out[g].copy_(w2_s[r, lg - w1_groups])


@torch.library.custom_op("flare::weight_dma_unpack_wo_a", mutates_args=("woa_vals_out", "woa_sc_out"))
def _weight_dma_unpack_wo_a(
    w1_vals_bufs: list[torch.Tensor],
    w1_sc_bufs: list[torch.Tensor],
    w2_vals_bufs: list[torch.Tensor],
    w2_sc_bufs: list[torch.Tensor],
    woa_vals_out: torch.Tensor,
    woa_sc_out: torch.Tensor,
    world: int,
    o_groups: int,
    local_groups: int,
    w1_groups: int,
    w2_groups: int,
    o_lora_rank: int,
    group_width: int,
    wo_a_m_tiles: int,
    wo_a_k_tiles: int,
    w1_packed: bool,
    w2_packed: bool,
    stream_handle: int,
    done_ev: int,
    asym_last_rank: bool = False,
    wait_ev: int = -1,
    vec_unpack_views3: bool = True,
) -> None:
    """Unpack Window-1 + Window-2 ``wo_a`` values & scales on ``stream_handle`` (optionally waiting ``wait_ev``)."""
    kw = dict(
        world=world,
        o_groups=o_groups,
        local_groups=local_groups,
        w1_groups=w1_groups,
        w2_groups=w2_groups,
        o_lora_rank=o_lora_rank,
        group_width=group_width,
        wo_a_m_tiles=wo_a_m_tiles,
        wo_a_k_tiles=wo_a_k_tiles,
        w1_packed=w1_packed,
        w2_packed=w2_packed,
        asym_last_rank=asym_last_rank,
        vec_unpack_views3=vec_unpack_views3,
    )
    if not woa_vals_out.is_cuda or stream_handle == 0:
        _copy_unpack_wo_a(w1_vals_bufs, w1_sc_bufs, w2_vals_bufs, w2_sc_bufs, woa_vals_out, woa_sc_out, **kw)
        return
    if stream_handle in (-2, 2):
        from hyperflare_recipes.components import side_streams as _side_streams

        aux = _side_streams.side_stream(
            woa_vals_out.device, "ds41-wgather-unpack", high_priority=True
        )
    else:
        aux = torch.cuda.ExternalStream(stream_handle, device=woa_vals_out.device)
    if wait_ev >= 0:
        aux.wait_event(_COLLECTIVE_EVENTS[wait_ev].get())
    with torch.cuda.stream(aux):
        _copy_unpack_wo_a(w1_vals_bufs, w1_sc_bufs, w2_vals_bufs, w2_sc_bufs, woa_vals_out, woa_sc_out, **kw)
        if done_ev >= 0:
            _COLLECTIVE_EVENTS[done_ev].get().record(aux)


@_weight_dma_unpack_wo_a.register_fake
def _fake_weight_dma_unpack_wo_a(
    w1_vals_bufs, w1_sc_bufs, w2_vals_bufs, w2_sc_bufs, woa_vals_out, woa_sc_out,
    world, o_groups, local_groups, w1_groups, w2_groups, o_lora_rank, group_width,
    wo_a_m_tiles, wo_a_k_tiles, w1_packed, w2_packed, stream_handle, done_ev, asym_last_rank=False, wait_ev=-1,
    vec_unpack_views3=True,
):
    pass


def _copy_unpack_wob(
    wob_vals_bufs: list[torch.Tensor] | tuple[torch.Tensor, ...],
    wob_sc_bufs: list[torch.Tensor] | tuple[torch.Tensor, ...],
    wob_vals_out: torch.Tensor,
    wob_sc_out: torch.Tensor,
    *,
    world: int,
    hidden_size: int,
    local_o_cols: int,
    full_o_cols: int,
    wo_b_m_tiles: int,
    local_wo_b_k_tiles: int,
    full_wo_b_k_tiles: int,
    packed: bool = False,
    asym_last_rank: bool = False,
) -> None:
    last_o_cols = max(0, full_o_cols - (world - 1) * local_o_cols) if (packed and asym_last_rank) else local_o_cols
    last_k_tiles = (
        max(0, full_wo_b_k_tiles - (world - 1) * local_wo_b_k_tiles)
        if (packed and asym_last_rank) else local_wo_b_k_tiles
    )
    if (
        wob_vals_out.is_cuda
        and wob_vals_out.is_contiguous()
        and wob_sc_out.is_contiguous()
        and _is_byte_aligned(wob_vals_out, 4)
        and _is_byte_aligned(wob_sc_out, 4)
        and len(wob_vals_bufs) == 1
        and (packed or len(wob_sc_bufs) == 1)
        and local_o_cols % 4 == 0
        and last_o_cols % 4 == 0
        and full_o_cols % 4 == 0
    ):
        v_i32 = (hidden_size * local_o_cols) // 4
        last_v_i32 = (hidden_size * last_o_cols) // 4
        s_i32 = (wo_b_m_tiles * local_wo_b_k_tiles * 512) // 4
        src_v_ptr = wob_vals_bufs[0].view(torch.uint8).reshape(-1).view(torch.int32)
        if packed:
            src_s_ptr = src_v_ptr[v_i32:]
            rank_v_stride = rank_s_stride = v_i32 + s_i32
            sc_last_delta = (last_v_i32 - v_i32) if asym_last_rank else 0
        else:
            src_s_ptr = wob_sc_bufs[0].view(torch.uint8).reshape(-1).view(torch.int32)
            rank_v_stride, rank_s_stride = v_i32, s_i32
            sc_last_delta = 0
        grid = (hidden_size + wo_b_m_tiles,)
        _fused_unpack_wob_kernel[grid](
            src_v_ptr,
            src_s_ptr,
            wob_vals_out.view(torch.uint8).reshape(-1).view(torch.int32),
            wob_sc_out.view(torch.uint8).reshape(-1).view(torch.int32),
            WORLD=world,
            HIDDEN=hidden_size,
            LOCAL_COLS_I32=local_o_cols // 4,
            LAST_COLS_I32=last_o_cols // 4,
            FULL_COLS_I32=full_o_cols // 4,
            M_TILES=wo_b_m_tiles,
            LOCAL_KTILES=local_wo_b_k_tiles,
            LAST_KTILES=last_k_tiles,
            FULL_KTILES=full_wo_b_k_tiles,
            RANK_VALS_STRIDE_I32=rank_v_stride,
            RANK_SC_STRIDE_I32=rank_s_stride,
            SC_LAST_DELTA_I32=sc_last_delta,
            BLOCK_I32=256,
            num_warps=4,
        )
        return

    if packed and asym_last_rank:
        v_bytes = hidden_size * local_o_cols
        s_bytes = wo_b_m_tiles * local_wo_b_k_tiles * 512
        last_v_bytes = hidden_size * last_o_cols
        last_s_bytes = wo_b_m_tiles * last_k_tiles * 512
        total = world * (v_bytes + s_bytes)
        per_rank = wob_vals_bufs[0].view(torch.uint8).reshape(-1)[:total].view(world, v_bytes + s_bytes)
        dst_v = wob_vals_out.view(torch.uint8)
        for r in range(world):
            is_last = r == world - 1
            rv_bytes = last_v_bytes if is_last else v_bytes
            rs_bytes = last_s_bytes if is_last else s_bytes
            r_cols = last_o_cols if is_last else local_o_cols
            r_kt = last_k_tiles if is_last else local_wo_b_k_tiles
            c0 = r * local_o_cols
            c1 = min(c0 + r_cols, full_o_cols)
            if c1 > c0:
                dst_v[:, c0:c1].copy_(per_rank[r, :rv_bytes].view(hidden_size, r_cols)[:, :c1 - c0])
            k0 = r * local_wo_b_k_tiles
            k1 = min(k0 + r_kt, full_wo_b_k_tiles)
            if k1 > k0:
                wob_sc_out[0, :, k0:k1].copy_(
                    per_rank[r, rv_bytes:rv_bytes + rs_bytes].view(wo_b_m_tiles, r_kt, 32, 4, 4)[:, :k1 - k0]
                )
        return

    if packed:
        v_bytes = hidden_size * local_o_cols
        s_bytes = wo_b_m_tiles * local_wo_b_k_tiles * 512
        sv, ss = _split_packed_pair(wob_vals_bufs[0], world, v_bytes, s_bytes)
        wob_vals_bufs = (sv,)
        wob_sc_bufs = (ss,)

    vals_exact = full_o_cols == world * local_o_cols
    r0 = 0
    for b in wob_vals_bufs:
        src_3d = b.view(torch.float8_e4m3fn).view(world, -1, local_o_cols)
        rows_b = src_3d.shape[1]
        r1 = r0 + rows_b
        if vals_exact:
            wob_vals_out[r0:r1].view(rows_b, world, local_o_cols).permute(1, 0, 2).copy_(src_3d)
        else:
            for r in range(world):
                c0 = r * local_o_cols
                c1 = min(c0 + local_o_cols, full_o_cols)
                if c1 <= c0:
                    break
                wob_vals_out[r0:r1, c0:c1].copy_(src_3d[r, :, :c1 - c0])
        r0 = r1

    sc_exact = full_wo_b_k_tiles == world * local_wo_b_k_tiles
    t0 = 0
    for b in wob_sc_bufs:
        src_6d = b.view(torch.uint8).view(world, -1, local_wo_b_k_tiles, 32, 4, 4)
        tiles_b = src_6d.shape[1]
        t1 = t0 + tiles_b
        if sc_exact:
            wob_sc_out[0, t0:t1].view(tiles_b, world, local_wo_b_k_tiles, 32, 4, 4).permute(
                1, 0, 2, 3, 4, 5
            ).copy_(src_6d)
        else:
            for r in range(world):
                k0 = r * local_wo_b_k_tiles
                k1 = min(k0 + local_wo_b_k_tiles, full_wo_b_k_tiles)
                if k1 <= k0:
                    break
                wob_sc_out[0, t0:t1, k0:k1].copy_(src_6d[r, :, :k1 - k0])
        t0 = t1


@torch.library.custom_op("flare::weight_dma_unpack_wob", mutates_args=("wob_vals_out", "wob_sc_out"))
def _weight_dma_unpack_wob(
    wob_vals_bufs: list[torch.Tensor],
    wob_sc_bufs: list[torch.Tensor],
    wob_vals_out: torch.Tensor,
    wob_sc_out: torch.Tensor,
    world: int,
    hidden_size: int,
    local_o_cols: int,
    full_o_cols: int,
    wo_b_m_tiles: int,
    local_wo_b_k_tiles: int,
    full_wo_b_k_tiles: int,
    packed: bool,
    stream_handle: int,
    done_ev: int,
    asym_last_rank: bool = False,
) -> None:
    """Transpose-unpack ``wo_b`` values & scales on ``aux`` before recording ``done_ev``."""
    kw = dict(
        world=world,
        hidden_size=hidden_size,
        local_o_cols=local_o_cols,
        full_o_cols=full_o_cols,
        wo_b_m_tiles=wo_b_m_tiles,
        local_wo_b_k_tiles=local_wo_b_k_tiles,
        full_wo_b_k_tiles=full_wo_b_k_tiles,
        packed=packed,
        asym_last_rank=asym_last_rank,
    )
    if not wob_vals_out.is_cuda or stream_handle == 0:
        _copy_unpack_wob(wob_vals_bufs, wob_sc_bufs, wob_vals_out, wob_sc_out, **kw)
        return
    aux = torch.cuda.ExternalStream(stream_handle, device=wob_vals_out.device)
    with torch.cuda.stream(aux):
        _copy_unpack_wob(wob_vals_bufs, wob_sc_bufs, wob_vals_out, wob_sc_out, **kw)
        if done_ev >= 0:
            _COLLECTIVE_EVENTS[done_ev].get().record(aux)


@_weight_dma_unpack_wob.register_fake
def _fake_weight_dma_unpack_wob(
    wob_vals_bufs, wob_sc_bufs, wob_vals_out, wob_sc_out,
    world, hidden_size, local_o_cols, full_o_cols,
    wo_b_m_tiles, local_wo_b_k_tiles, full_wo_b_k_tiles,
    packed, stream_handle, done_ev, asym_last_rank=False,
):
    pass


def _is_mxfp8_weight(weight) -> bool:
    from b12x.gemm.blockscaled import MXFP8LinearWeight

    return isinstance(weight, MXFP8LinearWeight)


def _is_wo_mxfp8_weights(weight) -> bool:
    from b12x.gemm.wo_projection import WOProjectionMXFP8Weights

    return isinstance(weight, WOProjectionMXFP8Weights)


def _mxfp8_scale_phys(scale_mma: torch.Tensor) -> torch.Tensor:
    """Return the zero-copy contiguous physical [L, m_tiles, k_tiles, 32, 4, 4] uint8 view."""
    phys = scale_mma.permute(5, 2, 4, 0, 1, 3).view(torch.uint8)
    if not phys.is_contiguous():
        raise ValueError("MXFP8 scale_mma must use contiguous F8_128x4 swizzled storage")
    return phys


def _mxfp8_from_parts(
    values: torch.Tensor,
    scale_phys_u8: torch.Tensor,
    *,
    in_features: int,
    padded_in_features: int,
    out_features: int,
    scale_rows: torch.Tensor | None = None,
):
    """Build an MXFP8LinearWeight from runtime tensors without data_ptr() checks."""
    from b12x.quantization.mxfp8 import MXFP8Rows
    from b12x.gemm.blockscaled import MXFP8LinearWeight

    scale_mma = scale_phys_u8.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    return MXFP8LinearWeight(
        weight=MXFP8Rows(values=values, scale_rows=scale_rows, scale_mma=scale_mma),
        in_features=in_features,
        padded_in_features=padded_in_features,
        out_features=out_features,
    )


def _wo_a_values_phys(values: torch.Tensor, local_groups: int, rank: int, group_width: int) -> torch.Tensor:
    """Return the zero-copy contiguous [local_groups, rank, group_width] FP8 view of wo_a.values."""
    if values.ndim == 3:
        phys = values.permute(2, 0, 1)
    elif values.ndim == 2 and local_groups == 1:
        phys = values.unsqueeze(0)
    else:
        raise ValueError(f"unexpected wo_a.values shape {tuple(values.shape)} for {local_groups} groups")
    if tuple(phys.shape) != (local_groups, rank, group_width) or not phys.is_contiguous():
        raise ValueError(
            f"wo_a.values physical view must be contiguous {(local_groups, rank, group_width)}, "
            f"got {tuple(phys.shape)} contiguous={phys.is_contiguous()}"
        )
    return phys


def is_gatherable_ds41_attention(layers) -> bool:
    """True when every encoder layer carries MXFP8 sharded ``q_b`` and ``output`` weights."""
    if not layers:
        return False
    for layer in layers:
        attn = layer.attention if hasattr(layer, "attention") else layer
        if not isinstance(attn, dict):
            return False
        qb = attn.get("q_b")
        out = attn.get("output")
        if (
            not _is_mxfp8_weight(qb)
            or getattr(qb.weight, "scale_mma", None) is None
            or not _is_wo_mxfp8_weights(out)
            or getattr(out.wo_a, "scale_mma", None) is None
            or getattr(out.wo_b, "scale_mma", None) is None
        ):
            return False
    return True


def full_ds41_attention_template(
    sharded_attn: dict[str, object],
    config_text: dict,
    *,
    device: torch.device,
    examples=None,
) -> dict[str, object]:
    """Allocate ONE transient full-head DS41 MXFP8 attention template for preparation/tuning.

    Shared across all encoder layers (and across all prefill graphs when ``examples`` is provided)
    during ``PreparedAttention`` construction and released before graph capture via
    ``release_weight=True`` + ``examples.clear()`` so zero persistent replicated MXFP8 bytes remain.
    """
    from b12x.gemm.wo_projection import WOProjectionMXFP8Weights
    from b12x.quantization.mxfp8 import MXFP8Rows

    num_heads = int(config_text["num_attention_heads"])
    head_dim = int(config_text["head_dim"])
    q_lora_rank = int(config_text["q_lora_rank"])
    o_groups = int(config_text["o_groups"])
    o_lora_rank = int(config_text["o_lora_rank"])
    hidden_size = int(config_text["hidden_size"])

    full_q_rows = num_heads * head_dim
    group_width = full_q_rows // o_groups
    full_o_cols = o_groups * o_lora_rank

    def _zeros(role: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        if examples is not None:
            return declaration_tensor(examples, "ds41_wgather.tpl." + role, shape, dtype, device)
        return torch.zeros(shape, dtype=dtype, device=device)

    def _scales(role: str, shape: tuple[int, ...]) -> torch.Tensor:
        if examples is not None:
            t = declaration_tensor(examples, "ds41_wgather.tpl." + role, shape, torch.uint8, device)
            t.fill_(127)
            return t
        return torch.full(shape, 127, dtype=torch.uint8, device=device)

    qb_vals = _zeros("qb_vals", (full_q_rows, q_lora_rank), torch.float8_e4m3fn)
    qb_sc_phys = _scales("qb_sc", (1, full_q_rows // 128, q_lora_rank // 128, 32, 4, 4))
    q_b_full = _mxfp8_from_parts(
        qb_vals, qb_sc_phys,
        in_features=q_lora_rank, padded_in_features=q_lora_rank, out_features=full_q_rows,
        scale_rows=None,
    )

    wo_a_vals = _zeros("wo_a_vals", (o_groups, o_lora_rank, group_width), torch.float8_e4m3fn).permute(1, 2, 0)
    wo_a_sc = _scales(
        "wo_a_sc", (o_groups, o_lora_rank // 128, group_width // 128, 32, 4, 4)
    ).view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    wo_b_vals = _zeros("wo_b_vals", (hidden_size, full_o_cols), torch.float8_e4m3fn)
    wo_b_sc = _scales(
        "wo_b_sc", (1, hidden_size // 128, full_o_cols // 128, 32, 4, 4)
    ).view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    sharded_out = sharded_attn.get("output")
    output_full = WOProjectionMXFP8Weights(
        wo_a=MXFP8Rows(values=wo_a_vals, scale_rows=None, scale_mma=wo_a_sc, values_tiled=None),
        wo_b=MXFP8Rows(values=wo_b_vals, scale_rows=None, scale_mma=wo_b_sc, values_tiled=None),
        groups=o_groups,
        group_width=group_width,
        rank=o_lora_rank,
        hidden=hidden_size,
        sfb_k_replicated=getattr(sharded_out, "sfb_k_replicated", False),
    )
    return {"q_b_full": q_b_full, "output_full": output_full}


def _max_shard_bytes(runtime, world_size: int) -> int:
    if runtime is None:
        return 1 << 30
    total_cap = _row_shard_capacity_bytes(runtime)
    per_rank_total = total_cap // world_size
    shard_cap = getattr(runtime, "shard_capacity", None)
    if shard_cap is not None:
        return min(int(shard_cap), int(per_rank_total))
    return int(per_rank_total)


def _split_rows(
    total_rows: int,
    row_bytes: int,
    max_shard_bytes: int,
    *,
    align: int = 1,
) -> tuple[tuple[int, int], ...]:
    """Split ``total_rows`` into ``align``-aligned slices each fitting within ``max_shard_bytes``."""
    if total_rows <= 0 or row_bytes <= 0:
        raise ValueError("weight gather tensor must be non-empty")
    if total_rows * row_bytes <= max_shard_bytes:
        return ((0, total_rows),)
    if align > 1 and total_rows % align != 0:
        align = 1
    tile_bytes = align * row_bytes
    max_tiles = max_shard_bytes // tile_bytes
    if max_tiles < 1 and align > 1:
        align = 1
        tile_bytes = row_bytes
        max_tiles = max_shard_bytes // tile_bytes
    if max_tiles < 1:
        raise ValueError(
            f"weight gather single row ({row_bytes} B) exceeds shard capacity ({max_shard_bytes} B)"
        )
    total_tiles = total_rows // align
    n_chunks = (total_tiles + max_tiles - 1) // max_tiles
    step_tiles = min(max_tiles, (total_tiles + n_chunks - 1) // n_chunks)
    return tuple(
        (t * align, min(total_tiles, t + step_tiles) * align)
        for t in range(0, total_tiles, step_tiles)
    )


@dataclass(frozen=True)
class _DS41Geometry:
    world: int
    num_heads: int
    head_dim: int
    q_lora_rank: int
    o_groups: int
    o_lora_rank: int
    hidden_size: int
    full_q_rows: int
    full_q_m_tiles: int
    q_k_tiles: int
    group_width: int
    wo_a_m_tiles: int
    wo_a_k_tiles: int
    full_o_cols: int
    wo_b_m_tiles: int
    full_wo_b_k_tiles: int
    local_q_rows: int
    local_q_m_tiles: int
    local_groups: int
    local_o_cols: int
    local_wo_b_k_tiles: int
    sfb_k_replicated: bool


@dataclass(frozen=True)
class GatheredDS41AttentionWeights:
    """Transient full-head DS41 MXFP8 attention weights reconstructed for one encoder layer."""

    q_b: object
    output: object


@dataclass(frozen=True)
class PhasedDS41Qb:
    """Prefetched ``wq_b`` (and optional early ``wo_a`` gather) handed from layer ``L`` to ``L+1``."""

    layer_index: int
    q_b: object
    pending_wo: PendingDS41WobGather | None = None
    pending_woa: PendingDS41WoaGather | None = None


@dataclass(frozen=True)
class PendingDS41QbGather:
    """In-flight async all-gather of ``wq_b`` only (Layer 0 cold-start Phase 1)."""

    layer_index: int
    qb_vals_bufs: tuple[torch.Tensor, ...]
    qb_sc_bufs: tuple[torch.Tensor, ...]
    done_ev: StreamEventSlot
    qb_packed: bool = False
    qb_vals_out: torch.Tensor | None = None
    qb_sc_out: torch.Tensor | None = None
    pack_bufs: tuple[torch.Tensor, ...] = ()
    copy_out_qb: tuple[torch.Tensor, torch.Tensor] | None = None

    @property
    def all_buffers(self) -> list[torch.Tensor]:
        if self.qb_vals_out is not None and self.qb_sc_out is not None:
            return [self.qb_vals_out, self.qb_sc_out]
        return [*self.qb_vals_bufs, *self.qb_sc_bufs]

    @property
    def raw_buffers(self) -> list[torch.Tensor]:
        raw = list(self.pack_bufs)
        if self.qb_vals_out is not None and self.qb_sc_out is not None:
            raw.extend(self.qb_vals_bufs)
            raw.extend(self.qb_sc_bufs)
        return raw


@dataclass(frozen=True)
class PendingDS41WoaGather:
    """In-flight async all-gather of ``wo_a`` only (Layer 0 cold-start Phase 2a)."""

    layer_index: int
    woa_vals_bufs: tuple[torch.Tensor, ...]
    woa_sc_bufs: tuple[torch.Tensor, ...]
    done_ev: StreamEventSlot
    woa_packed: bool = False
    woa_vals_out: torch.Tensor | None = None
    woa_sc_out: torch.Tensor | None = None
    pack_bufs: tuple[torch.Tensor, ...] = ()

    @property
    def all_buffers(self) -> list[torch.Tensor]:
        if self.woa_vals_out is not None and self.woa_sc_out is not None:
            return [self.woa_vals_out, self.woa_sc_out]
        return [*self.woa_vals_bufs, *self.woa_sc_bufs]

    @property
    def raw_buffers(self) -> list[torch.Tensor]:
        raw = list(self.pack_bufs)
        if self.woa_vals_out is not None and self.woa_sc_out is not None:
            raw.extend(self.woa_vals_bufs)
            raw.extend(self.woa_sc_bufs)
        return raw


@dataclass(frozen=True)
class PendingDS41QbWoaGather:
    """In-flight async all-gather of ``wq_b`` + Window-1 ``wo_a`` groups."""

    layer_index: int
    qb_vals_bufs: tuple[torch.Tensor, ...]
    qb_sc_bufs: tuple[torch.Tensor, ...]
    woa_vals_bufs: tuple[torch.Tensor, ...]
    woa_sc_bufs: tuple[torch.Tensor, ...]
    done_ev: StreamEventSlot
    qb_packed: bool = False
    woa_packed: bool = False
    qb_vals_out: torch.Tensor | None = None
    qb_sc_out: torch.Tensor | None = None
    pack_bufs: tuple[torch.Tensor, ...] = ()
    copy_out_qb: tuple[torch.Tensor, torch.Tensor] | None = None

    @property
    def all_buffers(self) -> list[torch.Tensor]:
        qb_live = (
            [self.qb_vals_out, self.qb_sc_out]
            if (self.qb_vals_out is not None and self.qb_sc_out is not None)
            else [*self.qb_vals_bufs, *self.qb_sc_bufs]
        )
        return [*qb_live, *self.woa_vals_bufs, *self.woa_sc_bufs]

    @property
    def raw_buffers(self) -> list[torch.Tensor]:
        raw = list(self.pack_bufs)
        if self.qb_vals_out is not None and self.qb_sc_out is not None:
            raw.extend(self.qb_vals_bufs)
            raw.extend(self.qb_sc_bufs)
        return raw


@dataclass(frozen=True)
class PendingDS41WobGather:
    """In-flight async all-gather of Window-2 ``wo_a`` group (if rebalanced) + ``wo_b`` + async unpack."""

    layer_index: int
    wob_vals_bufs: tuple[torch.Tensor, ...]
    wob_sc_bufs: tuple[torch.Tensor, ...]
    done_ev: StreamEventSlot
    woa_vals_bufs: tuple[torch.Tensor, ...] = ()
    woa_sc_bufs: tuple[torch.Tensor, ...] = ()
    wob_vals_out: torch.Tensor | None = None
    wob_sc_out: torch.Tensor | None = None
    woa_vals_out: torch.Tensor | None = None
    woa_sc_out: torch.Tensor | None = None
    woa_packed: bool = False
    wob_packed: bool = False
    pack_bufs: tuple[torch.Tensor, ...] = ()
    extra_raw_bufs: tuple[torch.Tensor, ...] = ()
    wob_asym: bool = False
    woa_done_ev: StreamEventSlot | None = None
    woa_pack_bufs: tuple[torch.Tensor, ...] = ()
    static_wob: object | None = None
    woa_waited: bool = False
    deferred_unpack_args: tuple | None = None

    @property
    def woa_buffers(self) -> list[torch.Tensor]:
        return (
            [self.woa_vals_out, self.woa_sc_out]
            if (self.woa_vals_out is not None and self.woa_sc_out is not None)
            else [*self.woa_vals_bufs, *self.woa_sc_bufs]
        )

    @property
    def wob_buffers(self) -> list[torch.Tensor]:
        return (
            [self.wob_vals_out, self.wob_sc_out]
            if (self.wob_vals_out is not None and self.wob_sc_out is not None)
            else [*self.wob_vals_bufs, *self.wob_sc_bufs]
        )

    @property
    def all_buffers(self) -> list[torch.Tensor]:
        return [*self.woa_buffers, *self.wob_buffers]

    @property
    def raw_woa_buffers(self) -> list[torch.Tensor]:
        """Raw DMA/compact buffers consumed ONLY by ``wo_a`` unpack (freed after ``finish_wo_a_only``)."""
        raw = [*self.woa_pack_bufs]
        if self.woa_vals_out is not None and self.woa_sc_out is not None:
            raw.extend(self.woa_vals_bufs)
            raw.extend(self.woa_sc_bufs)
        return raw

    @property
    def raw_wob_only_buffers(self) -> list[torch.Tensor]:
        """Raw DMA/compact buffers consumed by ``wo_b`` unpack (freed after ``finish_wo_b_only``)."""
        raw = [*self.pack_bufs, *self.extra_raw_bufs]
        if self.wob_vals_out is not None and self.wob_sc_out is not None:
            raw.extend(self.wob_vals_bufs)
            raw.extend(self.wob_sc_bufs)
        return raw

    @property
    def raw_wob_buffers(self) -> list[torch.Tensor]:
        """Raw DMA buffers consumed by async unpack kernels (freed right after ``wait_wob``)."""
        return [*self.raw_woa_buffers, *self.raw_wob_only_buffers]


@dataclass(frozen=True)
class PendingDS41AllGather:
    """In-flight async all-gather of ``wq_b`` + ``wo_a`` + ``wo_b`` (Layer 0)."""

    layer_index: int
    qb_vals_bufs: tuple[torch.Tensor, ...]
    qb_sc_bufs: tuple[torch.Tensor, ...]
    woa_vals_bufs: tuple[torch.Tensor, ...]
    woa_sc_bufs: tuple[torch.Tensor, ...]
    wob_vals_bufs: tuple[torch.Tensor, ...]
    wob_sc_bufs: tuple[torch.Tensor, ...]
    done_ev: StreamEventSlot
    qb_packed: bool = False
    woa_packed: bool = False
    wob_packed: bool = False
    pack_bufs: tuple[torch.Tensor, ...] = ()
    static_wob: object | None = None

    @property
    def all_buffers(self) -> list[torch.Tensor]:
        return [
            *self.qb_vals_bufs, *self.qb_sc_bufs,
            *self.woa_vals_bufs, *self.woa_sc_bufs,
            *self.wob_vals_bufs, *self.wob_sc_bufs,
        ]

    @property
    def raw_buffers(self) -> list[torch.Tensor]:
        return list(self.pack_bufs)


def _extract_ds41_shard_views(attn: dict[str, object], geom: _DS41Geometry):
    """Return zero-copy 2D contiguous byte/FP8 shard views for one DS41 encoder layer."""
    qb = attn["q_b"]
    out = attn["output"]
    qb_vals = qb.weight.values
    qb_sc = _mxfp8_scale_phys(qb.weight.scale_mma).squeeze(0).view(geom.local_q_m_tiles, geom.q_k_tiles * 512)
    woa_vals = _wo_a_values_phys(
        out.wo_a.values, geom.local_groups, geom.o_lora_rank, geom.group_width
    ).view(geom.local_groups * geom.o_lora_rank, geom.group_width)
    woa_sc = _mxfp8_scale_phys(out.wo_a.scale_mma).view(
        geom.local_groups * geom.wo_a_m_tiles, geom.wo_a_k_tiles * 512
    )
    wob_vals = out.wo_b.values
    if not wob_vals.is_contiguous():
        raise ValueError("wo_b.values must be contiguous")
    wob_sc = _mxfp8_scale_phys(out.wo_b.scale_mma).squeeze(0).view(
        geom.wo_b_m_tiles, geom.local_wo_b_k_tiles * 512
    )
    return qb_vals, qb_sc, woa_vals, woa_sc, wob_vals, wob_sc


def _prepack_pair_u8(src_vals: torch.Tensor, src_sc: torch.Tensor) -> torch.Tensor:
    """Return a contiguous uint8 ``[v_bytes + s_bytes]`` buffer holding ``(src_vals, src_sc)``.

    Zero-copy when ``src_vals`` and ``src_sc`` already occupy adjacent 512B-aligned slices of the
    same backing storage (e.g. subsequent prefill capacities sharing the same ``ModelWeights``).
    """
    v_bytes = src_vals.numel() * src_vals.element_size()
    s_bytes = src_sc.numel() * src_sc.element_size()
    if v_bytes % _PACK_ROW_BYTES != 0 or s_bytes % _PACK_ROW_BYTES != 0:
        raise ValueError(
            f"pre-packed weight shards must be {_PACK_ROW_BYTES}B-aligned, got {v_bytes} B and {s_bytes} B"
        )
    if (
        src_vals.is_contiguous()
        and src_sc.is_contiguous()
        and src_vals.device == src_sc.device
        and not src_vals.is_meta
    ):
        v_off = src_vals.storage_offset() * src_vals.element_size()
        s_off = src_sc.storage_offset() * src_sc.element_size()
        if (
            src_vals.untyped_storage().data_ptr() == src_sc.untyped_storage().data_ptr()
            and s_off == v_off + v_bytes
            and v_off % _PACK_ROW_BYTES == 0
        ):
            return torch.empty(0, dtype=torch.uint8, device=src_vals.device).set_(
                src_vals.untyped_storage(), v_off, (v_bytes + s_bytes,), (1,)
            )
    packed_u8 = persistent_empty(
        (v_bytes + s_bytes,), torch.uint8, src_vals.device, alignment=_PACK_ROW_BYTES
    )
    _pack_pair_into(src_vals, src_sc, packed_u8)
    return packed_u8


def _rebind_tensor_attr(obj, attr: str, new_tensor: torch.Tensor) -> None:
    """Rebind ``obj.<attr>`` to ``new_tensor`` while preserving any LCM partition annotation."""
    old_tensor = getattr(obj, attr, None)
    if isinstance(old_tensor, torch.Tensor):
        try:
            from ignition.preparation.rebuild_manifest import annotate_partition, lookup_partition
        except ImportError:
            annotate_partition = lookup_partition = None
        if lookup_partition is not None and annotate_partition is not None:
            spec = lookup_partition(old_tensor)
            if spec is not None:
                annotate_partition(new_tensor, spec)
    object.__setattr__(obj, attr, new_tensor)


def _prepack_ds41_layer_shards(
    attn: dict[str, object],
    geom: _DS41Geometry,
    *,
    pack_qb: bool,
    pack_woa: bool,
    pack_wob: bool,
    woa_w1_vals_bytes: int = 0,
    woa_w2_all_sc_shape: tuple[int, int] | None = None,
) -> dict[str, torch.Tensor]:
    """Pre-pack static shard pairs in-place, aliasing ``MXFP8Rows`` views into the packed buffers.

    Rebinding ``MXFP8Rows.values`` and ``MXFP8Rows.scale_mma`` to zero-copy views inside each
    packed buffer lets Python drop the separate backing storages immediately (zero net VRAM growth).
    """
    qb_vals, qb_sc, woa_vals, woa_sc, wob_vals, wob_sc = _extract_ds41_shard_views(attn, geom)
    out_bufs: dict[str, torch.Tensor] = {}

    if pack_qb:
        v_bytes = qb_vals.numel() * qb_vals.element_size()
        s_bytes = qb_sc.numel() * qb_sc.element_size()
        packed_u8 = _prepack_pair_u8(qb_vals, qb_sc)
        new_vals = packed_u8[:v_bytes].view(torch.float8_e4m3fn).view(geom.local_q_rows, geom.q_lora_rank)
        new_sc = (
            packed_u8[v_bytes:]
            .view(torch.float8_e8m0fnu)
            .view(1, geom.local_q_m_tiles, geom.q_k_tiles, 32, 4, 4)
            .permute(3, 4, 1, 5, 2, 0)
        )
        qb_rows = attn["q_b"].weight
        _rebind_tensor_attr(qb_rows, "values", new_vals)
        _rebind_tensor_attr(qb_rows, "scale_mma", new_sc)
        out_bufs["qb"] = packed_u8.view(torch.bfloat16).view(
            (v_bytes + s_bytes) // _PACK_ROW_BYTES, _PACK_ROW_BF16
        )

    if pack_woa:
        v_bytes = woa_vals.numel() * woa_vals.element_size()
        s_bytes = woa_sc.numel() * woa_sc.element_size()
        packed_u8 = _prepack_pair_u8(woa_vals, woa_sc)
        woa_phys = packed_u8[:v_bytes].view(torch.float8_e4m3fn).view(
            geom.local_groups, geom.o_lora_rank, geom.group_width
        )
        new_vals = woa_phys[0] if geom.local_groups == 1 else woa_phys.permute(1, 2, 0)
        new_sc = (
            packed_u8[v_bytes:]
            .view(torch.float8_e8m0fnu)
            .view(geom.local_groups, geom.wo_a_m_tiles, geom.wo_a_k_tiles, 32, 4, 4)
            .permute(3, 4, 1, 5, 2, 0)
        )
        woa_rows = attn["output"].wo_a
        _rebind_tensor_attr(woa_rows, "values", new_vals)
        _rebind_tensor_attr(woa_rows, "scale_mma", new_sc)
        out_bufs["woa"] = packed_u8.view(torch.bfloat16).view(
            (v_bytes + s_bytes) // _PACK_ROW_BYTES, _PACK_ROW_BF16
        )
        if woa_w2_all_sc_shape is not None:
            out_bufs["woa_w2_all_sc"] = packed_u8[woa_w1_vals_bytes:].view(torch.bfloat16).view(
                woa_w2_all_sc_shape
            )

    if pack_wob:
        v_bytes = wob_vals.numel() * wob_vals.element_size()
        s_bytes = wob_sc.numel() * wob_sc.element_size()
        packed_u8 = _prepack_pair_u8(wob_vals, wob_sc)
        new_vals = packed_u8[:v_bytes].view(torch.float8_e4m3fn).view(geom.hidden_size, geom.local_o_cols)
        new_sc = (
            packed_u8[v_bytes:]
            .view(torch.float8_e8m0fnu)
            .view(1, geom.wo_b_m_tiles, geom.local_wo_b_k_tiles, 32, 4, 4)
            .permute(3, 4, 1, 5, 2, 0)
        )
        wob_rows = attn["output"].wo_b
        _rebind_tensor_attr(wob_rows, "values", new_vals)
        _rebind_tensor_attr(wob_rows, "scale_mma", new_sc)
        out_bufs["wob"] = packed_u8.view(torch.bfloat16).view(
            (v_bytes + s_bytes) // _PACK_ROW_BYTES, _PACK_ROW_BF16
        )

    return out_bufs


def _unpack_qb(
    qb_vals_bufs: tuple[torch.Tensor, ...],
    qb_sc_bufs: tuple[torch.Tensor, ...],
    geom: _DS41Geometry,
    *,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
):
    if len(qb_vals_bufs) == 1:
        qb_vals = qb_vals_bufs[0].view(torch.float8_e4m3fn)[:geom.full_q_rows]
    else:
        qb_vals = torch.cat(
            [b.view(torch.float8_e4m3fn).view(geom.world, -1, geom.q_lora_rank) for b in qb_vals_bufs],
            dim=1,
        ).reshape(geom.world * geom.local_q_rows, geom.q_lora_rank)[:geom.full_q_rows].contiguous()

    if len(qb_sc_bufs) == 1:
        qb_sc_phys = (
            qb_sc_bufs[0]
            .view(torch.uint8)
            .view(geom.world * geom.local_q_m_tiles, geom.q_k_tiles, 32, 4, 4)[:geom.full_q_m_tiles]
            .view(1, geom.full_q_m_tiles, geom.q_k_tiles, 32, 4, 4)
        )
    else:
        qb_sc_phys = (
            torch.cat(
                [b.view(torch.uint8).view(geom.world, -1, geom.q_k_tiles, 32, 4, 4) for b in qb_sc_bufs],
                dim=1,
            )
            .reshape(geom.world * geom.local_q_m_tiles, geom.q_k_tiles, 32, 4, 4)[:geom.full_q_m_tiles]
            .contiguous()
            .view(1, geom.full_q_m_tiles, geom.q_k_tiles, 32, 4, 4)
        )
    if out is not None:
        dst_vals, dst_sc = out
        if (
            tuple(dst_vals.shape) != tuple(qb_vals.shape)
            or dst_vals.dtype != qb_vals.dtype
            or dst_vals.device != qb_vals.device
        ):
            raise ValueError(
                f"_unpack_qb destination values expected shape {tuple(qb_vals.shape)}, dtype "
                f"{qb_vals.dtype}, and device {qb_vals.device}, got {tuple(dst_vals.shape)}, "
                f"{dst_vals.dtype}, and {dst_vals.device}"
            )
        if (
            tuple(dst_sc.shape) != tuple(qb_sc_phys.shape)
            or dst_sc.dtype != qb_sc_phys.dtype
            or dst_sc.device != qb_sc_phys.device
        ):
            raise ValueError(
                f"_unpack_qb destination scales expected shape {tuple(qb_sc_phys.shape)}, dtype "
                f"{qb_sc_phys.dtype}, and device {qb_sc_phys.device}, got {tuple(dst_sc.shape)}, "
                f"{dst_sc.dtype}, and {dst_sc.device}"
            )
        dst_vals.copy_(qb_vals)
        dst_sc.copy_(qb_sc_phys)
        qb_vals, qb_sc_phys = dst_vals, dst_sc
    return _mxfp8_from_parts(
        qb_vals, qb_sc_phys,
        in_features=geom.q_lora_rank,
        padded_in_features=geom.q_lora_rank,
        out_features=geom.full_q_rows,
        scale_rows=None,
    )


def _unpack_wo_a(
    woa_vals_bufs: tuple[torch.Tensor, ...],
    woa_sc_bufs: tuple[torch.Tensor, ...],
    geom: _DS41Geometry,
):
    from b12x.quantization.mxfp8 import MXFP8Rows

    if len(woa_vals_bufs) == 1:
        woa_vals = (
            woa_vals_bufs[0]
            .view(torch.float8_e4m3fn)
            .view(geom.world * geom.local_groups, geom.o_lora_rank, geom.group_width)[:geom.o_groups]
            .permute(1, 2, 0)
        )
    else:
        woa_vals = (
            torch.cat(
                [b.view(torch.float8_e4m3fn).view(geom.world, -1, geom.group_width) for b in woa_vals_bufs],
                dim=1,
            )
            .reshape(geom.world * geom.local_groups, geom.o_lora_rank, geom.group_width)[:geom.o_groups]
            .contiguous()
            .permute(1, 2, 0)
        )

    if len(woa_sc_bufs) == 1:
        woa_sc = (
            woa_sc_bufs[0]
            .view(torch.uint8)
            .view(geom.world * geom.local_groups, geom.wo_a_m_tiles, geom.wo_a_k_tiles, 32, 4, 4)[:geom.o_groups]
            .view(torch.float8_e8m0fnu)
            .permute(3, 4, 1, 5, 2, 0)
        )
    else:
        woa_sc = (
            torch.cat(
                [b.view(torch.uint8).view(geom.world, -1, geom.wo_a_k_tiles, 32, 4, 4) for b in woa_sc_bufs],
                dim=1,
            )
            .reshape(geom.world * geom.local_groups, geom.wo_a_m_tiles, geom.wo_a_k_tiles, 32, 4, 4)[:geom.o_groups]
            .contiguous()
            .view(torch.float8_e8m0fnu)
            .permute(3, 4, 1, 5, 2, 0)
        )
    return MXFP8Rows(values=woa_vals, scale_rows=None, scale_mma=woa_sc, values_tiled=None)


def _unpack_wo_b(
    wob_vals_bufs: tuple[torch.Tensor, ...],
    wob_sc_bufs: tuple[torch.Tensor, ...],
    geom: _DS41Geometry,
):
    from b12x.quantization.mxfp8 import MXFP8Rows

    if len(wob_vals_bufs) == 1:
        wob_vals = (
            wob_vals_bufs[0]
            .view(torch.float8_e4m3fn)
            .view(geom.world, geom.hidden_size, geom.local_o_cols)
            .permute(1, 0, 2)
            .reshape(geom.hidden_size, geom.world * geom.local_o_cols)[:, :geom.full_o_cols]
            .contiguous()
        )
    else:
        wob_vals = torch.cat(
            [
                b.view(torch.float8_e4m3fn)
                .view(geom.world, -1, geom.local_o_cols)
                .permute(1, 0, 2)
                .reshape(-1, geom.world * geom.local_o_cols)[:, :geom.full_o_cols]
                for b in wob_vals_bufs
            ],
            dim=0,
        ).contiguous()

    if len(wob_sc_bufs) == 1:
        wob_sc_phys = (
            wob_sc_bufs[0]
            .view(torch.uint8)
            .view(geom.world, geom.wo_b_m_tiles, geom.local_wo_b_k_tiles, 32, 4, 4)
            .permute(1, 0, 2, 3, 4, 5)
            .reshape(1, geom.wo_b_m_tiles, geom.world * geom.local_wo_b_k_tiles, 32, 4, 4)[
                :, :, :geom.full_wo_b_k_tiles
            ]
            .contiguous()
        )
    else:
        wob_sc_phys = (
            torch.cat(
                [
                    b.view(torch.uint8)
                    .view(geom.world, -1, geom.local_wo_b_k_tiles, 32, 4, 4)
                    .permute(1, 0, 2, 3, 4, 5)
                    .reshape(-1, geom.world * geom.local_wo_b_k_tiles, 32, 4, 4)[
                        :, :geom.full_wo_b_k_tiles
                    ]
                    for b in wob_sc_bufs
                ],
                dim=0,
            )
            .unsqueeze(0)
            .contiguous()
        )
    wob_sc = wob_sc_phys.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    return MXFP8Rows(values=wob_vals, scale_rows=None, scale_mma=wob_sc, values_tiled=None)


def _assemble_ds41_weights(
    qb_vals_bufs: tuple[torch.Tensor, ...],
    qb_sc_bufs: tuple[torch.Tensor, ...],
    woa_vals_bufs: tuple[torch.Tensor, ...],
    woa_sc_bufs: tuple[torch.Tensor, ...],
    wob_vals_bufs: tuple[torch.Tensor, ...],
    wob_sc_bufs: tuple[torch.Tensor, ...],
    geom: _DS41Geometry,
) -> GatheredDS41AttentionWeights:
    from b12x.gemm.wo_projection import WOProjectionMXFP8Weights

    q_b = _unpack_qb(qb_vals_bufs, qb_sc_bufs, geom)
    wo_a = _unpack_wo_a(woa_vals_bufs, woa_sc_bufs, geom)
    wo_b = _unpack_wo_b(wob_vals_bufs, wob_sc_bufs, geom)
    output = WOProjectionMXFP8Weights(
        wo_a=wo_a,
        wo_b=wo_b,
        groups=geom.o_groups,
        group_width=geom.group_width,
        rank=geom.o_lora_rank,
        hidden=geom.hidden_size,
        sfb_k_replicated=geom.sfb_k_replicated,
    )
    return GatheredDS41AttentionWeights(q_b=q_b, output=output)


def reconstruct_ds41_attention_from_rank_shards(
    rank_sharded_attns: list[dict[str, object]],
    config_text: dict,
    *,
    max_shard_bytes: int | None = None,
) -> tuple[GatheredDS41AttentionWeights, dict[str, int]]:
    """Pure tensor simulation of DS41 weight all-gather + auto-chunking across all ranks.

    Used by CPU unit tests to verify bit-exact reconstruction across arbitrary ``world_size``
    (TP2/TP3/TP4) and arbitrary ``shard_capacity`` (e.g. 4096-chunk vs 7680-chunk).
    Returns ``(reconstructed_weights, chunk_counts)``.
    """
    world = len(rank_sharded_attns)
    if world < 2:
        raise ValueError("weight reconstruction requires at least 2 ranks")
    geom = DS41AttentionWeightGatherer._build_geometry(rank_sharded_attns[0], config_text, world)
    cap = (1 << 30) if max_shard_bytes is None else int(max_shard_bytes)
    plan = DS41AttentionWeightGatherer._compute_slice_plan(geom, cap)
    rank_views = [_extract_ds41_shard_views(attn, geom) for attn in rank_sharded_attns]

    def _sim_gather(tensor_idx: int, slices: tuple[tuple[int, int], ...]) -> tuple[torch.Tensor, ...]:
        bufs = []
        for r0, r1 in slices:
            parts = [rv[tensor_idx][r0:r1].contiguous().view(torch.bfloat16) for rv in rank_views]
            bufs.append(torch.cat(parts, dim=0).contiguous())
        return tuple(bufs)

    qb_vals_bufs = _sim_gather(0, plan["qb_vals"])
    qb_sc_bufs = _sim_gather(1, plan["qb_sc"])
    woa_vals_bufs = _sim_gather(2, plan["woa_vals"])
    woa_sc_bufs = _sim_gather(3, plan["woa_sc"])
    wob_vals_bufs = _sim_gather(4, plan["wob_vals"])
    wob_sc_bufs = _sim_gather(5, plan["wob_sc"])
    weights = _assemble_ds41_weights(
        qb_vals_bufs, qb_sc_bufs, woa_vals_bufs, woa_sc_bufs, wob_vals_bufs, wob_sc_bufs, geom
    )
    chunk_counts = {k: len(v) for k, v in plan.items()}
    return weights, chunk_counts


def reconstruct_ds41_attention_asymmetric_packed(
    rank_sharded_attns: list[dict[str, object]],
    config_text: dict,
    *,
    split_woa: bool = True,
    poison_byte: int = 0xA5,
) -> tuple[GatheredDS41AttentionWeights, dict[str, tuple[int, ...]]]:
    """Simulate asymmetric packed DMA AllGather across ranks with tail poisoning.

    Compacts the last rank's live prefix, copies ONLY ``shard_bytes_per_rank[r]`` bytes per rank
    into a poisoned (``poison_byte``) output buffer, and runs ``_copy_unpack_{qb_packed,wo_a,wob}``
    with ``asym_last_rank=True`` to prove bit-exact reconstruction without touching padded tails.
    """
    from b12x.gemm.wo_projection import WOProjectionMXFP8Weights
    from b12x.quantization.mxfp8 import MXFP8Rows

    world = len(rank_sharded_attns)
    if world < 2:
        raise ValueError("asymmetric weight reconstruction requires at least 2 ranks")
    g = DS41AttentionWeightGatherer._build_geometry(rank_sharded_attns[0], config_text, world)
    rank_views = [_extract_ds41_shard_views(attn, g) for attn in rank_sharded_attns]
    last_r = world - 1
    dev = rank_views[0][0].device

    def _sim_asym_gather(
        per_rank_full: list[torch.Tensor], shard_bytes: tuple[int, ...], compact_spec: tuple | None
    ) -> torch.Tensor:
        full_bytes = per_rank_full[0].numel() * per_rank_full[0].element_size()
        out_u8 = torch.full((world, full_bytes), poison_byte, dtype=torch.uint8, device=dev)
        for r in range(world):
            src = per_rank_full[r]
            if r == last_r and compact_spec is not None:
                cbuf = torch.full((full_bytes,), poison_byte, dtype=torch.uint8, device=dev)
                src = _compact_last_rank_source(src, cbuf, compact_spec)
            src_u8 = src.contiguous().view(torch.uint8).reshape(-1)
            nbytes = shard_bytes[r]
            if nbytes > 0:
                out_u8[r, :nbytes].copy_(src_u8[:nbytes])
        return out_u8.view(torch.bfloat16)

    shard_bytes_map: dict[str, tuple[int, ...]] = {}

    # 1. wq_b
    qb_full_v = g.local_q_rows * g.q_lora_rank
    qb_full_s = g.local_q_m_tiles * g.q_k_tiles * 512
    last_q_rows = max(0, g.full_q_rows - last_r * g.local_q_rows)
    last_q_mt = max(0, g.full_q_m_tiles - last_r * g.local_q_m_tiles)
    qb_last_v = last_q_rows * g.q_lora_rank
    qb_last_s = last_q_mt * g.q_k_tiles * 512
    qb_asym = last_q_rows < g.local_q_rows
    qb_sb = (qb_full_v + qb_full_s,) * last_r + (qb_last_v + qb_last_s,)
    shard_bytes_map["qb"] = qb_sb
    qb_packed_ranks = [_prepack_pair_u8(rv[0], rv[1]) for rv in rank_views]
    qb_dst = _sim_asym_gather(
        qb_packed_ranks, qb_sb, ("pair_prefix", qb_last_v, qb_full_v, qb_last_s) if qb_asym else None
    )
    qb_vals_out = torch.empty((g.full_q_rows, g.q_lora_rank), dtype=torch.float8_e4m3fn, device=dev)
    qb_sc_out = torch.empty((1, g.full_q_m_tiles, g.q_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
    _copy_unpack_qb_packed(
        qb_dst, qb_vals_out, qb_sc_out,
        world=world, full_q_rows=g.full_q_rows, local_q_rows=g.local_q_rows,
        q_lora_rank=g.q_lora_rank, full_q_m_tiles=g.full_q_m_tiles,
        local_q_m_tiles=g.local_q_m_tiles, q_k_tiles=g.q_k_tiles,
        asym_last_rank=qb_asym,
    )
    q_b = _mxfp8_from_parts(
        qb_vals_out, qb_sc_out,
        in_features=g.q_lora_rank, padded_in_features=g.q_lora_rank, out_features=g.full_q_rows,
    )

    # 2. wo_a (split w1_vals + woa_w2_all_sc, or unified packed woa)
    last_groups = max(0, g.o_groups - last_r * g.local_groups)
    woa_asym = last_groups < g.local_groups
    g_v = g.o_lora_rank * g.group_width
    g_s = g.wo_a_m_tiles * g.wo_a_k_tiles * 512
    woa_vals_out = torch.empty((g.o_groups, g.o_lora_rank, g.group_width), dtype=torch.float8_e4m3fn, device=dev)
    woa_sc_out = torch.empty((g.o_groups, g.wo_a_m_tiles, g.wo_a_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
    woa_packed_ranks = [_prepack_pair_u8(rv[2], rv[3]) for rv in rank_views]
    if split_woa and g.local_groups >= 2:
        w2_groups = 1
        w1_groups = g.local_groups - w2_groups
        w1_v_bytes = w1_groups * g_v
        w2_v_bytes = w2_groups * g_v
        all_s_bytes = g.local_groups * g_s
        last_w2_groups = max(0, last_groups - w1_groups)
        last_w2_v = last_w2_groups * g_v
        last_all_s = last_groups * g_s
        w1_dst = _sim_asym_gather([p[:w1_v_bytes] for p in woa_packed_ranks], (w1_v_bytes,) * world, None)
        w2_sb = (w2_v_bytes + all_s_bytes,) * last_r + (last_w2_v + last_all_s,)
        shard_bytes_map["woa_w2_all_sc"] = w2_sb
        w2_dst = _sim_asym_gather(
            [p[w1_v_bytes:] for p in woa_packed_ranks],
            w2_sb,
            ("pair_prefix", last_w2_v, w2_v_bytes, last_all_s) if woa_asym else None,
        )
        _copy_unpack_wo_a(
            (w1_dst,), (), (w2_dst,), (), woa_vals_out, woa_sc_out,
            world=world, o_groups=g.o_groups, local_groups=g.local_groups,
            w1_groups=w1_groups, w2_groups=w2_groups, o_lora_rank=g.o_lora_rank,
            group_width=g.group_width, wo_a_m_tiles=g.wo_a_m_tiles, wo_a_k_tiles=g.wo_a_k_tiles,
            w1_packed=False, w2_packed=True, asym_last_rank=woa_asym,
        )
    else:
        full_v = g.local_groups * g_v
        full_s = g.local_groups * g_s
        last_v = last_groups * g_v
        last_s = last_groups * g_s
        woa_sb = (full_v + full_s,) * last_r + (last_v + last_s,)
        shard_bytes_map["woa"] = woa_sb
        woa_dst = _sim_asym_gather(
            woa_packed_ranks, woa_sb, ("pair_prefix", last_v, full_v, last_s) if woa_asym else None
        )
        _copy_unpack_wo_a(
            (woa_dst,), (), (), (), woa_vals_out, woa_sc_out,
            world=world, o_groups=g.o_groups, local_groups=g.local_groups,
            w1_groups=g.local_groups, w2_groups=0, o_lora_rank=g.o_lora_rank,
            group_width=g.group_width, wo_a_m_tiles=g.wo_a_m_tiles, wo_a_k_tiles=g.wo_a_k_tiles,
            w1_packed=True, w2_packed=False, asym_last_rank=woa_asym,
        )
    wo_a = MXFP8Rows(
        values=woa_vals_out.permute(1, 2, 0),
        scale_rows=None,
        scale_mma=woa_sc_out.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
        values_tiled=None,
    )

    # 3. wo_b
    last_o_cols = max(0, g.full_o_cols - last_r * g.local_o_cols)
    last_k_tiles = max(0, g.full_wo_b_k_tiles - last_r * g.local_wo_b_k_tiles)
    wob_asym = last_o_cols < g.local_o_cols
    wob_full_v = g.hidden_size * g.local_o_cols
    wob_full_s = g.wo_b_m_tiles * g.local_wo_b_k_tiles * 512
    wob_last_v = g.hidden_size * last_o_cols
    wob_last_s = g.wo_b_m_tiles * last_k_tiles * 512
    wob_sb = (wob_full_v + wob_full_s,) * last_r + (wob_last_v + wob_last_s,)
    shard_bytes_map["wob"] = wob_sb
    wob_packed_ranks = [_prepack_pair_u8(rv[4], rv[5]) for rv in rank_views]
    wob_dst = _sim_asym_gather(
        wob_packed_ranks,
        wob_sb,
        ("wob", g.hidden_size, g.local_o_cols, last_o_cols,
         g.wo_b_m_tiles, g.local_wo_b_k_tiles, last_k_tiles) if wob_asym else None,
    )
    wob_vals_out = torch.empty((g.hidden_size, g.full_o_cols), dtype=torch.float8_e4m3fn, device=dev)
    wob_sc_out = torch.empty((1, g.wo_b_m_tiles, g.full_wo_b_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
    _copy_unpack_wob(
        (wob_dst,), (), wob_vals_out, wob_sc_out,
        world=world, hidden_size=g.hidden_size, local_o_cols=g.local_o_cols,
        full_o_cols=g.full_o_cols, wo_b_m_tiles=g.wo_b_m_tiles,
        local_wo_b_k_tiles=g.local_wo_b_k_tiles, full_wo_b_k_tiles=g.full_wo_b_k_tiles,
        packed=True, asym_last_rank=wob_asym,
    )
    wo_b = MXFP8Rows(
        values=wob_vals_out,
        scale_rows=None,
        scale_mma=wob_sc_out.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
        values_tiled=None,
    )
    return GatheredDS41AttentionWeights(
        q_b=q_b,
        output=WOProjectionMXFP8Weights(
            wo_a=wo_a, wo_b=wo_b, groups=g.o_groups, group_width=g.group_width,
            rank=g.o_lora_rank, hidden=g.hidden_size, sfb_k_replicated=g.sfb_k_replicated,
        ),
    ), shard_bytes_map


def reconstruct_ds41_attention_scratch_views(
    rank_sharded_attns: list[dict[str, object]],
    config_text: dict,
    *,
    asym: bool = True,
    poison_byte: int = 0x5A,
) -> GatheredDS41AttentionWeights:
    """Pure tensor simulation of zero-copy DMA scratch-views unpack with disjoint rank buffers."""
    from b12x.gemm.wo_projection import WOProjectionMXFP8Weights
    from b12x.quantization.mxfp8 import MXFP8Rows

    world = len(rank_sharded_attns)
    if world < 2:
        raise ValueError("scratch-views weight reconstruction requires at least 2 ranks")
    g = DS41AttentionWeightGatherer._build_geometry(rank_sharded_attns[0], config_text, world)
    rank_views = [_extract_ds41_shard_views(attn, g) for attn in rank_sharded_attns]
    last_r = world - 1
    dev = rank_views[0][0].device

    def _sim_views(
        per_rank_full: list[torch.Tensor], shard_bytes: tuple[int, ...], compact_spec: tuple | None
    ) -> tuple[torch.Tensor, ...]:
        full_bytes = per_rank_full[0].numel() * per_rank_full[0].element_size()
        views = []
        for r in range(world):
            src = per_rank_full[r]
            if r == last_r and compact_spec is not None:
                cbuf = torch.full((full_bytes,), poison_byte, dtype=torch.uint8, device=dev)
                src = _compact_last_rank_source(src, cbuf, compact_spec)
            src_u8 = src.contiguous().view(torch.uint8).reshape(-1)
            slot = torch.full((full_bytes,), poison_byte, dtype=torch.uint8, device=dev)
            nbytes = shard_bytes[r]
            if nbytes > 0:
                slot[:nbytes].copy_(src_u8[:nbytes])
            views.append(slot.view(torch.bfloat16))
        return tuple(views)

    # 1. wq_b
    qb_full_v = g.local_q_rows * g.q_lora_rank
    qb_full_s = g.local_q_m_tiles * g.q_k_tiles * 512
    last_q_rows = max(0, g.full_q_rows - last_r * g.local_q_rows)
    last_q_mt = max(0, g.full_q_m_tiles - last_r * g.local_q_m_tiles)
    qb_last_v = last_q_rows * g.q_lora_rank
    qb_last_s = last_q_mt * g.q_k_tiles * 512
    qb_asym = asym and (last_q_rows < g.local_q_rows)
    qb_sb = ((qb_full_v + qb_full_s,) * last_r + (qb_last_v + qb_last_s,)) if qb_asym else ((qb_full_v + qb_full_s,) * world)
    qb_packed_ranks = [_prepack_pair_u8(rv[0], rv[1]) for rv in rank_views]
    qb_views = _sim_views(qb_packed_ranks, qb_sb, ("pair_prefix", qb_last_v, qb_full_v, qb_last_s) if qb_asym else None)
    qb_vals_out = torch.empty((g.full_q_rows, g.q_lora_rank), dtype=torch.float8_e4m3fn, device=dev)
    qb_sc_out = torch.empty((1, g.full_q_m_tiles, g.q_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
    _copy_unpack_qb_views(
        qb_views, qb_vals_out, qb_sc_out,
        world=world, full_q_rows=g.full_q_rows, local_q_rows=g.local_q_rows,
        q_lora_rank=g.q_lora_rank, full_q_m_tiles=g.full_q_m_tiles,
        local_q_m_tiles=g.local_q_m_tiles, q_k_tiles=g.q_k_tiles, asym_last_rank=qb_asym,
    )
    q_b = _mxfp8_from_parts(
        qb_vals_out, qb_sc_out,
        in_features=g.q_lora_rank, padded_in_features=g.q_lora_rank, out_features=g.full_q_rows,
    )

    # 2. wo_a
    g_v = g.o_lora_rank * g.group_width
    g_s = g.wo_a_m_tiles * g.wo_a_k_tiles * 512
    full_v = g.local_groups * g_v
    full_s = g.local_groups * g_s
    last_groups = max(0, g.o_groups - last_r * g.local_groups)
    last_v = last_groups * g_v
    last_s = last_groups * g_s
    woa_asym = asym and (last_groups < g.local_groups)
    woa_sb = ((full_v + full_s,) * last_r + (last_v + last_s,)) if woa_asym else ((full_v + full_s,) * world)
    woa_packed_ranks = [_prepack_pair_u8(rv[2], rv[3]) for rv in rank_views]
    woa_views = _sim_views(woa_packed_ranks, woa_sb, ("pair_prefix", last_v, full_v, last_s) if woa_asym else None)
    woa_vals_out = torch.empty((g.o_groups, g.o_lora_rank, g.group_width), dtype=torch.float8_e4m3fn, device=dev)
    woa_sc_out = torch.empty((g.o_groups, g.wo_a_m_tiles, g.wo_a_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
    _copy_unpack_woa_views(
        woa_views, woa_vals_out, woa_sc_out,
        world=world, o_groups=g.o_groups, local_groups=g.local_groups,
        o_lora_rank=g.o_lora_rank, group_width=g.group_width,
        wo_a_m_tiles=g.wo_a_m_tiles, wo_a_k_tiles=g.wo_a_k_tiles, asym_last_rank=woa_asym,
    )
    wo_a = MXFP8Rows(
        values=woa_vals_out.permute(1, 2, 0),
        scale_rows=None,
        scale_mma=woa_sc_out.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
        values_tiled=None,
    )

    # 3. wo_b
    last_o_cols = max(0, g.full_o_cols - last_r * g.local_o_cols)
    last_k_tiles = max(0, g.full_wo_b_k_tiles - last_r * g.local_wo_b_k_tiles)
    wob_asym = asym and (last_o_cols < g.local_o_cols)
    wob_full_v = g.hidden_size * g.local_o_cols
    wob_full_s = g.wo_b_m_tiles * g.local_wo_b_k_tiles * 512
    wob_last_v = g.hidden_size * last_o_cols
    wob_last_s = g.wo_b_m_tiles * last_k_tiles * 512
    wob_sb = ((wob_full_v + wob_full_s,) * last_r + (wob_last_v + wob_last_s,)) if wob_asym else ((wob_full_v + wob_full_s,) * world)
    wob_packed_ranks = [_prepack_pair_u8(rv[4], rv[5]) for rv in rank_views]
    wob_views = _sim_views(
        wob_packed_ranks, wob_sb,
        ("wob", g.hidden_size, g.local_o_cols, last_o_cols,
         g.wo_b_m_tiles, g.local_wo_b_k_tiles, last_k_tiles) if wob_asym else None,
    )
    wob_vals_out = torch.empty((g.hidden_size, g.full_o_cols), dtype=torch.float8_e4m3fn, device=dev)
    wob_sc_out = torch.empty((1, g.wo_b_m_tiles, g.full_wo_b_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
    _copy_unpack_wob_views(
        wob_views, wob_vals_out, wob_sc_out,
        world=world, hidden_size=g.hidden_size, local_o_cols=g.local_o_cols,
        full_o_cols=g.full_o_cols, wo_b_m_tiles=g.wo_b_m_tiles,
        local_wo_b_k_tiles=g.local_wo_b_k_tiles, full_wo_b_k_tiles=g.full_wo_b_k_tiles,
        asym_last_rank=wob_asym,
    )
    wo_b = MXFP8Rows(
        values=wob_vals_out,
        scale_rows=None,
        scale_mma=wob_sc_out.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
        values_tiled=None,
    )
    return GatheredDS41AttentionWeights(
        q_b=q_b,
        output=WOProjectionMXFP8Weights(
            wo_a=wo_a, wo_b=wo_b, groups=g.o_groups, group_width=g.group_width,
            rank=g.o_lora_rank, hidden=g.hidden_size, sfb_k_replicated=g.sfb_k_replicated,
        ),
    )


BOUND_CUR_LAYER = 0
BOUND_NEXT_LAYER = 1


def _rebase_static_wob(static_wob):
    if static_wob is None:
        return None
    vals = getattr(static_wob, "values", None)
    scale_mma = getattr(static_wob, "scale_mma", None)
    if not isinstance(vals, torch.Tensor) and not isinstance(scale_mma, torch.Tensor):
        return static_wob
    new_vals = rebase_view(vals) if isinstance(vals, torch.Tensor) else vals
    new_scale_mma = rebase_view(scale_mma) if isinstance(scale_mma, torch.Tensor) else scale_mma
    scale_rows = getattr(static_wob, "scale_rows", None)
    values_tiled = getattr(static_wob, "values_tiled", None)
    new_scale_rows = rebase_view(scale_rows) if isinstance(scale_rows, torch.Tensor) else scale_rows
    new_values_tiled = rebase_view(values_tiled) if isinstance(values_tiled, torch.Tensor) else values_tiled
    if (
        new_vals is vals
        and new_scale_mma is scale_mma
        and new_scale_rows is scale_rows
        and new_values_tiled is values_tiled
    ):
        return static_wob
    from b12x.quantization.mxfp8 import MXFP8Rows

    if isinstance(static_wob, MXFP8Rows):
        return MXFP8Rows(
            values=new_vals,
            scale_rows=new_scale_rows,
            scale_mma=new_scale_mma,
            values_tiled=new_values_tiled,
        )
    return static_wob


class _BoundLayerSlot:
    """Per-layer rebased views, static ``wo_b``, and ``*handle`` event slots for staged weight gather."""

    __slots__ = (
        "views",
        "prepacked",
        "static_wob",
        "ev_qb_woa_done",
        "ev_wob_done",
        "ev_all_done",
        "ev_qb_done",
        "ev_woa_done",
        "ev_woa_dma_done",
        "wob_op",
        "phased_wob_op",
        "has_precompacted_wob",
    )

    def __init__(
        self,
        *,
        views: tuple[torch.Tensor, ...],
        prepacked: dict[str, torch.Tensor],
        static_wob,
        ev_qb_woa_done: StreamEventSlot,
        ev_wob_done: StreamEventSlot,
        ev_all_done: StreamEventSlot,
        ev_qb_done: StreamEventSlot,
        ev_woa_done: StreamEventSlot,
        ev_woa_dma_done: StreamEventSlot,
        wob_op: _WeightGatherOp | None = None,
        phased_wob_op: _WeightGatherOp | None = None,
        has_precompacted_wob: bool = False,
        rebase: bool = False,
    ):
        self.views = tuple(rebase_view(t) for t in views) if rebase else tuple(views)
        self.prepacked = {k: rebase_view(v) for k, v in prepacked.items()} if rebase else dict(prepacked)
        self.static_wob = _rebase_static_wob(static_wob) if rebase else static_wob
        self.ev_qb_woa_done = ev_qb_woa_done
        self.ev_wob_done = ev_wob_done
        self.ev_all_done = ev_all_done
        self.ev_qb_done = ev_qb_done
        self.ev_woa_done = ev_woa_done
        self.ev_woa_dma_done = ev_woa_dma_done
        self.wob_op = wob_op
        self.phased_wob_op = phased_wob_op
        self.has_precompacted_wob = bool(has_precompacted_wob)

    def rebased(self) -> "_BoundLayerSlot":
        """Return a shallow copy whose tensor views are rebased to ``storage_offset=0``."""
        return _BoundLayerSlot(
            views=self.views,
            prepacked=self.prepacked,
            static_wob=self.static_wob,
            ev_qb_woa_done=self.ev_qb_woa_done,
            ev_wob_done=self.ev_wob_done,
            ev_all_done=self.ev_all_done,
            ev_qb_done=self.ev_qb_done,
            ev_woa_done=self.ev_woa_done,
            ev_woa_dma_done=self.ev_woa_dma_done,
            wob_op=self.wob_op,
            phased_wob_op=self.phased_wob_op,
            has_precompacted_wob=self.has_precompacted_wob,
            rebase=True,
        )


class DS41AttentionWeightGatherer:
    """Shape-deduplicated ZeRO-3 MXFP8 attention weight gatherer for DS41 row-sharded prefill.

    All 20 encoder layers share identical sharded tensor shapes, so only at most 6 shape-keyed
    ``PreparedGatherShards`` collective plans are declared (all reusing ``prefill_collective`` on
    ``workspace.auxiliary_stream`` with zero PeerStorage growth via automatic row chunking when
    ``shard_nbytes > shard_capacity``).

    Overlap schedule (channel-safe with all activation collectives on ``prefill_collective``):
    - Layer 0: ``start_all(0)`` at start of ``PreparedDecoder.__call__`` -> ``finish_all`` right
      after Layer 0 ``attention_hc(A)`` and strictly before ``run_shard_qkv_q`` / ``cr_kv_gather_0``.
    - Layers ``0..18`` prefetching ``L+1`` inside ``_run_row_shard_dma``:
      - Window 1 (during ``_run_ffn_gathered(A)``): chain ``start_qb_woa(L+1)`` after ``p_ffn_b``
        (+ optional ``p_eng_0``) -> ``wait_qb_woa`` before ``p_mlp_a``.
      - Window 2 (during ``_run_ffn_gathered(B)``): chain ``start_wob(L+1)`` after ``p_mlp_a``
        (+ optional ``p_eng_1``) -> ``wait_wob`` before ``p_mlp_b`` -> ``unpack_layer`` on main
        stream right after ``p_mlp_b`` starts.
    """

    is_bound_layer: bool = False
    has_next_layer: bool = False
    out_qb: tuple[torch.Tensor, torch.Tensor] | None = None
    out_woa: tuple[torch.Tensor, torch.Tensor] | None = None
    out_cur_qb: tuple[torch.Tensor, torch.Tensor] | None = None
    out_cur_woa: tuple[torch.Tensor, torch.Tensor] | None = None

    @staticmethod
    def _build_geometry(attn: dict[str, object], config_text: dict, world_size: int) -> _DS41Geometry:
        num_heads = int(config_text["num_attention_heads"])
        head_dim = int(config_text["head_dim"])
        q_lora_rank = int(config_text["q_lora_rank"])
        o_groups = int(config_text["o_groups"])
        o_lora_rank = int(config_text["o_lora_rank"])
        hidden_size = int(config_text["hidden_size"])

        full_q_rows = num_heads * head_dim
        group_width = full_q_rows // o_groups
        full_o_cols = o_groups * o_lora_rank

        qb = attn["q_b"]
        out = attn["output"]
        if not _is_mxfp8_weight(qb) or not _is_wo_mxfp8_weights(out):
            raise ValueError("DS41 weight gather requires MXFP8LinearWeight q_b and WOProjectionMXFP8Weights output")
        local_q_rows, k_q = int(qb.weight.values.shape[0]), int(qb.weight.values.shape[1])
        if k_q != q_lora_rank or local_q_rows % 128 != 0 or world_size * local_q_rows < full_q_rows:
            raise ValueError(
                f"DS41 q_b shard shape {tuple(qb.weight.values.shape)} incompatible with "
                f"full ({full_q_rows}, {q_lora_rank}) at world_size={world_size}"
            )
        local_groups = int(out.groups)
        local_o_cols = local_groups * o_lora_rank
        if (
            int(out.group_width) != group_width
            or int(out.rank) != o_lora_rank
            or int(out.hidden) != hidden_size
            or world_size * local_groups < o_groups
            or tuple(out.wo_b.values.shape) != (hidden_size, local_o_cols)
        ):
            raise ValueError(
                f"DS41 output shard geometry (groups={local_groups}, width={out.group_width}, "
                f"rank={out.rank}, hidden={out.hidden}) incompatible with world_size={world_size}"
            )
        local_q_m_tiles = local_q_rows // 128
        q_k_tiles = q_lora_rank // 128
        wo_a_m_tiles = o_lora_rank // 128
        wo_a_k_tiles = group_width // 128
        wo_b_m_tiles = hidden_size // 128
        local_wo_b_k_tiles = local_o_cols // 128
        if tuple(qb.weight.scale_mma.shape) != (32, 4, local_q_m_tiles, 4, q_k_tiles, 1):
            raise ValueError(f"unexpected q_b.scale_mma shape {tuple(qb.weight.scale_mma.shape)}")
        if tuple(out.wo_a.scale_mma.shape) != (32, 4, wo_a_m_tiles, 4, wo_a_k_tiles, local_groups):
            raise ValueError(f"unexpected wo_a.scale_mma shape {tuple(out.wo_a.scale_mma.shape)}")
        if tuple(out.wo_b.scale_mma.shape) != (32, 4, wo_b_m_tiles, 4, local_wo_b_k_tiles, 1):
            raise ValueError(f"unexpected wo_b.scale_mma shape {tuple(out.wo_b.scale_mma.shape)}")
        return _DS41Geometry(
            world=int(world_size),
            num_heads=num_heads,
            head_dim=head_dim,
            q_lora_rank=q_lora_rank,
            o_groups=o_groups,
            o_lora_rank=o_lora_rank,
            hidden_size=hidden_size,
            full_q_rows=full_q_rows,
            full_q_m_tiles=full_q_rows // 128,
            q_k_tiles=q_k_tiles,
            group_width=group_width,
            wo_a_m_tiles=wo_a_m_tiles,
            wo_a_k_tiles=wo_a_k_tiles,
            full_o_cols=full_o_cols,
            wo_b_m_tiles=wo_b_m_tiles,
            full_wo_b_k_tiles=full_o_cols // 128,
            local_q_rows=local_q_rows,
            local_q_m_tiles=local_q_m_tiles,
            local_groups=local_groups,
            local_o_cols=local_o_cols,
            local_wo_b_k_tiles=local_wo_b_k_tiles,
            sfb_k_replicated=bool(getattr(out, "sfb_k_replicated", False)),
        )

    @staticmethod
    def _compute_slice_plan(geom: _DS41Geometry, max_shard_bytes: int) -> dict[str, tuple[tuple[int, int], ...]]:
        return {
            "qb_vals": _split_rows(geom.local_q_rows, geom.q_lora_rank, max_shard_bytes, align=128),
            "qb_sc": _split_rows(geom.local_q_m_tiles, geom.q_k_tiles * 512, max_shard_bytes, align=1),
            "woa_vals": _split_rows(
                geom.local_groups * geom.o_lora_rank, geom.group_width, max_shard_bytes, align=128
            ),
            "woa_sc": _split_rows(
                geom.local_groups * geom.wo_a_m_tiles, geom.wo_a_k_tiles * 512, max_shard_bytes, align=1
            ),
            "wob_vals": _split_rows(geom.hidden_size, geom.local_o_cols, max_shard_bytes, align=128),
            "wob_sc": _split_rows(geom.wo_b_m_tiles, geom.local_wo_b_k_tiles * 512, max_shard_bytes, align=1),
        }

    def __init__(
        self,
        layer_weights: list[dict[str, object]],
        config_text: dict,
        *,
        world_size: int,
        runtime,
        coordinator,
        session,
        name: str,
        workspace: ScratchArena | None = None,
        device: torch.device,
        examples=None,
        replicated_wob: dict[int, object] | None = None,
        policy=None,
    ):
        if world_size < 2:
            raise ValueError(f"DS41 attention weight gather requires world_size >= 2, got {world_size}")
        if not layer_weights:
            raise ValueError("DS41 attention weight gather requires at least one encoder layer")
        self.policy = WeightGatherPolicy.from_policy(policy)
        self.world = int(world_size)
        self.runtime = runtime
        self.device = device
        self.replicated_wob: dict[int, object] = dict(replicated_wob) if replicated_wob else {}
        self.all_wob_replicated: bool = bool(
            self.replicated_wob and all(i in self.replicated_wob for i in range(len(layer_weights)))
        )
        self.geom = self._build_geometry(layer_weights[0], config_text, self.world)
        self.max_shard_bytes = _max_shard_bytes(runtime, self.world)
        self.slice_plan = self._compute_slice_plan(self.geom, self.max_shard_bytes)
        self.is_roce = runtime is not None and _roce(runtime)
        self.prepack_enabled = self.policy.weight_prepack
        aux = (
            None
            if self.is_roce
            else (
                workspace.auxiliary_stream
                if isinstance(workspace, ScratchArena) and workspace.overlap and torch.device(device).type == "cuda"
                else None
            )
        )
        self.stream_handle = aux.cuda_stream if aux is not None else 0
        self.use_aux_stream = aux is not None
        if self.use_aux_stream:
            from hyperflare_recipes.components import side_streams as _side_streams

            # Pre-allocate the side stream before graph capture, and pass a non-negative
            # sentinel (2, never a real 64-bit CUstream address) into TorchDynamo so
            # process-local CUstream pointers never enter AOT compiled guards and satisfy
            # Dynamo's unbacked_sources 0 <= handle invariant (#760).
            _side_streams.side_stream(
                torch.device(device), "ds41-wgather-unpack", high_priority=True
            )
            self._unpack_stream_handle = 2
        else:
            self._unpack_stream_handle = 0

        # Rebalance 1 of local_groups `wo_a` groups from Window 1 to Window 2 when local_groups >= 2
        # (e.g., TP3 local_groups=3 -> 2 groups in Window 1 + 1 group in Window 2) so Window 1 stays
        # hidden behind FFN A even with faster MoE kernels.
        self.woa_w2_groups = 1 if self.geom.local_groups >= 2 else 0
        self.woa_w1_groups = self.geom.local_groups - self.woa_w2_groups
        w1_vals_rows = self.woa_w1_groups * self.geom.o_lora_rank
        w2_vals_rows = self.woa_w2_groups * self.geom.o_lora_rank
        w1_sc_rows = self.woa_w1_groups * self.geom.wo_a_m_tiles
        w2_sc_rows = self.woa_w2_groups * self.geom.wo_a_m_tiles
        self.window_slice_plan: dict[str, tuple[tuple[int, int], ...]] = (
            {k: v for k, v in self.slice_plan.items() if k not in ("wob_vals", "wob_sc")}
            if self.all_wob_replicated
            else dict(self.slice_plan)
        )
        if self.woa_w2_groups > 0:
            self.window_slice_plan["woa_vals_w1"] = _split_rows(
                w1_vals_rows, self.geom.group_width, self.max_shard_bytes, align=128
            )
            self.window_slice_plan["woa_vals_w2"] = tuple(
                (r0 + w1_vals_rows, r1 + w1_vals_rows)
                for r0, r1 in _split_rows(w2_vals_rows, self.geom.group_width, self.max_shard_bytes, align=128)
            )
            self.window_slice_plan["woa_sc_w1"] = _split_rows(
                w1_sc_rows, self.geom.wo_a_k_tiles * 512, self.max_shard_bytes, align=1
            )
            self.window_slice_plan["woa_sc_w2"] = tuple(
                (r0 + w1_sc_rows, r1 + w1_sc_rows)
                for r0, r1 in _split_rows(w2_sc_rows, self.geom.wo_a_k_tiles * 512, self.max_shard_bytes, align=1)
            )

        # Coalesce tiny scale gathers with value gathers whenever vals + scales <= max_shard_bytes
        # (reduces 8 -> 4 DMA calls/layer on TP3 PREFILL=7680/9216, and 3 when woa_w2_groups == 0).
        g = self.geom
        packed_candidates = {
            "qb": (0, 0, g.local_q_rows, g.local_q_rows * g.q_lora_rank,
                   1, 0, g.local_q_m_tiles, g.local_q_m_tiles * g.q_k_tiles * 512),
            "woa": (2, 0, g.local_groups * g.o_lora_rank, g.local_groups * g.o_lora_rank * g.group_width,
                    3, 0, g.local_groups * g.wo_a_m_tiles, g.local_groups * g.wo_a_m_tiles * g.wo_a_k_tiles * 512),
        }
        if not self.all_wob_replicated:
            packed_candidates["wob"] = (
                4, 0, g.hidden_size, g.hidden_size * g.local_o_cols,
                5, 0, g.wo_b_m_tiles, g.wo_b_m_tiles * g.local_wo_b_k_tiles * 512,
            )
        if self.woa_w2_groups > 0:
            packed_candidates["woa_w1"] = (
                2, 0, w1_vals_rows, w1_vals_rows * g.group_width,
                3, 0, w1_sc_rows, w1_sc_rows * g.wo_a_k_tiles * 512,
            )
            packed_candidates["woa_w2"] = (
                2, w1_vals_rows, w1_vals_rows + w2_vals_rows, w2_vals_rows * g.group_width,
                3, w1_sc_rows, w1_sc_rows + w2_sc_rows, w2_sc_rows * g.wo_a_k_tiles * 512,
            )
        packed_specs: dict[str, tuple[int, int, int, int, int, int, tuple[int, int]]] = {}
        for pkey, (v_idx, v_r0, v_r1, v_bytes, s_idx, s_r0, s_r1, s_bytes) in packed_candidates.items():
            total_bytes = v_bytes + s_bytes
            if (
                v_bytes > 0
                and s_bytes > 0
                and v_bytes % _PACK_ROW_BYTES == 0
                and s_bytes % _PACK_ROW_BYTES == 0
                and total_bytes <= self.max_shard_bytes
            ):
                packed_specs[pkey] = (
                    v_idx, v_r0, v_r1, s_idx, s_r0, s_r1,
                    (total_bytes // _PACK_ROW_BYTES, _PACK_ROW_BF16),
                )

        # When pre-packing static shards in-place (zero extra VRAM), wo_a is laid out contiguously as
        # [w1_vals | w2_vals | w1_sc | w2_sc]. Window 1 sends w1_vals directly (zero pack), and Window 2
        # sends [w2_vals | w1_sc | w2_sc] as one contiguous slice so all 4 gathers/layer skip runtime pack.
        self._prepack_woa_split = False
        woa_w2_all_sc_shape: tuple[int, int] | None = None
        w1_v_bytes = w1_vals_rows * g.group_width
        if self.prepack_enabled and self.woa_w2_groups > 0:
            w2_v_bytes = w2_vals_rows * g.group_width
            all_s_bytes = g.local_groups * g.wo_a_m_tiles * g.wo_a_k_tiles * 512
            if (
                w2_v_bytes > 0
                and all_s_bytes > 0
                and w1_v_bytes % _PACK_ROW_BYTES == 0
                and w2_v_bytes % _PACK_ROW_BYTES == 0
                and all_s_bytes % _PACK_ROW_BYTES == 0
                and w2_v_bytes + all_s_bytes <= self.max_shard_bytes
                and len(self.window_slice_plan["woa_vals_w1"]) == 1
            ):
                self._prepack_woa_split = True
                woa_w2_all_sc_shape = ((w2_v_bytes + all_s_bytes) // _PACK_ROW_BYTES, _PACK_ROW_BF16)
                packed_specs["woa_w2_all_sc"] = (
                    2, w1_vals_rows, w1_vals_rows + w2_vals_rows,
                    3, 0, g.local_groups * g.wo_a_m_tiles,
                    woa_w2_all_sc_shape,
                )

        if self.prepack_enabled:
            pack_qb = "qb" in packed_specs
            pack_woa = ("woa" in packed_specs) or self._prepack_woa_split
            pack_wob = "wob" in packed_specs
            self._prepacked_layer_bufs: tuple[dict[str, torch.Tensor], ...] = tuple(
                _prepack_ds41_layer_shards(
                    attn,
                    self.geom,
                    pack_qb=pack_qb,
                    pack_woa=pack_woa,
                    pack_wob=(pack_wob and i not in self.replicated_wob),
                    woa_w1_vals_bytes=w1_v_bytes,
                    woa_w2_all_sc_shape=woa_w2_all_sc_shape,
                )
                for i, attn in enumerate(layer_weights)
            )
            for layer_bufs in self._prepacked_layer_bufs:
                for buf in layer_bufs.values():
                    record_numeric_tensor(buf)
        else:
            self._prepacked_layer_bufs = tuple({} for _ in layer_weights)

        self.layer_views = tuple(_extract_ds41_shard_views(attn, self.geom) for attn in layer_weights)
        for views in self.layer_views:
            for tensor in views:
                record_numeric_tensor(tensor)

        # Compute exact transient dummy pool size needed for DMA plan declarations (released at finalization).
        src_shapes: list[tuple[int, int]] = []
        row_widths_bf16 = {
            "qb_vals": self.geom.q_lora_rank // 2,
            "qb_sc": self.geom.q_k_tiles * 256,
            "woa_vals": self.geom.group_width // 2,
            "woa_sc": self.geom.wo_a_k_tiles * 256,
            "woa_vals_w1": self.geom.group_width // 2,
            "woa_vals_w2": self.geom.group_width // 2,
            "woa_sc_w1": self.geom.wo_a_k_tiles * 256,
            "woa_sc_w2": self.geom.wo_a_k_tiles * 256,
            "wob_vals": self.geom.local_o_cols // 2,
            "wob_sc": self.geom.local_wo_b_k_tiles * 256,
        }
        max_pool_bf16 = 0
        for key, slices in self.window_slice_plan.items():
            cols = row_widths_bf16[key]
            for r0, r1 in slices:
                sh = (r1 - r0, cols)
                src_shapes.append(sh)
                src_n = sh[0] * sh[1]
                src_aligned = (src_n + 7) & ~7
                max_pool_bf16 = max(max_pool_bf16, src_aligned + src_n * self.world)
        for spec in packed_specs.values():
            sh = spec[6]
            src_shapes.append(sh)
            src_n = sh[0] * sh[1]
            src_aligned = (src_n + 7) & ~7
            max_pool_bf16 = max(max_pool_bf16, src_aligned + src_n * self.world)

        if runtime is None or self.is_roce:
            self._dummy_pool: torch.Tensor | None = None
        elif examples is not None:
            self._dummy_pool = declaration_tensor(
                examples, "ds41_wgather.dummy_pool", (max_pool_bf16,), torch.bfloat16, device
            )
        else:
            self._dummy_pool = torch.zeros(max_pool_bf16, dtype=torch.bfloat16, device=device)
        self._roce_gather: PreparedGatherShards | None = None
        if self.is_roce:
            src_tiny = torch.zeros((1, 8), dtype=torch.bfloat16, device=device)
            dst_tiny = torch.zeros((self.world, 8), dtype=torch.bfloat16, device=device)
            self._roce_gather = PreparedGatherShards(
                src_tiny, dst_tiny, runtime=runtime, coordinator=coordinator,
                session=session, name=f"{name}.ds41_wgather.roce",
            )

        self._ops: dict[tuple, _WeightGatherOp] = {}
        self._gathers_by_shape: dict[tuple[int, int], PreparedGatherShards] = {}
        self._gathers: list[PreparedGatherShards] = (
            [self._roce_gather] if self._roce_gather is not None else []
        )

        self.capabilities = _resolve_runtime_capabilities(runtime, is_roce=self.is_roce)
        caps = self.capabilities
        if self.policy.direct_dst_wg and not caps.direct_dst_targets:
            raise RuntimeError(
                "WeightGatherPolicy.direct_dst_wg=True requires a non-RoCE runtime providing all_gather_to_dst_targets"
            )
        if runtime is not None and not self.is_roce and self.world >= 2:
            if self.policy.asym_wg_dma and not caps.asym_all_gather:
                raise RuntimeError(
                    "WeightGatherPolicy.asym_wg_dma=True requires a DMA runtime supporting shard_bytes_per_rank "
                    "(set asym_wg_dma=False for non-DMA runtimes)"
                )
            if self.policy.wg_scratch_views and not caps.scratch_views:
                raise RuntimeError(
                    "WeightGatherPolicy.wg_scratch_views=True requires a runtime supporting "
                    "all_gather_to_scratch/release_all_gather_scratch (set wg_scratch_views=False for non-DMA runtimes)"
                )
            if self.policy.wg_segmented_dma and self.policy.asym_wg_dma and not caps.segmented_all_gather:
                raise RuntimeError(
                    "WeightGatherPolicy.wg_segmented_dma=True requires a runtime supporting segmented DMA all-gather "
                    "(set wg_segmented_dma=False for non-DMA runtimes)"
                )
            if self.policy.wg_decouple_wob and not caps.all_gather_to_dst:
                raise RuntimeError(
                    "WeightGatherPolicy.wg_decouple_wob=True requires a runtime providing all_gather_to_dst "
                    "(set wg_decouple_wob=False for non-DMA runtimes)"
                )

        # Asymmetric DMA AllGather for last-rank zero-padded attention weights
        # (TP3: Rank 2 sends 16h wq_b, 0.25 MiB woa_w2_all_sc, 2048-col wo_b; ~600 MB/chunk saved).
        self.asym_enabled = bool(
            self.policy.asym_wg_dma
            and not self.is_roce
            and self.world >= 2
            and caps.asym_all_gather
        )
        # Zero-copy DMA scratch views unpack directly from rank-indexed scratch slots,
        # eliminating intermediate CopyLaunches and 41.6/46.4 MiB raw pool0 staging buffers.
        self.scratch_views_enabled = bool(
            self.policy.wg_scratch_views
            and not self.is_roce
            and self.world >= 2
            and caps.scratch_views
        )
        self._asym_specs: dict[str, tuple[tuple[int, ...], tuple]] = {}
        if self.asym_enabled:
            last_r = self.world - 1
            last_q_rows = max(0, g.full_q_rows - last_r * g.local_q_rows)
            last_q_m_tiles = max(0, g.full_q_m_tiles - last_r * g.local_q_m_tiles)
            if "qb" in packed_specs and last_q_rows < g.local_q_rows:
                full_v = g.local_q_rows * g.q_lora_rank
                full_s = g.local_q_m_tiles * g.q_k_tiles * 512
                last_v = last_q_rows * g.q_lora_rank
                last_s = last_q_m_tiles * g.q_k_tiles * 512
                if (last_v + last_s) % 16 == 0 and (last_v + last_s) < (full_v + full_s):
                    self._asym_specs["qb"] = (
                        (full_v + full_s,) * last_r + (last_v + last_s,),
                        ("pair_prefix", last_v, full_v, last_s),
                    )
            last_groups = max(0, g.o_groups - last_r * g.local_groups)
            if last_groups < g.local_groups:
                g_v_bytes = g.o_lora_rank * g.group_width
                g_s_bytes = g.wo_a_m_tiles * g.wo_a_k_tiles * 512
                if "woa" in packed_specs:
                    full_v = g.local_groups * g_v_bytes
                    full_s = g.local_groups * g_s_bytes
                    last_v = last_groups * g_v_bytes
                    last_s = last_groups * g_s_bytes
                    if (last_v + last_s) % 16 == 0 and (last_v + last_s) < (full_v + full_s):
                        self._asym_specs["woa"] = (
                            (full_v + full_s,) * last_r + (last_v + last_s,),
                            ("pair_prefix", last_v, full_v, last_s),
                        )
                if "woa_w2_all_sc" in packed_specs:
                    last_w2_groups = max(0, last_groups - self.woa_w1_groups)
                    full_v = self.woa_w2_groups * g_v_bytes
                    full_s = g.local_groups * g_s_bytes
                    last_v = last_w2_groups * g_v_bytes
                    last_s = last_groups * g_s_bytes
                    if (last_v + last_s) % 16 == 0 and (last_v + last_s) < (full_v + full_s):
                        self._asym_specs["woa_w2_all_sc"] = (
                            (full_v + full_s,) * last_r + (last_v + last_s,),
                            ("pair_prefix", last_v, full_v, last_s),
                        )
            last_o_cols = max(0, g.full_o_cols - last_r * g.local_o_cols)
            last_k_tiles = max(0, g.full_wo_b_k_tiles - last_r * g.local_wo_b_k_tiles)
            if "wob" in packed_specs and last_o_cols < g.local_o_cols and last_o_cols % 4 == 0:
                full_v = g.hidden_size * g.local_o_cols
                full_s = g.wo_b_m_tiles * g.local_wo_b_k_tiles * 512
                last_v = g.hidden_size * last_o_cols
                last_s = g.wo_b_m_tiles * last_k_tiles * 512
                if (last_v + last_s) % 16 == 0 and (last_v + last_s) < (full_v + full_s):
                    self._asym_specs["wob"] = (
                        (full_v + full_s,) * last_r + (last_v + last_s,),
                        ("wob", g.hidden_size, g.local_o_cols, last_o_cols,
                         g.wo_b_m_tiles, g.local_wo_b_k_tiles, last_k_tiles),
                    )

        self._asym_packed_keys: set[str] = set(self._asym_specs)
        is_last_rank = getattr(runtime, "rank", -1) == (self.world - 1)
        # When runtime supports segmented PCIe DMA AllGather, pair_prefix keys
        # (`qb`, `woa`, `woa_w2_all_sc`) transmit `(vals[:last_v], sc[:last_s])` directly with
        # 0 B compact_buf and 0 `_pack_pair_u32_kernel` launches.
        self.segmented_dma_enabled = bool(
            self.asym_enabled
            and self.policy.wg_segmented_dma
            and caps.segmented_all_gather
        )
        # Precompute decouple_wob & direct-dst capabilities in __init__
        # (never inspect .runtime or policy toggles inside traced forward / start_wo).
        self.wg_decouple_wob = bool(self.policy.wg_decouple_wob)
        self._wob_double_buf_static = bool(
            self.policy.wob_double_buf
            and self.use_aux_stream
            and self._unpack_stream_handle != 0
        )
        self._woa_views3_static = bool(
            self._wob_double_buf_static
            and self.policy.wg_woa_views3
            and not self.wg_decouple_wob
        )
        self._use_all_gather_to_dst = bool(
            self.wg_decouple_wob and caps.all_gather_to_dst
        )
        self._direct_dst_wg_enabled = bool(self.policy.direct_dst_wg and caps.direct_dst_targets)
        self._unpack_evict_first = bool(self.policy.unpack_evict_first)
        self._asym_segmented_keys: set[str] = {
            pkey
            for pkey, (_, cspec) in self._asym_specs.items()
            if self.segmented_dma_enabled and cspec[0] == "pair_prefix"
        }
        self._asym_compact_bytes: dict[str, int] = {
            pkey: (
                0
                if pkey in self._asym_segmented_keys
                else packed_specs[pkey][6][0] * packed_specs[pkey][6][1] * 2
            )
            for pkey in self._asym_packed_keys
        }

        for sh in src_shapes:
            self._get_or_create_op(sh, runtime=runtime, coordinator=coordinator, session=session, name=name)

        # Build per-tensor ordered tuples of (r0, r1, op) so forward code always reads op.handle directly.
        self._tensor_ops: dict[str, tuple[tuple[int, int, _WeightGatherOp], ...]] = {
            key: tuple((r0, r1, self._ops[(r1 - r0, row_widths_bf16[key])]) for r0, r1 in slices)
            for key, slices in self.window_slice_plan.items()
        }
        n_layers = len(layer_weights)
        req_precompact_layers, wob_hiprio_compact = _precompact_wob_config(
            self.policy.precompact_wob_mode, n_layers
        )
        can_precompact_wob = bool(
            "wob" in self._asym_specs
            and "wob" in packed_specs
            and self.prepack_enabled
            and not self.is_roce
            and caps.segmented_all_gather
        )
        if req_precompact_layers and not can_precompact_wob:
            raise RuntimeError(
                f"WeightGatherPolicy.precompact_wob_mode={self.policy.precompact_wob_mode!r} requires "
                "non-RoCE prepacked asymmetric wo_b with segmented DMA all-gather support"
            )
        self._precompact_wob_layers: frozenset[int] = (
            frozenset(
                i
                for i in req_precompact_layers
                if i not in self.replicated_wob and "wob" in self._prepacked_layer_bufs[i]
            )
            if can_precompact_wob
            else frozenset()
        )
        self._wob_hiprio_compact = bool(wob_hiprio_compact and "wob" in self._asym_specs)

        self._packed_ops: dict[str, tuple[int, int, int, int, int, int, _WeightGatherOp]] = {}
        for pkey, (v_idx, v_r0, v_r1, s_idx, s_r0, s_r1, sh) in packed_specs.items():
            if pkey in self._asym_specs:
                shard_bytes, compact_spec = self._asym_specs[pkey]
                op = self._get_or_create_op(
                    sh,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name,
                    asym_tag=pkey,
                    shard_bytes_per_rank=shard_bytes,
                    compact_spec=compact_spec if is_last_rank else None,
                    use_segmented_dma=pkey in self._asym_segmented_keys,
                    use_all_gather_to_dst=bool(pkey == "woa" and self._use_all_gather_to_dst),
                    hiprio_compact=bool(pkey == "wob" and self._wob_hiprio_compact),
                )
            elif pkey == "woa" and self._use_all_gather_to_dst:
                op = self._get_or_create_op(
                    sh,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name,
                    asym_tag="woa_dst",
                    use_all_gather_to_dst=True,
                )
            else:
                op = self._ops[sh]
            self._packed_ops[pkey] = (v_idx, v_r0, v_r1, s_idx, s_r0, s_r1, op)
        # Zero-SM direct-dst ``wo_a`` gather (all_gather_to_dst) allows
        # launching ``wo_a`` ahead of ``cr_mlp_0`` during saturated MoE_W4A8 without SM stalls.
        self.supports_zero_sm_wo_a = bool(
            self._use_all_gather_to_dst
            and "woa" in self._packed_ops
            and self.prepack_enabled
        )
        # In phased `start_wo`, use asymmetric `wob` compaction when `policy.asym_wob_phased` is enabled.
        self._phased_wob_asym = bool("wob" in self._asym_packed_keys and self.policy.asym_wob_phased)
        if "wob" in packed_specs:
            self._phased_wob_op = (
                self._packed_ops["wob"][6]
                if self._phased_wob_asym
                else self._ops[packed_specs["wob"][6]]
            )
        else:
            self._phased_wob_op = None

        # Statically pre-compact frozen Rank-(W-1) ``wo_b`` weight/scale buffers ONCE
        # across graphs for selected layers (cached on ``wo_b`` owner; 0 B extra pool0).
        self._precompacted_wob_ops: dict[int, _WeightGatherOp] = {}
        if self._precompact_wob_layers:
            wob_sh = packed_specs["wob"][6]
            wob_shard_bytes, wob_compact_spec = self._asym_specs["wob"]
            for i in sorted(self._precompact_wob_layers):
                precomp_src: torch.Tensor | None = None
                if is_last_rank:
                    wob_owner = layer_weights[i]["output"].wo_b
                    src_wob = self._prepacked_layer_bufs[i]["wob"]
                    cached = getattr(wob_owner, "_precompacted_wob", None)
                    if (
                        isinstance(cached, torch.Tensor)
                        and cached.device == src_wob.device
                        and cached.dtype == torch.uint8
                        and getattr(wob_owner, "_precompacted_wob_spec", None) == wob_compact_spec
                    ):
                        precomp_src = cached
                    else:
                        precomp_src = _precompact_wob_last_rank(src_wob, wob_compact_spec)
                        object.__setattr__(wob_owner, "_precompacted_wob", precomp_src)
                        object.__setattr__(wob_owner, "_precompacted_wob_spec", wob_compact_spec)
                    record_numeric_tensor(precomp_src)
                self._precompacted_wob_ops[i] = self._get_or_create_op(
                    wob_sh,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name,
                    asym_tag=f"wob_precompact_l{i}",
                    shard_bytes_per_rank=wob_shard_bytes,
                    compact_spec=None,
                    precompacted_src=precomp_src,
                )

        self._ev_handoff = StreamEventSlot()
        self._ev_qb_woa_done = tuple(StreamEventSlot() for _ in range(n_layers))
        self._ev_wob_done = tuple(StreamEventSlot() for _ in range(n_layers))
        self._ev_all_done = tuple(StreamEventSlot() for _ in range(n_layers))
        self._ev_qb_done = tuple(StreamEventSlot() for _ in range(n_layers))
        self._ev_woa_done = tuple(StreamEventSlot() for _ in range(n_layers))
        self._ev_woa_dma_done = tuple(StreamEventSlot() for _ in range(n_layers))
        self._layer_slots: tuple[_BoundLayerSlot, ...] = tuple(
            _BoundLayerSlot(
                views=self.layer_views[i],
                prepacked=self._prepacked_layer_bufs[i],
                static_wob=self.replicated_wob.get(i),
                ev_qb_woa_done=self._ev_qb_woa_done[i],
                ev_wob_done=self._ev_wob_done[i],
                ev_all_done=self._ev_all_done[i],
                ev_qb_done=self._ev_qb_done[i],
                ev_woa_done=self._ev_woa_done[i],
                ev_woa_dma_done=self._ev_woa_dma_done[i],
                wob_op=self._precompacted_wob_ops.get(i),
                phased_wob_op=(
                    self._precompacted_wob_ops.get(i) if self._phased_wob_asym else None
                ),
                has_precompacted_wob=(i in self._precompacted_wob_ops),
            )
            for i in range(n_layers)
        )

        if session is not None:
            register_finalizer(session, self._release_dummy_pool)
            if self.stream_handle and isinstance(workspace, ScratchArena):
                register_finalizer(session, self._validate_zero_scratch)

    def _release_dummy_pool(self):
        self._dummy_pool = None

    def _validate_zero_scratch(self):
        for g in self._gathers:
            if not g.single and g.plan.memory_requirements().scratch_nbytes:
                raise ValueError("async DS41 attention weight gather requires zero-scratch collective plans")

    def register_parallel(self, workspace: ScratchArena, plans, *, reserve_sms: int | None = None):
        if (
            (not self.stream_handle and torch.device(self.device).type == "cuda")
            or not isinstance(workspace, ScratchArena)
            or not workspace.overlap
        ):
            return
        required_sms = (_roce_reserve_sms(self.runtime) if self.is_roce else 2) if reserve_sms is None else reserve_sms
        if isinstance(required_sms, bool) or not isinstance(required_sms, int) or required_sms < 0:
            raise ValueError(f"reserve_sms must be a non-negative integer, got {required_sms!r}")
        for g in self._gathers:
            if not g.single:
                for p in plans:
                    workspace.register_parallel(g.plan, p, reserve_sms=required_sms)

    def functional(self, *, session):
        for g in self._gathers:
            g.functional(session=session)
        return self

    def _get_or_create_op(
        self,
        src_shape: tuple[int, int],
        *,
        runtime,
        coordinator,
        session,
        name: str,
        asym_tag: str | None = None,
        shard_bytes_per_rank: tuple[int, ...] | None = None,
        compact_spec: tuple | None = None,
        use_segmented_dma: bool = False,
        use_all_gather_to_dst: bool = False,
        precompacted_src: torch.Tensor | None = None,
        hiprio_compact: bool = False,
    ) -> _WeightGatherOp:
        op_key = src_shape if asym_tag is None else (src_shape, asym_tag)
        if op_key in self._ops:
            return self._ops[op_key]
        dst_shape = (src_shape[0] * self.world, src_shape[1])
        if self._roce_gather is not None:
            op = _WeightGatherOp(self._roce_gather, src_shape, dst_shape)
            self._ops[op_key] = op
            return op
        gather = self._gathers_by_shape.get(src_shape)
        if gather is None:
            src_n = src_shape[0] * src_shape[1]
            dst_n = dst_shape[0] * dst_shape[1]
            src_aligned = (src_n + 7) & ~7
            if self._dummy_pool is not None and src_aligned + dst_n <= self._dummy_pool.numel():
                src_ex = self._dummy_pool[:src_n].view(src_shape)
                dst_ex = self._dummy_pool[src_aligned:src_aligned + dst_n].view(dst_shape)
            else:
                src_ex = torch.zeros(src_shape, dtype=torch.bfloat16, device=self.device)
                dst_ex = torch.zeros(dst_shape, dtype=torch.bfloat16, device=self.device)
            idx = len(self._gathers_by_shape)
            gather = PreparedGatherShards(
                src_ex, dst_ex, runtime=runtime, coordinator=coordinator,
                session=session, name=f"{name}.ds41_wgather.{idx}",
            )
            self._gathers_by_shape[src_shape] = gather
            self._gathers.append(gather)
        op = _WeightGatherOp(
            gather,
            src_shape,
            dst_shape,
            shard_bytes_per_rank=shard_bytes_per_rank,
            compact_spec=compact_spec,
            use_segmented_dma=use_segmented_dma,
            use_all_gather_to_dst=use_all_gather_to_dst,
            precompacted_src=precompacted_src,
            hiprio_compact=hiprio_compact,
            direct_dst_wg=self._direct_dst_wg_enabled,
            unpack_evict_first=self._unpack_evict_first,
            vec_unpack_views3=self.policy.vec_unpack_views3,
        )
        self._ops[op_key] = op
        return op

    def _layer_slot(self, layer_index: int) -> _BoundLayerSlot:
        return self._layer_slots[layer_index]

    def _bound_out_qb(self, layer_index: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        del layer_index
        return None

    def _bound_out_woa(self, layer_index: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        del layer_index
        return None

    def allocate_qb_buffers(
        self, device: torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Allocate unpacked ``(qb_vals, qb_sc)`` destination tensors matching ``self.geom``."""
        g = self.geom
        dev = self.device if device is None else device
        return (
            torch.empty((g.full_q_rows, g.q_lora_rank), dtype=torch.float8_e4m3fn, device=dev),
            torch.empty((1, g.full_q_m_tiles, g.q_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev),
        )

    def allocate_woa_buffers(
        self, device: torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Allocate unpacked ``(woa_vals, woa_sc)`` destination tensors matching ``self.geom``."""
        g = self.geom
        dev = self.device if device is None else device
        return (
            torch.empty((g.o_groups, g.o_lora_rank, g.group_width), dtype=torch.float8_e4m3fn, device=dev),
            torch.empty((g.o_groups, g.wo_a_m_tiles, g.wo_a_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev),
        )

    def bind_layer(
        self,
        cur_layer: int,
        next_layer: int | None = None,
        *,
        out_qb: tuple[torch.Tensor, torch.Tensor] | None = None,
        out_woa: tuple[torch.Tensor, torch.Tensor] | None = None,
        out_cur_qb: tuple[torch.Tensor, torch.Tensor] | None = None,
        out_cur_woa: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> "_BoundLayerWeightGather":
        """Return a stage-shareable facade binding ``(cur_layer, next_layer)`` with rebased views and ``*handle`` events."""
        return _BoundLayerWeightGather(
            self,
            cur_layer=cur_layer,
            next_layer=next_layer,
            out_qb=out_qb,
            out_woa=out_woa,
            out_cur_qb=out_cur_qb,
            out_cur_woa=out_cur_woa,
        )

    def _wob_op_for_layer(self, layer_index: int, *, phased: bool = False) -> _WeightGatherOp:
        """Return the ``wob`` gather op for ``layer_index``."""
        slot = self._layer_slot(layer_index)
        if phased:
            return slot.phased_wob_op if slot.phased_wob_op is not None else self._phased_wob_op
        return slot.wob_op if slot.wob_op is not None else self._packed_ops["wob"][6]

    def _wob_compact_bytes(self, layer_index: int, wob_asym: bool) -> int:
        """Return forward-local compact buffer bytes for ``wo_b`` (0 when statically pre-compacted)."""
        if not wob_asym or self._layer_slot(layer_index).has_precompacted_wob:
            return 0
        return self._asym_compact_bytes.get("wob", 0)

    def _prepacked_src(self, layer_index: int, pkey: str, *, asym: bool = True) -> torch.Tensor | None:
        """Return the prepacked slice for ``(layer_index, pkey)``."""
        del asym
        return self._layer_slot(layer_index).prepacked.get(pkey)

    def _can_direct_gather_qb(
        self,
        out_qb: tuple[torch.Tensor, torch.Tensor],
        *,
        device: torch.device | None = None,
    ) -> bool:
        """Return True when uncoalesced ``q_b`` slices map byte-for-byte into ``out_qb``."""
        g = self.geom
        v_ops = self._tensor_ops.get("qb_vals", ())
        s_ops = self._tensor_ops.get("qb_sc", ())
        if (
            len(v_ops) != 1
            or len(s_ops) != 1
            or v_ops[0][0] != 0
            or v_ops[0][1] != g.local_q_rows
            or s_ops[0][0] != 0
            or s_ops[0][1] != g.local_q_m_tiles
            or g.world * g.local_q_rows != g.full_q_rows
            or g.world * g.local_q_m_tiles != g.full_q_m_tiles
        ):
            return False
        v_dst, s_dst = out_qb
        v_op = v_ops[0][2]
        s_op = s_ops[0][2]
        dev = self.device if device is None else device
        return (
            v_dst is not s_dst
            and v_dst.is_contiguous()
            and s_dst.is_contiguous()
            and _is_byte_aligned(v_dst, 2)
            and _is_byte_aligned(s_dst, 2)
            and v_dst.device == dev
            and s_dst.device == dev
            and v_dst.dtype == torch.float8_e4m3fn
            and s_dst.dtype == torch.uint8
            and tuple(v_dst.shape) == (g.full_q_rows, g.q_lora_rank)
            and tuple(s_dst.shape) == (1, g.full_q_m_tiles, g.q_k_tiles, 32, 4, 4)
            and v_dst.numel() * v_dst.element_size() == math.prod(v_op.dst_shape) * 2
            and s_dst.numel() * s_dst.element_size() == math.prod(s_op.dst_shape) * 2
        )

    def _can_direct_gather_woa(
        self,
        out_woa: tuple[torch.Tensor, torch.Tensor],
        *,
        device: torch.device | None = None,
    ) -> bool:
        """Return True when uncoalesced ``wo_a`` slices map byte-for-byte into ``out_woa``."""
        g = self.geom
        v_ops = self._tensor_ops.get("woa_vals", ())
        s_ops = self._tensor_ops.get("woa_sc", ())
        if (
            len(v_ops) != 1
            or len(s_ops) != 1
            or v_ops[0][0] != 0
            or v_ops[0][1] != g.local_groups * g.o_lora_rank
            or s_ops[0][0] != 0
            or s_ops[0][1] != g.local_groups * g.wo_a_m_tiles
            or g.world * g.local_groups != g.o_groups
        ):
            return False
        v_dst, s_dst = out_woa
        v_op = v_ops[0][2]
        s_op = s_ops[0][2]
        dev = self.device if device is None else device
        return (
            v_dst is not s_dst
            and v_dst.is_contiguous()
            and s_dst.is_contiguous()
            and _is_byte_aligned(v_dst, 2)
            and _is_byte_aligned(s_dst, 2)
            and v_dst.device == dev
            and s_dst.device == dev
            and v_dst.dtype == torch.float8_e4m3fn
            and s_dst.dtype == torch.uint8
            and tuple(v_dst.shape) == (g.o_groups, g.o_lora_rank, g.group_width)
            and tuple(s_dst.shape) == (g.o_groups, g.wo_a_m_tiles, g.wo_a_k_tiles, 32, 4, 4)
            and v_dst.numel() * v_dst.element_size() == math.prod(v_op.dst_shape) * 2
            and s_dst.numel() * s_dst.element_size() == math.prod(s_op.dst_shape) * 2
        )

    def _launch_group(
        self,
        layer_index: int,
        keys_and_indices: tuple[tuple[str, int], ...],
        dependencies: list[torch.Tensor],
        *,
        channel_token: torch.Tensor,
        done_ev: StreamEventSlot | None,
        packed_pairs: tuple[tuple[str, str, str], ...] = (),
        dst_overrides: dict[str, tuple[torch.Tensor, ...]] | None = None,
    ) -> tuple[dict[str, tuple[torch.Tensor, ...]], set[str], tuple[torch.Tensor, ...]]:
        """Allocate all destination/pack buffers first, then enqueue every slice or packed pair on ``aux``.

        ``packed_pairs`` lists ``(pair_key, vals_key, sc_key)`` triples eligible for coalescing;
        when ``pair_key in self._packed_ops``, both keys merge into one DMA gather stored under
        ``allocated[vals_key] = (dst_buf,)`` and ``allocated[sc_key] = ()`` with ``pair_key`` in
        the returned ``used_packed`` set.
        """
        views = self._layer_slot(layer_index).views
        used_packed: set[str] = set()
        pair_by_vkey: dict[str, tuple[str, str]] = {}
        skip_skeys: set[str] = set()
        for pkey, vkey, skey in packed_pairs:
            if pkey in self._packed_ops:
                used_packed.add(pkey)
                pair_by_vkey[vkey] = (pkey, skey)
                skip_skeys.add(skey)
        if dst_overrides:
            for okey in dst_overrides:
                if okey in pair_by_vkey or okey in skip_skeys:
                    raise ValueError(
                        f"dst_overrides[{okey!r}] is incompatible with coalesced pair gather"
                    )

        # Allocate all destination and pack buffers before the first main->aux handoff event so no
        # main-stream op can run between allocation and the handoff event.
        allocated: dict[str, tuple[torch.Tensor, ...]] = {}
        pack_bufs: list[torch.Tensor] = []
        launches: list[tuple] = []
        for key, view_idx in keys_and_indices:
            if key in skip_skeys:
                continue
            if key in pair_by_vkey:
                pkey, skey = pair_by_vkey[key]
                v_idx, v_r0, v_r1, s_idx, s_r0, s_r1, op = self._packed_ops[pkey]
                if pkey == "wob":
                    op = self._wob_op_for_layer(layer_index, phased=False)
                prepacked = self._prepacked_src(layer_index, pkey, asym=(pkey in self._asym_packed_keys))
                compact_bytes = (
                    self._wob_compact_bytes(layer_index, pkey in self._asym_packed_keys)
                    if pkey == "wob"
                    else self._asym_compact_bytes.get(pkey, 0)
                )
                if prepacked is not None:
                    dst_buf = torch.empty(op.dst_shape, dtype=torch.bfloat16, device=prepacked.device)
                    allocated[key] = (dst_buf,)
                    allocated[skey] = ()
                    if compact_bytes > 0:
                        compact_buf = torch.empty((compact_bytes,), dtype=torch.uint8, device=prepacked.device)
                        pack_bufs.append(compact_buf)
                        launches.append(("slice_compact", prepacked, compact_buf, dst_buf, op))
                    else:
                        launches.append(("slice", prepacked, dst_buf, op))
                    continue
                src_v = views[v_idx][v_r0:v_r1]
                src_s = views[s_idx][s_r0:s_r1]
                pack_buf = torch.empty(op.src_shape, dtype=torch.bfloat16, device=src_v.device)
                dst_buf = torch.empty(op.dst_shape, dtype=torch.bfloat16, device=src_v.device)
                pack_bufs.append(pack_buf)
                allocated[key] = (dst_buf,)
                allocated[skey] = ()
                if compact_bytes > 0:
                    compact_buf = torch.empty((compact_bytes,), dtype=torch.uint8, device=src_v.device)
                    pack_bufs.append(compact_buf)
                    launches.append(("packed_compact", src_v, src_s, pack_buf, compact_buf, dst_buf, op))
                else:
                    launches.append(("packed", src_v, src_s, pack_buf, dst_buf, op))
                continue
            src_full = views[view_idx]
            overrides = None if dst_overrides is None else dst_overrides.get(key)
            ops = self._tensor_ops[key]
            if overrides is not None and len(overrides) != len(ops):
                raise ValueError(
                    f"dst_overrides[{key!r}] length {len(overrides)} != slice count {len(ops)}"
                )
            bufs = []
            for slice_idx, (r0, r1, op) in enumerate(ops):
                buf = (
                    overrides[slice_idx]
                    if overrides is not None
                    else torch.empty(op.dst_shape, dtype=torch.bfloat16, device=src_full.device)
                )
                bufs.append(buf)
                launches.append(("slice", src_full[r0:r1], buf, op))
            allocated[key] = tuple(bufs)

        last_idx = len(launches) - 1
        handoff_handle = self._ev_handoff.handle if self.use_aux_stream else -1
        prev_dst: torch.Tensor | None = None
        for idx, item in enumerate(launches):
            slice_deps = dependencies if idx == 0 else [prev_dst]
            h_ev = handoff_handle if idx == 0 else -1
            d_ev = done_ev.handle if (done_ev is not None and self.use_aux_stream and idx == last_idx) else -1
            if item[0] == "packed_compact":
                _, src_v, src_s, pack_buf, compact_buf, dst_buf, op = item
                _weight_dma_gather_packed(
                    src_v,
                    src_s,
                    pack_buf,
                    compact_buf,
                    dst_buf,
                    channel_token,
                    slice_deps,
                    op.handle,
                    self.stream_handle,
                    h_ev,
                    d_ev,
                )
                prev_dst = dst_buf
            elif item[0] == "packed":
                _, src_v, src_s, pack_buf, dst_buf, op = item
                _weight_dma_gather_packed(
                    src_v,
                    src_s,
                    pack_buf,
                    None,
                    dst_buf,
                    channel_token,
                    slice_deps,
                    op.handle,
                    self.stream_handle,
                    h_ev,
                    d_ev,
                )
                prev_dst = dst_buf
            elif item[0] == "slice_compact":
                _, src_slice, compact_buf, dst_buf, op = item
                _weight_dma_gather_slice(
                    src_slice,
                    compact_buf,
                    dst_buf,
                    channel_token,
                    slice_deps,
                    op.handle,
                    self.stream_handle,
                    h_ev,
                    d_ev,
                )
                prev_dst = dst_buf
            else:
                _, src_slice, dst_buf, op = item
                _weight_dma_gather_slice(
                    src_slice,
                    None,
                    dst_buf,
                    channel_token,
                    slice_deps,
                    op.handle,
                    self.stream_handle,
                    h_ev,
                    d_ev,
                )
                prev_dst = dst_buf
        return allocated, used_packed, tuple(pack_bufs)

    def start_qb(
        self,
        layer_index: int,
        dependencies: list[torch.Tensor],
        *,
        channel_token: torch.Tensor,
        out_qb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> PendingDS41QbGather:
        """Layer 0 cold-start Phase 1 (and phased L1..L19 Window 1): launch only ``wq_b`` on ``aux``."""
        slot = self._layer_slot(layer_index)
        done_ev = slot.ev_qb_done
        g = self.geom
        dev = slot.views[0].device
        qb_coalesced = "qb" in self._packed_ops
        eff_out_qb = self._bound_out_qb(layer_index) if out_qb is None else out_qb
        if qb_coalesced:
            if eff_out_qb is not None:
                qb_vals_out, qb_sc_out = eff_out_qb
            else:
                qb_vals_out = torch.empty((g.full_q_rows, g.q_lora_rank), dtype=torch.float8_e4m3fn, device=dev)
                qb_sc_out = torch.empty((1, g.full_q_m_tiles, g.q_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
        else:
            qb_vals_out = qb_sc_out = None
        qb_asym = "qb" in self._asym_packed_keys
        qb_pre = slot.prepacked.get("qb") if qb_coalesced else None
        if self.scratch_views_enabled and qb_coalesced and qb_pre is not None:
            _, _, _, _, _, _, qb_op = self._packed_ops["qb"]
            qb_compact_bytes = self._asym_compact_bytes.get("qb", 0)
            handoff_handle = self._ev_handoff.handle if self.use_aux_stream else -1
            done_handle = done_ev.handle if self.use_aux_stream else -1
            pack_bufs: tuple[torch.Tensor, ...] = ()
            compact_buf: torch.Tensor | None = None
            if qb_compact_bytes > 0:
                compact_buf = torch.empty((qb_compact_bytes,), dtype=torch.uint8, device=dev)
                pack_bufs = (compact_buf,)
            _weight_dma_gather_unpack_qb_views(
                qb_pre, compact_buf, qb_vals_out, qb_sc_out, channel_token, dependencies,
                qb_op.handle, g.world, g.full_q_rows, g.local_q_rows, g.q_lora_rank,
                g.full_q_m_tiles, g.local_q_m_tiles, g.q_k_tiles,
                self.stream_handle, handoff_handle, done_handle,
                True if compact_buf is not None else qb_asym,
            )
            return PendingDS41QbGather(
                layer_index=layer_index,
                qb_vals_bufs=(),
                qb_sc_bufs=(),
                done_ev=done_ev,
                qb_packed=True,
                qb_vals_out=qb_vals_out,
                qb_sc_out=qb_sc_out,
                pack_bufs=pack_bufs,
            )
        direct_out_qb = bool(
            not qb_coalesced and eff_out_qb is not None and self._can_direct_gather_qb(eff_out_qb, device=dev)
        )
        dst_overrides = (
            {"qb_vals": (eff_out_qb[0],), "qb_sc": (eff_out_qb[1],)}
            if direct_out_qb
            else None
        )
        allocated, used_packed, pack_bufs = self._launch_group(
            layer_index,
            (("qb_vals", 0), ("qb_sc", 1)),
            dependencies,
            channel_token=channel_token,
            done_ev=None if qb_coalesced else done_ev,
            packed_pairs=(("qb", "qb_vals", "qb_sc"),),
            dst_overrides=dst_overrides,
        )
        if qb_coalesced:
            _weight_dma_unpack_qb(
                allocated["qb_vals"][0],
                qb_vals_out,
                qb_sc_out,
                g.world,
                g.full_q_rows,
                g.local_q_rows,
                g.q_lora_rank,
                g.full_q_m_tiles,
                g.local_q_m_tiles,
                g.q_k_tiles,
                self.stream_handle,
                done_ev.handle if self.use_aux_stream else -1,
                "qb" in self._asym_packed_keys,
            )
        if direct_out_qb:
            return PendingDS41QbGather(
                layer_index=layer_index,
                qb_vals_bufs=(),
                qb_sc_bufs=(),
                done_ev=done_ev,
                qb_packed=False,
                qb_vals_out=eff_out_qb[0],
                qb_sc_out=eff_out_qb[1],
                pack_bufs=pack_bufs,
            )
        return PendingDS41QbGather(
            layer_index=layer_index,
            qb_vals_bufs=allocated["qb_vals"],
            qb_sc_bufs=allocated["qb_sc"],
            done_ev=done_ev,
            qb_packed="qb" in used_packed,
            qb_vals_out=qb_vals_out,
            qb_sc_out=qb_sc_out,
            pack_bufs=pack_bufs,
            copy_out_qb=None if qb_coalesced else eff_out_qb,
        )

    def finish_qb(
        self,
        pending: PendingDS41QbGather,
        dependencies: list[torch.Tensor],
    ):
        """Join Layer 0 ``wq_b`` gather on ``main`` and unpack ``wq_b``."""
        if self.use_aux_stream:
            wait_deps = [*dependencies, *pending.raw_buffers]
            _weight_event_wait(pending.all_buffers, wait_deps, pending.done_ev.handle)
        elif dependencies:
            _weight_order_after(pending.all_buffers, dependencies)
        if pending.qb_vals_out is not None and pending.qb_sc_out is not None:
            return _mxfp8_from_parts(
                pending.qb_vals_out,
                pending.qb_sc_out,
                in_features=self.geom.q_lora_rank,
                padded_in_features=self.geom.q_lora_rank,
                out_features=self.geom.full_q_rows,
                scale_rows=None,
            )
        return _unpack_qb(pending.qb_vals_bufs, pending.qb_sc_bufs, self.geom, out=pending.copy_out_qb)

    def start_wo_a(
        self,
        layer_index: int,
        dependencies: list[torch.Tensor],
        *,
        channel_token: torch.Tensor,
        zero_sm_dst: bool = False,
        out_woa: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> PendingDS41WoaGather:
        """Launch ``wo_a`` on ``aux`` (L0 cold-start Phase 2a, or FFN-B early ``wo_a``).

        When ``zero_sm_dst=True`` and the runtime supports ``all_gather_to_dst``,
        uses Copy-Engine-only ``all_gather_to_dst`` (0 SMs) into a forward-local raw buffer so
        saturated 376-CTA ``MoE_W4A8`` never starves ``wo_a`` unpack; caller unpacks on free
        main SMs via :meth:`unpack_waited_wo_a` after :meth:`wait_wo_a`.
        """
        slot = self._layer_slot(layer_index)
        done_ev = slot.ev_woa_done
        g = self.geom
        dev = slot.views[2].device
        woa_asym = "woa" in self._asym_packed_keys
        woa_pre = slot.prepacked.get("woa") if "woa" in self._packed_ops else None
        eff_out_woa = self._bound_out_woa(layer_index) if out_woa is None else out_woa
        if zero_sm_dst and self.supports_zero_sm_wo_a and "woa" in self._packed_ops and woa_pre is not None:
            _, _, _, _, _, _, woa_op = self._packed_ops["woa"]
            woa_raw = torch.empty(woa_op.dst_shape, dtype=torch.bfloat16, device=dev)
            woa_compact_bytes = self._asym_compact_bytes.get("woa", 0)
            handoff_handle = self._ev_handoff.handle if self.use_aux_stream else -1
            done_handle = done_ev.handle if self.use_aux_stream else -1
            pack_bufs: tuple[torch.Tensor, ...] = ()
            compact_buf: torch.Tensor | None = None
            if woa_compact_bytes > 0:
                compact_buf = torch.empty((woa_compact_bytes,), dtype=torch.uint8, device=dev)
                pack_bufs = (compact_buf,)
            _weight_dma_gather_slice(
                woa_pre, compact_buf, woa_raw, channel_token, dependencies,
                woa_op.handle, self.stream_handle, handoff_handle, done_handle,
            )
            return PendingDS41WoaGather(
                layer_index=layer_index,
                woa_vals_bufs=(woa_raw,),
                woa_sc_bufs=(),
                done_ev=done_ev,
                woa_packed=True,
                woa_vals_out=None,
                woa_sc_out=None,
                pack_bufs=pack_bufs,
            )
        if self.scratch_views_enabled and "woa" in self._packed_ops and woa_pre is not None:
            _, _, _, _, _, _, woa_op = self._packed_ops["woa"]
            if eff_out_woa is not None:
                woa_vals_out, woa_sc_out = eff_out_woa
            else:
                woa_vals_out = torch.empty((g.o_groups, g.o_lora_rank, g.group_width), dtype=torch.float8_e4m3fn, device=dev)
                woa_sc_out = torch.empty((g.o_groups, g.wo_a_m_tiles, g.wo_a_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
            woa_compact_bytes = self._asym_compact_bytes.get("woa", 0)
            handoff_handle = self._ev_handoff.handle if self.use_aux_stream else -1
            done_handle = done_ev.handle if self.use_aux_stream else -1
            pack_bufs: tuple[torch.Tensor, ...] = ()
            compact_buf: torch.Tensor | None = None
            if woa_compact_bytes > 0:
                compact_buf = torch.empty((woa_compact_bytes,), dtype=torch.uint8, device=dev)
                pack_bufs = (compact_buf,)
            _weight_dma_gather_unpack_woa_views(
                woa_pre, compact_buf, woa_vals_out, woa_sc_out, channel_token, dependencies,
                woa_op.handle, g.world, g.o_groups, g.local_groups, g.o_lora_rank,
                g.group_width, g.wo_a_m_tiles, g.wo_a_k_tiles,
                self.stream_handle, handoff_handle, done_handle,
                True if compact_buf is not None else woa_asym,
            )
            return PendingDS41WoaGather(
                layer_index=layer_index,
                woa_vals_bufs=(),
                woa_sc_bufs=(),
                done_ev=done_ev,
                woa_packed=True,
                woa_vals_out=woa_vals_out,
                woa_sc_out=woa_sc_out,
                pack_bufs=pack_bufs,
            )
        woa_coalesced = "woa" in self._packed_ops
        direct_out_woa = bool(
            not woa_coalesced and eff_out_woa is not None and self._can_direct_gather_woa(eff_out_woa, device=dev)
        )
        dst_overrides = (
            {"woa_vals": (eff_out_woa[0],), "woa_sc": (eff_out_woa[1],)}
            if direct_out_woa
            else None
        )
        unpack_into_out_woa = bool(eff_out_woa is not None and not direct_out_woa)
        if unpack_into_out_woa:
            woa_vals_out, woa_sc_out = eff_out_woa
            expected_v_shape = (g.o_groups, g.o_lora_rank, g.group_width)
            expected_s_shape = (g.o_groups, g.wo_a_m_tiles, g.wo_a_k_tiles, 32, 4, 4)
            if (
                tuple(woa_vals_out.shape) != expected_v_shape
                or woa_vals_out.dtype != torch.float8_e4m3fn
                or woa_vals_out.device != dev
            ):
                raise ValueError(
                    f"start_wo_a out_woa values expected shape {expected_v_shape}, dtype "
                    f"{torch.float8_e4m3fn}, and device {dev}, got {tuple(woa_vals_out.shape)}, "
                    f"{woa_vals_out.dtype}, and {woa_vals_out.device}"
                )
            if (
                tuple(woa_sc_out.shape) != expected_s_shape
                or woa_sc_out.dtype != torch.uint8
                or woa_sc_out.device != dev
            ):
                raise ValueError(
                    f"start_wo_a out_woa scales expected shape {expected_s_shape}, dtype "
                    f"{torch.uint8}, and device {dev}, got {tuple(woa_sc_out.shape)}, "
                    f"{woa_sc_out.dtype}, and {woa_sc_out.device}"
                )
        allocated, used_packed, pack_bufs = self._launch_group(
            layer_index,
            (("woa_vals", 2), ("woa_sc", 3)),
            dependencies,
            channel_token=channel_token,
            done_ev=None if unpack_into_out_woa else done_ev,
            packed_pairs=(("woa", "woa_vals", "woa_sc"),),
            dst_overrides=dst_overrides,
        )
        if direct_out_woa:
            return PendingDS41WoaGather(
                layer_index=layer_index,
                woa_vals_bufs=(),
                woa_sc_bufs=(),
                done_ev=done_ev,
                woa_packed=False,
                woa_vals_out=eff_out_woa[0],
                woa_sc_out=eff_out_woa[1],
                pack_bufs=pack_bufs,
            )
        woa_packed = "woa" in used_packed
        if unpack_into_out_woa:
            _weight_dma_unpack_wo_a(
                list(allocated["woa_vals"]),
                list(allocated["woa_sc"]),
                [],
                [],
                woa_vals_out,
                woa_sc_out,
                g.world,
                g.o_groups,
                g.local_groups,
                g.local_groups,
                0,
                g.o_lora_rank,
                g.group_width,
                g.wo_a_m_tiles,
                g.wo_a_k_tiles,
                woa_packed,
                False,
                self.stream_handle,
                done_ev.handle if self.use_aux_stream else -1,
                woa_packed and ("woa" in self._asym_packed_keys),
                -1,
                self.policy.vec_unpack_views3,
            )
            return PendingDS41WoaGather(
                layer_index=layer_index,
                woa_vals_bufs=allocated["woa_vals"],
                woa_sc_bufs=allocated["woa_sc"],
                done_ev=done_ev,
                woa_packed=woa_packed,
                woa_vals_out=woa_vals_out,
                woa_sc_out=woa_sc_out,
                pack_bufs=pack_bufs,
            )
        return PendingDS41WoaGather(
            layer_index=layer_index,
            woa_vals_bufs=allocated["woa_vals"],
            woa_sc_bufs=allocated["woa_sc"],
            done_ev=done_ev,
            woa_packed=woa_packed,
            pack_bufs=pack_bufs,
        )

    def wait_wo_a(
        self,
        pending: PendingDS41WoaGather,
        dependencies: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """Join Layer 0 ``wo_a`` gather on ``main`` before ``p_kv_a`` launches."""
        bufs = pending.all_buffers
        if self.use_aux_stream:
            wait_deps = [*dependencies, *pending.raw_buffers]
            _weight_event_wait(bufs, wait_deps, pending.done_ev.handle)
        elif dependencies:
            _weight_order_after(bufs, dependencies)
        return bufs

    def unpack_waited_wo_a(
        self,
        pending: PendingDS41WoaGather,
        *,
        out_woa: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> PendingDS41WoaGather:
        """Unpack a waited zero-SM ``wo_a`` raw buffer on main SMs and release raw storage."""
        if pending.woa_vals_out is not None and pending.woa_sc_out is not None:
            return pending
        if not pending.woa_vals_bufs:
            return pending
        g = self.geom
        dev = pending.woa_vals_bufs[0].device
        eff_out_woa = self._bound_out_woa(pending.layer_index) if out_woa is None else out_woa
        if eff_out_woa is not None:
            woa_vals_out, woa_sc_out = eff_out_woa
        else:
            woa_vals_out = torch.empty((g.o_groups, g.o_lora_rank, g.group_width), dtype=torch.float8_e4m3fn, device=dev)
            woa_sc_out = torch.empty((g.o_groups, g.wo_a_m_tiles, g.wo_a_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
        _weight_dma_unpack_wo_a(
            list(pending.woa_vals_bufs),
            list(pending.woa_sc_bufs),
            [],
            [],
            woa_vals_out,
            woa_sc_out,
            g.world,
            g.o_groups,
            g.local_groups,
            g.local_groups,
            0,
            g.o_lora_rank,
            g.group_width,
            g.wo_a_m_tiles,
            g.wo_a_k_tiles,
            pending.woa_packed,
            False,
            0,
            -1,
            pending.woa_packed and ("woa" in self._asym_packed_keys),
            -1,
            self.policy.vec_unpack_views3,
        )
        return PendingDS41WoaGather(
            layer_index=pending.layer_index,
            woa_vals_bufs=(),
            woa_sc_bufs=(),
            done_ev=pending.done_ev,
            woa_packed=pending.woa_packed,
            woa_vals_out=woa_vals_out,
            woa_sc_out=woa_sc_out,
            pack_bufs=(),
        )

    _supports_phased_start_wo_b_only: bool = True

    def start_wo_b_only(
        self,
        layer_index: int,
        dependencies: list[torch.Tensor],
        *,
        channel_token: torch.Tensor,
        phased: bool = False,
        defer_unpack: bool = False,
    ) -> PendingDS41WobGather:
        """Launch ``wo_b`` DMA on ``aux`` (unpack directly from scratch views when enabled).

        Used for both Layer 0 cold-start Phase 2b (``phased=False``) and
        phased ``MLA Half-A`` when ``wo_a`` was already gathered in Layer ``L-1`` ``FFN B``
        (``phased=True``, matching ``start_wo``'s ``_phased_wob_asym`` and per-layer op).
        When ``defer_unpack=True``, enqueues only the P2P DMA on ``aux`` so the caller can gate
        ``_fused_unpack_wob_views3_kernel`` via :meth:`start_wo_b_unpack` after ``attn_hc(B)``.
        """
        slot = self._layer_slot(layer_index)
        done_ev = slot.ev_wob_done
        static_wob = slot.static_wob
        if static_wob is not None:
            return PendingDS41WobGather(
                layer_index=layer_index,
                wob_vals_bufs=(),
                wob_sc_bufs=(),
                done_ev=done_ev,
                static_wob=static_wob,
            )
        g = self.geom
        dev = slot.views[4].device
        wob_asym = self._phased_wob_asym if phased else ("wob" in self._asym_packed_keys)
        wob_pre = slot.prepacked.get("wob") if "wob" in self._packed_ops else None
        if self.scratch_views_enabled and "wob" in self._packed_ops and wob_pre is not None:
            wob_op = self._wob_op_for_layer(layer_index, phased=phased)
            wob_vals_out = torch.empty((g.hidden_size, g.full_o_cols), dtype=torch.float8_e4m3fn, device=dev)
            wob_sc_out = torch.empty((1, g.wo_b_m_tiles, g.full_wo_b_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
            wob_compact_bytes = self._wob_compact_bytes(layer_index, wob_asym)
            handoff_handle = self._ev_handoff.handle if self.use_aux_stream else -1
            done_handle = done_ev.handle if self.use_aux_stream else -1
            pack_bufs: tuple[torch.Tensor, ...] = ()
            compact_buf: torch.Tensor | None = None
            if wob_compact_bytes > 0:
                compact_buf = torch.empty((wob_compact_bytes,), dtype=torch.uint8, device=dev)
                pack_bufs = (compact_buf,)
            if defer_unpack and self.use_aux_stream:
                _weight_dma_gather_wob_views_dma_only(
                    wob_pre, compact_buf, channel_token, dependencies,
                    wob_op.handle, self.stream_handle, handoff_handle,
                )
                return PendingDS41WobGather(
                    layer_index=layer_index,
                    wob_vals_bufs=(),
                    wob_sc_bufs=(),
                    done_ev=done_ev,
                    wob_vals_out=wob_vals_out,
                    wob_sc_out=wob_sc_out,
                    wob_packed=True,
                    pack_bufs=pack_bufs,
                    wob_asym=wob_asym,
                    deferred_unpack_args=(wob_pre, wob_op.handle, wob_asym, channel_token),
                )
            _weight_dma_gather_unpack_wob_views(
                wob_pre, compact_buf, wob_vals_out, wob_sc_out, channel_token, dependencies,
                wob_op.handle, g.world, g.hidden_size, g.local_o_cols, g.full_o_cols,
                g.wo_b_m_tiles, g.local_wo_b_k_tiles, g.full_wo_b_k_tiles,
                self.stream_handle, handoff_handle, done_handle,
                True if compact_buf is not None else wob_asym,
            )
            return PendingDS41WobGather(
                layer_index=layer_index,
                wob_vals_bufs=(),
                wob_sc_bufs=(),
                done_ev=done_ev,
                wob_vals_out=wob_vals_out,
                wob_sc_out=wob_sc_out,
                wob_packed=True,
                pack_bufs=pack_bufs,
                wob_asym=wob_asym,
            )
        allocated, used_packed, pack_bufs = self._launch_group(
            layer_index,
            (("wob_vals", 4), ("wob_sc", 5)),
            dependencies,
            channel_token=channel_token,
            done_ev=done_ev,
            packed_pairs=(("wob", "wob_vals", "wob_sc"),),
        )
        wob_packed = "wob" in used_packed
        return PendingDS41WobGather(
            layer_index=layer_index,
            wob_vals_bufs=allocated["wob_vals"],
            wob_sc_bufs=allocated["wob_sc"],
            done_ev=done_ev,
            wob_vals_out=None,
            wob_sc_out=None,
            wob_packed=wob_packed,
            pack_bufs=pack_bufs,
            wob_asym=wob_packed and ("wob" in self._asym_packed_keys),
        )

    def finish_wo(
        self,
        pending_woa: PendingDS41WoaGather,
        pending_wob: PendingDS41WobGather,
        dependencies: list[torch.Tensor],
    ):
        """Join Layer 0 ``wo_b`` (after ``compressed_mla`` frees ``q_a``), unpack on main if needed, assemble weights."""
        from b12x.gemm.wo_projection import WOProjectionMXFP8Weights
        from b12x.quantization.mxfp8 import MXFP8Rows

        if pending_wob.static_wob is None:
            if getattr(pending_wob, "deferred_unpack_args", None) is not None:
                pending_wob = self.start_wo_b_unpack(pending_wob, dependencies)
            self.wait_wob(pending_wob, dependencies)
        g = self.geom
        if pending_woa.woa_vals_out is not None and pending_woa.woa_sc_out is not None:
            wo_a = MXFP8Rows(
                values=pending_woa.woa_vals_out.permute(1, 2, 0),
                scale_rows=None,
                scale_mma=pending_woa.woa_sc_out.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
                values_tiled=None,
            )
        elif pending_woa.woa_packed:
            dev = pending_woa.woa_vals_bufs[0].device
            woa_vals_out = torch.empty((g.o_groups, g.o_lora_rank, g.group_width), dtype=torch.float8_e4m3fn, device=dev)
            woa_sc_out = torch.empty((g.o_groups, g.wo_a_m_tiles, g.wo_a_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
            _weight_dma_unpack_wo_a(
                list(pending_woa.woa_vals_bufs),
                list(pending_woa.woa_sc_bufs),
                [],
                [],
                woa_vals_out,
                woa_sc_out,
                g.world,
                g.o_groups,
                g.local_groups,
                g.local_groups,
                0,
                g.o_lora_rank,
                g.group_width,
                g.wo_a_m_tiles,
                g.wo_a_k_tiles,
                True,
                False,
                0,
                -1,
                "woa" in self._asym_packed_keys,
                -1,
                self.policy.vec_unpack_views3,
            )
            wo_a = MXFP8Rows(
                values=woa_vals_out.permute(1, 2, 0),
                scale_rows=None,
                scale_mma=woa_sc_out.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
                values_tiled=None,
            )
        else:
            wo_a = _unpack_wo_a(pending_woa.woa_vals_bufs, pending_woa.woa_sc_bufs, g)
        if pending_wob.static_wob is not None:
            wo_b = pending_wob.static_wob
        else:
            if pending_wob.wob_vals_out is not None and pending_wob.wob_sc_out is not None:
                wob_vals_out = pending_wob.wob_vals_out
                wob_sc_out = pending_wob.wob_sc_out
            else:
                dev = pending_wob.wob_vals_bufs[0].device
                wob_vals_out = torch.empty((g.hidden_size, g.full_o_cols), dtype=torch.float8_e4m3fn, device=dev)
                wob_sc_out = torch.empty((1, g.wo_b_m_tiles, g.full_wo_b_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
                _weight_dma_unpack_wob(
                    list(pending_wob.wob_vals_bufs),
                    list(pending_wob.wob_sc_bufs),
                    wob_vals_out,
                    wob_sc_out,
                    g.world,
                    g.hidden_size,
                    g.local_o_cols,
                    g.full_o_cols,
                    g.wo_b_m_tiles,
                    g.local_wo_b_k_tiles,
                    g.full_wo_b_k_tiles,
                    pending_wob.wob_packed,
                    0,
                    -1,
                    pending_wob.wob_asym,
                )
            wo_b = MXFP8Rows(
                values=wob_vals_out,
                scale_rows=None,
                scale_mma=wob_sc_out.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
                values_tiled=None,
            )
        return WOProjectionMXFP8Weights(
            wo_a=wo_a,
            wo_b=wo_b,
            groups=g.o_groups,
            group_width=g.group_width,
            rank=g.o_lora_rank,
            hidden=g.hidden_size,
            sfb_k_replicated=g.sfb_k_replicated,
        )

    def start_wo(
        self,
        layer_index: int,
        dependencies: list[torch.Tensor],
        *,
        channel_token: torch.Tensor,
        out_woa: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> PendingDS41WobGather:
        """Phased L1-L19 Phase 2: direct scratch-views unpack with split wo_a/wo_b events."""
        slot = self._layer_slot(layer_index)
        woa_done_ev = slot.ev_woa_done
        done_ev = slot.ev_wob_done
        woa_done_handle = woa_done_ev.handle if self.use_aux_stream else -1
        dev = slot.views[2].device
        g = self.geom
        eff_out_woa = self._bound_out_woa(layer_index) if out_woa is None else out_woa
        if eff_out_woa is not None:
            woa_vals_out, woa_sc_out = eff_out_woa
        else:
            woa_vals_out = torch.empty((g.o_groups, g.o_lora_rank, g.group_width), dtype=torch.float8_e4m3fn, device=dev)
            woa_sc_out = torch.empty((g.o_groups, g.wo_a_m_tiles, g.wo_a_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
        woa_asym = "woa" in self._asym_packed_keys
        wob_asym = self._phased_wob_asym
        woa_pre = slot.prepacked.get("woa") if "woa" in self._packed_ops else None
        wob_pre = slot.prepacked.get("wob") if "wob" in self._packed_ops else None
        static_wob = slot.static_wob
        if static_wob is not None and self.scratch_views_enabled and "woa" in self._packed_ops and woa_pre is not None:
            # Replicated static wo_b skips all wo_b P2P DMA, Rank-2 compaction,
            # wo_b unpack, and transient wo_b pool0 allocations; gather only wo_a!
            _, _, _, _, _, _, woa_op = self._packed_ops["woa"]
            woa_pack_bufs: list[torch.Tensor] = []
            handoff_handle = self._ev_handoff.handle if self.use_aux_stream else -1
            woa_compact_bytes = self._asym_compact_bytes.get("woa", 0)
            woa_dma_done_handle = slot.ev_woa_dma_done.handle if self._woa_views3_static else -1
            unpack_sh = self._unpack_stream_handle if self._woa_views3_static else 0
            woa_compact_buf: torch.Tensor | None = None
            if woa_compact_bytes > 0:
                woa_compact_buf = torch.empty((woa_compact_bytes,), dtype=torch.uint8, device=dev)
                woa_pack_bufs.append(woa_compact_buf)
            _weight_dma_gather_unpack_woa_views(
                woa_pre, woa_compact_buf, woa_vals_out, woa_sc_out, channel_token, dependencies,
                woa_op.handle, g.world, g.o_groups, g.local_groups, g.o_lora_rank,
                g.group_width, g.wo_a_m_tiles, g.wo_a_k_tiles,
                self.stream_handle, handoff_handle, woa_done_handle,
                True if woa_compact_buf is not None else woa_asym,
                unpack_sh, woa_dma_done_handle,
            )
            return PendingDS41WobGather(
                layer_index=layer_index,
                wob_vals_bufs=(),
                wob_sc_bufs=(),
                done_ev=woa_done_ev,
                woa_vals_bufs=(),
                woa_sc_bufs=(),
                wob_vals_out=None,
                wob_sc_out=None,
                woa_vals_out=woa_vals_out,
                woa_sc_out=woa_sc_out,
                woa_packed=True,
                wob_packed=False,
                pack_bufs=(),
                wob_asym=False,
                woa_done_ev=woa_done_ev,
                woa_pack_bufs=tuple(woa_pack_bufs),
                static_wob=static_wob,
            )
        if static_wob is not None:
            allocated, used_packed, pack_bufs = self._launch_group(
                layer_index,
                (("woa_vals", 2), ("woa_sc", 3)),
                dependencies,
                channel_token=channel_token,
                done_ev=None,
                packed_pairs=(("woa", "woa_vals", "woa_sc"),),
            )
            woa_packed = "woa" in used_packed
            _weight_dma_unpack_wo_a(
                list(allocated["woa_vals"]),
                list(allocated["woa_sc"]),
                [],
                [],
                woa_vals_out,
                woa_sc_out,
                g.world,
                g.o_groups,
                g.local_groups,
                g.local_groups,
                0,
                g.o_lora_rank,
                g.group_width,
                g.wo_a_m_tiles,
                g.wo_a_k_tiles,
                woa_packed,
                False,
                self.stream_handle,
                woa_done_handle,
                woa_packed and ("woa" in self._asym_packed_keys),
                -1,
                self.policy.vec_unpack_views3,
            )
            return PendingDS41WobGather(
                layer_index=layer_index,
                wob_vals_bufs=(),
                wob_sc_bufs=(),
                done_ev=woa_done_ev,
                woa_vals_bufs=allocated["woa_vals"],
                woa_sc_bufs=allocated["woa_sc"],
                wob_vals_out=None,
                wob_sc_out=None,
                woa_vals_out=woa_vals_out,
                woa_sc_out=woa_sc_out,
                woa_packed=woa_packed,
                wob_packed=False,
                pack_bufs=(),
                wob_asym=False,
                woa_done_ev=woa_done_ev,
                woa_pack_bufs=pack_bufs,
                static_wob=static_wob,
            )
        if (
            self.scratch_views_enabled
            and "woa" in self._packed_ops
            and "wob" in self._packed_ops
            and woa_pre is not None
            and wob_pre is not None
        ):
            _, _, _, _, _, _, woa_op = self._packed_ops["woa"]
            wob_op = self._wob_op_for_layer(layer_index, phased=True)
            wob_vals_out = torch.empty((g.hidden_size, g.full_o_cols), dtype=torch.float8_e4m3fn, device=dev)
            wob_sc_out = torch.empty((1, g.wo_b_m_tiles, g.full_wo_b_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
            woa_pack_bufs: list[torch.Tensor] = []
            pack_bufs: list[torch.Tensor] = []
            handoff_handle = self._ev_handoff.handle if self.use_aux_stream else -1
            woa_compact_bytes = self._asym_compact_bytes.get("woa", 0)
            wob_compact_bytes = self._wob_compact_bytes(layer_index, wob_asym)
            # Allocate all aux-written buffers (including Step 2/3 wo_b compact scratch) BEFORE
            # Step 1's main->aux handoff event so Step 2/3 can safely pass handoff_ev=-1.
            wob_compact_buf: torch.Tensor | None = None
            if wob_compact_bytes > 0:
                wob_compact_buf = torch.empty((wob_compact_bytes,), dtype=torch.uint8, device=dev)
                pack_bufs.append(wob_compact_buf)
            woa_dst_bytes = woa_op.dst_shape[0] * woa_op.dst_shape[1] * 2
            decouple_wob = bool(
                self._wob_double_buf_static
                and (wob_vals_out.numel() * wob_vals_out.element_size()) >= woa_dst_bytes
            )
            woa_views3 = bool(decouple_wob and self._woa_views3_static)
            if woa_views3:
                # Restore zero-copy views3 direct unpack for wo_a on the dedicated
                # ds41-wgather-unpack side stream (constant sentinel 2 -> cross-rank AOT identical),
                # eliminating 5x _CopyLaunch (37.1 MiB round-trip through wob_vals_out) per layer.
                woa_dma_done_handle = slot.ev_woa_dma_done.handle
                woa_compact_buf: torch.Tensor | None = None
                if woa_compact_bytes > 0:
                    if wob_vals_out.numel() >= woa_compact_bytes:
                        woa_compact_buf = wob_vals_out
                    else:
                        woa_compact_buf = torch.empty((woa_compact_bytes,), dtype=torch.uint8, device=dev)
                        woa_pack_bufs.append(woa_compact_buf)
                _weight_dma_gather_unpack_woa_views(
                    woa_pre, woa_compact_buf, woa_vals_out, woa_sc_out, channel_token, dependencies,
                    woa_op.handle, g.world, g.o_groups, g.local_groups, g.o_lora_rank,
                    g.group_width, g.wo_a_m_tiles, g.wo_a_k_tiles,
                    self.stream_handle, handoff_handle, woa_done_handle,
                    True if woa_compact_buf is not None else woa_asym,
                    self._unpack_stream_handle, woa_dma_done_handle,
                )
                wob_pre_unpack_wait = -1
            elif decouple_wob:
                # Gather wo_a into disjoint wob_vals_out (0 B extra pool0; 37.1 MiB <= 40.0 MiB),
                # immediately free the DMA channel for wo_b P2P on aux, and overlap _weight_dma_unpack_wo_a
                # on the dedicated ds41-wgather-unpack side stream. Step 3 waits woa_done_ev ONLY after
                # wo_b's all_gather_to_scratch finishes (~540 us after wo_a unpack completed -> 0 us wait!).
                woa_dma_done_handle = slot.ev_woa_dma_done.handle
                woa_compact_buf = None
                if woa_compact_bytes > 0:
                    if woa_vals_out.numel() >= woa_compact_bytes:
                        woa_compact_buf = woa_vals_out
                    else:
                        woa_compact_buf = torch.empty((woa_compact_bytes,), dtype=torch.uint8, device=dev)
                        woa_pack_bufs.append(woa_compact_buf)
                _weight_dma_gather_slice(
                    woa_pre, woa_compact_buf, wob_vals_out, channel_token, dependencies,
                    woa_op.handle, self.stream_handle, handoff_handle, woa_dma_done_handle,
                )
                _weight_dma_unpack_wo_a(
                    [wob_vals_out],
                    [],
                    [],
                    [],
                    woa_vals_out,
                    woa_sc_out,
                    g.world,
                    g.o_groups,
                    g.local_groups,
                    g.local_groups,
                    0,
                    g.o_lora_rank,
                    g.group_width,
                    g.wo_a_m_tiles,
                    g.wo_a_k_tiles,
                    True,
                    False,
                    self._unpack_stream_handle,
                    woa_done_handle,
                    woa_asym,
                    woa_dma_done_handle,
                    self.policy.vec_unpack_views3,
                )
                wob_pre_unpack_wait = woa_done_handle
            else:
                # Step 1 (aux): Zero-copy scratch-views gather + unpack wo_a -> (woa_vals_out, woa_sc_out) + record woa_done_ev.
                # Reuse disjoint wob_vals_out (written only in Step 2) as Rank-(W-1) compact scratch (0 B extra).
                woa_compact_buf = None
                if woa_compact_bytes > 0:
                    if wob_vals_out.numel() >= woa_compact_bytes:
                        woa_compact_buf = wob_vals_out
                    else:
                        woa_compact_buf = torch.empty((woa_compact_bytes,), dtype=torch.uint8, device=dev)
                        woa_pack_bufs.append(woa_compact_buf)
                _weight_dma_gather_unpack_woa_views(
                    woa_pre, woa_compact_buf, woa_vals_out, woa_sc_out, channel_token, dependencies,
                    woa_op.handle, g.world, g.o_groups, g.local_groups, g.o_lora_rank,
                    g.group_width, g.wo_a_m_tiles, g.wo_a_k_tiles,
                    self.stream_handle, handoff_handle, woa_done_handle,
                    True if woa_compact_buf is not None else woa_asym,
                )
                wob_pre_unpack_wait = -1
            # Step 2/3 (aux): Zero-copy scratch-views gather + unpack wo_b -> (wob_vals_out, wob_sc_out) + record done_ev.
            wob_done_handle = done_ev.handle if self.use_aux_stream else -1
            wob_deps = [woa_vals_out, woa_sc_out]
            _weight_dma_gather_unpack_wob_views(
                wob_pre, wob_compact_buf, wob_vals_out, wob_sc_out, channel_token, wob_deps,
                wob_op.handle, g.world, g.hidden_size, g.local_o_cols, g.full_o_cols,
                g.wo_b_m_tiles, g.local_wo_b_k_tiles, g.full_wo_b_k_tiles,
                self.stream_handle, -1, wob_done_handle,
                True if wob_compact_buf is not None else wob_asym,
                wob_pre_unpack_wait,
            )
            return PendingDS41WobGather(
                layer_index=layer_index,
                wob_vals_bufs=(),
                wob_sc_bufs=(),
                done_ev=done_ev,
                woa_vals_bufs=(),
                woa_sc_bufs=(),
                wob_vals_out=wob_vals_out,
                wob_sc_out=wob_sc_out,
                woa_vals_out=woa_vals_out,
                woa_sc_out=woa_sc_out,
                woa_packed=True,
                wob_packed=True,
                pack_bufs=tuple(pack_bufs),
                wob_asym=wob_asym,
                woa_done_ev=woa_done_ev,
                woa_pack_bufs=tuple(woa_pack_bufs),
            )
        if "woa" in self._packed_ops and "wob" in self._packed_ops:
            views = slot.views
            woa_v_idx, woa_v_r0, woa_v_r1, woa_s_idx, woa_s_r0, woa_s_r1, woa_op = self._packed_ops["woa"]
            wob_v_idx, wob_v_r0, wob_v_r1, wob_s_idx, wob_s_r0, wob_s_r1, _ = self._packed_ops["wob"]
            wob_op = self._wob_op_for_layer(layer_index, phased=True)
            woa_dst_n = woa_op.dst_shape[0] * woa_op.dst_shape[1]
            wob_dst_n = wob_op.dst_shape[0] * wob_op.dst_shape[1]
            decouple_wob = bool(self._wob_double_buf_static)
            if decouple_wob:
                woa_raw = torch.empty((woa_dst_n,), dtype=torch.bfloat16, device=dev)
                wob_raw = torch.empty((wob_dst_n,), dtype=torch.bfloat16, device=dev)
                woa_dma_done_handle = slot.ev_woa_dma_done.handle
                woa_unpack_stream = self._unpack_stream_handle
            else:
                shared_raw = torch.empty((max(woa_dst_n, wob_dst_n),), dtype=torch.bfloat16, device=dev)
                woa_raw = shared_raw
                wob_raw = shared_raw
                woa_dma_done_handle = -1
                woa_unpack_stream = self.stream_handle
            pack_bufs: list[torch.Tensor] = []
            woa_pack_bufs: list[torch.Tensor] = []
            handoff_handle = self._ev_handoff.handle if self.use_aux_stream else -1
            woa_compact_bytes = self._asym_compact_bytes.get("woa", 0)
            use_woa_out_as_compact = woa_compact_bytes > 0 and woa_vals_out.numel() >= woa_compact_bytes
            woa_compact_buf = None
            if woa_compact_bytes > 0:
                if use_woa_out_as_compact:
                    woa_compact_buf = woa_vals_out
                else:
                    woa_compact_buf = torch.empty((woa_compact_bytes,), dtype=torch.uint8, device=dev)
                    woa_pack_bufs.append(woa_compact_buf)
            # Allocate all aux-written Step 1 + Step 3 buffers BEFORE Step 1's main->aux handoff
            # event so Step 3 can safely pass handoff_ev=-1 without risking flat-pool aliasing.
            woa_pack: torch.Tensor | None = None
            if woa_pre is None:
                woa_pack = torch.empty(woa_op.src_shape, dtype=torch.bfloat16, device=dev)
                woa_pack_bufs.append(woa_pack)
            wob_compact_bytes = self._wob_compact_bytes(layer_index, wob_asym)
            wob_compact_buf: torch.Tensor | None = None
            if wob_compact_bytes > 0:
                wob_compact_buf = torch.empty((wob_compact_bytes,), dtype=torch.uint8, device=dev)
                pack_bufs.append(wob_compact_buf)
            wob_pack: torch.Tensor | None = None
            if wob_pre is None:
                wob_pack = torch.empty(wob_op.src_shape, dtype=torch.bfloat16, device=dev)
                pack_bufs.append(wob_pack)
            # Step 1 (aux): Gather wo_a into woa_raw.
            if woa_pre is not None:
                _weight_dma_gather_slice(
                    woa_pre, woa_compact_buf, woa_raw, channel_token, dependencies,
                    woa_op.handle, self.stream_handle, handoff_handle, woa_dma_done_handle,
                )
            else:
                _weight_dma_gather_packed(
                    views[woa_v_idx][woa_v_r0:woa_v_r1], views[woa_s_idx][woa_s_r0:woa_s_r1],
                    woa_pack, woa_compact_buf, woa_raw, channel_token, dependencies,
                    woa_op.handle, self.stream_handle, handoff_handle, woa_dma_done_handle,
                )
            # Step 2 (unpack_stream when decoupled, else aux): Unpack wo_a out of woa_raw into (woa_vals_out, woa_sc_out).
            _weight_dma_unpack_wo_a(
                [woa_raw],
                [],
                [],
                [],
                woa_vals_out,
                woa_sc_out,
                g.world,
                g.o_groups,
                g.local_groups,
                g.local_groups,
                0,
                g.o_lora_rank,
                g.group_width,
                g.wo_a_m_tiles,
                g.wo_a_k_tiles,
                True,
                False,
                woa_unpack_stream,
                woa_done_handle,
                woa_asym,
                woa_dma_done_handle,
                self.policy.vec_unpack_views3,
            )
            # Step 3 (aux): Gather wo_b into wob_raw (overlapping Step 2 when double-buffered).
            wob_done_handle = done_ev.handle if self.use_aux_stream else -1
            wob_deps = [woa_vals_out, woa_sc_out]
            if wob_pre is not None:
                _weight_dma_gather_slice(
                    wob_pre, wob_compact_buf, wob_raw, channel_token, wob_deps,
                    wob_op.handle, self.stream_handle, -1, wob_done_handle,
                )
            else:
                _weight_dma_gather_packed(
                    views[wob_v_idx][wob_v_r0:wob_v_r1], views[wob_s_idx][wob_s_r0:wob_s_r1],
                    wob_pack, wob_compact_buf, wob_raw, channel_token, wob_deps,
                    wob_op.handle, self.stream_handle, -1, wob_done_handle,
                )
            return PendingDS41WobGather(
                layer_index=layer_index,
                wob_vals_bufs=(wob_raw,),
                wob_sc_bufs=(),
                done_ev=done_ev,
                woa_vals_bufs=(woa_raw,) if decouple_wob else (),
                woa_sc_bufs=(),
                wob_vals_out=None,
                wob_sc_out=None,
                woa_vals_out=woa_vals_out,
                woa_sc_out=woa_sc_out,
                woa_packed=True,
                wob_packed=True,
                pack_bufs=tuple(pack_bufs),
                wob_asym=wob_asym,
                woa_done_ev=woa_done_ev,
                woa_pack_bufs=tuple(woa_pack_bufs),
            )
        # Fallback for small shard capacities where woa or wob is chunked (unpacked):
        # still defer wo_b unpack to finish_wo_only (V2).
        allocated, used_packed, pack_bufs = self._launch_group(
            layer_index,
            (("woa_vals", 2), ("woa_sc", 3), ("wob_vals", 4), ("wob_sc", 5)),
            dependencies,
            channel_token=channel_token,
            done_ev=None,
            packed_pairs=(("woa", "woa_vals", "woa_sc"), ("wob", "wob_vals", "wob_sc")),
        )
        woa_packed = "woa" in used_packed
        wob_packed = "wob" in used_packed
        _weight_dma_unpack_wo_a(
            list(allocated["woa_vals"]),
            list(allocated["woa_sc"]),
            [],
            [],
            woa_vals_out,
            woa_sc_out,
            g.world,
            g.o_groups,
            g.local_groups,
            g.local_groups,
            0,
            g.o_lora_rank,
            g.group_width,
            g.wo_a_m_tiles,
            g.wo_a_k_tiles,
            woa_packed,
            False,
            self.stream_handle,
            done_ev.handle if self.use_aux_stream else -1,
            woa_packed and ("woa" in self._asym_packed_keys),
            -1,
            self.policy.vec_unpack_views3,
        )
        return PendingDS41WobGather(
            layer_index=layer_index,
            wob_vals_bufs=allocated["wob_vals"],
            wob_sc_bufs=allocated["wob_sc"],
            done_ev=done_ev,
            woa_vals_bufs=allocated["woa_vals"],
            woa_sc_bufs=allocated["woa_sc"],
            wob_vals_out=None,
            wob_sc_out=None,
            woa_vals_out=woa_vals_out,
            woa_sc_out=woa_sc_out,
            woa_packed=woa_packed,
            wob_packed=wob_packed,
            pack_bufs=pack_bufs,
            wob_asym=wob_packed and ("wob" in self._asym_packed_keys),
        )

    def assemble_wo_weights(self, wo_a, wo_b):
        """Assemble ``WOProjectionMXFP8Weights`` from already-joined ``wo_a`` and ``wo_b`` ``MXFP8Rows``."""
        from b12x.gemm.wo_projection import WOProjectionMXFP8Weights

        g = self.geom
        return WOProjectionMXFP8Weights(
            wo_a=wo_a,
            wo_b=wo_b,
            groups=g.o_groups,
            group_width=g.group_width,
            rank=g.o_lora_rank,
            hidden=g.hidden_size,
            sfb_k_replicated=g.sfb_k_replicated,
        )

    def assemble_wo_a_from_pending(self, pending_woa: PendingDS41WoaGather):
        """Build ``wo_a`` ``MXFP8Rows`` from an already-waited Layer-0 ``PendingDS41WoaGather``."""
        from b12x.quantization.mxfp8 import MXFP8Rows

        g = self.geom
        if pending_woa.woa_vals_out is not None and pending_woa.woa_sc_out is not None:
            return MXFP8Rows(
                values=pending_woa.woa_vals_out.permute(1, 2, 0),
                scale_rows=None,
                scale_mma=pending_woa.woa_sc_out.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
                values_tiled=None,
            )
        if pending_woa.woa_packed:
            dev = pending_woa.woa_vals_bufs[0].device
            woa_vals_out = torch.empty((g.o_groups, g.o_lora_rank, g.group_width), dtype=torch.float8_e4m3fn, device=dev)
            woa_sc_out = torch.empty((g.o_groups, g.wo_a_m_tiles, g.wo_a_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
            _weight_dma_unpack_wo_a(
                list(pending_woa.woa_vals_bufs),
                list(pending_woa.woa_sc_bufs),
                [],
                [],
                woa_vals_out,
                woa_sc_out,
                g.world,
                g.o_groups,
                g.local_groups,
                g.local_groups,
                0,
                g.o_lora_rank,
                g.group_width,
                g.wo_a_m_tiles,
                g.wo_a_k_tiles,
                True,
                False,
                0,
                -1,
                "woa" in self._asym_packed_keys,
                -1,
                self.policy.vec_unpack_views3,
            )
            return MXFP8Rows(
                values=woa_vals_out.permute(1, 2, 0),
                scale_rows=None,
                scale_mma=woa_sc_out.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
                values_tiled=None,
            )
        return _unpack_wo_a(pending_woa.woa_vals_bufs, pending_woa.woa_sc_bufs, g)

    def finish_wo_a_only(
        self,
        pending: PendingDS41WobGather,
        dependencies: list[torch.Tensor],
    ):
        """Join ONLY ``wo_a`` on ``main`` before ``wo_a`` GEMM while ``wo_b`` continues on ``aux``."""
        from b12x.quantization.mxfp8 import MXFP8Rows

        woa_bufs = pending.woa_buffers
        if getattr(pending, "woa_waited", False):
            if dependencies:
                _weight_order_after(woa_bufs, dependencies)
        elif self.use_aux_stream:
            ev = pending.woa_done_ev if pending.woa_done_ev is not None else pending.done_ev
            wait_deps = [*dependencies, *pending.raw_woa_buffers]
            _weight_event_wait(woa_bufs, wait_deps, ev.handle)
        elif dependencies:
            _weight_order_after(woa_bufs, dependencies)
        return MXFP8Rows(
            values=pending.woa_vals_out.permute(1, 2, 0),
            scale_rows=None,
            scale_mma=pending.woa_sc_out.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
            values_tiled=None,
        )

    def start_wo_b_unpack(
        self,
        pending: PendingDS41WobGather,
        dependencies: list[torch.Tensor],
        *,
        channel_token: torch.Tensor | None = None,
    ) -> PendingDS41WobGather:
        """Enqueue deferred ``_fused_unpack_wob_views3_kernel`` on ``aux`` gated after ``dependencies`` on ``main``."""
        d_args = getattr(pending, "deferred_unpack_args", None)
        if d_args is None:
            return pending
        wob_pre, op_handle, wob_asym, stored_tok = d_args
        eff_tok = stored_tok if channel_token is None else channel_token
        g = self.geom
        handoff_handle = self._ev_handoff.handle if self.use_aux_stream else -1
        done_handle = pending.done_ev.handle if self.use_aux_stream else -1
        _weight_dma_unpack_wob_views_on_aux(
            wob_pre,
            pending.wob_vals_out,
            pending.wob_sc_out,
            eff_tok,
            list(dependencies),
            op_handle,
            g.world,
            g.hidden_size,
            g.local_o_cols,
            g.full_o_cols,
            g.wo_b_m_tiles,
            g.local_wo_b_k_tiles,
            g.full_wo_b_k_tiles,
            self.stream_handle,
            handoff_handle,
            done_handle,
            wob_asym,
        )
        return replace(pending, deferred_unpack_args=None)

    def finish_wo_b_only(
        self,
        pending: PendingDS41WobGather,
        dependencies: list[torch.Tensor],
    ):
        """Join ONLY ``wo_b`` on ``main`` AFTER ``wo_a`` GEMM (ordered via ``wo_a_dep``)."""
        from b12x.quantization.mxfp8 import MXFP8Rows

        if pending.static_wob is not None:
            return pending.static_wob
        if getattr(pending, "deferred_unpack_args", None) is not None:
            pending = self.start_wo_b_unpack(pending, dependencies)
        wob_bufs = pending.wob_buffers
        if self.use_aux_stream:
            wait_deps = [*dependencies, *pending.raw_wob_only_buffers]
            _weight_event_wait(wob_bufs, wait_deps, pending.done_ev.handle)
        elif dependencies:
            _weight_order_after(wob_bufs, dependencies)
        g = self.geom
        if pending.wob_vals_out is not None and pending.wob_sc_out is not None:
            wob_vals_out = pending.wob_vals_out
            wob_sc_out = pending.wob_sc_out
        else:
            dev = pending.wob_vals_bufs[0].device
            wob_vals_out = torch.empty((g.hidden_size, g.full_o_cols), dtype=torch.float8_e4m3fn, device=dev)
            wob_sc_out = torch.empty((1, g.wo_b_m_tiles, g.full_wo_b_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
            _weight_dma_unpack_wob(
                list(pending.wob_vals_bufs),
                list(pending.wob_sc_bufs),
                wob_vals_out,
                wob_sc_out,
                g.world,
                g.hidden_size,
                g.local_o_cols,
                g.full_o_cols,
                g.wo_b_m_tiles,
                g.local_wo_b_k_tiles,
                g.full_wo_b_k_tiles,
                pending.wob_packed,
                0,
                -1,
                pending.wob_asym,
            )
        return MXFP8Rows(
            values=wob_vals_out,
            scale_rows=None,
            scale_mma=wob_sc_out.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
            values_tiled=None,
        )

    def finish_wo_only(
        self,
        pending: PendingDS41WobGather,
        dependencies: list[torch.Tensor],
    ):
        """Join phased ``wo_a`` + ``wo_b`` DMA, unpack ``wo_b`` after ``q_a`` frees (V2), assemble weights."""
        from b12x.gemm.wo_projection import WOProjectionMXFP8Weights
        from b12x.quantization.mxfp8 import MXFP8Rows

        if pending.static_wob is not None:
            wo_a = self.finish_wo_a_only(pending, dependencies)
            return self.assemble_wo_weights(wo_a, pending.static_wob)
        if getattr(pending, "deferred_unpack_args", None) is not None:
            pending = self.start_wo_b_unpack(pending, dependencies)
        self.wait_wob(pending, dependencies)
        g = self.geom
        wo_a = MXFP8Rows(
            values=pending.woa_vals_out.permute(1, 2, 0),
            scale_rows=None,
            scale_mma=pending.woa_sc_out.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
            values_tiled=None,
        )
        if pending.wob_vals_out is not None and pending.wob_sc_out is not None:
            wob_vals_out = pending.wob_vals_out
            wob_sc_out = pending.wob_sc_out
        else:
            dev = pending.wob_vals_bufs[0].device
            wob_vals_out = torch.empty((g.hidden_size, g.full_o_cols), dtype=torch.float8_e4m3fn, device=dev)
            wob_sc_out = torch.empty((1, g.wo_b_m_tiles, g.full_wo_b_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
            _weight_dma_unpack_wob(
                list(pending.wob_vals_bufs),
                list(pending.wob_sc_bufs),
                wob_vals_out,
                wob_sc_out,
                g.world,
                g.hidden_size,
                g.local_o_cols,
                g.full_o_cols,
                g.wo_b_m_tiles,
                g.local_wo_b_k_tiles,
                g.full_wo_b_k_tiles,
                pending.wob_packed,
                0,
                -1,
                pending.wob_asym,
            )
        wo_b = MXFP8Rows(
            values=wob_vals_out,
            scale_rows=None,
            scale_mma=wob_sc_out.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
            values_tiled=None,
        )
        return WOProjectionMXFP8Weights(
            wo_a=wo_a,
            wo_b=wo_b,
            groups=g.o_groups,
            group_width=g.group_width,
            rank=g.o_lora_rank,
            hidden=g.hidden_size,
            sfb_k_replicated=g.sfb_k_replicated,
        )

    def start_all(
        self,
        layer_index: int,
        dependencies: list[torch.Tensor],
        *,
        channel_token: torch.Tensor,
    ) -> PendingDS41AllGather:
        """Layer 0: launch all 3 tensors (``wq_b``, ``wo_a``, ``wo_b``) on ``aux``."""
        slot = self._layer_slot(layer_index)
        done_ev = slot.ev_all_done
        static_wob = slot.static_wob
        if static_wob is not None:
            keys = (("qb_vals", 0), ("qb_sc", 1), ("woa_vals", 2), ("woa_sc", 3))
            pairs = (("qb", "qb_vals", "qb_sc"), ("woa", "woa_vals", "woa_sc"))
        else:
            keys = (("qb_vals", 0), ("qb_sc", 1), ("woa_vals", 2), ("woa_sc", 3), ("wob_vals", 4), ("wob_sc", 5))
            pairs = (("qb", "qb_vals", "qb_sc"), ("woa", "woa_vals", "woa_sc"), ("wob", "wob_vals", "wob_sc"))
        allocated, used_packed, pack_bufs = self._launch_group(
            layer_index,
            keys,
            dependencies,
            channel_token=channel_token,
            done_ev=done_ev,
            packed_pairs=pairs,
        )
        return PendingDS41AllGather(
            layer_index=layer_index,
            qb_vals_bufs=allocated["qb_vals"],
            qb_sc_bufs=allocated["qb_sc"],
            woa_vals_bufs=allocated["woa_vals"],
            woa_sc_bufs=allocated["woa_sc"],
            wob_vals_bufs=allocated.get("wob_vals", ()),
            wob_sc_bufs=allocated.get("wob_sc", ()),
            done_ev=done_ev,
            qb_packed="qb" in used_packed,
            woa_packed="woa" in used_packed,
            wob_packed="wob" in used_packed,
            pack_bufs=pack_bufs,
            static_wob=static_wob,
        )

    def finish_all(
        self,
        pending: PendingDS41AllGather,
        dependencies: list[torch.Tensor],
    ) -> GatheredDS41AttentionWeights:
        """Join Layer 0 gather on ``main`` and unpack ``wq_b``, ``wo_a``, ``wo_b``."""
        from b12x.gemm.wo_projection import WOProjectionMXFP8Weights
        from b12x.quantization.mxfp8 import MXFP8Rows

        if self.use_aux_stream:
            wait_deps = [*dependencies, *pending.raw_buffers]
            _weight_event_wait(pending.all_buffers, wait_deps, pending.done_ev.handle)
        elif dependencies:
            _weight_order_after(pending.all_buffers, dependencies)
        g = self.geom
        dev = pending.qb_vals_bufs[0].device
        if pending.qb_packed:
            qb_vals_out = torch.empty((g.full_q_rows, g.q_lora_rank), dtype=torch.float8_e4m3fn, device=dev)
            qb_sc_out = torch.empty((1, g.full_q_m_tiles, g.q_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
            _weight_dma_unpack_qb(
                pending.qb_vals_bufs[0],
                qb_vals_out,
                qb_sc_out,
                g.world,
                g.full_q_rows,
                g.local_q_rows,
                g.q_lora_rank,
                g.full_q_m_tiles,
                g.local_q_m_tiles,
                g.q_k_tiles,
                0,
                -1,
                "qb" in self._asym_packed_keys,
            )
            q_b = _mxfp8_from_parts(
                qb_vals_out, qb_sc_out,
                in_features=g.q_lora_rank, padded_in_features=g.q_lora_rank, out_features=g.full_q_rows,
            )
        else:
            q_b = _unpack_qb(pending.qb_vals_bufs, pending.qb_sc_bufs, g)
        if pending.woa_packed:
            woa_vals_out = torch.empty((g.o_groups, g.o_lora_rank, g.group_width), dtype=torch.float8_e4m3fn, device=dev)
            woa_sc_out = torch.empty((g.o_groups, g.wo_a_m_tiles, g.wo_a_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
            _weight_dma_unpack_wo_a(
                list(pending.woa_vals_bufs),
                list(pending.woa_sc_bufs),
                [],
                [],
                woa_vals_out,
                woa_sc_out,
                g.world,
                g.o_groups,
                g.local_groups,
                g.local_groups,
                0,
                g.o_lora_rank,
                g.group_width,
                g.wo_a_m_tiles,
                g.wo_a_k_tiles,
                True,
                False,
                0,
                -1,
                "woa" in self._asym_packed_keys,
                -1,
                self.policy.vec_unpack_views3,
            )
            wo_a = MXFP8Rows(
                values=woa_vals_out.permute(1, 2, 0),
                scale_rows=None,
                scale_mma=woa_sc_out.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
                values_tiled=None,
            )
        else:
            wo_a = _unpack_wo_a(pending.woa_vals_bufs, pending.woa_sc_bufs, g)
        if pending.static_wob is not None:
            wo_b = pending.static_wob
        elif pending.wob_packed:
            wob_vals_out = torch.empty((g.hidden_size, g.full_o_cols), dtype=torch.float8_e4m3fn, device=dev)
            wob_sc_out = torch.empty((1, g.wo_b_m_tiles, g.full_wo_b_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
            _weight_dma_unpack_wob(
                list(pending.wob_vals_bufs),
                list(pending.wob_sc_bufs),
                wob_vals_out,
                wob_sc_out,
                g.world,
                g.hidden_size,
                g.local_o_cols,
                g.full_o_cols,
                g.wo_b_m_tiles,
                g.local_wo_b_k_tiles,
                g.full_wo_b_k_tiles,
                True,
                0,
                -1,
                "wob" in self._asym_packed_keys,
            )
            wo_b = MXFP8Rows(
                values=wob_vals_out,
                scale_rows=None,
                scale_mma=wob_sc_out.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
                values_tiled=None,
            )
        else:
            wo_b = _unpack_wo_b(pending.wob_vals_bufs, pending.wob_sc_bufs, g)
        return GatheredDS41AttentionWeights(
            q_b=q_b,
            output=WOProjectionMXFP8Weights(
                wo_a=wo_a, wo_b=wo_b, groups=g.o_groups, group_width=g.group_width,
                rank=g.o_lora_rank, hidden=g.hidden_size, sfb_k_replicated=g.sfb_k_replicated,
            ),
        )

    def start_qb_woa(
        self,
        layer_index: int,
        dependencies: list[torch.Tensor],
        *,
        channel_token: torch.Tensor,
        out_qb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> PendingDS41QbWoaGather:
        """Window 1 (during FFN A): launch ``L+1`` ``wq_b`` + Window-1 ``wo_a`` groups on ``aux``."""
        slot = self._layer_slot(layer_index)
        done_ev = slot.ev_qb_woa_done
        g = self.geom
        dev = slot.views[0].device
        woa_v_key = "woa_vals_w1" if self.woa_w2_groups > 0 else "woa_vals"
        woa_s_key = "woa_sc_w1" if self.woa_w2_groups > 0 else "woa_sc"
        woa_pkey = "woa_w1" if self.woa_w2_groups > 0 else "woa"
        qb_coalesced = "qb" in self._packed_ops
        eff_out_qb = self._bound_out_qb(layer_index) if out_qb is None else out_qb
        if qb_coalesced:
            if eff_out_qb is not None:
                qb_vals_out, qb_sc_out = eff_out_qb
            else:
                qb_vals_out = torch.empty((g.full_q_rows, g.q_lora_rank), dtype=torch.float8_e4m3fn, device=dev)
                qb_sc_out = torch.empty((1, g.full_q_m_tiles, g.q_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
        else:
            qb_vals_out = qb_sc_out = None
        if self._prepack_woa_split:
            launch_keys = (("qb_vals", 0), ("qb_sc", 1), (woa_v_key, 2))
            launch_pairs = (("qb", "qb_vals", "qb_sc"),)
        else:
            launch_keys = (("qb_vals", 0), ("qb_sc", 1), (woa_v_key, 2), (woa_s_key, 3))
            launch_pairs = (("qb", "qb_vals", "qb_sc"), (woa_pkey, woa_v_key, woa_s_key))
        direct_out_qb = bool(
            not qb_coalesced and eff_out_qb is not None and self._can_direct_gather_qb(eff_out_qb, device=dev)
        )
        dst_overrides = (
            {"qb_vals": (eff_out_qb[0],), "qb_sc": (eff_out_qb[1],)}
            if direct_out_qb
            else None
        )
        allocated, used_packed, pack_bufs = self._launch_group(
            layer_index,
            launch_keys,
            dependencies,
            channel_token=channel_token,
            done_ev=None if qb_coalesced else done_ev,
            packed_pairs=launch_pairs,
            dst_overrides=dst_overrides,
        )
        if qb_coalesced:
            _weight_dma_unpack_qb(
                allocated["qb_vals"][0],
                qb_vals_out,
                qb_sc_out,
                g.world,
                g.full_q_rows,
                g.local_q_rows,
                g.q_lora_rank,
                g.full_q_m_tiles,
                g.local_q_m_tiles,
                g.q_k_tiles,
                self.stream_handle,
                done_ev.handle if self.use_aux_stream else -1,
                "qb" in self._asym_packed_keys,
            )
        if direct_out_qb:
            return PendingDS41QbWoaGather(
                layer_index=layer_index,
                qb_vals_bufs=(),
                qb_sc_bufs=(),
                woa_vals_bufs=allocated[woa_v_key],
                woa_sc_bufs=allocated.get(woa_s_key, ()),
                done_ev=done_ev,
                qb_packed=False,
                woa_packed=woa_pkey in used_packed,
                qb_vals_out=eff_out_qb[0],
                qb_sc_out=eff_out_qb[1],
                pack_bufs=pack_bufs,
            )
        return PendingDS41QbWoaGather(
            layer_index=layer_index,
            qb_vals_bufs=allocated["qb_vals"],
            qb_sc_bufs=allocated["qb_sc"],
            woa_vals_bufs=allocated[woa_v_key],
            woa_sc_bufs=allocated.get(woa_s_key, ()),
            done_ev=done_ev,
            qb_packed="qb" in used_packed,
            woa_packed=woa_pkey in used_packed,
            qb_vals_out=qb_vals_out,
            qb_sc_out=qb_sc_out,
            pack_bufs=pack_bufs,
            copy_out_qb=None if qb_coalesced else eff_out_qb,
        )

    def wait_qb_woa(
        self,
        pending: PendingDS41QbWoaGather,
        dependencies: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """Join Window 1 (``wq_b`` + ``wo_a``) on ``main`` strictly before ``p_mlp_a`` launches."""
        bufs = pending.all_buffers
        if self.use_aux_stream:
            wait_deps = [*dependencies, *pending.raw_buffers]
            _weight_event_wait(bufs, wait_deps, pending.done_ev.handle)
        elif dependencies:
            _weight_order_after(bufs, dependencies)
        return bufs

    def start_wob(
        self,
        layer_index: int,
        dependencies: list[torch.Tensor],
        *,
        channel_token: torch.Tensor,
        pending_qb_woa: PendingDS41QbWoaGather | None = None,
        out_woa: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> PendingDS41WobGather:
        """Window 2 (during FFN B): launch ``L+1`` tail ``wo_a`` + ``wo_b`` + async ``wo_a``/``wo_b`` unpack on ``aux``."""
        slot = self._layer_slot(layer_index)
        done_ev = slot.ev_wob_done
        dev = slot.views[4].device
        g = self.geom
        static_wob = slot.static_wob
        eff_out_woa = self._bound_out_woa(layer_index) if out_woa is None else out_woa
        if static_wob is not None:
            async_woa = pending_qb_woa is not None
            if async_woa:
                if eff_out_woa is not None:
                    woa_vals_out, woa_sc_out = eff_out_woa
                else:
                    woa_vals_out = torch.empty((g.o_groups, g.o_lora_rank, g.group_width), dtype=torch.float8_e4m3fn, device=dev)
                    woa_sc_out = torch.empty((g.o_groups, g.wo_a_m_tiles, g.wo_a_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
            else:
                woa_vals_out = woa_sc_out = None
            allocated: dict[str, tuple[torch.Tensor, ...]] = {}
            used_packed: set[str] = set()
            pack_bufs: tuple[torch.Tensor, ...] = ()
            woa_w2_pkey = "woa_w2_all_sc" if self._prepack_woa_split else "woa_w2"
            if self.woa_w2_groups > 0:
                allocated, used_packed, pack_bufs = self._launch_group(
                    layer_index,
                    (("woa_vals_w2", 2), ("woa_sc_w2", 3)),
                    dependencies,
                    channel_token=channel_token,
                    done_ev=None if async_woa else done_ev,
                    packed_pairs=((woa_w2_pkey, "woa_vals_w2", "woa_sc_w2"),),
                )
            woa_w2_packed = woa_w2_pkey in used_packed
            extra_raw: tuple[torch.Tensor, ...] = ()
            woa_waited = False
            if async_woa:
                if self.woa_w2_groups == 0:
                    # No Window-2 DMA ran on aux (so no main->aux handoff event was recorded);
                    # order outputs after dependencies and unpack synchronously on main.
                    if dependencies:
                        _weight_order_after([woa_vals_out, woa_sc_out], dependencies)
                    unpack_stream = 0
                    unpack_done_ev = -1
                    woa_waited = True
                else:
                    unpack_stream = self.stream_handle
                    unpack_done_ev = done_ev.handle if self.use_aux_stream else -1
                _weight_dma_unpack_wo_a(
                    list(pending_qb_woa.woa_vals_bufs),
                    list(pending_qb_woa.woa_sc_bufs),
                    list(allocated.get("woa_vals_w2", ())),
                    list(allocated.get("woa_sc_w2", ())),
                    woa_vals_out,
                    woa_sc_out,
                    g.world,
                    g.o_groups,
                    g.local_groups,
                    self.woa_w1_groups,
                    self.woa_w2_groups,
                    g.o_lora_rank,
                    g.group_width,
                    g.wo_a_m_tiles,
                    g.wo_a_k_tiles,
                    pending_qb_woa.woa_packed,
                    woa_w2_packed,
                    unpack_stream,
                    unpack_done_ev,
                    (woa_w2_packed and (woa_w2_pkey in self._asym_packed_keys))
                    or (self.woa_w2_groups == 0 and pending_qb_woa.woa_packed and ("woa" in self._asym_packed_keys)),
                    -1,
                    self.policy.vec_unpack_views3,
                )
                if not woa_waited:
                    extra_raw = (*pending_qb_woa.woa_vals_bufs, *pending_qb_woa.woa_sc_bufs)
            return PendingDS41WobGather(
                layer_index=layer_index,
                wob_vals_bufs=(),
                wob_sc_bufs=(),
                done_ev=done_ev,
                woa_vals_bufs=allocated.get("woa_vals_w2", ()),
                woa_sc_bufs=allocated.get("woa_sc_w2", ()),
                wob_vals_out=None,
                wob_sc_out=None,
                woa_vals_out=woa_vals_out,
                woa_sc_out=woa_sc_out,
                woa_packed=woa_w2_packed,
                wob_packed=False,
                woa_pack_bufs=(*pack_bufs, *extra_raw),
                static_wob=static_wob,
                woa_waited=woa_waited,
            )
        # Allocate contiguous unpacked outputs BEFORE the handoff event in _launch_group
        # so Inductor orders aux writes strictly after any prior flat-pool reuse.
        wob_vals_out = torch.empty((g.hidden_size, g.full_o_cols), dtype=torch.float8_e4m3fn, device=dev)
        wob_sc_out = torch.empty((1, g.wo_b_m_tiles, g.full_wo_b_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
        async_woa = pending_qb_woa is not None
        if async_woa:
            if eff_out_woa is not None:
                woa_vals_out, woa_sc_out = eff_out_woa
            else:
                woa_vals_out = torch.empty((g.o_groups, g.o_lora_rank, g.group_width), dtype=torch.float8_e4m3fn, device=dev)
                woa_sc_out = torch.empty((g.o_groups, g.wo_a_m_tiles, g.wo_a_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
        else:
            woa_vals_out = woa_sc_out = None
        keys = (
            (("woa_vals_w2", 2), ("woa_sc_w2", 3), ("wob_vals", 4), ("wob_sc", 5))
            if self.woa_w2_groups > 0
            else (("wob_vals", 4), ("wob_sc", 5))
        )
        woa_w2_pkey = "woa_w2_all_sc" if self._prepack_woa_split else "woa_w2"
        packed_pairs = (
            ((woa_w2_pkey, "woa_vals_w2", "woa_sc_w2"), ("wob", "wob_vals", "wob_sc"))
            if self.woa_w2_groups > 0
            else (("wob", "wob_vals", "wob_sc"),)
        )
        allocated, used_packed, pack_bufs = self._launch_group(
            layer_index,
            keys,
            dependencies,
            channel_token=channel_token,
            done_ev=None,
            packed_pairs=packed_pairs,
        )
        woa_w2_packed = woa_w2_pkey in used_packed
        wob_packed = "wob" in used_packed
        extra_raw: tuple[torch.Tensor, ...] = ()
        if async_woa:
            _weight_dma_unpack_wo_a(
                list(pending_qb_woa.woa_vals_bufs),
                list(pending_qb_woa.woa_sc_bufs),
                list(allocated.get("woa_vals_w2", ())),
                list(allocated.get("woa_sc_w2", ())),
                woa_vals_out,
                woa_sc_out,
                g.world,
                g.o_groups,
                g.local_groups,
                self.woa_w1_groups,
                self.woa_w2_groups,
                g.o_lora_rank,
                g.group_width,
                g.wo_a_m_tiles,
                g.wo_a_k_tiles,
                pending_qb_woa.woa_packed,
                woa_w2_packed,
                self.stream_handle,
                -1,
                (woa_w2_packed and (woa_w2_pkey in self._asym_packed_keys))
                or (self.woa_w2_groups == 0 and pending_qb_woa.woa_packed and ("woa" in self._asym_packed_keys)),
                -1,
                self.policy.vec_unpack_views3,
            )
            extra_raw = (*pending_qb_woa.woa_vals_bufs, *pending_qb_woa.woa_sc_bufs)
        _weight_dma_unpack_wob(
            list(allocated["wob_vals"]),
            list(allocated["wob_sc"]),
            wob_vals_out,
            wob_sc_out,
            g.world,
            g.hidden_size,
            g.local_o_cols,
            g.full_o_cols,
            g.wo_b_m_tiles,
            g.local_wo_b_k_tiles,
            g.full_wo_b_k_tiles,
            wob_packed,
            self.stream_handle,
            done_ev.handle if self.use_aux_stream else -1,
            wob_packed and ("wob" in self._asym_packed_keys),
        )
        return PendingDS41WobGather(
            layer_index=layer_index,
            wob_vals_bufs=allocated["wob_vals"],
            wob_sc_bufs=allocated["wob_sc"],
            done_ev=done_ev,
            woa_vals_bufs=allocated.get("woa_vals_w2", ()),
            woa_sc_bufs=allocated.get("woa_sc_w2", ()),
            wob_vals_out=wob_vals_out,
            wob_sc_out=wob_sc_out,
            woa_vals_out=woa_vals_out,
            woa_sc_out=woa_sc_out,
            woa_packed=woa_w2_packed,
            wob_packed=wob_packed,
            pack_bufs=pack_bufs,
            extra_raw_bufs=extra_raw,
        )

    def wait_wob(
        self,
        pending: PendingDS41WobGather,
        dependencies: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """Join Window 2 (``wo_b`` + async unpack) on ``main`` strictly before ``p_mlp_b`` launches.

        Terminal for deferred-unpack handles (``deferred_unpack_args is not None``): because
        ``PendingDS41WobGather`` is frozen, callers that subsequently pass the handle to
        :meth:`finish_wo`, :meth:`finish_wo_b_only`, or :meth:`finish_wo_only` must invoke
        ``pending = start_wo_b_unpack(pending, deps)`` first or call ``finish_*`` directly.
        """
        if pending.static_wob is not None and not pending.woa_buffers:
            return []
        if getattr(pending, "deferred_unpack_args", None) is not None:
            pending = self.start_wo_b_unpack(pending, dependencies)
        bufs = pending.all_buffers
        if pending.static_wob is not None and getattr(pending, "woa_waited", False):
            if dependencies:
                _weight_order_after(bufs, dependencies)
            return bufs
        if self.use_aux_stream:
            if (
                pending.woa_done_ev is not None
                and pending.woa_done_ev is not pending.done_ev
                and pending.woa_buffers
            ):
                _weight_event_wait(
                    pending.woa_buffers,
                    [*dependencies, *pending.raw_woa_buffers],
                    pending.woa_done_ev.handle,
                )
                if pending.wob_buffers:
                    _weight_event_wait(
                        pending.wob_buffers,
                        [*dependencies, *pending.raw_wob_only_buffers],
                        pending.done_ev.handle,
                    )
            else:
                wait_deps = [*dependencies, *pending.raw_wob_buffers]
                _weight_event_wait(bufs, wait_deps, pending.done_ev.handle)
        elif dependencies:
            _weight_order_after(bufs, dependencies)
        return bufs

    def unpack_layer(
        self,
        pending_qb_woa: PendingDS41QbWoaGather,
        pending_wob: PendingDS41WobGather,
        *,
        order_after: list[torch.Tensor] = (),
    ) -> GatheredDS41AttentionWeights:
        """Assemble ``L+1`` weights on ``main`` (zero-copy when ``q_b``/``wo_a``/``wo_b`` unpacked on ``aux``)."""
        from b12x.gemm.wo_projection import WOProjectionMXFP8Weights
        from b12x.quantization.mxfp8 import MXFP8Rows

        if order_after:
            _weight_order_after(pending_wob.all_buffers, list(order_after))
        g = self.geom
        if pending_qb_woa.qb_vals_out is not None and pending_qb_woa.qb_sc_out is not None:
            q_b = _mxfp8_from_parts(
                pending_qb_woa.qb_vals_out,
                pending_qb_woa.qb_sc_out,
                in_features=g.q_lora_rank,
                padded_in_features=g.q_lora_rank,
                out_features=g.full_q_rows,
                scale_rows=None,
            )
        else:
            q_b = _unpack_qb(
                pending_qb_woa.qb_vals_bufs,
                pending_qb_woa.qb_sc_bufs,
                g,
                out=pending_qb_woa.copy_out_qb,
            )
        if pending_wob.woa_vals_out is not None and pending_wob.woa_sc_out is not None:
            wo_a = MXFP8Rows(
                values=pending_wob.woa_vals_out.permute(1, 2, 0),
                scale_rows=None,
                scale_mma=pending_wob.woa_sc_out.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
                values_tiled=None,
            )
        elif pending_qb_woa.woa_packed or pending_wob.woa_packed:
            dev = pending_qb_woa.woa_vals_bufs[0].device
            woa_vals_out = torch.empty((g.o_groups, g.o_lora_rank, g.group_width), dtype=torch.float8_e4m3fn, device=dev)
            woa_sc_out = torch.empty((g.o_groups, g.wo_a_m_tiles, g.wo_a_k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
            woa_asym = (
                (pending_wob.woa_packed and ("woa_w2_all_sc" in self._asym_packed_keys))
                or (self.woa_w2_groups == 0 and pending_qb_woa.woa_packed and ("woa" in self._asym_packed_keys))
            )
            _weight_dma_unpack_wo_a(
                list(pending_qb_woa.woa_vals_bufs),
                list(pending_qb_woa.woa_sc_bufs),
                list(pending_wob.woa_vals_bufs),
                list(pending_wob.woa_sc_bufs),
                woa_vals_out,
                woa_sc_out,
                g.world,
                g.o_groups,
                g.local_groups,
                self.woa_w1_groups,
                self.woa_w2_groups,
                g.o_lora_rank,
                g.group_width,
                g.wo_a_m_tiles,
                g.wo_a_k_tiles,
                pending_qb_woa.woa_packed,
                pending_wob.woa_packed,
                0,
                -1,
                woa_asym,
                -1,
                self.policy.vec_unpack_views3,
            )
            wo_a = MXFP8Rows(
                values=woa_vals_out.permute(1, 2, 0),
                scale_rows=None,
                scale_mma=woa_sc_out.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
                values_tiled=None,
            )
        else:
            wo_a = _unpack_wo_a(
                pending_qb_woa.woa_vals_bufs + pending_wob.woa_vals_bufs,
                pending_qb_woa.woa_sc_bufs + pending_wob.woa_sc_bufs,
                g,
            )
        if pending_wob.static_wob is not None:
            wo_b = pending_wob.static_wob
        elif pending_wob.wob_vals_out is not None and pending_wob.wob_sc_out is not None:
            wo_b = MXFP8Rows(
                values=pending_wob.wob_vals_out,
                scale_rows=None,
                scale_mma=pending_wob.wob_sc_out.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
                values_tiled=None,
            )
        else:
            wo_b = _unpack_wo_b(pending_wob.wob_vals_bufs, pending_wob.wob_sc_bufs, g)
        output = WOProjectionMXFP8Weights(
            wo_a=wo_a,
            wo_b=wo_b,
            groups=g.o_groups,
            group_width=g.group_width,
            rank=g.o_lora_rank,
            hidden=g.hidden_size,
            sfb_k_replicated=g.sfb_k_replicated,
        )
        return GatheredDS41AttentionWeights(q_b=q_b, output=output)

    def gather_sync(
        self,
        layer_index: int,
        *,
        channel_token: torch.Tensor | None = None,
    ) -> GatheredDS41AttentionWeights:
        """Synchronous full-layer gather on the current stream (fallback / testing)."""
        slot = self._layer_slot(layer_index)
        views = slot.views
        token = (
            torch.empty(1, dtype=torch.int32, device=views[0].device)
            if channel_token is None else channel_token
        )
        allocated: dict[str, tuple[torch.Tensor, ...]] = {}
        static_wob = slot.static_wob
        keys = (
            (("qb_vals", 0), ("qb_sc", 1), ("woa_vals", 2), ("woa_sc", 3))
            if static_wob is not None
            else (("qb_vals", 0), ("qb_sc", 1), ("woa_vals", 2), ("woa_sc", 3), ("wob_vals", 4), ("wob_sc", 5))
        )
        for key, view_idx in keys:
            src_full = views[view_idx]
            bufs = []
            for r0, r1, op in self._tensor_ops[key]:
                buf = torch.empty(op.dst_shape, dtype=torch.bfloat16, device=src_full.device)
                _weight_gather_slice(src_full[r0:r1], buf, token, op.handle)
                bufs.append(buf)
            allocated[key] = tuple(bufs)
        if static_wob is not None:
            from b12x.gemm.wo_projection import WOProjectionMXFP8Weights

            q_b = _unpack_qb(allocated["qb_vals"], allocated["qb_sc"], self.geom)
            wo_a = _unpack_wo_a(allocated["woa_vals"], allocated["woa_sc"], self.geom)
            output = WOProjectionMXFP8Weights(
                wo_a=wo_a,
                wo_b=static_wob,
                groups=self.geom.o_groups,
                group_width=self.geom.group_width,
                rank=self.geom.o_lora_rank,
                hidden=self.geom.hidden_size,
                sfb_k_replicated=self.geom.sfb_k_replicated,
            )
            return GatheredDS41AttentionWeights(q_b=q_b, output=output)
        return _assemble_ds41_weights(
            allocated["qb_vals"], allocated["qb_sc"],
            allocated["woa_vals"], allocated["woa_sc"],
            allocated["wob_vals"], allocated["wob_sc"],
            self.geom,
        )


class _BoundLayerWeightGather(DS41AttentionWeightGatherer):
    """Stage-shareable facade over :class:`DS41AttentionWeightGatherer` for one ``(cur_layer, next_layer)`` pair.

    Exposes only constant slot indices (``BOUND_CUR_LAYER = 0``, ``BOUND_NEXT_LAYER = 1``), rebased
    zero-offset layer shard views, ``*handle`` event/op slots, and optional preallocated destination
    buffers (``out_qb``, ``out_woa``) so TorchDynamo never specializes on ``layer_index`` across
    staged row-sharded DMA encoder layers ``L1..L19``.
    """

    def __init__(
        self,
        gatherer: DS41AttentionWeightGatherer,
        *,
        cur_layer: int,
        next_layer: int | None = None,
        out_qb: tuple[torch.Tensor, torch.Tensor] | None = None,
        out_woa: tuple[torch.Tensor, torch.Tensor] | None = None,
        out_cur_qb: tuple[torch.Tensor, torch.Tensor] | None = None,
        out_cur_woa: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        self.policy = gatherer.policy
        self.world = gatherer.world
        self.device = gatherer.device
        self.geom = gatherer.geom
        self.max_shard_bytes = gatherer.max_shard_bytes
        self.slice_plan = gatherer.slice_plan
        self.is_roce = gatherer.is_roce
        self.prepack_enabled = gatherer.prepack_enabled
        self.stream_handle = gatherer.stream_handle
        self.use_aux_stream = gatherer.use_aux_stream
        self._unpack_stream_handle = gatherer._unpack_stream_handle
        self.woa_w1_groups = gatherer.woa_w1_groups
        self.woa_w2_groups = gatherer.woa_w2_groups
        self.window_slice_plan = gatherer.window_slice_plan
        self._prepack_woa_split = gatherer._prepack_woa_split
        self.asym_enabled = gatherer.asym_enabled
        self.scratch_views_enabled = gatherer.scratch_views_enabled
        self._asym_packed_keys = gatherer._asym_packed_keys
        self.segmented_dma_enabled = gatherer.segmented_dma_enabled
        self.wg_decouple_wob = gatherer.wg_decouple_wob
        self._wob_double_buf_static = gatherer._wob_double_buf_static
        self._woa_views3_static = gatherer._woa_views3_static
        self._use_all_gather_to_dst = gatherer._use_all_gather_to_dst
        self._asym_segmented_keys = gatherer._asym_segmented_keys
        self._asym_compact_bytes = gatherer._asym_compact_bytes
        self._tensor_ops = gatherer._tensor_ops
        self._packed_ops = gatherer._packed_ops
        self.supports_zero_sm_wo_a = gatherer.supports_zero_sm_wo_a
        self._phased_wob_asym = gatherer._phased_wob_asym
        self._phased_wob_op = gatherer._phased_wob_op
        self._ev_handoff = gatherer._ev_handoff

        self._cur = gatherer._layer_slots[cur_layer].rebased()
        self._nxt = None if next_layer is None else gatherer._layer_slots[next_layer].rebased()
        self.is_bound_layer = True
        self.has_next_layer = next_layer is not None
        self.out_qb = out_qb
        self.out_woa = out_woa
        self.out_cur_qb = out_cur_qb
        self.out_cur_woa = out_cur_woa

        rep_wob: dict[int, object] = {}
        if self._cur.static_wob is not None:
            rep_wob[BOUND_CUR_LAYER] = self._cur.static_wob
        if self._nxt is not None and self._nxt.static_wob is not None:
            rep_wob[BOUND_NEXT_LAYER] = self._nxt.static_wob
        self.replicated_wob = rep_wob
        self.all_wob_replicated = bool(
            self._cur.static_wob is not None
            and (self._nxt is None or self._nxt.static_wob is not None)
        )

    def functional(self, *, session=None):
        raise TypeError(
            "_BoundLayerWeightGather is a per-layer forward facade; "
            "call functional() on the parent DS41AttentionWeightGatherer"
        )

    def register_parallel(self, session) -> None:
        raise TypeError(
            "_BoundLayerWeightGather is a per-layer forward facade; "
            "call register_parallel() on the parent DS41AttentionWeightGatherer"
        )

    def bind_layer(self, cur_layer: int, next_layer: int | None = None, **kwargs):
        raise TypeError(
            "_BoundLayerWeightGather is already bound to a layer pair; "
            "call bind_layer() on the parent DS41AttentionWeightGatherer"
        )

    def _layer_slot(self, layer_index: int) -> _BoundLayerSlot:
        if layer_index == BOUND_CUR_LAYER or layer_index == "cur":
            return self._cur
        if layer_index == BOUND_NEXT_LAYER or layer_index == "next":
            if self._nxt is None:
                raise ValueError("_BoundLayerWeightGather has no bound next_layer")
            return self._nxt
        raise ValueError(
            f"_BoundLayerWeightGather expects BOUND_CUR_LAYER (0) or BOUND_NEXT_LAYER (1), got {layer_index!r}"
        )

    def _bound_out_qb(self, layer_index: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        if layer_index == BOUND_NEXT_LAYER or layer_index == "next":
            return self.out_qb
        if layer_index == BOUND_CUR_LAYER or layer_index == "cur":
            return self.out_cur_qb
        return None

    def _bound_out_woa(self, layer_index: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        if layer_index == BOUND_NEXT_LAYER or layer_index == "next":
            return self.out_woa
        if layer_index == BOUND_CUR_LAYER or layer_index == "cur":
            return self.out_cur_woa
        return None

    def make_cur_phased_qb(
        self,
        qb_vals: torch.Tensor,
        qb_sc: torch.Tensor,
        *,
        woa_vals: torch.Tensor | None = None,
        woa_sc: torch.Tensor | None = None,
        woa_waited: bool = False,
    ) -> PhasedDS41Qb:
        """Wrap carried unpacked ``q_b`` (and optional prefetched ``wo_a``) into ``PhasedDS41Qb(BOUND_CUR_LAYER, ...)``."""
        g = self.geom
        q_b = _mxfp8_from_parts(
            qb_vals,
            qb_sc,
            in_features=g.q_lora_rank,
            padded_in_features=g.q_lora_rank,
            out_features=g.full_q_rows,
            scale_rows=None,
        )
        pending_wo = None
        pending_woa = None
        if woa_vals is not None and woa_sc is not None:
            if self._cur.static_wob is not None:
                pending_wo = PendingDS41WobGather(
                    layer_index=BOUND_CUR_LAYER,
                    wob_vals_bufs=(),
                    wob_sc_bufs=(),
                    done_ev=self._cur.ev_woa_done,
                    woa_vals_bufs=(),
                    woa_sc_bufs=(),
                    wob_vals_out=None,
                    wob_sc_out=None,
                    woa_vals_out=woa_vals,
                    woa_sc_out=woa_sc,
                    woa_packed=True,
                    wob_packed=False,
                    woa_done_ev=self._cur.ev_woa_done,
                    static_wob=self._cur.static_wob,
                    woa_waited=bool(woa_waited),
                )
            else:
                pending_woa = PendingDS41WoaGather(
                    layer_index=BOUND_CUR_LAYER,
                    woa_vals_bufs=(),
                    woa_sc_bufs=(),
                    done_ev=self._cur.ev_woa_done,
                    woa_packed=True,
                    woa_vals_out=woa_vals,
                    woa_sc_out=woa_sc,
                )
        return PhasedDS41Qb(
            layer_index=BOUND_CUR_LAYER,
            q_b=q_b,
            pending_wo=pending_wo,
            pending_woa=pending_woa,
        )
