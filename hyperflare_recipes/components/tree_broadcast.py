# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused rank-zero tree broadcast, verify-metadata/prologue packing, and hybrid tree+chain width planning."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .collectives import (
    PreparedAllGather,
    allgather_is_rank_major,
    fixed_channel_fp32_words,
)
from .litetree import DraftTreeBatch, compute_tree_depth_survival_confidence
from .paged_batch import Metadata
from .prediction_carry import DEFAULT_MASK_TOKEN_ID

DEFAULT_TREE_WIDTHS: tuple[int, ...] = (8, 6)
DEFAULT_NARROW_CHAIN_WIDTHS: tuple[int, ...] = (3, 2)
DEFAULT_BRIDGE_CHAIN_WIDTHS: tuple[int, ...] = (4, 5)
DEFAULT_MAX_TREE_BATCH: int = 2


@dataclass(frozen=True)
class HybridTreeCatalogConfig:
    """Explicit configuration for hybrid tree + linear-chain speculative graph catalogs."""

    tree_widths: tuple[int, ...] = DEFAULT_TREE_WIDTHS
    narrow_chain_widths: tuple[int, ...] = DEFAULT_NARROW_CHAIN_WIDTHS
    bridge_chain_widths: tuple[int, ...] = DEFAULT_BRIDGE_CHAIN_WIDTHS
    max_tree_batch: int = DEFAULT_MAX_TREE_BATCH


def resolve_hybrid_tree_widths(
    batch: int,
    *,
    max_width: int,
    tree_widths: tuple[int, ...] = DEFAULT_TREE_WIDTHS,
    narrow_chain_widths: tuple[int, ...] = DEFAULT_NARROW_CHAIN_WIDTHS,
    bridge_chain_widths: tuple[int, ...] = DEFAULT_BRIDGE_CHAIN_WIDTHS,
    max_tree_batch: int = DEFAULT_MAX_TREE_BATCH,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return ``(tree_widths, chain_widths)`` for a batch size in a hybrid tree+chain catalog.

    For ``batch > max_tree_batch``, returns ``((), ())`` so the caller registers standard linear
    chains only. For ``batch == 1``, includes ``bridge_chain_widths`` (default ``(4, 5)``) to
    bridge narrow linear chains (``(3, 2)``) to wide trees (``(8, 6)``) without a width cliff.
    Pass ``bridge_chain_widths=()`` to disable bridge rungs explicitly.
    """
    b = int(batch)
    cap = int(max_width)
    if b < 1 or cap < 2 or b > int(max_tree_batch):
        return (), ()
    selected_trees = tuple(
        w
        for w in sorted(set(int(x) for x in tree_widths), reverse=True)
        if 2 <= w <= cap
    )
    if not selected_trees and cap >= 4:
        selected_trees = (cap,)
    tree_set = set(selected_trees)
    chain_candidates = (
        (*narrow_chain_widths, *bridge_chain_widths) if b == 1 else narrow_chain_widths
    )
    selected_chains = tuple(
        w
        for w in sorted(set(int(x) for x in chain_candidates), reverse=True)
        if 2 <= w <= cap and w not in tree_set
    )
    if not selected_trees and not selected_chains:
        selected_trees = (cap,)
    return selected_trees, selected_chains


def tree_broadcast_words_per_row(width: int, confidence_width: int = 0) -> int:
    """Return packed 32-bit word count per batch row for ``PreparedTreeBroadcast``."""
    w = int(width)
    cw = max(0, int(confidence_width))
    if w < 1:
        raise ValueError(f"Tree broadcast width must be >= 1, got {w}")
    # Layout per batch row: [length, selected_budget, root_pos_lo, root_pos_hi,
    # tokens(W), parents(W), depths(W), reach_probs(W), conf_reach_probs(CW), conf_depths(CW)].
    return 4 + 4 * w + 2 * cw


def create_tree_broadcast_runtime(
    group,
    device,
    *,
    max_batch: int = 2,
    max_width: int = 16,
    max_confidence_width: int = 16,
    ipc=None,
):
    """Allocate a dedicated PCIe all-gather channel sized for ``PreparedTreeBroadcast``."""
    import torch.distributed as dist

    from .collectives import create_all_gather_runtime

    world_size = dist.get_world_size(group)
    words = int(max_batch) * tree_broadcast_words_per_row(
        max_width, max_confidence_width
    )
    # DcpAllToAll column partitions require 64-BF16-column alignment per rank (32 FP32 words).
    bf16_per_rank = triton.cdiv(words * 2, 64) * 64
    return create_all_gather_runtime(
        group,
        device,
        max_rows=1,
        columns=bf16_per_rank * world_size,
        ipc=ipc,
    )


@triton.jit
def _rank0_gather_word_offset(
    flat_idx, PACKET_ROW_WORDS: tl.constexpr, WORLD: tl.constexpr
):
    """Map logical flat word index into rank 0's slice of a ``[rows, WORLD * PACKET_ROW_WORDS]`` gather buffer."""
    return (flat_idx // PACKET_ROW_WORDS) * (WORLD * PACKET_ROW_WORDS) + (
        flat_idx % PACKET_ROW_WORDS
    )


@triton.jit
def _tree_broadcast_pack_kernel(
    Tokens,
    Parents,
    Depths,
    Positions,
    Lengths,
    ReachProbs,
    SelectedBudget,
    ConfReachProbs,
    ConfDepths,
    Packet,
    W: tl.constexpr,
    BW: tl.constexpr,
    CW: tl.constexpr,
    BCW: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    TOTAL_WORDS: tl.constexpr,
    PACKET_TOTAL_WORDS: tl.constexpr,
    HAS_REACH: tl.constexpr,
    HAS_SEL_BUDGET: tl.constexpr,
    HAS_CONF: tl.constexpr,
):
    """Pack a ``DraftTreeBatch`` into a contiguous 32-bit word slab inside an FP32 transport buffer."""
    b = tl.program_id(0).to(tl.int64)
    pkt_i32 = Packet.to(tl.pointer_type(tl.int32))
    base = b * ROW_STRIDE

    length = tl.load(Lengths + b).to(tl.int32)
    sel_bud = (
        tl.load(SelectedBudget + b).to(tl.int32)
        if HAS_SEL_BUDGET
        else tl.full((), 0, dtype=tl.int32)
    )
    root_pos = tl.load(Positions + b * W).to(tl.int64)
    rp_lo = (root_pos & 0xFFFFFFFF).to(tl.uint32).to(tl.int32, bitcast=True)
    rp_hi = ((root_pos >> 32) & 0xFFFFFFFF).to(tl.uint32).to(tl.int32, bitcast=True)

    tl.store(pkt_i32 + base + 0, length)
    tl.store(pkt_i32 + base + 1, sel_bud)
    tl.store(pkt_i32 + base + 2, rp_lo)
    tl.store(pkt_i32 + base + 3, rp_hi)

    n = tl.arange(0, BW)
    nm = n < W
    tok = tl.load(Tokens + b * W + n, mask=nm, other=0).to(tl.int32)
    par = tl.load(Parents + b * W + n, mask=nm, other=-1).to(tl.int32)
    dep = tl.load(Depths + b * W + n, mask=nm, other=-1).to(tl.int32)
    tl.store(pkt_i32 + base + 4 + n, tok, mask=nm)
    tl.store(pkt_i32 + base + 4 + W + n, par, mask=nm)
    tl.store(pkt_i32 + base + 4 + 2 * W + n, dep, mask=nm)

    if HAS_REACH:
        rp = (
            tl.load(ReachProbs + b * W + n, mask=nm, other=0.0)
            .to(tl.float32)
            .to(tl.int32, bitcast=True)
        )
        tl.store(pkt_i32 + base + 4 + 3 * W + n, rp, mask=nm)
    else:
        tl.store(pkt_i32 + base + 4 + 3 * W + n, 0, mask=nm)

    if HAS_CONF:
        cn = tl.arange(0, BCW)
        cnm = cn < CW
        crp = (
            tl.load(ConfReachProbs + b * CW + cn, mask=cnm, other=0.0)
            .to(tl.float32)
            .to(tl.int32, bitcast=True)
        )
        cdep = tl.load(ConfDepths + b * CW + cn, mask=cnm, other=-1).to(tl.int32)
        tl.store(pkt_i32 + base + 4 + 4 * W + cn, crp, mask=cnm)
        tl.store(pkt_i32 + base + 4 + 4 * W + CW + cn, cdep, mask=cnm)

    if PACKET_TOTAL_WORDS > TOTAL_WORDS:
        if b == 0:
            for p0 in tl.static_range(TOTAL_WORDS, PACKET_TOTAL_WORDS, 64):
                pi = p0 + tl.arange(0, 64)
                tl.store(pkt_i32 + pi, 0, mask=pi < PACKET_TOTAL_WORDS)


@triton.jit
def _tree_broadcast_unpack_kernel(
    Gathered,
    Starts,
    OutTokens,
    OutParents,
    OutDepths,
    OutPositions,
    OutLengths,
    OutReachProbs,
    OutSelectedBudget,
    OutConfReachProbs,
    OutConfDepths,
    W: tl.constexpr,
    BW: tl.constexpr,
    CW: tl.constexpr,
    BCW: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    PACKET_ROW_WORDS: tl.constexpr,
    WORLD: tl.constexpr,
    HAS_STARTS: tl.constexpr,
    HAS_REACH: tl.constexpr,
    HAS_SEL_BUDGET: tl.constexpr,
    HAS_CONF: tl.constexpr,
):
    """Unpack rank 0's gathered words into bit-identical ``DraftTreeBatch`` buffers across all TP ranks."""
    b = tl.program_id(0).to(tl.int64)
    g_i32 = Gathered.to(tl.pointer_type(tl.int32))
    base = b * ROW_STRIDE

    length = tl.load(
        g_i32 + _rank0_gather_word_offset(base + 0, PACKET_ROW_WORDS, WORLD)
    )
    tl.store(OutLengths + b, length)
    if HAS_SEL_BUDGET:
        sel_bud = tl.load(
            g_i32 + _rank0_gather_word_offset(base + 1, PACKET_ROW_WORDS, WORLD)
        )
        tl.store(OutSelectedBudget + b, sel_bud)

    if HAS_STARTS:
        root_pos = tl.load(Starts + b).to(tl.int64)
    else:
        rp_lo = (
            tl.load(
                g_i32 + _rank0_gather_word_offset(base + 2, PACKET_ROW_WORDS, WORLD)
            )
            .to(tl.uint32, bitcast=True)
            .to(tl.uint64)
            .to(tl.int64)
        )
        rp_hi = tl.load(
            g_i32 + _rank0_gather_word_offset(base + 3, PACKET_ROW_WORDS, WORLD)
        ).to(tl.int64)
        root_pos = (rp_hi << 32) | rp_lo

    n = tl.arange(0, BW)
    nm = n < W
    tok_i32 = tl.load(
        g_i32 + _rank0_gather_word_offset(base + 4 + n, PACKET_ROW_WORDS, WORLD),
        mask=nm,
        other=0,
    )
    par_i32 = tl.load(
        g_i32 + _rank0_gather_word_offset(base + 4 + W + n, PACKET_ROW_WORDS, WORLD),
        mask=nm,
        other=-1,
    )
    dep_i32 = tl.load(
        g_i32
        + _rank0_gather_word_offset(base + 4 + 2 * W + n, PACKET_ROW_WORDS, WORLD),
        mask=nm,
        other=-1,
    )
    pos_i64 = tl.where(dep_i32 >= 0, root_pos + dep_i32.to(tl.int64), -1)

    tl.store(OutTokens + b * W + n, tok_i32.to(tl.int64), mask=nm)
    tl.store(OutParents + b * W + n, par_i32, mask=nm)
    tl.store(OutDepths + b * W + n, dep_i32, mask=nm)
    tl.store(OutPositions + b * W + n, pos_i64, mask=nm)

    if HAS_REACH:
        rp_i32 = tl.load(
            g_i32
            + _rank0_gather_word_offset(base + 4 + 3 * W + n, PACKET_ROW_WORDS, WORLD),
            mask=nm,
            other=0,
        )
        tl.store(
            OutReachProbs + b * W + n, rp_i32.to(tl.float32, bitcast=True), mask=nm
        )

    if HAS_CONF:
        cn = tl.arange(0, BCW)
        cnm = cn < CW
        crp_i32 = tl.load(
            g_i32
            + _rank0_gather_word_offset(base + 4 + 4 * W + cn, PACKET_ROW_WORDS, WORLD),
            mask=cnm,
            other=0,
        )
        cdep_i32 = tl.load(
            g_i32
            + _rank0_gather_word_offset(
                base + 4 + 4 * W + CW + cn, PACKET_ROW_WORDS, WORLD
            ),
            mask=cnm,
            other=-1,
        )
        tl.store(
            OutConfReachProbs + b * CW + cn,
            crp_i32.to(tl.float32, bitcast=True),
            mask=cnm,
        )
        tl.store(OutConfDepths + b * CW + cn, cdep_i32, mask=cnm)


@triton.jit
def _tree_broadcast_unpack_and_prepare_verify_kernel(
    Gathered,
    Starts,
    Active,
    Frame,
    OutTokens,
    OutParents,
    OutDepths,
    OutPositions,
    OutLengths,
    OutReachProbs,
    OutSelectedBudget,
    OutConfReachProbs,
    OutConfDepths,
    OutMetaTokens,
    OutMetaPositions,
    OutMetaParents,
    OutMetaLengths,
    ConfidenceTable,
    B: tl.constexpr,
    W: tl.constexpr,
    BW: tl.constexpr,
    CW: tl.constexpr,
    BCW: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    PACKET_ROW_WORDS: tl.constexpr,
    WORLD: tl.constexpr,
    HAS_REACH: tl.constexpr,
    HAS_SEL_BUDGET: tl.constexpr,
    HAS_CONF: tl.constexpr,
    PUBLISH_CONF: tl.constexpr,
    CAP: tl.constexpr,
    OUT_D: tl.constexpr,
    EPS: tl.constexpr,
):
    """Unpack rank-0 tree broadcast, pack flat verify Metadata buffers, and publish survival confidence in one launch."""
    b = tl.program_id(0).to(tl.int64)
    g_i32 = Gathered.to(tl.pointer_type(tl.int32))
    base = b * ROW_STRIDE
    act = tl.load(Active + b) != 0

    length = tl.load(
        g_i32 + _rank0_gather_word_offset(base + 0, PACKET_ROW_WORDS, WORLD)
    )
    tl.store(OutLengths + b, length)
    tlen = tl.where(act, length, 0)
    tl.store(OutMetaLengths + b, tlen)
    if HAS_SEL_BUDGET:
        sel_bud = tl.load(
            g_i32 + _rank0_gather_word_offset(base + 1, PACKET_ROW_WORDS, WORLD)
        )
        tl.store(OutSelectedBudget + b, sel_bud)

    root_pos = tl.load(Starts + b).to(tl.int64)

    n = tl.arange(0, BW)
    nm = n < W
    tok_i64 = tl.load(
        g_i32 + _rank0_gather_word_offset(base + 4 + n, PACKET_ROW_WORDS, WORLD),
        mask=nm,
        other=0,
    ).to(tl.int64)
    par_i32 = tl.load(
        g_i32 + _rank0_gather_word_offset(base + 4 + W + n, PACKET_ROW_WORDS, WORLD),
        mask=nm,
        other=-1,
    )
    dep_i32 = tl.load(
        g_i32
        + _rank0_gather_word_offset(base + 4 + 2 * W + n, PACKET_ROW_WORDS, WORLD),
        mask=nm,
        other=-1,
    )
    pos_i64 = tl.where(dep_i32 >= 0, root_pos + dep_i32.to(tl.int64), -1)

    flat = b * W + n
    tl.store(OutTokens + flat, tok_i64, mask=nm)
    tl.store(OutParents + flat, par_i32, mask=nm)
    tl.store(OutDepths + flat, dep_i32, mask=nm)
    tl.store(OutPositions + flat, pos_i64, mask=nm)

    live = act & (n < tlen)
    tl.store(OutMetaTokens + flat, tl.where(live, tok_i64, 0), mask=nm)
    tl.store(OutMetaPositions + flat, tl.where(live, pos_i64, -1), mask=nm)
    tl.store(OutMetaParents + flat, tl.where(live, par_i32, -1), mask=nm)

    if HAS_REACH:
        rp_f32 = tl.load(
            g_i32
            + _rank0_gather_word_offset(base + 4 + 3 * W + n, PACKET_ROW_WORDS, WORLD),
            mask=nm,
            other=0,
        ).to(tl.float32, bitcast=True)
        tl.store(OutReachProbs + flat, rp_f32, mask=nm)

    if HAS_CONF:
        cn = tl.arange(0, BCW)
        cnm = cn < CW
        crp_f32 = tl.load(
            g_i32
            + _rank0_gather_word_offset(base + 4 + 4 * W + cn, PACKET_ROW_WORDS, WORLD),
            mask=cnm,
            other=0,
        ).to(tl.float32, bitcast=True)
        cdep_i32 = tl.load(
            g_i32
            + _rank0_gather_word_offset(
                base + 4 + 4 * W + CW + cn, PACKET_ROW_WORDS, WORLD
            ),
            mask=cnm,
            other=-1,
        )
        tl.store(OutConfReachProbs + b * CW + cn, crp_f32, mask=cnm)
        tl.store(OutConfDepths + b * CW + cn, cdep_i32, mask=cnm)

    if PUBLISH_CONF:
        frame_idx = tl.load(Frame).to(tl.int64)
        frame_base = ConfidenceTable + frame_idx * (CAP * OUT_D)
        if HAS_CONF:
            finite_rp = tl.where(
                (crp_f32 == crp_f32) & (crp_f32 > 0.0), tl.minimum(crp_f32, 1.0), 0.0
            )
            prev_s = tl.full((), 1.0, dtype=tl.float32)
            for d in tl.static_range(1, OUT_D + 1):
                s_d = tl.sum(tl.where(cnm & (cdep_i32 == d), finite_rp, 0.0), axis=0)
                s_d = tl.minimum(tl.maximum(s_d, 0.0), prev_s)
                denom = tl.maximum(prev_s, EPS)
                ratio = tl.minimum(tl.maximum(s_d / denom, 0.0), 1.0)
                c_d = tl.where(act & (prev_s > EPS), ratio, 0.0)
                tl.store(frame_base + b * OUT_D + (d - 1), c_d)
                prev_s = s_d
        elif HAS_REACH:
            finite_rp = tl.where(
                (rp_f32 == rp_f32) & (rp_f32 > 0.0), tl.minimum(rp_f32, 1.0), 0.0
            )
            prev_s = tl.full((), 1.0, dtype=tl.float32)
            for d in tl.static_range(1, OUT_D + 1):
                s_d = tl.sum(tl.where(nm & (dep_i32 == d), finite_rp, 0.0), axis=0)
                s_d = tl.minimum(tl.maximum(s_d, 0.0), prev_s)
                denom = tl.maximum(prev_s, EPS)
                ratio = tl.minimum(tl.maximum(s_d / denom, 0.0), 1.0)
                c_d = tl.where(act & (prev_s > EPS), ratio, 0.0)
                tl.store(frame_base + b * OUT_D + (d - 1), c_d)
                prev_s = s_d
        else:
            val_default = tl.where(act, 0.5, 0.0)
            for d in tl.static_range(OUT_D):
                tl.store(frame_base + b * OUT_D + d, val_default)
        if CAP > B:
            if b == 0:
                zero32 = tl.zeros((32,), dtype=tl.float32)
                for r0 in tl.range(B, CAP, 32):
                    rr = r0 + tl.arange(0, 32)
                    rm_cap = rr < CAP
                    rr64 = rr.to(tl.int64)
                    for d in tl.static_range(OUT_D):
                        tl.store(frame_base + rr64 * OUT_D + d, zero32, mask=rm_cap)


class PreparedTreeBroadcast:
    """Broadcast rank 0's ``DraftTreeBatch`` to all TP ranks through one prepared word AllGather.

    Eliminates cross-rank speculative tree divergence caused by near-tie flips in replicated
    LiteTree scoring or best-first tree construction. On every rank, ``pack`` serializes the
    local ``DraftTreeBatch`` into a compact 32-bit word slab, one prepared ``PreparedAllGather``
    exchanges slabs over a caller-owned channel (PCIe ``DcpAllToAll``, RoCE, or mock ``gather_fn``),
    and ``unpack`` reconstructs a bit-identical ``DraftTreeBatch`` exclusively from rank 0's slice.
    When ``world_size <= 1`` without ``gather_fn``, calls are a zero-cost no-op.
    """

    def __init__(
        self,
        *,
        batch: int,
        width: int,
        confidence_width: int | None = None,
        world_size: int,
        device: torch.device | str,
        runtime=None,
        session=None,
        coordinator=None,
        name: str = "tree_broadcast",
        gather_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        packet_row_words: int | None = None,
    ) -> None:
        dev = torch.device(device)
        self.batch = int(batch)
        self.width = int(width)
        self.confidence_width = (
            self.width if confidence_width is None else max(0, int(confidence_width))
        )
        self.world_size = int(world_size)
        if self.batch < 1 or self.width < 1:
            raise ValueError(
                f"PreparedTreeBroadcast requires positive batch and width, got {(self.batch, self.width)}"
            )
        self.row_stride = tree_broadcast_words_per_row(
            self.width, self.confidence_width
        )
        self.total_words = self.batch * self.row_stride
        self._bw = max(16, triton.next_power_of_2(self.width))
        self._bcw = max(16, triton.next_power_of_2(max(1, self.confidence_width)))

        self._use_gather_fn = gather_fn is not None
        self._gather_fn = gather_fn
        self._noop = (self.world_size <= 1) and (not self._use_gather_fn)
        self._rank_major = False
        self.gather = None

        if self._noop:
            self._gather_rows = 1
            self._packet_row_words = ((self.total_words + 3) // 4) * 4
            self._packet_total_words = self._packet_row_words
            return

        if self._use_gather_fn:
            if packet_row_words is not None:
                prw = int(packet_row_words)
                if prw < 4:
                    raise ValueError(f"packet_row_words must be >= 4, got {prw}")
                self._packet_row_words = prw
                self._gather_rows = triton.cdiv(self.total_words, prw)
            else:
                self._gather_rows = 1
                self._packet_row_words = ((self.total_words + 3) // 4) * 4
            self._packet_total_words = self._gather_rows * self._packet_row_words
            return

        if runtime is None:
            raise ValueError(
                "PreparedTreeBroadcast requires runtime when world_size > 1"
            )
        self._rank_major = allgather_is_rank_major(runtime)
        channel_words = fixed_channel_fp32_words(runtime)
        if channel_words is None:
            self._packet_row_words = ((self.total_words + 3) // 4) * 4
            self._gather_rows = 1
        else:
            self._packet_row_words = channel_words
            self._gather_rows = triton.cdiv(self.total_words, self._packet_row_words)
            if self._gather_rows > int(runtime.max_batch_size):
                raise ValueError(
                    f"PreparedTreeBroadcast needs {self._gather_rows} rows of {self._packet_row_words} words, "
                    f"exceeding runtime.max_batch_size={runtime.max_batch_size}"
                )
        self._packet_total_words = self._gather_rows * self._packet_row_words
        pkt_ex = torch.zeros(
            (self._gather_rows, self._packet_row_words), dtype=torch.float32, device=dev
        )
        out_shape = (
            (self.world_size, self._gather_rows, self._packet_row_words)
            if self._rank_major
            else (self._gather_rows, self.world_size * self._packet_row_words)
        )
        out_ex = torch.zeros(out_shape, dtype=torch.float32, device=dev)
        self.gather = PreparedAllGather(
            pkt_ex,
            out_ex,
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=f"{name}.gather",
        ).functional(session=session)

    def __call__(
        self,
        tree: DraftTreeBatch,
        starts: torch.Tensor | None = None,
    ) -> DraftTreeBatch:
        if self._noop:
            return tree
        batch, width = (int(x) for x in tree.tokens.shape)
        if batch != self.batch or width != self.width:
            raise ValueError(
                f"Expected tree [{self.batch}, {self.width}], got {(batch, width)}"
            )

        has_reach = tree.reach_probs is not None
        has_sel = tree.selected_budget is not None
        has_conf = (tree.confidence_reach_probs is not None) and (
            tree.confidence_depths is not None
        )
        if has_conf:
            assert (
                tree.confidence_reach_probs is not None
                and tree.confidence_depths is not None
            )
            cw = int(tree.confidence_reach_probs.shape[1])
            if cw != self.confidence_width or tuple(tree.confidence_depths.shape) != (
                batch,
                cw,
            ):
                raise ValueError(
                    f"Expected confidence tensors [{batch}, {self.confidence_width}], got "
                    f"{tuple(tree.confidence_reach_probs.shape)} and {tuple(tree.confidence_depths.shape)}"
                )

        device = tree.tokens.device
        tokens_c = tree.tokens.contiguous()
        parents_c = tree.parents.to(torch.int32).contiguous()
        depths_c = tree.depths.to(torch.int32).contiguous()
        positions_c = tree.positions.to(torch.int64).contiguous()
        lengths_c = tree.lengths.to(torch.int32).contiguous()

        if tokens_c.is_cuda:
            packet = torch.empty(
                (self._gather_rows, self._packet_row_words),
                dtype=torch.float32,
                device=device,
            )
            reach_in = (
                tree.reach_probs.float().contiguous()
                if has_reach
                else torch.empty((1,), dtype=torch.float32, device=device)
            )
            sel_in = (
                tree.selected_budget.to(torch.int32).contiguous()
                if has_sel
                else lengths_c
            )
            conf_rp_in = (
                tree.confidence_reach_probs.float().contiguous()
                if has_conf
                else torch.empty((1,), dtype=torch.float32, device=device)
            )
            conf_dep_in = (
                tree.confidence_depths.to(torch.int32).contiguous()
                if has_conf
                else depths_c
            )

            torch.library.wrap_triton(_tree_broadcast_pack_kernel)[(batch,)](
                tokens_c,
                parents_c,
                depths_c,
                positions_c,
                lengths_c,
                reach_in,
                sel_in,
                conf_rp_in,
                conf_dep_in,
                packet,
                W=width,
                BW=self._bw,
                CW=self.confidence_width,
                BCW=self._bcw,
                ROW_STRIDE=self.row_stride,
                TOTAL_WORDS=self.total_words,
                PACKET_TOTAL_WORDS=self._packet_total_words,
                HAS_REACH=has_reach,
                HAS_SEL_BUDGET=has_sel,
                HAS_CONF=has_conf,
                num_warps=1,
            )

            gathered = (
                self._gather_fn(packet) if self._use_gather_fn else self.gather(packet)
            )
            is_rank_major = self._rank_major or (gathered.ndim == 3)
            gathered_r0 = gathered[0] if is_rank_major else gathered
            unpack_world = 1 if is_rank_major else self.world_size

            out_tokens = torch.empty((batch, width), dtype=torch.int64, device=device)
            out_parents = torch.empty((batch, width), dtype=torch.int32, device=device)
            out_depths = torch.empty((batch, width), dtype=torch.int32, device=device)
            out_positions = torch.empty(
                (batch, width), dtype=torch.int64, device=device
            )
            out_lengths = torch.empty((batch,), dtype=torch.int32, device=device)
            out_reach = (
                torch.empty((batch, width), dtype=torch.float32, device=device)
                if has_reach
                else torch.empty((1,), dtype=torch.float32, device=device)
            )
            out_sel = (
                torch.empty((batch,), dtype=torch.int32, device=device)
                if has_sel
                else torch.empty((1,), dtype=torch.int32, device=device)
            )
            out_conf_rp = (
                torch.empty(
                    (batch, self.confidence_width), dtype=torch.float32, device=device
                )
                if has_conf
                else torch.empty((1,), dtype=torch.float32, device=device)
            )
            out_conf_dep = (
                torch.empty(
                    (batch, self.confidence_width), dtype=torch.int32, device=device
                )
                if has_conf
                else torch.empty((1,), dtype=torch.int32, device=device)
            )
            has_starts = starts is not None
            starts_arg = (
                starts.to(device=device, dtype=torch.int64).reshape(batch).contiguous()
                if has_starts
                else positions_c
            )

            torch.library.wrap_triton(_tree_broadcast_unpack_kernel)[(batch,)](
                gathered_r0,
                starts_arg,
                out_tokens,
                out_parents,
                out_depths,
                out_positions,
                out_lengths,
                out_reach,
                out_sel,
                out_conf_rp,
                out_conf_dep,
                W=width,
                BW=self._bw,
                CW=self.confidence_width,
                BCW=self._bcw,
                ROW_STRIDE=self.row_stride,
                PACKET_ROW_WORDS=self._packet_row_words,
                WORLD=unpack_world,
                HAS_STARTS=has_starts,
                HAS_REACH=has_reach,
                HAS_SEL_BUDGET=has_sel,
                HAS_CONF=has_conf,
                num_warps=1,
            )

            return DraftTreeBatch(
                tokens=out_tokens,
                parents=out_parents,
                depths=out_depths,
                positions=out_positions,
                lengths=out_lengths,
                reach_probs=out_reach if has_reach else None,
                selected_budget=out_sel if has_sel else None,
                confidence_reach_probs=out_conf_rp if has_conf else None,
                confidence_depths=out_conf_dep if has_conf else None,
            )

        # CPU fallback preserving exact packet layout and rank-0 selection for unit tests.
        pkt_i32 = torch.zeros(
            (self._packet_total_words,), dtype=torch.int32, device=device
        )
        for b in range(batch):
            base = b * self.row_stride
            pkt_i32[base + 0] = lengths_c[b]
            pkt_i32[base + 1] = (
                tree.selected_budget[b].to(torch.int32) if has_sel else 0
            )
            rpos_val = int(positions_c[b, 0].item())
            lo_u32 = rpos_val & 0xFFFFFFFF
            hi_u32 = (rpos_val >> 32) & 0xFFFFFFFF
            pkt_i32[base + 2] = lo_u32 - 0x100000000 if lo_u32 >= 0x80000000 else lo_u32
            pkt_i32[base + 3] = hi_u32 - 0x100000000 if hi_u32 >= 0x80000000 else hi_u32
            pkt_i32[base + 4 : base + 4 + width] = tokens_c[b].to(torch.int32)
            pkt_i32[base + 4 + width : base + 4 + 2 * width] = parents_c[b]
            pkt_i32[base + 4 + 2 * width : base + 4 + 3 * width] = depths_c[b]
            if has_reach:
                pkt_i32[base + 4 + 3 * width : base + 4 + 4 * width] = (
                    tree.reach_probs[b].float().contiguous().view(torch.int32)
                )
            if has_conf:
                cw = self.confidence_width
                pkt_i32[base + 4 + 4 * width : base + 4 + 4 * width + cw] = (
                    tree.confidence_reach_probs[b]
                    .float()
                    .contiguous()
                    .view(torch.int32)
                )
                pkt_i32[base + 4 + 4 * width + cw : base + 4 + 4 * width + 2 * cw] = (
                    tree.confidence_depths[b].to(torch.int32).contiguous()
                )
        packet = pkt_i32.view(self._gather_rows, self._packet_row_words).view(
            torch.float32
        )
        gathered = (
            self._gather_fn(packet) if self._use_gather_fn else self.gather(packet)
        )
        if self._rank_major or gathered.ndim == 3:
            r0_words = gathered[0].reshape(-1).contiguous().view(torch.int32)
        else:
            r0_words = (
                gathered.view(
                    self._gather_rows, self.world_size, self._packet_row_words
                )[:, 0, :]
                .reshape(-1)
                .contiguous()
                .view(torch.int32)
            )

        out_tokens = torch.empty((batch, width), dtype=torch.int64, device=device)
        out_parents = torch.empty((batch, width), dtype=torch.int32, device=device)
        out_depths = torch.empty((batch, width), dtype=torch.int32, device=device)
        out_positions = torch.empty((batch, width), dtype=torch.int64, device=device)
        out_lengths = torch.empty((batch,), dtype=torch.int32, device=device)
        out_reach = (
            torch.empty((batch, width), dtype=torch.float32, device=device)
            if has_reach
            else None
        )
        out_sel = (
            torch.empty((batch,), dtype=torch.int32, device=device) if has_sel else None
        )
        out_conf_rp = (
            torch.empty(
                (batch, self.confidence_width), dtype=torch.float32, device=device
            )
            if has_conf
            else None
        )
        out_conf_dep = (
            torch.empty(
                (batch, self.confidence_width), dtype=torch.int32, device=device
            )
            if has_conf
            else None
        )

        for b in range(batch):
            base = b * self.row_stride
            out_lengths[b] = r0_words[base + 0]
            if out_sel is not None:
                out_sel[b] = r0_words[base + 1]
            if starts is not None:
                root_pos = int(starts.reshape(batch)[b].item())
            else:
                lo = int(r0_words[base + 2].item()) & 0xFFFFFFFF
                hi = int(r0_words[base + 3].item())
                root_pos = (hi << 32) | lo
            out_tokens[b] = r0_words[base + 4 : base + 4 + width].to(torch.int64)
            out_parents[b] = r0_words[base + 4 + width : base + 4 + 2 * width]
            out_depths[b] = r0_words[base + 4 + 2 * width : base + 4 + 3 * width]
            out_positions[b] = torch.where(
                out_depths[b] >= 0, root_pos + out_depths[b].to(torch.int64), -1
            )
            if out_reach is not None:
                out_reach[b] = (
                    r0_words[base + 4 + 3 * width : base + 4 + 4 * width]
                    .contiguous()
                    .view(torch.float32)
                )
            if out_conf_rp is not None and out_conf_dep is not None:
                cw = self.confidence_width
                out_conf_rp[b] = (
                    r0_words[base + 4 + 4 * width : base + 4 + 4 * width + cw]
                    .contiguous()
                    .view(torch.float32)
                )
                out_conf_dep[b] = r0_words[
                    base + 4 + 4 * width + cw : base + 4 + 4 * width + 2 * cw
                ]
        return DraftTreeBatch(
            tokens=out_tokens,
            parents=out_parents,
            depths=out_depths,
            positions=out_positions,
            lengths=out_lengths,
            reach_probs=out_reach,
            selected_budget=out_sel,
            confidence_reach_probs=out_conf_rp,
            confidence_depths=out_conf_dep,
        )

    def broadcast_and_prepare_verify(
        self,
        tree: DraftTreeBatch,
        *,
        active: torch.Tensor,
        starts: torch.Tensor,
        state_rows: torch.Tensor,
        page_table: torch.Tensor,
        qsl: torch.Tensor,
        live_counts: torch.Tensor,
        sample_indices: torch.Tensor,
        requests: torch.Tensor,
        confidence_output: torch.Tensor | None = None,
        confidence_frame: torch.Tensor | None = None,
    ) -> tuple[DraftTreeBatch, Metadata, torch.Tensor]:
        """Broadcast rank-0 tree and pack verification Metadata + confidence table in one post-AllGather launch."""
        batch, width = (int(x) for x in tree.tokens.shape)
        if batch != self.batch or width != self.width:
            raise ValueError(
                f"Expected tree [{self.batch}, {self.width}], got {(batch, width)}"
            )
        total = batch * width
        device = tree.tokens.device
        publish_conf = (
            confidence_output is not None and confidence_frame is not None and width > 1
        )
        if publish_conf:
            assert confidence_frame is not None
            if confidence_frame.numel() != 1:
                raise ValueError(
                    f"confidence_frame must have exactly 1 element, got shape {tuple(confidence_frame.shape)}"
                )

        if self._noop or not tree.tokens.is_cuda:
            out_tree = self(tree, starts=starts)
            act_b = active.to(device=device, dtype=torch.bool).reshape(batch)
            tlen = torch.where(
                act_b,
                out_tree.lengths.to(torch.int32),
                torch.zeros_like(out_tree.lengths, dtype=torch.int32),
            )
            col = torch.arange(width, device=device)[None, :]
            live = act_b[:, None] & (col < tlen[:, None])
            meta_tokens = torch.where(live, out_tree.tokens, 0).reshape(-1).contiguous()
            meta_positions = (
                torch.where(live, out_tree.positions, -1).reshape(-1).contiguous()
            )
            meta_parents = (
                torch.where(live, out_tree.parents, -1).reshape(-1).contiguous()
            )
            if publish_conf:
                assert confidence_output is not None and confidence_frame is not None
                cap = int(confidence_output.shape[1])
                out_d = int(confidence_output.shape[2])
                rp_src = (
                    out_tree.confidence_reach_probs
                    if out_tree.confidence_reach_probs is not None
                    else out_tree.reach_probs
                )
                dep_src = (
                    out_tree.confidence_depths
                    if out_tree.confidence_depths is not None
                    else out_tree.depths
                )
                if rp_src is not None and dep_src is not None:
                    step_conf = compute_tree_depth_survival_confidence(
                        rp_src, dep_src, active=act_b, max_drafts=out_d
                    )
                else:
                    step_conf = torch.full(
                        (batch, out_d), 0.5, dtype=torch.float32, device=device
                    )
                masked = torch.where(
                    act_b[:, None], step_conf, torch.zeros_like(step_conf)
                )
                padded = torch.zeros((cap, out_d), dtype=torch.float32, device=device)
                padded[:batch, :out_d] = masked[:, :out_d]
                confidence_output.index_copy_(
                    0, confidence_frame.reshape(1).long(), padded.unsqueeze(0)
                )
            token_page_table = _expand_token_page_table(page_table, batch, width)
            meta = Metadata(
                token_ids=meta_tokens,
                positions=meta_positions,
                requests=requests,
                query_start_loc=qsl,
                starts=starts,
                lengths=tlen,
                state_rows=state_rows,
                page_table=page_table,
                token_page_table=token_page_table,
                live_counts=live_counts,
                sample_indices=sample_indices,
                max_query_tokens=width,
            )
            return out_tree, meta, meta_parents

        has_reach = tree.reach_probs is not None
        has_sel = tree.selected_budget is not None
        has_conf = (tree.confidence_reach_probs is not None) and (
            tree.confidence_depths is not None
        )
        if has_conf:
            assert (
                tree.confidence_reach_probs is not None
                and tree.confidence_depths is not None
            )
            cw = int(tree.confidence_reach_probs.shape[1])
            if cw != self.confidence_width or tuple(tree.confidence_depths.shape) != (
                batch,
                cw,
            ):
                raise ValueError(
                    f"Expected confidence tensors [{batch}, {self.confidence_width}], got "
                    f"{tuple(tree.confidence_reach_probs.shape)} and {tuple(tree.confidence_depths.shape)}"
                )

        tokens_c = tree.tokens.contiguous()
        parents_c = tree.parents.to(torch.int32).contiguous()
        depths_c = tree.depths.to(torch.int32).contiguous()
        positions_c = tree.positions.to(torch.int64).contiguous()
        lengths_c = tree.lengths.to(torch.int32).contiguous()

        packet = torch.empty(
            (self._gather_rows, self._packet_row_words),
            dtype=torch.float32,
            device=device,
        )
        reach_in = (
            tree.reach_probs.float().contiguous()
            if has_reach
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        sel_in = (
            tree.selected_budget.to(torch.int32).contiguous() if has_sel else lengths_c
        )
        conf_rp_in = (
            tree.confidence_reach_probs.float().contiguous()
            if has_conf
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        conf_dep_in = (
            tree.confidence_depths.to(torch.int32).contiguous()
            if has_conf
            else depths_c
        )

        torch.library.wrap_triton(_tree_broadcast_pack_kernel)[(batch,)](
            tokens_c,
            parents_c,
            depths_c,
            positions_c,
            lengths_c,
            reach_in,
            sel_in,
            conf_rp_in,
            conf_dep_in,
            packet,
            W=width,
            BW=self._bw,
            CW=self.confidence_width,
            BCW=self._bcw,
            ROW_STRIDE=self.row_stride,
            TOTAL_WORDS=self.total_words,
            PACKET_TOTAL_WORDS=self._packet_total_words,
            HAS_REACH=has_reach,
            HAS_SEL_BUDGET=has_sel,
            HAS_CONF=has_conf,
            num_warps=1,
        )

        gathered = (
            self._gather_fn(packet) if self._use_gather_fn else self.gather(packet)
        )
        is_rank_major = self._rank_major or (gathered.ndim == 3)
        gathered_r0 = gathered[0] if is_rank_major else gathered
        unpack_world = 1 if is_rank_major else self.world_size

        out_tokens = torch.empty((batch, width), dtype=torch.int64, device=device)
        out_parents = torch.empty((batch, width), dtype=torch.int32, device=device)
        out_depths = torch.empty((batch, width), dtype=torch.int32, device=device)
        out_positions = torch.empty((batch, width), dtype=torch.int64, device=device)
        out_lengths = torch.empty((batch,), dtype=torch.int32, device=device)
        out_reach = (
            torch.empty((batch, width), dtype=torch.float32, device=device)
            if has_reach
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        out_sel = (
            torch.empty((batch,), dtype=torch.int32, device=device)
            if has_sel
            else torch.empty((1,), dtype=torch.int32, device=device)
        )
        out_conf_rp = (
            torch.empty(
                (batch, self.confidence_width), dtype=torch.float32, device=device
            )
            if has_conf
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        out_conf_dep = (
            torch.empty(
                (batch, self.confidence_width), dtype=torch.int32, device=device
            )
            if has_conf
            else torch.empty((1,), dtype=torch.int32, device=device)
        )
        meta_tokens = torch.empty((total,), dtype=torch.int64, device=device)
        meta_positions = torch.empty((total,), dtype=torch.int64, device=device)
        meta_parents = torch.empty((total,), dtype=torch.int32, device=device)
        meta_lengths = torch.empty((batch,), dtype=torch.int32, device=device)
        starts_arg = (
            starts.to(device=device, dtype=torch.int64).reshape(batch).contiguous()
        )
        active_arg = (
            active.to(device=device, dtype=torch.int32).reshape(batch).contiguous()
        )
        if publish_conf:
            assert confidence_output is not None and confidence_frame is not None
            cap = int(confidence_output.shape[1])
            out_d = int(confidence_output.shape[2])
            conf_table_arg = confidence_output
            conf_frame_arg = confidence_frame.reshape(1).contiguous()
        else:
            cap = 1
            out_d = 1
            conf_table_arg = torch.empty((1,), dtype=torch.float32, device=device)
            conf_frame_arg = starts_arg

        torch.library.wrap_triton(_tree_broadcast_unpack_and_prepare_verify_kernel)[
            (batch,)
        ](
            gathered_r0,
            starts_arg,
            active_arg,
            conf_frame_arg,
            out_tokens,
            out_parents,
            out_depths,
            out_positions,
            out_lengths,
            out_reach,
            out_sel,
            out_conf_rp,
            out_conf_dep,
            meta_tokens,
            meta_positions,
            meta_parents,
            meta_lengths,
            conf_table_arg,
            B=batch,
            W=width,
            BW=self._bw,
            CW=self.confidence_width,
            BCW=self._bcw,
            ROW_STRIDE=self.row_stride,
            PACKET_ROW_WORDS=self._packet_row_words,
            WORLD=unpack_world,
            HAS_REACH=has_reach,
            HAS_SEL_BUDGET=has_sel,
            HAS_CONF=has_conf,
            PUBLISH_CONF=publish_conf,
            CAP=cap,
            OUT_D=out_d,
            EPS=1e-6,
            num_warps=1,
        )

        token_page_table = _expand_token_page_table(page_table, batch, width)
        out_tree = DraftTreeBatch(
            tokens=out_tokens,
            parents=out_parents,
            depths=out_depths,
            positions=out_positions,
            lengths=out_lengths,
            reach_probs=out_reach if has_reach else None,
            selected_budget=out_sel if has_sel else None,
            confidence_reach_probs=out_conf_rp if has_conf else None,
            confidence_depths=out_conf_dep if has_conf else None,
        )
        meta = Metadata(
            token_ids=meta_tokens,
            positions=meta_positions,
            requests=requests,
            query_start_loc=qsl,
            starts=starts,
            lengths=meta_lengths,
            state_rows=state_rows,
            page_table=page_table,
            token_page_table=token_page_table,
            live_counts=live_counts,
            sample_indices=sample_indices,
            max_query_tokens=width,
        )
        return out_tree, meta, meta_parents


def _expand_token_page_table(
    page_table: torch.Tensor, batch: int, width: int
) -> torch.Tensor:
    """Return a zero-copy shared-row view at ``batch == 1`` or a contiguous expanded table for ``batch > 1``."""
    total = batch * width
    if batch == 1:
        return page_table.expand(total, -1)
    return (
        page_table.unsqueeze(1)
        .expand(batch, width, page_table.shape[1])
        .reshape(total, -1)
        .contiguous()
    )


@triton.jit
def _pack_tree_verify_metadata_kernel(
    TreeTokens,
    TreeParents,
    TreePositions,
    TreeLengths,
    Active,
    OutTokenIds,
    OutPositions,
    OutRequests,
    OutParents,
    OutLengths,
    B: tl.constexpr,
    MAX_W: tl.constexpr,
):
    """Pack [B, MAX_W] DraftTreeBatch tensors into flat [B * MAX_W] verification metadata buffers."""
    req = tl.program_id(0).to(tl.int64)
    local = tl.program_id(1).to(tl.int64)
    act = tl.load(Active + req) != 0
    tlen = tl.where(act, tl.load(TreeLengths + req).to(tl.int32), 0)
    flat = req * MAX_W + local
    live = act & (local < tlen)
    tok = tl.load(TreeTokens + flat).to(tl.int64)
    par = tl.load(TreeParents + flat).to(tl.int32)
    pos = tl.load(TreePositions + flat).to(tl.int64)
    tl.store(OutTokenIds + flat, tl.where(live, tok, 0))
    tl.store(OutPositions + flat, tl.where(live, pos, -1))
    tl.store(OutRequests + flat, req.to(tl.int32))
    tl.store(OutParents + flat, tl.where(live, par, -1))
    if local == 0:
        tl.store(OutLengths + req, tlen)


def pack_tree_verify_metadata(
    tree: DraftTreeBatch,
    *,
    active: torch.Tensor,
    starts: torch.Tensor,
    state_rows: torch.Tensor,
    page_table: torch.Tensor,
    qsl: torch.Tensor | None = None,
    live_counts: torch.Tensor | None = None,
    sample_indices: torch.Tensor | None = None,
) -> tuple[Metadata, torch.Tensor]:
    """Build packed verification ``Metadata`` and flat ``tree_parents [B * MAX_W]`` without host sync."""
    batch, max_w = int(tree.tokens.shape[0]), int(tree.tokens.shape[1])
    total = batch * max_w
    device = tree.tokens.device
    token_ids = torch.empty((total,), dtype=torch.int64, device=device)
    positions = torch.empty((total,), dtype=torch.int64, device=device)
    requests = torch.empty((total,), dtype=torch.int32, device=device)
    tree_parents = torch.empty((total,), dtype=torch.int32, device=device)
    lengths = torch.empty((batch,), dtype=torch.int32, device=device)

    if tree.tokens.is_cuda:
        torch.library.wrap_triton(_pack_tree_verify_metadata_kernel)[(batch, max_w)](
            tree.tokens.contiguous(),
            tree.parents.contiguous(),
            tree.positions.contiguous(),
            tree.lengths.contiguous(),
            active.to(torch.int32).contiguous(),
            token_ids,
            positions,
            requests,
            tree_parents,
            lengths,
            B=batch,
            MAX_W=max_w,
            num_warps=1,
        )
    else:
        act_b = active.bool()
        tlen = torch.where(
            act_b,
            tree.lengths.to(torch.int32),
            torch.zeros_like(tree.lengths, dtype=torch.int32),
        )
        col = torch.arange(max_w, device=device)[None, :]
        live = act_b[:, None] & (col < tlen[:, None])
        token_ids.copy_(torch.where(live, tree.tokens, 0).reshape(-1))
        positions.copy_(torch.where(live, tree.positions, -1).reshape(-1))
        requests.copy_(
            torch.arange(batch, dtype=torch.int32, device=device)[:, None]
            .expand(batch, max_w)
            .reshape(-1)
        )
        tree_parents.copy_(torch.where(live, tree.parents, -1).reshape(-1))
        lengths.copy_(tlen)

    if qsl is None:
        qsl = torch.arange(0, total + 1, max_w, dtype=torch.int32, device=device)
    if live_counts is None:
        live_counts = torch.empty((2,), dtype=torch.int32, device=device)
        live_counts[:1].fill_(total)
        live_counts[1:].fill_(batch)
    if sample_indices is None:
        sample_indices = torch.arange(total, dtype=torch.int64, device=device)
    token_page_table = _expand_token_page_table(page_table, batch, max_w)
    meta = Metadata(
        token_ids=token_ids,
        positions=positions,
        requests=requests,
        query_start_loc=qsl,
        starts=starts,
        lengths=lengths,
        state_rows=state_rows,
        page_table=page_table,
        token_page_table=token_page_table,
        live_counts=live_counts,
        sample_indices=sample_indices,
        max_query_tokens=max_w,
    )
    return meta, tree_parents


@triton.jit
def _pack_tree_round_prologue_kernel(
    RowSlots,
    RowGens,
    LiveRows,
    ReqGen,
    ReqStatus,
    ReqConsumed,
    ReqStateRows,
    ReqPending,
    ReqPageTables,
    ReqSeedI64,
    ReqParams,
    ReqMaxNew,
    ReqGenToks,
    HostLimits,
    OutActive,
    OutStarts,
    OutStateRows,
    OutPending,
    OutSeeds,
    OutTemps,
    OutTokenLimits,
    OutDraftTok,
    OutDraftPos,
    OutDraftLen,
    OutPageTable,
    OutMaxOdd,
    consumed_stride,
    state_row_stride,
    pt_stride,
    params_stride,
    W: tl.constexpr,
    BLOCK_LEN: tl.constexpr,
    CAPACITY: tl.constexpr,
    VOCAB: tl.constexpr,
    NOISE_TOK: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    PT_PAD: tl.constexpr,
    HAS_PARAMS: tl.constexpr,
    SCRATCH_PAGE_NONNEG: tl.constexpr,
    RATIO2_STRIDE: tl.constexpr = 128,
    RATIO2_PAGE_SLOTS: tl.constexpr = 64,
):
    """Fused Helios tree-round prologue: request lookup, draft Metadata pack, page-table mask, and odd cap."""
    row = tl.program_id(0).to(tl.int64)
    live = tl.load(LiveRows).to(tl.int64)
    slot = tl.load(RowSlots + row).to(tl.int64)
    rgen = tl.load(RowGens + row).to(tl.int64)
    zero64 = tl.full((), 0, dtype=tl.int64)
    safe = tl.minimum(
        tl.maximum(slot, zero64), tl.full((), CAPACITY - 1, dtype=tl.int64)
    )
    act = (
        (row < live)
        & (slot >= 0)
        & (slot < CAPACITY)
        & (tl.load(ReqGen + safe).to(tl.int64) == rgen)
        & (tl.load(ReqStatus + safe) == 1)
    )
    start = tl.where(
        act, tl.load(ReqConsumed + safe * consumed_stride).to(tl.int64), zero64
    )
    srow = tl.where(
        act, tl.load(ReqStateRows + safe * state_row_stride).to(tl.int64), zero64
    )
    pend = tl.where(act, tl.load(ReqPending + safe).to(tl.int64), zero64)
    pend = tl.minimum(tl.maximum(pend, zero64), tl.full((), VOCAB - 1, dtype=tl.int64))
    seed = tl.load(ReqSeedI64 + safe).to(tl.int64) & 0x7FFFFFFFFFFFFFFF
    rem = tl.minimum(
        tl.maximum(
            tl.load(ReqMaxNew + safe).to(tl.int64)
            - tl.load(ReqGenToks + safe).to(tl.int64),
            tl.full((), 1, dtype=tl.int64),
        ),
        tl.full((), W, dtype=tl.int64),
    )
    hlim = tl.minimum(
        tl.maximum(
            tl.load(HostLimits + row).to(tl.int64), tl.full((), 1, dtype=tl.int64)
        ),
        tl.full((), W, dtype=tl.int64),
    )
    tlim = tl.minimum(rem, hlim).to(tl.int32)

    tl.store(OutActive + row, act)
    tl.store(OutStarts + row, start)
    tl.store(OutStateRows + row, srow)
    tl.store(OutPending + row, pend)
    tl.store(OutSeeds + row, seed)
    if HAS_PARAMS:
        temp = tl.load(ReqParams + safe * params_stride).to(tl.float32)
        tl.store(
            OutTemps + row,
            tl.where(act, temp, tl.full((), 1.0, dtype=tl.float32)),
        )
    tl.store(
        OutTokenLimits + row,
        tl.where(act, tlim, tl.full((), 0, dtype=tl.int32)),
    )
    tl.store(
        OutDraftLen + row,
        tl.where(
            act, tl.full((), BLOCK_LEN, dtype=tl.int32), tl.full((), 0, dtype=tl.int32)
        ),
    )

    if SCRATCH_PAGE_NONNEG:
        odd_cap = tl.full((), W, dtype=tl.int32)
    else:
        s_pos = tl.maximum(start, zero64)
        p0 = s_pos // RATIO2_STRIDE
        p_last = (s_pos + W - 1) // RATIO2_STRIDE
        free_in_p0 = RATIO2_PAGE_SLOTS - (s_pos % RATIO2_STRIDE) // 2
        odd_cap = tl.where(p_last > p0, tl.full((), W, dtype=tl.int64), free_in_p0)
        odd_cap = tl.minimum(
            tl.maximum(odd_cap, tl.full((), 1, dtype=tl.int64)),
            tl.full((), W, dtype=tl.int64),
        ).to(tl.int32)
    tl.store(OutMaxOdd + row, odd_cap)

    neg1_64 = tl.full((), -1, dtype=tl.int64)
    noise_64 = tl.full((), NOISE_TOK, dtype=tl.int64)
    for c in tl.static_range(BLOCK_LEN):
        flat = row * BLOCK_LEN + c
        if c == 0:
            tl.store(OutDraftTok + flat, pend)
        else:
            tl.store(OutDraftTok + flat, noise_64)
        tl.store(OutDraftPos + flat, tl.where(act, start + c, neg1_64))

    for off in tl.range(0, MAX_BLOCKS, PT_PAD):
        idx = off + tl.arange(0, PT_PAD)
        m = idx < MAX_BLOCKS
        ptv = tl.load(ReqPageTables + safe * pt_stride + idx, mask=m, other=-1)
        tl.store(OutPageTable + row * MAX_BLOCKS + idx, tl.where(act, ptv, -1), mask=m)


def _resolve_prologue_strided_inputs(
    req_consumed: torch.Tensor,
    req_state_rows: torch.Tensor,
    req_page_tables: torch.Tensor,
    req_params: torch.Tensor | None,
    *,
    fallback_params: torch.Tensor,
    max_blocks: int,
) -> tuple[torch.Tensor, int, torch.Tensor, int, torch.Tensor, int, torch.Tensor, int]:
    """Bind strided Helios state-pool/table views alongside their exact runtime row strides.

    Preserves zero-copy strided 1D views (for example ``requests.consumed_tokens`` into
    ``state_pool``) and row-padded 2D page tables with ``stride(1) == 1``. Copies
    ``req_page_tables`` only when ``stride(1) != 1`` and always returns the stride of the
    actual tensor bound to the kernel so pointer indexing matches buffer layout.
    """
    if req_consumed.ndim < 1:
        raise ValueError(
            f"req_consumed must be at least 1D, got {tuple(req_consumed.shape)}"
        )
    if req_state_rows.ndim < 1:
        raise ValueError(
            f"req_state_rows must be at least 1D, got {tuple(req_state_rows.shape)}"
        )
    if req_page_tables.ndim != 2:
        raise ValueError(
            f"req_page_tables must be 2D [capacity, max_blocks], got {tuple(req_page_tables.shape)}"
        )
    if int(max_blocks) < 1 or int(max_blocks) > int(req_page_tables.shape[1]):
        raise ValueError(
            f"max_blocks must be in [1, {req_page_tables.shape[1]}], got {max_blocks}"
        )
    consumed_arg = req_consumed
    consumed_stride = int(consumed_arg.stride(0))
    state_rows_arg = req_state_rows
    state_row_stride = int(state_rows_arg.stride(0))
    pt_arg = (
        req_page_tables
        if req_page_tables.stride(1) == 1
        else req_page_tables.contiguous()
    )
    pt_stride = int(pt_arg.stride(0))
    if req_params is not None:
        if req_params.ndim < 1:
            raise ValueError(
                f"req_params must be at least 1D, got {tuple(req_params.shape)}"
            )
        params_arg = req_params
        params_stride = int(params_arg.stride(0))
    else:
        params_arg = fallback_params
        params_stride = 1
    return (
        consumed_arg,
        consumed_stride,
        state_rows_arg,
        state_row_stride,
        pt_arg,
        pt_stride,
        params_arg,
        params_stride,
    )


def pack_tree_round_prologue(
    *,
    row_slots: torch.Tensor,
    row_gens: torch.Tensor,
    live_rows: torch.Tensor,
    req_gen: torch.Tensor,
    req_status: torch.Tensor,
    req_consumed: torch.Tensor,
    req_state_rows: torch.Tensor,
    req_pending: torch.Tensor,
    req_page_tables: torch.Tensor,
    req_seed_i64: torch.Tensor,
    req_params: torch.Tensor | None,
    req_max_new: torch.Tensor,
    req_gen_toks: torch.Tensor,
    host_limits: torch.Tensor,
    batch: int,
    width: int,
    block_len: int,
    capacity: int,
    vocab: int,
    max_blocks: int,
    noise_token_id: int = DEFAULT_MASK_TOKEN_ID,
    scratch_page_nonneg: bool = False,
    ratio2_stride: int = 128,
    ratio2_page_slots: int = 64,
):
    """Run the fused tree-round prologue kernel and return unpacked per-request tensors."""
    device = row_slots.device
    has_params = req_params is not None
    out_active = torch.empty((batch,), dtype=torch.bool, device=device)
    out_starts = torch.empty((batch,), dtype=torch.int64, device=device)
    out_state_rows = torch.empty((batch,), dtype=torch.int64, device=device)
    out_pending = torch.empty((batch,), dtype=torch.int64, device=device)
    out_seeds = torch.empty((batch,), dtype=torch.int64, device=device)
    out_temps = torch.ones((batch,), dtype=torch.float32, device=device)
    out_token_limits = torch.empty((batch,), dtype=torch.int32, device=device)
    out_draft_tok = torch.empty((batch * block_len,), dtype=torch.int64, device=device)
    out_draft_pos = torch.empty((batch * block_len,), dtype=torch.int64, device=device)
    out_draft_len = torch.empty((batch,), dtype=torch.int32, device=device)
    out_page_table = torch.empty(
        (batch, max_blocks), dtype=req_page_tables.dtype, device=device
    )
    out_max_odd = torch.empty((batch,), dtype=torch.int32, device=device)
    fallback_params = torch.empty((1,), dtype=torch.float32, device=device)
    (
        consumed_arg,
        consumed_stride,
        state_rows_arg,
        state_row_stride,
        pt_arg,
        pt_stride,
        params_arg,
        params_stride,
    ) = _resolve_prologue_strided_inputs(
        req_consumed,
        req_state_rows,
        req_page_tables,
        req_params,
        fallback_params=fallback_params,
        max_blocks=int(max_blocks),
    )

    if row_slots.is_cuda:
        pt_pad = min(256, max(16, triton.next_power_of_2(max(1, max_blocks))))
        torch.library.wrap_triton(_pack_tree_round_prologue_kernel)[(batch,)](
            row_slots.contiguous(),
            row_gens.contiguous(),
            live_rows.contiguous(),
            req_gen.contiguous(),
            req_status.contiguous(),
            consumed_arg,
            state_rows_arg,
            req_pending.contiguous(),
            pt_arg,
            req_seed_i64.contiguous(),
            params_arg,
            req_max_new.contiguous(),
            req_gen_toks.contiguous(),
            host_limits.contiguous(),
            out_active,
            out_starts,
            out_state_rows,
            out_pending,
            out_seeds,
            out_temps,
            out_token_limits,
            out_draft_tok,
            out_draft_pos,
            out_draft_len,
            out_page_table,
            out_max_odd,
            consumed_stride,
            state_row_stride,
            pt_stride,
            params_stride,
            W=int(width),
            BLOCK_LEN=int(block_len),
            CAPACITY=int(capacity),
            VOCAB=int(vocab),
            NOISE_TOK=int(noise_token_id),
            MAX_BLOCKS=int(max_blocks),
            PT_PAD=pt_pad,
            HAS_PARAMS=has_params,
            SCRATCH_PAGE_NONNEG=bool(scratch_page_nonneg),
            RATIO2_STRIDE=int(ratio2_stride),
            RATIO2_PAGE_SLOTS=int(ratio2_page_slots),
            num_warps=4,
        )
    else:
        live = int(live_rows.reshape(-1)[0].item())
        w_i = int(width)
        blk_i = int(block_len)
        cap_i = int(capacity)
        vocab_i = int(vocab)
        noise_i = int(noise_token_id)
        mb_i = int(max_blocks)
        r2_stride = int(ratio2_stride)
        r2_slots = int(ratio2_page_slots)
        for row in range(int(batch)):
            slot = int(row_slots[row].item())
            rgen = int(row_gens[row].item())
            safe = min(max(slot, 0), cap_i - 1)
            act = (
                row < live
                and 0 <= slot < cap_i
                and int(req_gen[safe].item()) == rgen
                and int(req_status[safe].item()) == 1
            )
            start = int(consumed_arg[safe].reshape(-1)[0].item()) if act else 0
            srow = int(state_rows_arg[safe].reshape(-1)[0].item()) if act else 0
            pend = int(req_pending[safe].item()) if act else 0
            pend = min(max(pend, 0), vocab_i - 1)
            seed = int(req_seed_i64[safe].item()) & 0x7FFFFFFFFFFFFFFF
            rem = min(
                max(int(req_max_new[safe].item()) - int(req_gen_toks[safe].item()), 1),
                w_i,
            )
            hlim = min(max(int(host_limits[row].item()), 1), w_i)
            tlim = min(rem, hlim)

            out_active[row] = act
            out_starts[row] = start
            out_state_rows[row] = srow
            out_pending[row] = pend
            out_seeds[row] = seed
            if has_params:
                out_temps[row] = (
                    float(params_arg[safe].reshape(-1)[0].item()) if act else 1.0
                )
            out_token_limits[row] = tlim if act else 0
            out_draft_len[row] = blk_i if act else 0

            if scratch_page_nonneg:
                odd_cap = w_i
            else:
                s_pos = max(start, 0)
                p0 = s_pos // r2_stride
                p_last = (s_pos + w_i - 1) // r2_stride
                free_in_p0 = r2_slots - (s_pos % r2_stride) // 2
                odd_cap = w_i if p_last > p0 else free_in_p0
                odd_cap = min(max(odd_cap, 1), w_i)
            out_max_odd[row] = odd_cap

            for c in range(blk_i):
                flat = row * blk_i + c
                out_draft_tok[flat] = pend if c == 0 else noise_i
                out_draft_pos[flat] = (start + c) if act else -1
            if act:
                out_page_table[row].copy_(pt_arg[safe, :mb_i])
            else:
                out_page_table[row].fill_(-1)
    return (
        out_active,
        out_starts,
        out_state_rows,
        out_pending,
        out_seeds,
        out_temps,
        out_token_limits,
        out_draft_tok,
        out_draft_pos,
        out_draft_len,
        out_page_table,
        out_max_odd,
    )


__all__ = [
    "DEFAULT_BRIDGE_CHAIN_WIDTHS",
    "DEFAULT_MAX_TREE_BATCH",
    "DEFAULT_NARROW_CHAIN_WIDTHS",
    "DEFAULT_TREE_WIDTHS",
    "HybridTreeCatalogConfig",
    "PreparedTreeBroadcast",
    "_expand_token_page_table",
    "_pack_tree_round_prologue_kernel",
    "_pack_tree_verify_metadata_kernel",
    "create_tree_broadcast_runtime",
    "pack_tree_round_prologue",
    "pack_tree_verify_metadata",
    "resolve_hybrid_tree_widths",
    "tree_broadcast_words_per_row",
]
