# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grouped-superpage decode context parallel (DCP) placement, radix top-k merge, and active-KV reconstruction for Mistral 5.

Tokens are interleaved across DCP ranks in contiguous ``GROUP_TOKENS = 16`` chunks:
global position ``t`` belongs to group ``g = t // 16``, owned by DCP rank ``g % W``
at local index ``(g // W) * 16 + (t % 16)``. Each rank stores ``PAGE_TOKENS = 64``
local tokens per physical KV/index page (4 cycles of 16 tokens), so one shared logical
superpage covers ``64 * W`` global positions (128 tokens at DCP=2, 256 at DCP=4).

- **Chunked single-sequence prefill (``C=1``):** Uses a single-launch 5-plane Pure-CuTeDSL
  SM-P2P ``PCIeDCPKVReconstruct.reconstruct_m5_kv`` kernel to reconstruct only the live
  superpage window ``[start_sp, end_sp)`` into a shared linear scratch buffer, unlocking
  ``fp8_prefill_fused`` and dual-microbatch causal ping-pong prefill at near-zero overhead.
- **Decode / verify / multi-request prefill / MTP:** Uses gated single-RTT score-only
  ``PCIeSmP2PAllGather`` + a 1-read register-resident 4-pass 8-bit MSB radix top-2048
  merge kernel (with exact ``(score, W - 1 - rank, -local_idx)`` tie-breaking), followed
  by ``DcpAllToAll`` head gather + local QSA + ``PreparedLseReduceScatter``.
"""

from __future__ import annotations

import itertools as _itertools
import weakref as _weakref
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.tuning import declare

from .pool import PAGE_TOKENS

# Rows per collective slice: bounds head-exchange and candidate-gather scratch during chunked prefill.
SLICE_ROWS = 256
GROUP_TOKENS = 16
SUPPORTED_DCP_SIZES = (2, 4)
_LOCAL_IDX_MASK = tl.constexpr(0x3FFFFFFF)  # 30 bits -> supports >1B local tokens

_RECON_OWNERS = _weakref.WeakValueDictionary()
_RECON_HANDLES = _itertools.count(1)


@dataclass(frozen=True)
class ContextShards:
    """One rank's share of the grouped-superpage global context (``GROUP_TOKENS = 16``).

    Compiled forwards are shared by every rank, so ``index`` holds this rank's DCP-local
    rank as a one-element int64 device tensor rather than a traced Python constant.
    For subgroup DCP (e.g. ``DCP=2`` on ``TP=4`` with pairs ``{0,1}`` and ``{2,3}``),
    ``group_ranks`` records the global TP ranks belonging to this subgroup.
    """

    rank: int = 0
    world: int = 1
    index: torch.Tensor | None = None
    group_ranks: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.world < 1 or not 0 <= self.rank < self.world:
            raise ValueError("Mistral 5 context shards require a rank within a positive world")
        if self.world > 1 and (
            self.index is None or self.index.shape != (1,) or self.index.dtype != torch.int64
        ):
            raise ValueError("Mistral 5 context shards require the rank as a one-element int64 device tensor")

    @classmethod
    def on(
        cls,
        rank: int,
        world: int,
        device: torch.device | str,
        *,
        global_rank: int | None = None,
        tp_world: int | None = None,
    ) -> ContextShards:
        r = int(rank)
        w = int(world)
        dev = torch.device(device)
        idx = torch.tensor([r], dtype=torch.int64, device=dev) if w > 1 else None
        grp_ranks = None
        if w > 1 and tp_world is not None and int(tp_world) > w:
            gr = r if global_rank is None else int(global_rank)
            if gr % w != r:
                raise ValueError(f"subgroup DCP requires rank == global_rank % world, got {r} vs {gr} % {w}")
            base = (gr // w) * w
            grp_ranks = torch.tensor(list(range(base, base + w)), dtype=torch.int64, device=dev)
        if dev.type == "cuda":
            from ignition.preparation.persistent import persistent_copy
            from ignition.preparation.tensor_metadata import record_numeric_tensor

            if idx is not None:
                idx = persistent_copy(idx)
                record_numeric_tensor(idx)
            if grp_ranks is not None:
                grp_ranks = persistent_copy(grp_ranks)
                record_numeric_tensor(grp_ranks)
        return cls(r, w, idx, grp_ranks)

    @property
    def owner(self) -> int | torch.Tensor:
        return 0 if self.index is None else self.index

    @property
    def page_tokens(self) -> int:
        return PAGE_TOKENS * self.world

    def token_slots(self, positions: torch.Tensor, tables: torch.Tensor) -> torch.Tensor:
        """Return local physical KV/index slot per global position, or -1 if inactive/peer-owned."""
        safe = positions.clamp(min=0)
        if self.world == 1:
            local = safe
            owned = positions >= 0
        else:
            group = torch.div(safe, GROUP_TOKENS, rounding_mode="trunc")
            cycle = torch.div(group, self.world, rounding_mode="trunc")
            local = cycle * GROUP_TOKENS + (safe - group * GROUP_TOKENS)
            owned = (positions >= 0) & ((group % self.world) == self.owner)
        column = torch.div(local, PAGE_TOKENS, rounding_mode="trunc").clamp(0, tables.shape[-1] - 1)
        if tables.ndim == 2 and tables.shape[0] == 1 and positions.ndim == 1:
            page = tables[0].index_select(0, column.long()).long()
        else:
            page = tables.gather(-1, column[..., None].long()).squeeze(-1).long()
        live = owned & (page >= 0)
        return torch.where(live, page * PAGE_TOKENS + (local % PAGE_TOKENS), -1)

    def local_tokens(self, lengths: torch.Tensor) -> torch.Tensor:
        """Return this rank's count of owned positions in ``[0, lengths)`` under ``GROUP_TOKENS = 16``."""
        safe = lengths.clamp(min=0)
        if self.world == 1:
            return safe
        span = GROUP_TOKENS * self.world
        full_cycles = torch.div(safe, span, rounding_mode="trunc")
        rem = safe - full_cycles * span
        owner = self.owner.to(dtype=safe.dtype, device=safe.device) if isinstance(self.owner, torch.Tensor) else self.owner
        tail = (rem - owner * GROUP_TOKENS).clamp(0, GROUP_TOKENS)
        return (full_cycles * GROUP_TOKENS + tail).to(lengths.dtype)


@triton.jit
def _compute_merge_gate_kernel(
    positions_ptr,
    gate_ptr,
    ROWS: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Set ``gate[0] = 1`` iff any row has ``global_pos >= TOPK`` (needs cross-rank top-k merge)."""
    need = tl.zeros((), dtype=tl.int32)
    offs = tl.arange(0, BLOCK)
    for start in range(0, ROWS, BLOCK):
        idx = start + offs
        mask = idx < ROWS
        pos = tl.load(positions_ptr + idx, mask=mask, other=-1).to(tl.int64)
        if tl.max((pos >= TOPK).to(tl.int32), axis=0) > 0:
            need = 1
    tl.store(gate_ptr, need)


@triton.jit
def _pack_scores_kernel(
    indices_ptr,
    scores_ptr,
    local_lens_ptr,
    packed_ptr,
    gate_ptr,
    idx_stride,
    score_stride,
    packed_stride,
    TOPK: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    """Sanitize local top-k float32 scores into ``packed_ptr`` (invalid/NaN -> ``-inf``, ``-0.0 -> +0.0``)."""
    if HAS_GATE:
        if tl.load(gate_ptr) == 0:
            return
    row = tl.program_id(0).to(tl.int64)
    local_len = tl.load(local_lens_ptr + row).to(tl.int32)
    cols = tl.arange(0, TOPK)
    idx = tl.load(indices_ptr + row * idx_stride + cols).to(tl.int32)
    score = tl.load(scores_ptr + row * score_stride + cols).to(tl.float32)
    valid = (idx >= 0) & (idx < local_len) & (score == score)
    out = tl.where(valid, score + 0.0, -float("inf"))
    tl.store(packed_ptr + row * packed_stride + cols, out)


@triton.jit
def _score_to_u32_key(score, extra_valid):
    """Map IEEE-754 float32 to order-preserving uint32 > 0 for valid entries, or 0 for invalid/-inf/NaN."""
    s = score + 0.0
    u = s.to(tl.uint32, bitcast=True)
    valid = (s > -float("inf")) & (s == s) & extra_valid
    ord_u = tl.where((u & 0x80000000) != 0, ~u, u | 0x80000000)
    return tl.where(valid, ord_u, tl.full((), 0, dtype=tl.uint32))


@triton.jit
def _radix_select_bin(hist, bins, remaining):
    """Select the highest 8-bit radix bin whose suffix count covers ``remaining``."""
    at_least = tl.cumsum(hist, 0, reverse=True)
    packed = tl.max(
        tl.where(
            at_least >= remaining,
            (bins << 40) | ((at_least - hist).to(tl.int64) << 20) | hist.to(tl.int64),
            -1,
        ),
        0,
    )
    above = ((packed >> 20) & 0xFFFFF).to(tl.int32)
    bin_count = (packed & 0xFFFFF).to(tl.int32)
    return (packed >> 40).to(tl.uint32), remaining - above, bin_count


@triton.jit
def _merge_owned_topk_kernel(
    gathered_scores_ptr,
    own_indices_ptr,
    local_lens_ptr,
    out_indices_ptr,
    rank_ptr,
    gate_ptr,
    gathered_row_stride,
    gathered_rank_stride,
    own_stride,
    out_stride,
    WORLD: tl.constexpr,
    TOPK: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    """1-read register-resident 4-pass 8-bit MSB radix top-``TOPK`` merge with exact tie-breaking.

    Reads each rank's ``TOPK`` scores once into registers (supporting both ``[WORLD, ROWS, TOPK]``
    rank-major output from ``PCIeSmP2PAllGather`` and ``[ROWS, WORLD * TOPK]`` row-major output),
    finds the exact global ``TOPK`` cutoff via 4-pass 8-bit MSB radix histogram with early exit,
    breaks cross-rank ties via exact rank-quota telescoping ``(score, W - 1 - rank)`` and rare
    intra-rank boundary ties via in-register radix on ``-local_idx``, and compacts this rank's
    owned indices directly to ``out_indices`` with ``-1`` trailing padding (zero ``tl.sort``).
    """
    if HAS_GATE:
        if tl.load(gate_ptr) == 0:
            return
    row = tl.program_id(0).to(tl.int64)
    rank = tl.load(rank_ptr).to(tl.int32)
    local_len = tl.load(local_lens_ptr + row).to(tl.int32)
    cols = tl.arange(0, TOPK)
    base_g = gathered_scores_ptr + row * gathered_row_stride

    own_idx = tl.load(own_indices_ptr + row * own_stride + cols).to(tl.int32)
    own_valid = (own_idx >= 0) & (own_idx < local_len)

    s0 = tl.load(base_g + cols).to(tl.float32)
    s1 = tl.load(base_g + gathered_rank_stride + cols).to(tl.float32)
    k0 = _score_to_u32_key(s0, tl.where(rank == 0, own_valid, True))
    k1 = _score_to_u32_key(s1, tl.where(rank == 1, own_valid, True))
    v0 = k0 > 0
    v1 = k1 > 0
    total_valid = tl.sum(v0.to(tl.int32), 0) + tl.sum(v1.to(tl.int32), 0)
    own_key = tl.where(rank == 0, k0, k1)

    if WORLD == 4:
        s2 = tl.load(base_g + 2 * gathered_rank_stride + cols).to(tl.float32)
        s3 = tl.load(base_g + 3 * gathered_rank_stride + cols).to(tl.float32)
        k2 = _score_to_u32_key(s2, tl.where(rank == 2, own_valid, True))
        k3 = _score_to_u32_key(s3, tl.where(rank == 3, own_valid, True))
        v2 = k2 > 0
        v3 = k3 > 0
        total_valid = total_valid + tl.sum(v2.to(tl.int32), 0) + tl.sum(v3.to(tl.int32), 0)
        own_key = tl.where(rank == 2, k2, tl.where(rank == 3, k3, own_key))

    # Fast path 1: underfull row (total_valid <= TOPK) -> emit all valid own entries.
    if total_valid <= TOPK:
        owned = own_key > 0
        count = tl.sum(owned.to(tl.int32), 0)
        dst = tl.cumsum(owned.to(tl.int32), 0) - 1
        tl.store(out_indices_ptr + row * out_stride + dst, own_idx, mask=owned)
        tl.store(out_indices_ptr + row * out_stride + cols, -1, mask=cols >= count)
        return

    # 4-pass 8-bit MSB radix cutoff search (all in registers, 0 GMEM re-reads).
    bins = tl.arange(0, 256).to(tl.int64)
    remaining = tl.full((), TOPK, dtype=tl.int32)

    hist0 = tl.histogram(((k0 >> 24) & 0xFF).to(tl.int32), 256, mask=v0) + tl.histogram(
        ((k1 >> 24) & 0xFF).to(tl.int32), 256, mask=v1
    )
    if WORLD == 4:
        hist0 = (
            hist0
            + tl.histogram(((k2 >> 24) & 0xFF).to(tl.int32), 256, mask=v2)
            + tl.histogram(((k3 >> 24) & 0xFF).to(tl.int32), 256, mask=v3)
        )
    digit0, remaining, bin_count0 = _radix_select_bin(hist0, bins, remaining)
    prefix = digit0
    resolved_shift = tl.where(bin_count0 == remaining, 24, -1).to(tl.int32)

    for p in tl.static_range(1, 4):
        if resolved_shift < 0:
            shift_prefix = 32 - p * 8
            shift_digit = 32 - (p + 1) * 8
            m0 = v0 & ((k0 >> shift_prefix) == prefix)
            m1 = v1 & ((k1 >> shift_prefix) == prefix)
            hist = tl.histogram(((k0 >> shift_digit) & 0xFF).to(tl.int32), 256, mask=m0) + tl.histogram(
                ((k1 >> shift_digit) & 0xFF).to(tl.int32), 256, mask=m1
            )
            if WORLD == 4:
                m2 = v2 & ((k2 >> shift_prefix) == prefix)
                m3 = v3 & ((k3 >> shift_prefix) == prefix)
                hist = (
                    hist
                    + tl.histogram(((k2 >> shift_digit) & 0xFF).to(tl.int32), 256, mask=m2)
                    + tl.histogram(((k3 >> shift_digit) & 0xFF).to(tl.int32), 256, mask=m3)
                )
            digit_p, remaining, bin_count_p = _radix_select_bin(hist, bins, remaining)
            prefix = (prefix << 8) | digit_p
            resolved_shift = tl.where(bin_count_p == remaining, shift_digit, -1).to(tl.int32)

    early_done = resolved_shift >= 0
    if early_done:
        cutoff = prefix << resolved_shift.to(tl.uint32)
        owned = own_key >= cutoff
    else:
        cutoff = prefix
        gt0 = tl.sum((k0 > cutoff).to(tl.int32), 0)
        gt1 = tl.sum((k1 > cutoff).to(tl.int32), 0)
        eq0 = tl.sum((k0 == cutoff).to(tl.int32), 0)
        eq1 = tl.sum((k1 == cutoff).to(tl.int32), 0)
        total_gt = gt0 + gt1
        eq_before = tl.where(rank > 0, eq0, 0)
        own_eq = tl.where(rank == 0, eq0, eq1)
        if WORLD == 4:
            gt2 = tl.sum((k2 > cutoff).to(tl.int32), 0)
            gt3 = tl.sum((k3 > cutoff).to(tl.int32), 0)
            eq2 = tl.sum((k2 == cutoff).to(tl.int32), 0)
            eq3 = tl.sum((k3 == cutoff).to(tl.int32), 0)
            total_gt = total_gt + gt2 + gt3
            eq_before = eq_before + tl.where(rank > 1, eq1, 0) + tl.where(rank > 2, eq2, 0)
            own_eq = tl.where(rank == 2, eq2, tl.where(rank == 3, eq3, own_eq))

        quota = tl.minimum(tl.maximum(TOPK - total_gt - eq_before, 0), own_eq)
        if quota == 0:
            owned = own_key > cutoff
        elif quota == own_eq:
            owned = own_key >= cutoff
        else:
            # Rare intra-rank boundary tie: select exact `quota` smallest `own_idx` via in-register radix.
            is_eq = own_key == cutoff
            tie_key = tl.where(is_eq, (_LOCAL_IDX_MASK - own_idx).to(tl.uint32) + 1, tl.full((), 0, dtype=tl.uint32))
            t_rem = quota
            t_hist0 = tl.histogram(((tie_key >> 24) & 0xFF).to(tl.int32), 256, mask=is_eq)
            td0, t_rem, t_bc0 = _radix_select_bin(t_hist0, bins, t_rem)
            t_pref = td0
            t_shift = tl.where(t_bc0 == t_rem, 24, -1).to(tl.int32)
            for tp in tl.static_range(1, 4):
                if t_shift < 0:
                    t_sp = 32 - tp * 8
                    t_sd = 32 - (tp + 1) * 8
                    tm = is_eq & ((tie_key >> t_sp) == t_pref)
                    th = tl.histogram(((tie_key >> t_sd) & 0xFF).to(tl.int32), 256, mask=tm)
                    tdp, t_rem, t_bcp = _radix_select_bin(th, bins, t_rem)
                    t_pref = (t_pref << 8) | tdp
                    t_shift = tl.where(t_bcp == t_rem, t_sd, -1).to(tl.int32)
            tie_cutoff = t_pref << tl.where(t_shift >= 0, t_shift, 0).to(tl.uint32)
            owned = (own_key > cutoff) | (is_eq & (tie_key >= tie_cutoff))

    count = tl.sum(owned.to(tl.int32), 0)
    dst = tl.cumsum(owned.to(tl.int32), 0) - 1
    tl.store(out_indices_ptr + row * out_stride + dst, own_idx, mask=owned)
    tl.store(out_indices_ptr + row * out_stride + cols, -1, mask=cols >= count)


def _launch(kernel, grid, args, **meta):
    from torch.fx.experimental.proxy_tensor import get_proxy_mode

    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        torch.library.wrap_triton(kernel)[grid](*args, **meta)
    else:
        kernel[grid](*args, **meta)


def prepare_compute_merge_gate(positions: torch.Tensor, gate: torch.Tensor, *, topk: int):
    rows = int(positions.shape[0])
    block = min(1024, triton.next_power_of_2(max(rows, 32)))
    options = dict(ROWS=rows, TOPK=int(topk), BLOCK=block, num_warps=4)
    compiled = prepare_triton(_compute_merge_gate_kernel, (positions, gate), (1, 1, 1), **options).compiled
    return compiled, options


def compute_merge_gate(
    positions: torch.Tensor,
    gate: torch.Tensor,
    *,
    topk: int,
    compiled=None,
    options: dict | None = None,
) -> None:
    if compiled is not None:
        assert options is not None
        launch_triton(_compute_merge_gate_kernel, compiled, (positions, gate), (1, 1, 1), **options)
    else:
        rows = int(positions.shape[0])
        block = min(1024, triton.next_power_of_2(max(rows, 32)))
        _launch(_compute_merge_gate_kernel, (1,), (positions, gate), ROWS=rows, TOPK=int(topk), BLOCK=block, num_warps=4)


def prepare_pack_scores(
    indices: torch.Tensor,
    scores: torch.Tensor,
    local_lens: torch.Tensor,
    packed: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
):
    rows, topk = int(indices.shape[0]), int(indices.shape[1])
    gate_arg = local_lens if gate is None else gate
    has_gate = gate is not None
    options = dict(TOPK=topk, HAS_GATE=has_gate, num_warps=4)
    compiled = prepare_triton(
        _pack_scores_kernel,
        (
            indices,
            scores,
            local_lens,
            packed,
            gate_arg,
            int(indices.stride(0)),
            int(scores.stride(0)),
            int(packed.stride(0)),
        ),
        (rows, 1, 1),
        **options,
    ).compiled
    return compiled, options


def pack_scores(
    indices: torch.Tensor,
    scores: torch.Tensor,
    local_lens: torch.Tensor,
    packed: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
    compiled=None,
    options: dict | None = None,
) -> None:
    rows, topk = int(indices.shape[0]), int(indices.shape[1])
    gate_arg = local_lens if gate is None else gate
    args = (
        indices,
        scores,
        local_lens,
        packed,
        gate_arg,
        int(indices.stride(0)),
        int(scores.stride(0)),
        int(packed.stride(0)),
    )
    if compiled is not None:
        assert options is not None
        launch_triton(_pack_scores_kernel, compiled, args, (rows, 1, 1), **options)
    else:
        _launch(_pack_scores_kernel, (rows,), args, TOPK=topk, HAS_GATE=gate is not None, num_warps=4)


def _gathered_strides(gathered_scores: torch.Tensor, topk: int) -> tuple[int, int]:
    """Return ``(row_stride, rank_stride)`` for ``[WORLD, ROWS, TOPK]`` or ``[ROWS, WORLD * TOPK]``."""
    if gathered_scores.ndim == 3:
        return int(gathered_scores.stride(1)), int(gathered_scores.stride(0))
    return int(gathered_scores.stride(0)), int(topk)


def prepare_merge_owned_topk(
    gathered_scores: torch.Tensor,
    own_indices: torch.Tensor,
    local_lens: torch.Tensor,
    out_indices: torch.Tensor,
    shards: ContextShards,
    *,
    gate: torch.Tensor | None = None,
):
    if shards.world not in (2, 4):
        raise ValueError(f"Mistral 5 DCP merge supports world sizes 2 and 4, got {shards.world}")
    assert shards.index is not None
    rows, topk = int(out_indices.shape[0]), int(out_indices.shape[1])
    row_stride, rank_stride = _gathered_strides(gathered_scores, topk)
    gate_arg = local_lens if gate is None else gate
    options = dict(WORLD=shards.world, TOPK=topk, HAS_GATE=gate is not None, num_warps=8)
    compiled = prepare_triton(
        _merge_owned_topk_kernel,
        (
            gathered_scores,
            own_indices,
            local_lens,
            out_indices,
            shards.index,
            gate_arg,
            row_stride,
            rank_stride,
            int(own_indices.stride(0)),
            int(out_indices.stride(0)),
        ),
        (rows, 1, 1),
        **options,
    ).compiled
    return compiled, options


def merge_owned_topk(
    gathered_scores: torch.Tensor,
    own_indices: torch.Tensor,
    local_lens: torch.Tensor,
    out_indices: torch.Tensor,
    shards: ContextShards,
    *,
    gate: torch.Tensor | None = None,
    compiled=None,
    options: dict | None = None,
) -> None:
    if shards.world not in (2, 4):
        raise ValueError(f"Mistral 5 DCP merge supports world sizes 2 and 4, got {shards.world}")
    assert shards.index is not None
    rows, topk = int(out_indices.shape[0]), int(out_indices.shape[1])
    row_stride, rank_stride = _gathered_strides(gathered_scores, topk)
    gate_arg = local_lens if gate is None else gate
    args = (
        gathered_scores,
        own_indices,
        local_lens,
        out_indices,
        shards.index,
        gate_arg,
        row_stride,
        rank_stride,
        int(own_indices.stride(0)),
        int(out_indices.stride(0)),
    )
    if compiled is not None:
        assert options is not None
        launch_triton(_merge_owned_topk_kernel, compiled, args, (rows, 1, 1), **options)
    else:
        _launch(
            _merge_owned_topk_kernel,
            (rows,),
            args,
            WORLD=shards.world,
            TOPK=topk,
            HAS_GATE=gate is not None,
            num_warps=8,
        )


@dataclass(frozen=True)
class Mistral5DCPReconBuffer:
    """Shared linear reconstructed FP8-block128 KV + FP8 planar index buffer reused across Sparse MQA layers."""

    key_cache: torch.Tensor      # [total_pages, 64, 1, 256] float8_e4m3fn
    value_cache: torch.Tensor    # [total_pages, 64, 1, 256] float8_e4m3fn
    key_scales: torch.Tensor     # [total_pages, 64, 1, 2] float32
    value_scales: torch.Tensor   # [total_pages, 64, 1, 2] float32
    index_k_cache: torch.Tensor  # [total_pages, 8448] uint8
    max_superpages: int
    dcp_world: int

    @classmethod
    def allocate(
        cls,
        *,
        max_superpages: int,
        dcp_world: int,
        device: torch.device | str,
    ) -> Mistral5DCPReconBuffer:
        total_pages = int(max_superpages) * int(dcp_world)
        return cls(
            key_cache=torch.zeros((total_pages, PAGE_TOKENS, 1, 256), dtype=torch.float8_e4m3fn, device=device),
            value_cache=torch.zeros((total_pages, PAGE_TOKENS, 1, 256), dtype=torch.float8_e4m3fn, device=device),
            key_scales=torch.zeros((total_pages, PAGE_TOKENS, 1, 2), dtype=torch.float32, device=device),
            value_scales=torch.zeros((total_pages, PAGE_TOKENS, 1, 2), dtype=torch.float32, device=device),
            index_k_cache=torch.zeros((total_pages, PAGE_TOKENS * (128 + 4)), dtype=torch.uint8, device=device),
            max_superpages=int(max_superpages),
            dcp_world=int(dcp_world),
        )

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.key_cache, self.value_cache, self.key_scales, self.value_scales, self.index_k_cache)


@torch.library.custom_op(
    "flare::m5_dcp_kv_reconstruct",
    mutates_args=("d_key", "d_val", "d_ks", "d_vs", "d_idx"),
)
def _m5_dcp_kv_reconstruct_op(
    c_key: torch.Tensor,
    c_val: torch.Tensor,
    c_ks: torch.Tensor,
    c_vs: torch.Tensor,
    c_idx: torch.Tensor,
    page_table: torch.Tensor,
    d_key: torch.Tensor,
    d_val: torch.Tensor,
    d_ks: torch.Tensor,
    d_vs: torch.Tensor,
    d_idx: torch.Tensor,
    start_sp: torch.Tensor,
    end_sp: torch.Tensor,
    handle: int,
) -> None:
    op = _RECON_OWNERS[handle]
    from hyperflare_recipes.components.collectives import _runtime_in_capture_context, enter_runtime_capture

    capture = getattr(op.runtime, "capture", None)
    kw = dict(max_superpages=op.max_superpages)
    if op.plan is not None:
        kw["plan"] = op.plan
    if (
        c_key.is_cuda
        and torch.cuda.is_current_stream_capturing()
        and callable(capture)
        and not _runtime_in_capture_context(op.runtime)
    ):
        with enter_runtime_capture(op.runtime, stream=torch.cuda.current_stream(c_key.device)):
            op.runtime.reconstruct_m5_kv(
                c_key, c_val, c_ks, c_vs, c_idx, page_table,
                d_key, d_val, d_ks, d_vs, d_idx,
                start_sp, end_sp, **kw,
            )
    else:
        op.runtime.reconstruct_m5_kv(
            c_key, c_val, c_ks, c_vs, c_idx, page_table,
            d_key, d_val, d_ks, d_vs, d_idx,
            start_sp, end_sp, **kw,
        )


@_m5_dcp_kv_reconstruct_op.register_fake
def _m5_dcp_kv_reconstruct_fake(
    c_key, c_val, c_ks, c_vs, c_idx, page_table, d_key, d_val, d_ks, d_vs, d_idx, start_sp, end_sp, handle
):
    pass


class PreparedMistral5DCPRecon:
    """Prepared 1-launch 5-plane SM-P2P active-KV reconstructor for Mistral 5 prefill."""

    def __init__(
        self,
        *,
        c_key: torch.Tensor,
        c_val: torch.Tensor,
        c_ks: torch.Tensor,
        c_vs: torch.Tensor,
        c_idx: torch.Tensor,
        page_table: torch.Tensor,
        recon_buffer: Mistral5DCPReconBuffer,
        runtime,
        session,
        coordinator,
        name: str,
    ) -> None:
        from b12x.comm import pcie

        self.runtime = runtime
        self.recon_buffer = recon_buffer
        self.max_superpages = int(recon_buffer.max_superpages)
        self.page_tokens = PAGE_TOKENS * int(recon_buffer.dcp_world)
        dev = c_key.device
        self._zero_sp = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._end_sp_scratch = torch.zeros((1,), dtype=torch.int32, device=dev)
        call = dict(
            c_key=c_key,
            c_val=c_val,
            c_ks=c_ks,
            c_vs=c_vs,
            c_idx=c_idx,
            page_table=page_table,
            d_key=recon_buffer.key_cache,
            d_val=recon_buffer.value_cache,
            d_ks=recon_buffer.key_scales,
            d_vs=recon_buffer.value_scales,
            d_idx=recon_buffer.index_k_cache,
            start_sp=self._zero_sp,
            end_sp=self._end_sp_scratch,
            max_superpages=self.max_superpages,
        )
        query = pcie.owner_query_from_runtime(
            runtime, surface="DcpKvReconstruct.reconstruct_m5_kv", call=call
        )
        self.plan = pcie.owner_plan(query, runtime=runtime)
        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda state, c=call: pcie.owner_prepared_call(state, **c),
                    collective=pcie.owner_collective(runtime, key=name),
                ),
            ),
            coordinator=coordinator,
        )
        self.handle = next(_RECON_HANDLES)
        _RECON_OWNERS[self.handle] = self

    def __call__(
        self,
        c_key: torch.Tensor,
        c_val: torch.Tensor,
        c_ks: torch.Tensor,
        c_vs: torch.Tensor,
        c_idx: torch.Tensor,
        page_table: torch.Tensor,
        start_sp: torch.Tensor,
        end_sp: torch.Tensor,
    ) -> None:
        buf = self.recon_buffer
        _m5_dcp_kv_reconstruct_op(
            c_key, c_val, c_ks, c_vs, c_idx, page_table,
            buf.key_cache, buf.value_cache, buf.key_scales, buf.value_scales, buf.index_k_cache,
            start_sp, end_sp, self.handle,
        )


@dataclass(frozen=True)
class ContextParallel:
    """Decode context parallel resources shared by all Sparse MQA and MTP layers of one rank."""

    shards: ContextShards
    heads: object
    candidates: object
    coordinator: object
    remote: bool = False
    recon: object | None = None
    recon_buffer: Mistral5DCPReconBuffer | None = None
    identity_page_table: torch.Tensor | None = None
    dcp_group: object | None = None
    owned_extra_runtimes: tuple[object, ...] = ()

    @property
    def candidates_rank_major(self) -> bool:
        """True when ``candidates`` uses ``PCIeSmP2PAllGather`` outputting ``[world, rows, topk]``."""
        return bool(getattr(self.candidates, "SM_P2P_ALL_GATHER", False))

    @property
    def supports_prefill_recon(self) -> bool:
        return (
            not self.remote
            and self.recon is not None
            and self.recon_buffer is not None
            and self.identity_page_table is not None
        )

    def slices(self, rows: int) -> list[tuple[int, int]]:
        return [(start, min(start + SLICE_ROWS, rows)) for start in range(0, rows, SLICE_ROWS)]


__all__ = [
    "ContextParallel",
    "ContextShards",
    "GROUP_TOKENS",
    "Mistral5DCPReconBuffer",
    "PreparedMistral5DCPRecon",
    "SLICE_ROWS",
    "SUPPORTED_DCP_SIZES",
    "compute_merge_gate",
    "merge_owned_topk",
    "pack_scores",
    "prepare_compute_merge_gate",
    "prepare_merge_owned_topk",
    "prepare_pack_scores",
]
