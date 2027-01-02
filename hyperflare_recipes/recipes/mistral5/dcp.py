# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grouped-superpage decode context parallel (DCP) placement, radix top-k merge, and active-KV reconstruction for Mistral 5.

Tokens are interleaved across DCP ranks in contiguous ``GROUP_TOKENS = 16`` chunks:
global position ``t`` belongs to group ``g = t // 16``, owned by DCP rank ``g % W``
at local index ``(g // W) * 16 + (t % 16)``. Each rank stores ``PAGE_TOKENS = 64``
local tokens per physical KV/index page (4 cycles of 16 tokens), so one shared logical
superpage covers ``64 * W`` global positions (128 tokens at DCP=2, 256 at DCP=4,
512 at DCP=8).

- **Chunked single-sequence prefill (``C=1``, FP8 backbone KV):** Uses a single-launch
  5-plane Pure-CuTeDSL SM-P2P ``PCIeDCPKVReconstruct.reconstruct_m5_kv`` kernel to
  reconstruct only the live superpage window ``[start_sp, end_sp)`` into a shared linear
  scratch buffer, unlocking ``fp8_prefill_fused`` and dual-microbatch causal ping-pong
  prefill at near-zero overhead.
- **Decode / verify / multi-request prefill / BF16 KV / MTP:** Uses gated score-only
  all-gather (rank-major ``PCIeSmP2PAllGather`` or row-major transport) + exact
  ``(score, -rank, -local_idx)`` top-``TOPK`` merge (1-read register-resident 4-pass
  8-bit MSB radix for ``WORLD in (2, 4)`` and single-sort rank-local binary search for
  ``WORLD == 8``), followed by head gather + local QSA + ``PreparedLseReduceScatter``.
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
_SUPPORTED_MERGE_WORLDS = (2, 4, 8)
_EMPTY_KEY = tl.constexpr(-9223372036854775808)
_INVALID_ORD = tl.constexpr(-2147483648)  # INT32_MIN < ord(-FLT_MAX) - 1 = -2139095041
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
        if tables.shape[-1] == 0:
            return torch.full_like(positions, -1, dtype=torch.long)
        col_raw = torch.div(local, PAGE_TOKENS, rounding_mode="trunc")
        in_range = (col_raw >= 0) & (col_raw < tables.shape[-1])
        column = col_raw.clamp(0, tables.shape[-1] - 1)
        if tables.ndim == 2 and tables.shape[0] == 1 and positions.ndim == 1:
            page = tables[0].index_select(0, column.long()).long()
        else:
            page = tables.gather(-1, column[..., None].long()).squeeze(-1).long()
        live = owned & in_range & (page >= 0)
        return torch.where(live, page * PAGE_TOKENS + (local % PAGE_TOKENS), -1)

    def local_tokens(self, lengths: torch.Tensor) -> torch.Tensor:
        """Return this rank's count of owned positions in ``[0, lengths)`` under ``GROUP_TOKENS = 16``."""
        safe = lengths.clamp(min=0)
        if self.world == 1:
            return safe
        span = GROUP_TOKENS * self.world
        full_cycles = torch.div(safe, span, rounding_mode="trunc")
        rem = safe - full_cycles * span
        owner = (
            self.owner.to(dtype=safe.dtype, device=safe.device)
            if isinstance(self.owner, torch.Tensor)
            else self.owner
        )
        tail = (rem - owner * GROUP_TOKENS).clamp(0, GROUP_TOKENS)
        return (full_cycles * GROUP_TOKENS + tail).to(lengths.dtype)


@triton.jit
def _orderable(scores):
    """Map non-NaN float32 scores to order-preserving signed int32 keys (``-0.0`` canonicalized to ``+0.0``)."""
    bits = scores.to(tl.int32, bitcast=True)
    ord_s = tl.where(bits < 0, bits ^ 2147483647, bits)
    return tl.where(scores == 0.0, 0, ord_s)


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
    all_ones = tl.full((), 0xFFFFFFFF, dtype=tl.uint32)
    ord_u = tl.where((u & 0x80000000) != 0, u ^ all_ones, u | 0x80000000)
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
def _compute_owned_mask_radix(
    base_g,
    own_idx,
    own_valid,
    rank,
    gathered_rank_stride,
    cols,
    WORLD: tl.constexpr,
    TOPK: tl.constexpr,
):
    """1-read register-resident 4-pass 8-bit MSB radix cutoff search for ``WORLD in (2, 4)``."""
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

    if total_valid <= TOPK:
        return own_key > 0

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

    if resolved_shift >= 0:
        cutoff = prefix << resolved_shift.to(tl.uint32)
        return (own_key > 0) & (own_key >= cutoff)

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
        return (own_key > 0) & (own_key > cutoff)
    if quota == own_eq:
        return (own_key > 0) & (own_key >= cutoff)

    # Rare intra-rank boundary tie: select exact `quota` smallest `own_idx` via in-register radix.
    is_eq = own_key == cutoff
    tie_key = tl.where(
        is_eq,
        tl.full((), 0x3FFFFFFF, dtype=tl.uint32) - own_idx.to(tl.uint32) + 1,
        tl.full((), 0, dtype=tl.uint32),
    )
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
    return (own_key > cutoff) | (is_eq & (tie_key >= tie_cutoff))


@triton.jit
def _compute_owned_sorted_bsearch(
    base_g,
    own_idx,
    own_valid,
    rank,
    gathered_rank_stride,
    cols,
    WORLD: tl.constexpr,
    TOPK: tl.constexpr,
    ITERS: tl.constexpr,
):
    """Single-sort rank-local binary search for ``WORLD == 8`` supporting arbitrary rank stride."""
    s_own = tl.load(base_g + rank.to(tl.int64) * gathered_rank_stride + cols).to(tl.float32)
    own_ok = own_valid & (s_own > -float("inf")) & (s_own == s_own)
    own_enc = tl.where(own_ok, own_idx ^ _LOCAL_IDX_MASK, 0).to(tl.int64)
    own_key = tl.where(own_ok, (_orderable(s_own).to(tl.int64) << 32) | own_enc, _EMPTY_KEY)

    k_own = tl.sort(own_key, descending=True)
    ord_own_sorted = (k_own >> 32).to(tl.int32)
    idx_own_sorted = (k_own & _LOCAL_IDX_MASK).to(tl.int32) ^ _LOCAL_IDX_MASK
    num_own_valid = tl.sum((k_own != _EMPTY_KEY).to(tl.int32), axis=0)

    lo = tl.zeros((), dtype=tl.int32)
    hi = num_own_valid
    for _ in range(ITERS):
        if lo < hi:
            mid = (lo + hi + 1) >> 1
            pivot = tl.sum(tl.where(cols == (mid - 1), ord_own_sorted, 0), axis=0)
            global_rank = mid
            for p in range(WORLD):
                if p != rank:
                    s_p = tl.load(base_g + p * gathered_rank_stride + cols).to(tl.float32)
                    v_p = (s_p > -float("inf")) & (s_p == s_p)
                    thresh = pivot - (p < rank).to(tl.int32)
                    global_rank += tl.sum((v_p & (_orderable(s_p) > thresh)).to(tl.int32), axis=0)
            fits = global_rank <= TOPK
            lo = tl.where(fits, mid, lo)
            hi = tl.where(fits, hi, mid - 1)
    return tl.where(cols < lo, idx_own_sorted, -1)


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
    ITERS: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    """Out-of-place top-``TOPK`` merge for disjoint ``own_indices`` and ``out_indices`` buffers."""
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

    if WORLD == 2 or WORLD == 4:
        owned = _compute_owned_mask_radix(
            base_g, own_idx, own_valid, rank, gathered_rank_stride, cols, WORLD=WORLD, TOPK=TOPK
        )
        count = tl.sum(owned.to(tl.int32), 0)
        dst = tl.cumsum(owned.to(tl.int32), 0) - 1
        tl.store(out_indices_ptr + row * out_stride + dst, own_idx, mask=owned)
        tl.store(out_indices_ptr + row * out_stride + cols, -1, mask=cols >= count)
    else:
        out_idx = _compute_owned_sorted_bsearch(
            base_g, own_idx, own_valid, rank, gathered_rank_stride, cols, WORLD=WORLD, TOPK=TOPK, ITERS=ITERS
        )
        tl.store(out_indices_ptr + row * out_stride + cols, out_idx)


@triton.jit
def _merge_owned_topk_inplace_kernel(
    gathered_scores_ptr,
    indices_ptr,
    local_lens_ptr,
    rank_ptr,
    gate_ptr,
    gathered_row_stride,
    gathered_rank_stride,
    indices_stride,
    WORLD: tl.constexpr,
    TOPK: tl.constexpr,
    ITERS: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    """In-place top-``TOPK`` merge taking a single ``indices_ptr`` operand (no aliased pointer args)."""
    if HAS_GATE:
        if tl.load(gate_ptr) == 0:
            return
    row = tl.program_id(0).to(tl.int64)
    rank = tl.load(rank_ptr).to(tl.int32)
    local_len = tl.load(local_lens_ptr + row).to(tl.int32)
    cols = tl.arange(0, TOPK)
    base_g = gathered_scores_ptr + row * gathered_row_stride
    row_indices_ptr = indices_ptr + row * indices_stride

    own_idx = tl.load(row_indices_ptr + cols).to(tl.int32)
    own_valid = (own_idx >= 0) & (own_idx < local_len)

    if WORLD == 2 or WORLD == 4:
        owned = _compute_owned_mask_radix(
            base_g, own_idx, own_valid, rank, gathered_rank_stride, cols, WORLD=WORLD, TOPK=TOPK
        )
        count = tl.sum(owned.to(tl.int32), 0)
        dst = tl.cumsum(owned.to(tl.int32), 0) - 1
        tl.debug_barrier()
        tl.store(row_indices_ptr + dst, own_idx, mask=owned)
        tl.store(row_indices_ptr + cols, -1, mask=cols >= count)
    else:
        out_idx = _compute_owned_sorted_bsearch(
            base_g, own_idx, own_valid, rank, gathered_rank_stride, cols, WORLD=WORLD, TOPK=TOPK, ITERS=ITERS
        )
        tl.debug_barrier()
        tl.store(row_indices_ptr + cols, out_idx)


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


def _validate_topk(topk: int) -> None:
    if topk < 1 or (topk & (topk - 1)) != 0:
        raise ValueError(f"Mistral 5 DCP requires a positive power-of-two topk, got {topk}")


def prepare_pack_scores(
    indices: torch.Tensor,
    scores: torch.Tensor,
    local_lens: torch.Tensor,
    packed: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
):
    rows, topk = int(indices.shape[0]), int(indices.shape[1])
    _validate_topk(topk)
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
        _validate_topk(topk)
        _launch(_pack_scores_kernel, (rows,), args, TOPK=topk, HAS_GATE=gate is not None, num_warps=4)


def _validate_merge_args(shards: ContextShards, topk: int) -> int:
    if shards.world not in _SUPPORTED_MERGE_WORLDS:
        raise ValueError(f"Mistral 5 DCP merge supports world sizes 2, 4, and 8, got {shards.world}")
    _validate_topk(topk)
    # Range [0, topk] has topk + 1 outcomes; bit_length() == ceil(log2(topk + 1)) guarantees lo == hi.
    return topk.bit_length()


def _gathered_strides(gathered_scores: torch.Tensor, topk: int) -> tuple[int, int]:
    """Return ``(row_stride, rank_stride)`` for ``[WORLD, ROWS, TOPK]`` or ``[ROWS, WORLD * TOPK]``."""
    if gathered_scores.ndim == 3:
        return int(gathered_scores.stride(1)), int(gathered_scores.stride(0))
    return int(gathered_scores.stride(0)), int(topk)


def _is_inplace_merge(own_indices: torch.Tensor, out_indices: torch.Tensor) -> bool:
    """Return True when ``own_indices`` and ``out_indices`` refer to the exact same storage slice.

    Raises ``ValueError`` on partial storage overlap so mutable pointer arguments never alias.
    """
    if own_indices is out_indices:
        return True
    if own_indices.device != out_indices.device:
        return False
    own_storage = own_indices.untyped_storage()
    out_storage = out_indices.untyped_storage()
    same_storage = False
    if hasattr(own_indices, "fake_mode") or hasattr(out_indices, "fake_mode"):
        same_storage = own_storage._cdata == out_storage._cdata
    else:
        own_ptr = int(own_storage.data_ptr())
        out_ptr = int(out_storage.data_ptr())
        if own_ptr != 0 and out_ptr != 0:
            own_end = own_ptr + int(own_storage.nbytes())
            out_end = out_ptr + int(out_storage.nbytes())
            same_storage = own_ptr < out_end and out_ptr < own_end
        else:
            same_storage = own_storage._cdata == out_storage._cdata
    if not same_storage:
        return False
    if (
        own_indices.shape == out_indices.shape
        and own_indices.stride() == out_indices.stride()
        and own_indices.storage_offset() == out_indices.storage_offset()
        and own_indices.dtype == out_indices.dtype
    ):
        return True
    # Distinct disjoint slices of the same larger backing tensor do not overlap.
    if own_indices.is_contiguous() and out_indices.is_contiguous():
        es = own_indices.element_size()
        a0 = own_indices.storage_offset() * es
        a1 = a0 + own_indices.numel() * es
        b0 = out_indices.storage_offset() * out_indices.element_size()
        b1 = b0 + out_indices.numel() * out_indices.element_size()
        if a1 <= b0 or b1 <= a0:
            return False
    raise ValueError(
        "merge_owned_topk requires own_indices and out_indices to be either disjoint or the exact same slice"
    )


def prepare_merge_owned_topk(
    gathered_scores: torch.Tensor,
    own_indices: torch.Tensor,
    local_lens: torch.Tensor,
    out_indices: torch.Tensor,
    shards: ContextShards,
    *,
    gate: torch.Tensor | None = None,
):
    rows, topk = int(out_indices.shape[0]), int(out_indices.shape[1])
    iters = _validate_merge_args(shards, topk)
    assert shards.index is not None
    row_stride, rank_stride = _gathered_strides(gathered_scores, topk)
    gate_arg = local_lens if gate is None else gate
    inplace = _is_inplace_merge(own_indices, out_indices)
    options = dict(
        WORLD=shards.world,
        TOPK=topk,
        ITERS=iters,
        HAS_GATE=gate is not None,
        num_warps=8,
    )
    if inplace:
        compiled = prepare_triton(
            _merge_owned_topk_inplace_kernel,
            (
                gathered_scores,
                out_indices,
                local_lens,
                shards.index,
                gate_arg,
                row_stride,
                rank_stride,
                int(out_indices.stride(0)),
            ),
            (rows, 1, 1),
            **options,
        ).compiled
    else:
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
    rows, topk = int(out_indices.shape[0]), int(out_indices.shape[1])
    if compiled is None:
        iters = _validate_merge_args(shards, topk)
    assert shards.index is not None
    row_stride, rank_stride = _gathered_strides(gathered_scores, topk)
    gate_arg = local_lens if gate is None else gate
    inplace = _is_inplace_merge(own_indices, out_indices)
    if inplace:
        kernel = _merge_owned_topk_inplace_kernel
        args = (
            gathered_scores,
            out_indices,
            local_lens,
            shards.index,
            gate_arg,
            row_stride,
            rank_stride,
            int(out_indices.stride(0)),
        )
    else:
        kernel = _merge_owned_topk_kernel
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
        launch_triton(kernel, compiled, args, (rows, 1, 1), **options)
    else:
        _launch(
            kernel,
            (rows,),
            args,
            WORLD=shards.world,
            TOPK=topk,
            ITERS=iters,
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


def supports_dcp_prefill_recon(
    context: ContextParallel | None,
    *,
    fp8_kv_cache: bool,
    mode: str = "prefill",
    shared_page_table: bool = True,
    has_indexer: bool = True,
) -> bool:
    """Single source of truth for single-host FP8-KV DCP prefill reconstruction eligibility."""
    return bool(
        context is not None
        and context.supports_prefill_recon
        and mode == "prefill"
        and shared_page_table
        and fp8_kv_cache
        and has_indexer
    )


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
    "supports_dcp_prefill_recon",
]
