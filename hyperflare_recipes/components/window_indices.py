# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Read-only window-cache addresses shared by attention layers of one forward."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass(frozen=True)
class WindowIndices:
    window_slots: torch.Tensor
    window_indices: torch.Tensor
    window_lengths: torch.Tensor
    window_page_size: int


@triton.jit
def _build_tree_window_indices_kernel(
    Positions,
    Requests,
    Starts,
    QueryStartLoc,
    TreeParents,
    OutSlots,
    OutIndices,
    OutLengths,
    PAGE_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_W: tl.constexpr,
    COMPACT_SLOTS: tl.constexpr = False,
):
    """Build collision-free physical staging slots and SWA attention indices along tree ancestor paths."""
    tok = tl.program_id(0).to(tl.int64)
    pos = tl.load(Positions + tok).to(tl.int64)
    req = tl.load(Requests + tok).to(tl.int64)
    q_beg = tl.load(QueryStartLoc + req).to(tl.int64)
    start = tl.load(Starts + req).to(tl.int64)
    local_row = tok - q_beg
    live = pos >= 0

    base = req * PAGE_SIZE
    if COMPACT_SLOTS:
        slot = tl.where(live, req * (PAGE_SIZE - WINDOW) + local_row, -1)
    else:
        slot = tl.where(live, base + WINDOW + local_row, -1)
    tl.store(OutSlots + tok, slot)

    offs = tl.arange(0, BLOCK_W)
    wm = offs < WIDTH
    out_row = OutIndices + tok * WIDTH

    if not live:
        tl.store(OutLengths + tok, 0)
        tl.store(out_row + offs, -1, mask=wm)
        return

    left = tl.maximum(pos - (WINDOW - 1), 0)

    # Walk parent pointers to collect the root-to-node ancestor chain within the sliding window.
    prefix_len = tl.maximum(start - left, 0)
    anc_rev = tl.full((BLOCK_W,), -1, tl.int64)
    anc_cnt = tl.full((), 0, tl.int64)
    cur = local_row
    for _step in tl.range(0, MAX_DEPTH, num_stages=1):
        valid_cur = cur >= 0
        safe_t = tl.maximum(q_beg + tl.maximum(cur, 0), 0)
        cur_pos = tl.load(Positions + safe_t, mask=valid_cur, other=-1).to(tl.int64)
        keep = valid_cur & (cur_pos >= left)
        anc_rev = tl.where((offs == anc_cnt) & keep, cur, anc_rev)
        anc_cnt += keep.to(tl.int64)
        nxt = tl.load(TreeParents + safe_t, mask=valid_cur, other=-1).to(tl.int64)
        cur = tl.where(valid_cur, nxt, -1)

    total_len = prefix_len + anc_cnt
    # Write committed prefix slots [0 .. prefix_len) and reversed ancestor slots [prefix_len .. total_len).
    p_pos = left + offs
    idx_out = tl.where(offs < prefix_len, base + (p_pos % WINDOW), -1)
    for k_i in tl.range(0, MAX_DEPTH, num_stages=1):
        in_anc = k_i < anc_cnt
        rev_idx = anc_cnt - 1 - k_i
        anc_node = tl.sum(tl.where(offs == rev_idx, anc_rev, 0), axis=0)
        target_col = prefix_len + k_i
        idx_out = tl.where((offs == target_col) & in_anc, base + WINDOW + anc_node, idx_out)

    tl.store(OutLengths + tok, total_len.to(tl.int32))
    tl.store(out_row + offs, idx_out.to(tl.int32), mask=wm)


def _tree_window_indices_torch(
    metadata,
    *,
    page_size: int,
    width: int,
    tree_parents: torch.Tensor,
    compact_slots: bool = False,
) -> WindowIndices:
    """Reference CPU/eager builder for tree-structured SWA attention indices."""
    device = metadata.positions.device
    tokens = int(metadata.positions.numel())
    slots = torch.full((tokens,), -1, dtype=torch.int64, device=device)
    indices = torch.full((tokens, width), -1, dtype=torch.int32, device=device)
    lengths = torch.zeros((tokens,), dtype=torch.int32, device=device)

    pos_cpu = metadata.positions.to("cpu", dtype=torch.int64).tolist()
    req_cpu = metadata.requests.to("cpu", dtype=torch.int64).tolist()
    start_cpu = metadata.starts.to("cpu", dtype=torch.int64).tolist()
    qsl_cpu = metadata.query_start_loc.to("cpu", dtype=torch.int64).tolist()
    par_cpu = tree_parents.to("cpu", dtype=torch.int64).tolist()

    for t in range(tokens):
        pos = int(pos_cpu[t])
        if pos < 0:
            continue
        req = int(req_cpu[t])
        q_beg = int(qsl_cpu[req])
        start = int(start_cpu[req])
        local_row = t - q_beg
        base = req * page_size
        if compact_slots:
            slots[t] = req * (page_size - 128) + local_row
        else:
            slots[t] = base + 128 + local_row

        left = max(0, pos - 127)
        entries = [base + (p % 128) for p in range(left, start)]
        chain = []
        cur = local_row
        while cur >= 0:
            if int(pos_cpu[q_beg + cur]) >= left:
                chain.append(cur)
            cur = int(par_cpu[q_beg + cur])
        chain.reverse()
        entries.extend(base + 128 + anc for anc in chain)

        if len(entries) > width:
            raise ValueError(f"tree SWA row {t} requires {len(entries)} entries > width {width}")
        lengths[t] = len(entries)
        if entries:
            indices[t, : len(entries)] = torch.tensor(entries, dtype=torch.int32, device=device)
    return WindowIndices(slots, indices, lengths, page_size)


class PreparedWindowIndices:
    """Refresh window addresses after their packed request metadata is produced.

    Layers may share these buffers while metadata, visibility, and replay bounds
    remain unchanged. Cache payloads and cache writes remain layer-specific.
    ``page_size`` is the logical token extent per request row (equal to the
    physical cache extent when ``compact_slots=False``, or ``128 + staging_tokens``
    when ``compact_slots=True`` splits the 128-token history ring from compact
    newly staged writes), independent of the total packed row capacity. Draft
    blocks expose every live query to every other query in its request; other
    modes use causal windows.
    """

    def __init__(self, metadata, *, mode, tokens, page_size, width, visible=None,
                 replay_start=None, buffers=None, compact_slots: bool = False):
        if mode not in ("decode", "verify", "prefill", "draft"):
            raise ValueError("window indices require a supported attention mode")
        if tokens != metadata.positions.numel() or page_size < 128 or width < 128:
            raise ValueError("window indices must match the packed rows and cache extent")
        if mode == "decode" and page_size != 128:
            raise ValueError("decode window indices require 128-token cache pages")
        if compact_slots and (mode not in ("verify", "draft") or page_size <= 128):
            raise ValueError("compact SWA write slots require verify/draft mode with page_size > 128")
        if compact_slots and (page_size - 128) != metadata.max_query_tokens:
            raise ValueError("compact SWA write slots require page_size == 128 + metadata.max_query_tokens")
        self.metadata, self.mode, self.visible = metadata, mode, visible
        self.replay_start, self.window_page_size = replay_start, page_size
        self.compact_slots = bool(compact_slots)
        self.width = width
        self.offsets = torch.arange(width, device=metadata.positions.device)
        if buffers is None:
            device = metadata.positions.device
            self.window_slots = torch.full((tokens,), -1, dtype=torch.int64, device=device)
            self.window_indices = torch.full((tokens, width), -1, dtype=torch.int32, device=device)
            self.window_lengths = torch.zeros(tokens, dtype=torch.int32, device=device)
        else:
            self.window_slots = buffers.full((tokens,), -1, torch.int64)
            self.window_indices = buffers.full((tokens, width), -1, torch.int32)
            self.window_lengths = buffers.zeros((tokens,), torch.int32)

    def functional(self):
        self.metadata = self.visible = self.replay_start = self.offsets = None
        self.window_slots = self.window_indices = self.window_lengths = None
        return self

    def __call__(self, metadata, visible=None, replay_start=None, *, tree_parents=None):
        m = metadata
        if tree_parents is not None:
            if self.mode != "verify":
                raise ValueError("tree window indices require mode='verify'")
            if visible is not None or replay_start is not None:
                raise ValueError(
                    "tree window indices do not support visible or replay_start bounds"
                )
            staging_tokens = self.window_page_size - 128
            if not (1 <= staging_tokens <= 64):
                raise ValueError(
                    f"tree window indices require 128 < page_size <= 192, got {self.window_page_size}"
                )
            max_query_tokens = int(getattr(m, "max_query_tokens", 1))
            if max_query_tokens > staging_tokens:
                raise ValueError(
                    f"tree window indices require max_query_tokens ({max_query_tokens}) "
                    f"<= staging_tokens ({staging_tokens})"
                )
            if m.positions.is_cuda and tree_parents.is_cuda:
                tokens = int(m.positions.numel())
                device = m.positions.device
                slots = torch.empty((tokens,), dtype=torch.int64, device=device)
                indices = torch.empty((tokens, self.width), dtype=torch.int32, device=device)
                lengths = torch.empty((tokens,), dtype=torch.int32, device=device)
                torch.library.wrap_triton(_build_tree_window_indices_kernel)[(tokens,)](
                    m.positions.contiguous(),
                    m.requests.contiguous(),
                    m.starts.contiguous(),
                    m.query_start_loc.contiguous(),
                    tree_parents.contiguous(),
                    slots,
                    indices,
                    lengths,
                    PAGE_SIZE=self.window_page_size,
                    WIDTH=self.width,
                    MAX_DEPTH=staging_tokens,
                    WINDOW=128,
                    BLOCK_W=max(128, triton.next_power_of_2(self.width)),
                    COMPACT_SLOTS=self.compact_slots,
                    num_warps=4,
                )
                return WindowIndices(slots, indices, lengths, self.window_page_size)
            return _tree_window_indices_torch(
                m,
                page_size=self.window_page_size,
                width=self.width,
                tree_parents=tree_parents,
                compact_slots=self.compact_slots,
            )
        offsets = torch.arange(self.width, device=m.positions.device)
        live, position = m.positions >= 0, m.positions.clamp_min(0)
        rows, starts = m.state_rows[m.requests], m.starts[m.requests]
        left = (position - 127).clamp_min(0)
        if replay_start is not None:
            available = position + 1 - replay_start[m.requests]
            left = position - available.clamp(0, 128) + 1
        right = position
        if visible is not None:
            image_left, image_right = visible
            left = torch.minimum(left, position - image_left)
            right = position + image_right
        lengths = torch.where(live, right - left + 1, 0)
        positions = left[:, None] + offsets
        if self.mode == "decode":
            slots = rows * 128 + position % 128
            indices = rows[:, None] * 128 + positions % 128
        else:
            base = m.requests * self.window_page_size
            if self.compact_slots:
                staging_tokens = self.window_page_size - 128
                slots = m.requests * staging_tokens + (position - starts)
            else:
                slots = base + 128 + position - starts
            indices = torch.where(
                positions < starts[:, None], positions % 128, 128 + positions - starts[:, None])
            indices = indices + base[:, None]
            if self.mode == "draft":
                context = starts.clamp(max=128)
                lengths = torch.where(live, context + m.lengths[m.requests], 0)
                indices = base[:, None] + torch.where(
                    offsets < context[:, None], offsets, 128 + offsets - context[:, None])
        return WindowIndices(torch.where(live, slots, -1),
            torch.where(offsets < lengths[:, None], indices, -1).to(torch.int32),
            lengths.to(torch.int32), self.window_page_size)
