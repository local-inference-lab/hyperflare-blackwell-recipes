# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pack a prefill chunk's decoder suffix while preserving absolute cache positions.

Decoder SWA bounded replay is an approximation described in section 3.2.2 of
the DeepSeek V4.1 technical report. Global KV must be produced from every
encoder row before gathering the suffix. Chunks that fit the replay window
retain their complete continuation history; a truncated chunk establishes a
fresh SWA boundary at its first retained row.
"""

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.paged_batch import Metadata


@dataclass(frozen=True)
class DecoderSuffix:
    metadata: Metadata
    indices: torch.Tensor
    live: torch.Tensor
    replay_start: torch.Tensor

    def gather(self, source):
        live = self.live.view((-1,) + (1,) * (source.ndim - 1))
        return torch.where(live, source[self.indices], 0)


def decoder_suffix_capacity(
    batch_rows: int, req_tokens: int, packed_tokens: int, *, window: int = 128
) -> int:
    """Return bounded decoder suffix token capacity, or 0 when suffix packing does not apply."""
    if window <= 0 or batch_rows < 1 or packed_tokens <= window:
        return 0
    if batch_rows == 1:
        return window
    if req_tokens > window:
        return min(packed_tokens, batch_rows * window)
    return 0


class PreparedDecoderSuffix:
    def __init__(self, metadata, *, window=128):
        batch = metadata.starts.numel()
        capacity = decoder_suffix_capacity(
            batch, metadata.max_query_tokens, metadata.positions.numel(), window=window
        )
        if capacity <= 0:
            if batch > 1 and metadata.positions.numel() > window and window > 0:
                raise ValueError("packed multi-request decoder suffix requires max_query_tokens larger than its window")
            raise ValueError("decoder suffix packing requires a prefill chunk larger than its window")
        if batch > 1 and metadata.sample_indices.numel() != batch:
            raise ValueError("packed multi-request decoder suffix requires one sample index per request")
        self.window = window
        self.batch = batch
        self.capacity = capacity
        self.metadata = Metadata.allocate(
            self.capacity,
            batch,
            metadata.page_table.shape[1],
            metadata.positions.device,
            samples=metadata.sample_indices.numel(),
            max_query_tokens=window,
            steering=getattr(metadata, "steering_scale", None) is not None,
        )
        self.replay_start = torch.zeros_like(metadata.starts)

    def functional(self):
        self.metadata = self.replay_start = None
        return self

    def begin(self, source):
        device = source.positions.device
        src_cap = source.positions.numel()
        if self.batch == 1:
            offsets = torch.arange(self.window, device=device)
            count = source.lengths[0].long()
            kept = count.clamp(max=self.window)
            skipped = count - kept
            indices = (source.query_start_loc[0] + skipped + offsets).clamp(0, src_cap - 1)
            live = (offsets < kept) & (source.positions[indices] >= 0)
            starts = source.starts + skipped
            pages = source.page_table
            metadata = Metadata(
                token_ids=torch.where(live, source.token_ids[indices], 0),
                sample_indices=(source.sample_indices - skipped).clamp(0, self.window - 1),
                query_start_loc=torch.cat((torch.zeros(1, dtype=torch.int32, device=device), kept.view(1).int())),
                state_rows=source.state_rows,
                starts=starts,
                lengths=kept.view(1).int(),
                requests=torch.zeros(self.window, dtype=torch.int64, device=device),
                positions=torch.where(live, source.positions[indices], -1),
                page_table=pages,
                token_page_table=pages.expand(self.window, -1),
                live_counts=torch.cat((kept.view(1).int(), source.live_counts[1:])),
                max_query_tokens=self.window,
                steering_scale=(
                    None
                    if getattr(source, "steering_scale", None) is None
                    else torch.where(live[:, None], source.steering_scale[indices], 0.0)
                ),
            )
            return DecoderSuffix(metadata, indices, live, torch.where(skipped > 0, starts, 0))

        batch = self.batch
        cap = self.capacity
        if source.sample_indices.numel() != batch:
            raise ValueError("packed multi-request decoder suffix requires one sample index per request")
        counts = source.lengths.long().clamp_min(0)
        kept = counts.clamp(max=self.window)
        skipped = counts - kept
        out_ends = kept.cumsum(0)
        out_begins = out_ends - kept
        total_kept = out_ends[-1]
        offsets = torch.arange(cap, dtype=torch.int64, device=device)
        requests = (offsets[:, None] >= out_ends[None, :]).sum(1).clamp(max=batch - 1)
        within = offsets - out_begins[requests]
        src_begins = source.query_start_loc[:-1].long() + skipped
        indices = (src_begins[requests] + within).clamp(0, src_cap - 1)
        live = (offsets < total_kept) & (source.positions[indices] >= 0)
        starts = source.starts + skipped
        pages = source.page_table
        out_last = (out_ends - 1).clamp_min(out_begins).clamp(0, cap - 1)
        out_first = out_begins.clamp(0, cap - 1)
        live_req = kept > 0
        sample_delta = out_begins - src_begins
        remapped = (source.sample_indices + sample_delta).clamp(min=out_first, max=out_last)
        # Empty requests (`kept == 0`) have zero suffix rows; map them to canonical
        # index 0 rather than `out_begins`, which aliases the next request's first slot.
        sample_indices = torch.where(live_req, remapped, 0)
        metadata = Metadata(
            token_ids=torch.where(live, source.token_ids[indices], 0),
            sample_indices=sample_indices,
            query_start_loc=torch.cat((torch.zeros(1, dtype=torch.int32, device=device), out_ends.int())),
            state_rows=source.state_rows,
            starts=starts,
            lengths=kept.int(),
            requests=requests,
            positions=torch.where(live, source.positions[indices], -1),
            page_table=pages,
            token_page_table=pages[requests],
            live_counts=torch.cat((total_kept.view(1).int(), source.live_counts[1:])),
            max_query_tokens=self.window,
            steering_scale=(
                None
                if getattr(source, "steering_scale", None) is None
                else torch.where(live[:, None], source.steering_scale[indices], 0.0)
            ),
        )
        return DecoderSuffix(metadata, indices, live, torch.where(skipped > 0, starts, torch.zeros_like(starts)))
