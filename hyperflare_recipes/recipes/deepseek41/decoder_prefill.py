# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pack a prefill chunk's decoder suffix while preserving absolute cache positions.

Decoder SWA bounded replay is an approximation described in section 3.2.2 of
the DeepSeek V4.1 technical report. Global KV must be produced from every
encoder row before gathering the suffix. Chunks that fit the replay window
retain their complete continuation history; a truncated chunk establishes a
fresh SWA boundary at its first retained row.
"""

from dataclasses import dataclass, replace

import torch

from hyperflare_recipes.components.paged_batch import Metadata


def prefill_lanes(source):
    """Convert a packed ragged input to independently padded attention lanes."""
    batch = source.starts.numel()
    width = source.max_query_tokens
    if batch == 1:
        return (source,)
    if source.positions.numel() != batch * width:
        raise ValueError("stationary prefill requires a full rectangular capacity")
    offsets = torch.arange(width, device=source.positions.device)
    lanes = []
    for row in range(batch):
        span = slice(row, row + 1)
        length = source.lengths[span]
        live = offsets < length
        indices = (source.query_start_loc[row] + offsets).clamp_max(source.positions.numel() - 1)
        pages = source.page_table[span]
        lanes.append(replace(
            source,
            token_ids=torch.where(live, source.token_ids[indices], 0),
            sample_indices=(length.long() - 1).clamp_min(0),
            query_start_loc=torch.cat((length.new_zeros(1), length)),
            state_rows=torch.where(length > 0, source.state_rows[span], 0),
            starts=source.starts[span],
            lengths=length,
            requests=torch.zeros_like(offsets),
            positions=torch.where(live, source.positions[indices], -1),
            page_table=pages,
            token_page_table=pages.expand(width, -1),
            live_counts=torch.cat((length, (length > 0).int())),
            rotary_positions=(
                None if source.rotary_positions is None else torch.where(live[:, None], source.rotary_positions[indices], -1)
            ),
            steering_scale=(
                None if source.steering_scale is None else torch.where(live[:, None], source.steering_scale[indices], 0)
            ),
        ))
    return tuple(lanes)


def prefill_tiles(source, width):
    """Slice a solo prompt without rebasing absolute positions or the page table."""
    tokens = source.positions.numel()
    if source.starts.numel() != 1 or width <= 0 or tokens % width:
        raise ValueError("a macro chunk requires whole tiles from one request")
    tiles = []
    for start in range(0, tokens, width):
        span = slice(start, start + width)
        lengths = (source.lengths - start).clamp(0, width)
        tiles.append(replace(
            source,
            token_ids=source.token_ids[span],
            state_rows=torch.where(lengths > 0, source.state_rows, 0),
            steering_scale=None if source.steering_scale is None else source.steering_scale[span],
            sample_indices=(lengths.long() - 1).clamp_min(0),
            query_start_loc=torch.cat((lengths.new_zeros(1), lengths)),
            starts=source.starts + source.lengths.clamp(max=start),
            lengths=lengths,
            requests=source.requests[span],
            positions=source.positions[span],
            token_page_table=source.page_table.expand(width, -1),
            live_counts=torch.cat((lengths, source.live_counts[1:] * (lengths > 0))),
            rotary_positions=None if source.rotary_positions is None else source.rotary_positions[span],
            max_query_tokens=width,
        ))
    return tuple(tiles)


@dataclass(frozen=True)
class DecoderSuffix:
    metadata: Metadata
    indices: torch.Tensor
    live: torch.Tensor
    replay_start: torch.Tensor

    def gather(self, source):
        live = self.live.view((-1,) + (1,) * (source.ndim - 1))
        return torch.where(live, source[self.indices], 0)

    def gather_tile(self, values, start, previous):
        local = self.indices - start
        width = values[0].shape[0]
        live = self.live & (local >= 0) & (local < width)
        indices = local.clamp(0, width - 1)
        return tuple(
            torch.where(live.view((-1,) + (1,) * (x.ndim - 1)), x[indices], 0 if previous is None else previous[j])
            for j, x in enumerate(values)
        )


class PreparedDecoderSuffix:
    def __init__(self, metadata, *, window=128):
        if metadata.starts.numel() != 1 or metadata.positions.numel() <= window or window <= 0:
            raise ValueError("decoder suffix packing requires one prefill chunk larger than its window")
        self.window = window
        self.metadata = Metadata.allocate(window, 1, metadata.page_table.shape[1], metadata.positions.device,
                                          samples=metadata.sample_indices.numel(),
                                          steering=getattr(metadata, "steering_scale", None) is not None)
        self.replay_start = torch.zeros_like(metadata.starts)

    def functional(self):
        self.metadata = self.replay_start = None
        return self

    def begin(self, source):
        offsets = torch.arange(self.window, device=source.positions.device)
        count = source.lengths[0].long()
        kept = count.clamp(max=self.window)
        skipped = count - kept
        indices = (source.query_start_loc[0] + skipped + offsets).clamp(0, source.positions.numel() - 1)
        live = (offsets < kept) & (source.positions[indices] >= 0)
        starts = source.starts + skipped
        pages = source.page_table
        metadata = Metadata(
            token_ids=torch.where(live, source.token_ids[indices], 0),
            sample_indices=(source.sample_indices - skipped).clamp(0, self.window - 1),
            query_start_loc=torch.cat((torch.zeros(1, dtype=torch.int32, device=offsets.device), kept.view(1).int())),
            state_rows=source.state_rows,
            starts=starts,
            lengths=kept.view(1).int(),
            requests=torch.zeros(self.window, dtype=torch.int64, device=offsets.device),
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


def encoder_capacities(requested, prefill_capacities, *, chunk):
    """Return the prefill capacities that receive an encoder-only twin (``prefill_skip_suffix``)."""
    if not requested:
        return ()
    missing = [capacity for capacity in requested if capacity not in prefill_capacities or capacity <= 128]
    if missing:
        raise ValueError(
            f"prefill_skip_suffix {','.join(map(str, requested))}: "
            f"{','.join(map(str, missing))} not captured prefill capacities above 128 "
            f"(ladder {','.join(map(str, prefill_capacities))} for chunk {chunk})"
        )
    return tuple(sorted(requested, reverse=True))


class PreparedEncoderGeneration:
    """Encoder-only prefill graph wrapper (graph kind ``encoder_prefill``)."""

    def __init__(self, decoder, batch, records, frame, sequence, *, runtime, coordinator, session, name):
        from hyperflare_recipes.components.collectives import PreparedAllReduce
        from ignition.components.sampling import PreparedSampling

        if not getattr(decoder, "encoder_only", False):
            raise ValueError("encoder-only generation requires an encoder-only decoder")
        self.decoder, self.batch = decoder, batch
        self.validation = PreparedAllReduce(
            batch.validation_input, batch.validation_sum, runtime=runtime,
            coordinator=coordinator, session=session, name=name + ".validation",
        )
        b, rows = batch.inputs, batch.rows
        self.completion = PreparedSampling(
            decoder.scratch.logits, batch.requests, b.row_slot_ids[:rows],
            b.row_generations[:rows], b.live_rows, records, frame, sequence,
            sample_enabled=b.sample_enabled[:rows],
        )
        self.completion.prepare()
        self.completion.functional(session=session)
        decoder.release_outputs()
        self.validation.functional(session=session)
        self.batch.functional()

    def __call__(self):
        self._run()

    def observe(self):
        return self._run(observe=True)

    def _run(self, *, observe=False):
        validation, present = self.batch.validate()
        metadata = self.batch.begin(self.validation(validation), present=present)
        self.decoder(metadata)
        self.batch.finish(metadata)
        self.completion.record_completion()
        if observe:
            return {
                "target." + name: getattr(metadata, name)
                for name in ("live_counts", "starts", "lengths", "query_start_loc", "token_ids", "positions")
            }
