# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks of Hy4.1 speculative (mode="verify") staging and accepted-prefix commit."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.hy41 import decoder as D
from hyperflare_recipes.recipes.hy41 import model as M
from hyperflare_recipes.recipes.hy41.config import INDEX_HEAD_DIM, INDEX_KPOOL, PAGE_TOKENS, SWA_WINDOW
from hyperflare_recipes.recipes.hy41.indexer import INDEX_TOPK, POOLED_PER_PAGE


def _verify_metadata(rows: int, width: int, starts, lengths, state_rows, pages):
    """Metadata shaped like a verify round: rows x width candidate slots per request."""
    tokens = rows * width
    offsets = torch.arange(tokens)
    lens = torch.tensor(lengths, dtype=torch.int64)
    ends = lens.cumsum(0)
    begins = ends - lens
    request = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=rows - 1)
    col = offsets - begins[request]
    live = offsets < ends[-1]
    starts_t = torch.tensor(starts, dtype=torch.int64)
    p = torch.tensor(pages, dtype=torch.int32)
    positions = torch.where(live, starts_t[request] + col, torch.full((tokens,), -1))
    return Metadata(
        token_ids=torch.arange(tokens) + 1,
        sample_indices=torch.arange(rows * width),
        query_start_loc=torch.nn.functional.pad(ends.to(torch.int32), (1, 0)),
        state_rows=torch.tensor(state_rows, dtype=torch.int64),
        starts=starts_t,
        lengths=torch.tensor(lengths, dtype=torch.int32),
        requests=request,
        positions=positions,
        page_table=p.expand(rows, -1).clone(),
        token_page_table=p[request].clone(),
        live_counts=torch.tensor([tokens, rows], dtype=torch.int32),
        max_query_tokens=width,
    )


def test_stage_verify_window_snapshots_history_without_touching_ring():
    gen = torch.Generator().manual_seed(51)
    ring = (torch.randn(2, SWA_WINDOW, M.RECORD_WIDTH, generator=gen) * 0.3).to(torch.bfloat16)
    ring_before = ring.clone()
    rows, width, start = 2, 6, 1000
    slab = torch.zeros(rows * (SWA_WINDOW + width), M.RECORD_WIDTH, dtype=torch.bfloat16)
    m = _verify_metadata(rows, width, [start, 50], [6, 3], [0, 1], [0, 0])
    records = (torch.randn(rows * width, M.RECORD_WIDTH, generator=gen) * 0.3).to(torch.bfloat16)
    M.stage_verify_window(ring, slab, records, m.positions, m.requests, m.starts, m.state_rows)
    assert torch.equal(ring, ring_before), "verify staging must not mutate the committed ring"
    slab3 = slab.view(rows, SWA_WINDOW + width, M.RECORD_WIDTH)
    offsets = torch.arange(SWA_WINDOW)
    for row, row_start, row_len in ((0, start, 6), (1, 50, 3)):
        hist_idx = torch.remainder(row_start - SWA_WINDOW + offsets, SWA_WINDOW)
        assert torch.equal(slab3[row, :SWA_WINDOW], ring[row, hist_idx])
        for c in range(row_len):
            tok = torch.arange(rows * width)[row * width + c]
            assert torch.equal(slab3[row, SWA_WINDOW + c], records[tok])
    # Padded rows/candidates never overwrite a live staged candidate.
    assert not torch.equal(slab3[0, SWA_WINDOW], records[width])  # slot 6 (live row 0) untouched by row 1
    # The window table maps each live query to its slab slots in chronological order.
    table, lengths = M.verify_window_table(m.positions, m.requests, m.starts, tokens_per_row=width)
    assert lengths.tolist()[:width] == [min(start + c + 1, SWA_WINDOW) for c in range(width)]
    row0_len = int(lengths[0])
    assert row0_len == SWA_WINDOW
    assert table.shape == (rows * width, SWA_WINDOW)
    # position 1000 with the 512-token window: first visible = 1000-511 = 489,
    # relative to start=1000 -> -511 -> slab slot window-511 = 1; the last entry
    # is the query's own candidate slot (window + 0).
    assert table[0, 0].item() == SWA_WINDOW - 511
    assert table[0, row0_len - 1].item() == SWA_WINDOW


def test_write_records_verify_sparse_padded_row_never_clobbers_slot_zero():
    mm = M
    plane = (torch.randn(4 * PAGE_TOKENS, mm.RECORD_WIDTH) * 0.3).to(torch.bfloat16)
    obj = mm.PreparedHy41Layer.__new__(mm.PreparedHy41Layer)
    obj.mode = "verify"
    obj.sparse = True
    obj.caches = SimpleNamespace(latent_flat=plane)
    pages = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
    m = SimpleNamespace(
        positions=torch.tensor([0, -1], dtype=torch.int64),
        token_page_table=pages.expand(2, -1),
    )
    record = (torch.randn(2, mm.RECORD_WIDTH) * 0.3).to(torch.bfloat16)
    before = plane.clone()
    obj._write_records(record, m)
    # Live row targeted page 0 slot 0 with `record[0]`; padded row must not overwrite it.
    assert torch.equal(plane[0], record[0])
    # Nothing else in the plane was touched.
    assert torch.equal(plane[1:], before[1:])


def test_write_records_verify_sparse_all_invalid_page_does_not_raise():
    """All rows invalid (page -1) must be a no-op, not an IndexError on a negative slot."""
    mm = M
    plane = (torch.randn(4 * PAGE_TOKENS, mm.RECORD_WIDTH) * 0.3).to(torch.bfloat16)
    obj = mm.PreparedHy41Layer.__new__(mm.PreparedHy41Layer)
    obj.mode = "verify"
    obj.sparse = True
    obj.caches = SimpleNamespace(latent_flat=plane)
    pages = torch.full((2, 4), -1, dtype=torch.int32)
    m = SimpleNamespace(
        positions=torch.tensor([-1, -1], dtype=torch.int64),
        token_page_table=pages,
    )
    record = (torch.randn(2, mm.RECORD_WIDTH) * 0.3).to(torch.bfloat16)
    before = plane.clone()
    obj._write_records(record, m)
    assert torch.equal(plane, before)


def test_write_records_verify_sliding_stages_without_mutating_ring():
    mm = M
    ring = (torch.randn(2, SWA_WINDOW, mm.RECORD_WIDTH) * 0.3).to(torch.bfloat16)
    slab = torch.zeros(2 * (SWA_WINDOW + 6), mm.RECORD_WIDTH, dtype=torch.bfloat16)
    obj = mm.PreparedHy41Layer.__new__(mm.PreparedHy41Layer)
    obj.mode = "verify"
    obj.sparse = False
    obj.caches = SimpleNamespace(window_flat=ring, stage_flat=slab)
    m = _verify_metadata(2, 6, [10, 900], [6, 4], [0, 1], [0, 0])
    record = (torch.randn(12, mm.RECORD_WIDTH) * 0.3).to(torch.bfloat16)
    before = ring.clone()
    obj._write_records(record, m)
    assert torch.equal(ring, before)
    slab3 = slab.view(2, SWA_WINDOW + 6, mm.RECORD_WIDTH)
    assert torch.equal(slab3[0, SWA_WINDOW], record[0])
    assert torch.equal(slab3[1, SWA_WINDOW + 3], record[6 + 3])


def test_commit_verify_window_commits_only_accepted_prefix():
    gen = torch.Generator().manual_seed(52)
    rows, width = 2, 6
    ring = torch.zeros(2, SWA_WINDOW, M.RECORD_WIDTH, dtype=torch.bfloat16)
    slab = torch.zeros(rows * (SWA_WINDOW + width), M.RECORD_WIDTH, dtype=torch.bfloat16)
    m = _verify_metadata(rows, width, [100, 950], [6, 5], [0, 1], [0, 0])
    records = (torch.randn(rows * width, M.RECORD_WIDTH, generator=gen) * 0.3).to(torch.bfloat16)
    M.stage_verify_window(ring, slab, records, m.positions, m.requests, m.starts, m.state_rows)
    counts = torch.tensor([2, 5], dtype=torch.int32)
    M.commit_verify_window(ring, slab, counts, m)
    slab3 = slab.view(rows, SWA_WINDOW + width, M.RECORD_WIDTH)
    # Row 0: accepted 2 candidates at positions 100,101 -> ring slots 100,101.
    assert torch.equal(ring[0, 100 % SWA_WINDOW], slab3[0, SWA_WINDOW])
    assert torch.equal(ring[0, 101 % SWA_WINDOW], slab3[0, SWA_WINDOW + 1])
    # Row 0: rejected candidates 2..5 are NOT in the ring.
    for c in range(2, 6):
        slot = (100 + c) % SWA_WINDOW
        assert torch.count_nonzero(ring[0, slot]) == 0
    # Row 1: accepted all 5.
    for c in range(5):
        assert torch.equal(ring[1, (950 + c) % SWA_WINDOW], slab3[1, SWA_WINDOW + c])
    # Committed row 0 history equals the non-speculative decode writer for the accepted tokens.
    ref = torch.zeros_like(ring)
    M.write_window_ring(ref, slab3[0, SWA_WINDOW:SWA_WINDOW + 2], torch.tensor([100, 101]),
                        torch.tensor([0, 0]))
    assert torch.equal(ring[0], ref[0])


def test_commit_verify_window_counts_full_equals_decode_path():
    gen = torch.Generator().manual_seed(53)
    width = 6
    ring = torch.zeros(1, SWA_WINDOW, M.RECORD_WIDTH, dtype=torch.bfloat16)
    slab = torch.zeros(SWA_WINDOW + width, M.RECORD_WIDTH, dtype=torch.bfloat16)
    m = _verify_metadata(1, width, [600], [6], [0], [0, 0])
    records = (torch.randn(width, M.RECORD_WIDTH, generator=gen) * 0.3).to(torch.bfloat16)
    M.stage_verify_window(ring, slab, records, m.positions, m.requests, m.starts, m.state_rows)
    M.commit_verify_window(ring, slab, torch.tensor([width], dtype=torch.int32), m)
    ref = torch.zeros_like(ring)
    M.write_window_ring(ref, records, torch.arange(600, 600 + width), torch.zeros(width, dtype=torch.int64))
    assert torch.equal(ring, ref)


def test_commit_verify_indexer_tail_uses_only_accepted_prefix():
    mm = M
    rows, width = 1, 6
    m = _verify_metadata(rows, width, [10], [4], [0], [0, 0])
    # Build a minimal decoder stub with one sparse layer's indexer.
    dec = mm.PreparedHy41Decoder.__new__(mm.PreparedHy41Decoder)
    dec._indexer_rope = torch.randn(width, 2 * mm.ROPE_DIM)
    tail_region = torch.zeros(2, INDEX_KPOOL * (INDEX_HEAD_DIM + 256), dtype=torch.bfloat16)
    plane = torch.zeros(8 * POOLED_PER_PAGE, INDEX_HEAD_DIM, dtype=torch.float16)
    # Pre-existing committed bytes at the slots the candidate groups overwrite.
    plane[3] = 7.0
    plane[5] = 8.0
    complete = torch.zeros(width, dtype=torch.bool)
    complete[0] = True    # accepted candidate writes slot 3
    complete[1] = True    # accepted candidate writes slot 5
    complete[2] = True    # rejected candidate wrote slot 999: must be rolled back (out of range
                          # skipped here) so use an in-range rejected slot 6
    slot = torch.zeros(width, dtype=torch.int64)
    slot[0], slot[1], slot[2] = 3, 5, 6
    plane[6] = 9.0
    pooled = (torch.randn(width, INDEX_HEAD_DIM) * 0.3).to(torch.float16)
    old = torch.zeros(width, INDEX_HEAD_DIM, dtype=torch.float16)
    old[0], old[1], old[2] = 7.0, 8.0, 9.0
    idxr = SimpleNamespace(
        _verify_keys=(torch.randn(width, INDEX_HEAD_DIM) * 0.3).to(torch.bfloat16),
        _verify_pooled=pooled, _verify_slot=slot, _verify_complete=complete,
        _verify_old=old, plane_flat=plane,
        tail_keys=tail_region.view(2, INDEX_KPOOL, -1)[:, :, :INDEX_HEAD_DIM],
        tail_rope=tail_region.view(torch.float32).view(2, INDEX_KPOOL, -1)[:, :, 64:192],
    )
    dec.layers = (SimpleNamespace(index=0, indexer=idxr),)
    stage = ((0, idxr._verify_keys, idxr._verify_pooled, idxr._verify_slot,
              idxr._verify_complete, idxr._verify_old),)
    dec._commit_verify_indexer_tail(torch.tensor([2], dtype=torch.int32), m, stage,
                                    dec._indexer_rope)
    assert torch.equal(plane[3], pooled[0]) and torch.equal(plane[5], pooled[1])
    assert torch.all(plane[6] == 9.0), "rejected candidate's plane write must be rolled back"
    # Accepted positions 10, 11 -> slots 2, 3 on state row 0. Tokens 2..5 rejected.
    assert torch.equal(idxr.tail_keys[0, 2], idxr._verify_keys[0])
    assert torch.equal(idxr.tail_keys[0, 3], idxr._verify_keys[1])
    assert torch.count_nonzero(idxr.tail_keys[0, 0]) == 0
    assert torch.count_nonzero(idxr.tail_keys[0, 1]) == 0
    assert torch.equal(idxr.tail_rope[0, 2], dec._indexer_rope[0])
    assert torch.equal(idxr.tail_rope[0, 3], dec._indexer_rope[1])


def test_commit_verify_history_uses_accepted_tokens_only():
    mm = M
    dec = mm.PreparedHy41Decoder.__new__(mm.PreparedHy41Decoder)
    hist = torch.zeros(4, 2, dtype=torch.int64)
    dec.history = hist
    m = _verify_metadata(2, 6, [10, 40], [6, 5], [1, 3], [0, 0])
    counts = torch.tensor([2, 3], dtype=torch.int32)
    dec._commit_verify_history(counts, m)
    # Row 0 accepted tokens 0,1 (ids 1,2); rejected 3..5 ignored.
    assert hist[1].tolist() == [1, 2]
    # Row 1 accepted tokens 6,7,8 (ids 7,8,9).
    assert hist[3].tolist() == [8, 9]
    assert hist[0].tolist() == [0, 0] and hist[2].tolist() == [0, 0]


def test_decoder_commit_is_noop_outside_verify():
    mm = M
    dec = mm.PreparedHy41Decoder.__new__(mm.PreparedHy41Decoder)
    dec.mode = "decode"
    counts = torch.tensor([3], dtype=torch.int32)
    assert dec.commit(counts) is counts


def _engram_stub(tokens: int, history: torch.Tensor):
    dec = M.PreparedHy41Decoder.__new__(M.PreparedHy41Decoder)
    dec.tokens = tokens
    dec.weights = SimpleNamespace(config=SimpleNamespace(text={"engram_pad_id": 120002}))
    dec.history = history
    dec._history_out = torch.zeros(tokens, 2, dtype=torch.int64)
    return dec


def _engram_meta(token_ids, positions):
    tokens = len(token_ids)
    lengths = torch.tensor([tokens], dtype=torch.int32)
    return SimpleNamespace(
        token_ids=torch.tensor(token_ids, dtype=torch.int64),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        state_rows=torch.tensor([0], dtype=torch.int64),
        requests=torch.zeros(tokens, dtype=torch.int64),
        positions=torch.tensor(positions, dtype=torch.int64),
        lengths=lengths,
    )


def test_engram_history_prev2_at_offset_one_matches_sequential_decode():
    # s = 10, history holds [T_{s-2}, T_{s-1}] = [8, 9].
    history = torch.tensor([[8, 9]], dtype=torch.int64)
    chunk = [10, 11, 12]
    positions = [10, 11, 12]
    dec = _engram_stub(len(chunk), history.clone())
    got = dec.engram_history_tokens(_engram_meta(chunk, positions)).tolist()
    assert got == [[8, 9], [9, 10], [10, 11]]

    # Reference: one token at a time with the previous token committed to history.
    ref_dec = _engram_stub(1, history.clone())
    ref = []
    for tid, pos in zip(chunk, positions):
        pair = ref_dec.engram_history_tokens(_engram_meta([tid], [pos]))[0].tolist()
        ref.append(pair)
        ref_dec.commit_history(_engram_meta([tid], [pos]))
    assert got == ref


def test_rotary_angles_accepts_single_column_positions():
    seen = []

    def rotary(pos):
        seen.append(tuple(pos.shape))
        return torch.zeros((int(pos.numel()), 64), dtype=torch.float32)

    obj = object.__new__(D.PreparedHy41LayerAttention)
    obj.rotary = rotary
    obj.rope_axes = None
    flat = torch.tensor([5, 6, 7], dtype=torch.int64)
    col = flat.unsqueeze(1)
    a = obj.rotary_angles(flat)
    b = obj.rotary_angles(col)
    assert seen == [(3,), (3,)]
    assert torch.equal(a, b)
