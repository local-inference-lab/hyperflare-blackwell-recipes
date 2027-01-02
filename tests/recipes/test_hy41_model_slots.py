# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks of the Hy4.1 captured-decoder slot/index arithmetic in model.py."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import os
import subprocess
import sys

import pytest
import torch

from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.hy41 import model as M
from hyperflare_recipes.recipes.hy41.config import (
    INDEX_HEAD_DIM, INDEX_KPOOL, PAGE_TOKENS, SPARSE_LAYER_IDS,
)
from hyperflare_recipes.recipes.hy41.indexer import (
    INDEX_GROUP_TOPK, INDEX_TOPK, POOLED_PER_PAGE,
)


def _metadata(tokens: int, rows: int, blocks: int, *, starts, lengths, state_rows, pages):
    p = torch.tensor(pages, dtype=torch.int32)
    offsets = torch.arange(tokens)
    ends = torch.tensor(lengths).cumsum(0)
    begins = ends - torch.tensor(lengths)
    request = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=rows - 1)
    cols = offsets - begins[request]
    return Metadata(
        token_ids=torch.arange(tokens) + 1,
        sample_indices=torch.arange(rows),
        query_start_loc=torch.nn.functional.pad(ends.to(torch.int32), (1, 0)),
        state_rows=torch.tensor(state_rows, dtype=torch.int64),
        starts=torch.tensor(starts, dtype=torch.int64),
        lengths=torch.tensor(lengths, dtype=torch.int32),
        requests=request,
        positions=torch.where(offsets < ends[-1],
                              torch.tensor(starts)[request] + cols,
                              torch.full((tokens,), -1)),
        page_table=p,
        token_page_table=(p.expand(tokens, -1).clone() if rows == 1 else p[request].clone()),
        live_counts=torch.tensor([tokens, rows], dtype=torch.int32),
        max_query_tokens=max(lengths),
    )


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") == "1",
                    reason="triton.compile is unavailable under TRITON_INTERPRET")
def test_index_select_kernel_compiles_offline():
    """Compile the sparse-indexer Triton kernel for sm_120 without a GPU."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton import compile as triton_compile

    target = GPUTarget("cuda", 120, 32)
    triton_compile(
        ASTSource(
            fn=M._index_select_kernel,
            signature={
                "QUERY": "*fp32", "WEIGHTS": "*fp32", "PAGE_TABLE": "*i32",
                "INDEX_PLANE": "*fp16", "POSITIONS": "*i64", "PART": "*i64",
                "tokens": "i32", "table_width": "i32", "plane_groups": "i32",
            },
            constexprs=dict(
                K=M.KERNEL_TOPK, HEADS=16, DIM=INDEX_HEAD_DIM, GPP=POOLED_PER_PAGE,
                PPC=M.KERNEL_TOPK // POOLED_PER_PAGE, SPLITS=M.INDEX_SPLITS,
            ),
        ),
        target=target,
    )
    triton_compile(
        ASTSource(
            fn=M._index_select_merge_kernel,
            signature={"PART": "*i64", "OUT": "*i32"},
            constexprs=dict(K=M.KERNEL_TOPK, SPLITS=M.INDEX_SPLITS),
        ),
        target=target,
    )


def test_ring_window_table_points_at_the_request_row():
    state_rows = torch.tensor([2, 5], dtype=torch.int64)
    requests = torch.tensor([0, 1, 1], dtype=torch.int64)
    positions = torch.tensor([0, 513, 1024], dtype=torch.int64)
    table, lengths = M.ring_window_table(state_rows, requests, positions, pages=16)
    assert table.shape == (3, 16) and table.dtype == torch.int32
    assert table[0].tolist() == [2] * 16
    assert table[1].tolist() == [5] * 16
    assert lengths.tolist() == [1, 514, 1025]


def test_sparse_slot_table_maps_selected_positions_through_token_page_table():
    # rows=1: token_page_table is the expanded page row.
    m = _metadata(4, 1, 8, starts=[0], lengths=[4], state_rows=[0],
                  pages=[10, 11, 12, 13, 14, 15, 16, 17])
    selected = torch.full((4, INDEX_TOPK), -1, dtype=torch.int64)
    selected[0, 0] = 0
    selected[1, :3] = torch.tensor([0, 1, 2])
    selected[3, 0] = 130  # logical page 1 -> physical page 11, slot 2
    table, lengths = M.sparse_slot_table(selected, m.token_page_table)
    assert table.shape == (4, INDEX_TOPK) and table.dtype == torch.int32
    assert lengths.tolist() == [1, 3, 0, 1]
    assert table[0, 0].item() == 10 * PAGE_TOKENS + 0
    assert table[1, 2].item() == 10 * PAGE_TOKENS + 2
    assert table[3, 0].item() == 11 * PAGE_TOKENS + 2
    assert (table[2] == -1).all()


def test_expand_selected_slots_keeps_causal_group_and_compacts_prefix():
    groups = torch.full((2, INDEX_GROUP_TOPK), -1, dtype=torch.int32)
    groups[0, 0] = 0
    groups[1, :2] = torch.tensor([0, 1])
    positions = torch.tensor([5, 11], dtype=torch.int64)
    out = torch.full((2, INDEX_TOPK), -1, dtype=torch.int64)
    M.expand_selected_slots(groups, positions, out)
    # token 0: group 0 (tokens 0..3) + own causal group 1 (token 4,5) = 6 slots
    assert (out[0, :6] == torch.tensor([0, 1, 2, 3, 4, 5])).all()
    assert (out[0, 6:] == -1).all()
    # token 1: groups 0,1 (tokens 0..7) + own causal group 2 (tokens 8..11) = 12 slots
    assert (out[1, :12] == torch.arange(12)).all()
    assert (out[1, 12:] == -1).all()


def _indexer_stub(tokens: int, *, groups_selected: torch.Tensor | None = None):
    from hyperflare_recipes.recipes.hy41 import model as mm
    from hyperflare_recipes.recipes.hy41.indexer import INDEX_HEAD_DIM

    obj = mm.PreparedHy41Indexer.__new__(mm.PreparedHy41Indexer)
    obj.tokens = tokens
    obj.eps = 1e-5
    obj.theta = 1e6
    obj.decoder = SimpleNamespace(
        tokens=tokens, rows=1, page_blocks=8, examples={}, device=torch.device("cpu"))
    obj.token_key = torch.zeros(tokens, INDEX_HEAD_DIM, dtype=torch.bfloat16)
    obj.query_raw = torch.zeros(tokens, 16 * INDEX_HEAD_DIM, dtype=torch.bfloat16)
    obj.head_weight_raw = torch.zeros(tokens, 16, dtype=torch.bfloat16)
    obj.plane_flat = torch.zeros(8 * POOLED_PER_PAGE, INDEX_HEAD_DIM, dtype=torch.float16)
    obj.plane = obj.plane_flat
    obj.tail_keys = torch.zeros(2, INDEX_KPOOL, INDEX_HEAD_DIM, dtype=torch.bfloat16)
    obj.tail_rope = torch.zeros(2, INDEX_KPOOL, 2 * M.ROPE_DIM, dtype=torch.float32)
    obj.page_table = torch.zeros(tokens, 8, dtype=torch.int32)
    obj.query = torch.zeros(tokens, 16, INDEX_HEAD_DIM, dtype=torch.float32)
    obj.head_weights = torch.zeros(tokens, 16, dtype=torch.float32)
    obj.groups = torch.full((tokens, INDEX_GROUP_TOPK), -1, dtype=torch.int32)
    obj.parts = torch.full((tokens, mm.INDEX_SPLITS, INDEX_GROUP_TOPK), -1, dtype=torch.int64)
    obj.selected = torch.full((tokens, INDEX_TOPK), -1, dtype=torch.int64)
    obj.w = {
        "k_norm": torch.ones(INDEX_HEAD_DIM, dtype=torch.float32),
        "value_proj": torch.zeros(INDEX_HEAD_DIM, INDEX_HEAD_DIM, dtype=torch.float32),
        "gate_proj": torch.zeros(INDEX_HEAD_DIM, INDEX_HEAD_DIM, dtype=torch.float32),
        "ape": torch.zeros(INDEX_KPOOL, INDEX_HEAD_DIM, dtype=torch.float32),
        "key_norm": torch.ones(INDEX_HEAD_DIM, dtype=torch.float32),
    }
    obj.wk = lambda hidden: obj.token_key.copy_(hidden.to(torch.bfloat16))
    obj.wq = lambda q_resid: obj.query_raw.zero_()
    obj.wp = lambda hidden: obj.head_weight_raw.zero_()
    obj.selected_out = groups_selected
    return obj


def test_write_keys_writes_only_complete_groups_into_the_physical_plane():
    # 6 tokens in one row: positions 0..5, page 3 -> pooled groups at page 3.
    m = _metadata(6, 1, 8, starts=[0], lengths=[6], state_rows=[0],
                  pages=[3, 0, 0, 0, 0, 0, 0, 0])
    obj = _indexer_stub(6)
    # value_proj identity, gate_proj zero, ape zero -> softmax uniform.
    obj.w["value_proj"] = torch.eye(INDEX_HEAD_DIM, dtype=torch.float32)
    obj.w["gate_proj"] = torch.zeros(INDEX_HEAD_DIM, INDEX_HEAD_DIM, dtype=torch.float32)
    hidden = torch.ones(6, INDEX_HEAD_DIM, dtype=torch.bfloat16)
    obj.write_keys(hidden, m)
    # Groups of 4 tokens: token 3 completes group 0; token 5 leaves group 1 incomplete.
    baseline = obj.plane_flat.clone()
    nz = (baseline != 0).any(dim=1)
    assert nz.sum().item() == 1  # only group 0, at page 3 slot 3*POOLED_PER_PAGE
    assert baseline[3 * POOLED_PER_PAGE].any()
    # Incomplete second group must not be written.
    assert torch.equal(baseline[3 * POOLED_PER_PAGE + 1], torch.zeros(INDEX_HEAD_DIM, dtype=torch.float16))


def _weighted_indexer_stub(tokens, *, value_proj, gate_proj, ape, k_norm, key_norm, plane_flat,
                           tail_keys, tail_rope):
    obj = _indexer_stub(tokens)
    obj.plane_flat = plane_flat
    obj.plane = plane_flat.view(-1, POOLED_PER_PAGE, INDEX_HEAD_DIM)
    obj.tail_keys = tail_keys
    obj.tail_rope = tail_rope
    obj.w["value_proj"] = value_proj
    obj.w["gate_proj"] = gate_proj
    obj.w["ape"] = ape
    obj.w["k_norm"] = k_norm
    obj.w["key_norm"] = key_norm
    return obj


def _write_span(holder, hidden, start, end, *, value_proj, gate_proj, ape, k_norm, key_norm):
    """Write hidden[0:end-start] at absolute positions [start, end), like one captured chunk."""
    n = end - start
    obj = _weighted_indexer_stub(
        n, value_proj=value_proj, gate_proj=gate_proj, ape=ape, k_norm=k_norm,
        key_norm=key_norm, plane_flat=holder.plane_flat, tail_keys=holder.tail_keys,
        tail_rope=holder.tail_rope)
    m = _metadata(n, 1, 8, starts=[start], lengths=[n], state_rows=[1],
                  pages=[0, 0, 0, 0, 0, 0, 0, 0])
    assert m.positions.tolist() == list(range(start, end))
    obj.write_keys(hidden[:n], m)
    return obj


def test_write_keys_pools_absolute_groups_across_unaligned_chunk_start():
    """A prefill chunk restored after a non-kpool-aligned cached prefix (every live
    Flare request restores a 14-token shared system preamble) must pool complete
    absolute-indexed groups identically to one aligned pass.

    Before the fix, ``write_keys`` grouped tokens by chunk-local index and checked
    ``positions[last] % 4 == 3`` on the chunk-local last token, so a chunk starting
    at absolute position 14 marked no group complete and left the index plane zero
    (all sparse layers then attended only their own group -> retrieval past ~2044
    tokens silently failed).
    """
    gen = torch.Generator().manual_seed(1101)
    tokens = 64
    hidden = (torch.randn(tokens, INDEX_HEAD_DIM, generator=gen) * 0.4).to(torch.bfloat16)
    weights = dict(
        value_proj=torch.randn(INDEX_HEAD_DIM, INDEX_HEAD_DIM, generator=gen) * 0.05,
        gate_proj=torch.randn(INDEX_HEAD_DIM, INDEX_HEAD_DIM, generator=gen) * 0.05,
        ape=torch.randn(INDEX_KPOOL, INDEX_HEAD_DIM, generator=gen) * 0.1,
        k_norm=torch.randn(INDEX_HEAD_DIM, generator=gen) * 0.1 + 1.0,
        key_norm=torch.randn(INDEX_HEAD_DIM, generator=gen) * 0.1 + 1.0,
    )

    def holder():
        return SimpleNamespace(
            plane_flat=torch.zeros(8 * POOLED_PER_PAGE, INDEX_HEAD_DIM, dtype=torch.float16),
            tail_keys=torch.zeros(2, INDEX_KPOOL, INDEX_HEAD_DIM, dtype=torch.bfloat16),
            tail_rope=torch.zeros(2, INDEX_KPOOL, 2 * M.ROPE_DIM, dtype=torch.float32))

    # Baseline: one aligned call over all tokens, positions 0..63.
    aligned = holder()
    _write_span(aligned, hidden, 0, tokens, **weights)

    # Restored prefix at absolute 14: [0, 14) written by the earlier request (its
    # tail row is what the snapshot restores), then [14, 64).
    split = holder()
    _write_span(split, hidden, 0, 14, **weights)
    _write_span(split, hidden[14:], 14, tokens, **weights)

    groups = tokens // INDEX_KPOOL
    # Group 3 straddles the split; its first two members come from the BF16 tail
    # (the continuation-region layout stores token keys BF16), so allow tail rounding.
    assert torch.allclose(split.plane_flat[:groups].float(), aligned.plane_flat[:groups].float(), atol=1e-2)
    # Groups wholly inside one span must be exact FP16.
    assert torch.allclose(split.plane_flat[4:groups].float(), aligned.plane_flat[4:groups].float(), atol=1e-3)


def test_indexer_three_axis_rope_rotates_query_and_group_start_key():
    """Image tokens carry per-axis M-RoPE positions: the query uses the token's
    three-axis angles and the pooled group key uses its first token's three-axis
    angles (HF's ``cos_groups[:, :, 0]``). Equal axes stay bit-identical to the
    one-dimensional path, so text prompts are unchanged."""
    from hyperflare_recipes.recipes.hy41.indexer import (
        apply_indexer_rope, indexer_rope_cos_sin, rotate_indexer_tail,
    )

    gen = torch.Generator().manual_seed(1303)
    x = (torch.randn(8, INDEX_HEAD_DIM, generator=gen) * 0.5).float()
    text_pos = torch.arange(10, 18)
    flat = apply_indexer_rope(x, text_pos, 1e7)
    equal_axes = text_pos[:, None].expand(-1, 3).clone()
    assert torch.equal(apply_indexer_rope(x, equal_axes, 1e7), flat)

    # A 3-axis image block: per-row current + r, per-col current + c.
    current = 10
    rows, cols = 2, 4
    per_axis = torch.tensor([[current, current + r, current + c]
                             for r in range(rows) for c in range(cols)])
    mixed = apply_indexer_rope(x[: rows * cols], per_axis, 1e7)
    assert not torch.equal(mixed[:, 64:], flat[: rows * cols, 64:])
    assert torch.equal(mixed[:, :64], flat[: rows * cols, :64])
    # The rotation reads the per-axis table: cos/sin per pair is doubled and
    # equals the explicit gather.
    cos, sin = indexer_rope_cos_sin(per_axis, 1e7)
    assert torch.allclose(rotate_indexer_tail(x[: rows * cols], cos, sin), mixed, rtol=0, atol=1e-6)
    # Consecutive columns share the temporal axis but differ on the width axis.
    assert not torch.equal(cos[0], cos[1])

    # Prefill write_keys over an aligned 8-token chunk: a group's pooled key uses
    # its FIRST token's 3-axis angles. (A chunk-straddling group reads the tail's
    # slot 0; that path is exercised by `_three_axis_cross_path_case` below.)
    obj = _indexer_stub(8)
    obj.w["value_proj"] = torch.eye(INDEX_HEAD_DIM, dtype=torch.float32)
    obj.w["gate_proj"] = torch.zeros(INDEX_HEAD_DIM, INDEX_HEAD_DIM, dtype=torch.float32)
    obj.w["k_norm"] = torch.ones(INDEX_HEAD_DIM, dtype=torch.float32)
    obj.w["key_norm"] = torch.ones(INDEX_HEAD_DIM, dtype=torch.float32)
    hidden = (torch.randn(8, INDEX_HEAD_DIM, generator=gen) * 0.4).to(torch.bfloat16)
    from dataclasses import replace
    m = _metadata(8, 1, 8, starts=[0], lengths=[8], state_rows=[0],
                  pages=[0, 0, 0, 0, 0, 0, 0, 0])
    m = replace(m, rotary_positions=torch.tensor(
        [[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 5],       # group 0: first token (0,0,0)
         [4, 4, 6], [5, 5, 6], [6, 6, 6], [7, 7, 6]], dtype=torch.int64))  # group 1: first (4,4,6)
    obj.write_keys(hidden, m)
    baseline = obj.plane_flat[1].clone()
    # Recompute the expected pooled keys with the first token's 3-axis angles.
    flat_m = _metadata(8, 1, 8, starts=[0], lengths=[8], state_rows=[0],
                       pages=[0, 0, 0, 0, 0, 0, 0, 0])
    obj2 = _indexer_stub(8)
    obj2.w = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in obj.w.items()}
    obj2.w["value_proj"] = torch.eye(INDEX_HEAD_DIM, dtype=torch.float32)
    obj2.w["gate_proj"] = torch.zeros(INDEX_HEAD_DIM, INDEX_HEAD_DIM, dtype=torch.float32)
    obj2.w["k_norm"] = torch.ones(INDEX_HEAD_DIM, dtype=torch.float32)
    obj2.w["key_norm"] = torch.ones(INDEX_HEAD_DIM, dtype=torch.float32)
    obj2.write_keys(hidden, flat_m)
    text_baseline = obj2.plane_flat[1].clone()
    assert not torch.equal(baseline, text_baseline), "group 1 must rotate at its first token's 3-axis position"
    assert torch.equal(baseline[:64], text_baseline[:64]), "non-rotary channels are unchanged"
    # Group 0's first token is (0,0,0) -> unchanged by 3-axis rotation.
    assert torch.equal(obj.plane_flat[0], obj2.plane_flat[0])


def test_indexer_reference_selects_a_far_needle_group_at_6_5k_tokens():
    """A distinctive needle group at the prompt end must rank into the top-511 prior
    groups of the last query at ~6.5k tokens (1625 groups, deeper than 511)."""
    from hyperflare_recipes.recipes.hy41.indexer import (
        INDEX_HEADS, apply_indexer_rope, pool_groups_reference, select_groups_reference,
        score_groups_reference,
    )

    gen = torch.Generator().manual_seed(1202)
    tokens = 6500 // INDEX_KPOOL * INDEX_KPOOL  # 1625 groups -> deeper than 511
    groups = tokens // INDEX_KPOOL
    keys = (torch.randn(tokens, INDEX_HEAD_DIM, generator=gen) * 0.3).float()
    pooled = pool_groups_reference(
        keys,
        torch.randn(INDEX_HEAD_DIM, INDEX_HEAD_DIM, generator=gen) * 0.05,
        torch.randn(INDEX_HEAD_DIM, INDEX_HEAD_DIM, generator=gen) * 0.05,
        torch.randn(INDEX_KPOOL, INDEX_HEAD_DIM, generator=gen) * 0.1,
        torch.randn(INDEX_HEAD_DIM, generator=gen) * 0.1 + 1.0)
    pooled = apply_indexer_rope(pooled, torch.arange(groups) * INDEX_KPOOL, 1e7)

    needle_group = groups - 2
    direction = pooled[needle_group].float() / pooled[needle_group].float().norm()
    q = direction.expand(tokens, INDEX_HEADS, INDEX_HEAD_DIM).clone() * 2.0
    head_weights = torch.full((tokens, INDEX_HEADS), (INDEX_HEADS * INDEX_HEAD_DIM) ** -0.5)
    scores = score_groups_reference(q, head_weights, pooled)
    selected = select_groups_reference(scores, torch.arange(tokens))
    last = [g for g in selected[-1].tolist() if g >= 0]
    assert needle_group in last
    assert len(last) == 511


def test_select_slots_produces_the_selected_table_shape(monkeypatch):
    from hyperflare_recipes.recipes.hy41 import model as mm

    tokens = 4
    m = _metadata(tokens, 1, 8, starts=[0], lengths=[tokens], state_rows=[0],
                  pages=[2, 0, 0, 0, 0, 0, 0, 0])
    obj = _indexer_stub(tokens)
    seen = {}

    def fake_select(query, head_weights, page_table, index_plane, positions, out, parts):
        seen["pos"] = positions.clone()
        out.fill_(-1)
        out[:, 0] = 0
        return out

    def fake_expand(groups, positions, selected):
        selected.fill_(-1)
        selected[:, :INDEX_KPOOL] = torch.arange(INDEX_KPOOL)
        return selected

    monkeypatch.setattr(mm, "index_select_groups", fake_select)
    monkeypatch.setattr(mm, "expand_selected_slots", fake_expand)
    q_resid = torch.zeros(tokens, 1024, dtype=torch.bfloat16)
    selected = obj.select_slots(obj.token_key, q_resid, m)
    assert selected.shape == (tokens, INDEX_TOPK) and selected.dtype == torch.int64
    assert (obj.page_table == m.token_page_table[:, : obj.decoder.page_blocks].to(torch.int32)).all()
    assert seen["pos"].tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("tokens", [1024, 2000])
def test_prefill_sliding_window_attends_to_exact_causal_window_past_512(tokens):
    """Prefill past the 512-slot ring must not read overwritten/duplicated records.

    The old ring page table laid every logical 512-page over the same ring row, so
    a chunk written before attention overwrote positions < 512 and a query at ~900
    attended garbage (cos ~0.8 vs the latent oracle). The staging slab + per-query
    window table must reproduce ``[max(0, p-511), p]`` in order once per query.
    """
    from b12x.attention import dense_mla

    from hyperflare_recipes.recipes.hy41.decoder import RECORD_WIDTH, SM_SCALE

    gen = torch.Generator().manual_seed(901)
    records = (torch.randn(tokens, RECORD_WIDTH, generator=gen) * 0.3).to(torch.float16).to(torch.bfloat16)
    ring = torch.zeros(2, 512, RECORD_WIDTH, dtype=torch.bfloat16)
    slab = torch.zeros(512 + tokens, RECORD_WIDTH, dtype=torch.bfloat16)
    positions = torch.arange(tokens, dtype=torch.int64)
    M.stage_prefill_window(ring, slab, records, positions, 0, torch.tensor(1))
    M.write_window_ring(ring, records, positions, torch.ones(tokens, dtype=torch.int64))
    table, lengths = M.prefill_window_table(positions, torch.tensor(0), tokens)
    assert table.shape == (tokens, 512) and table.dtype == torch.int32
    assert (lengths <= 512).all()
    assert lengths.tolist()[:3] == [1, 2, 3] and lengths[-1].item() == 512

    q = torch.randn(tokens, 2, RECORD_WIDTH, generator=gen).to(torch.bfloat16)
    starts = torch.arange(tokens + 1, dtype=torch.int32)
    got, _ = dense_mla.reference(q, slab.view(-1, 1, RECORD_WIDTH), table, lengths, starts,
                                 sm_scale=SM_SCALE, window_size=512, causal=True)
    for row in (513, 900, tokens - 1):
        visible = torch.arange(max(0, row - 511), row + 1, dtype=torch.int32)
        oracle, _ = dense_mla.reference(
            q[row:row + 1], records.view(tokens, 1, RECORD_WIDTH), visible.view(1, -1),
            torch.tensor([int(visible.numel())], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32), sm_scale=SM_SCALE, window_size=512, causal=True)
        cos = torch.nn.functional.cosine_similarity(
            got[row].float().reshape(-1), oracle[0].float().reshape(-1), dim=0).item()
        assert cos > 0.9999, f"tokens={tokens} row={row} cos={cos}"


def test_prefill_window_staging_recovers_rotated_history_across_chunks():
    """Chunk 2 at start=1024 must see the rotated history (positions 512..1023)."""
    gen = torch.Generator().manual_seed(902)
    records = (torch.randn(1536, M.RECORD_WIDTH, generator=gen) * 0.3).to(torch.bfloat16)
    ring = torch.zeros(1, 512, M.RECORD_WIDTH, dtype=torch.bfloat16)
    rows = torch.zeros(1536, dtype=torch.int64)
    # Chunk 1: positions 0..1023 into the ring (rotated: ring slot = pos % 512).
    M.write_window_ring(ring, records[:1024], torch.arange(1024), rows[:1024])
    assert torch.equal(ring[0, 0], records[512]) and torch.equal(ring[0, 511], records[1023])
    # Chunk 2: slab history must be positions 512..1023 in order, then chunk records.
    slab = torch.zeros(512 + 512, M.RECORD_WIDTH, dtype=torch.bfloat16)
    positions = torch.arange(1024, 1536)
    M.stage_prefill_window(ring, slab, records[1024:], positions, 1024, torch.tensor(0))
    assert torch.equal(slab[:512], records[512:1024])
    assert torch.equal(slab[512:], records[1024:1536])
    # Table for a query at position 1100: window positions 589..1100 → slab slots 77..588.
    table, lengths = M.prefill_window_table(positions, torch.tensor(1024), 512)
    row = 1100 - 1024
    assert lengths[row].item() == 512
    assert table[row, 0].item() == 77 and table[row, 511].item() == 588
    assert torch.equal(slab[table[row, 0]], records[589])
    assert torch.equal(slab[table[row, 511]], records[1100])


def test_decode_ring_write_one_token_per_step_is_unchanged():
    """Decode still writes pos % 512 one token at a time; padding rows are no-ops."""
    gen = torch.Generator().manual_seed(903)
    records = (torch.randn(600, M.RECORD_WIDTH, generator=gen) * 0.3).to(torch.bfloat16)
    ring = torch.zeros(2, 512, M.RECORD_WIDTH, dtype=torch.bfloat16)
    for pos in range(600):
        M.write_window_ring(ring, records[pos:pos + 1], torch.tensor([pos]),
                            torch.tensor([0]))
    assert torch.equal(ring[0, 512 % 512], records[512])
    assert torch.equal(ring[0, 599 % 512], records[599])
    assert torch.equal(ring[0, 511], records[511])  # positions 512..599 overwrote only slots 0..87
    before = ring.clone()
    # Decode graph pads rows to capacity: position -1 rows must not clobber live slots.
    padded_records = torch.zeros(4, M.RECORD_WIDTH, dtype=torch.bfloat16) + 7
    M.write_window_ring(ring, padded_records, torch.tensor([0, 1, -1, -1]),
                        torch.tensor([0, 1, 1, 1]))
    assert torch.equal(ring[0, 0], padded_records[0]) and torch.equal(ring[1, 1], padded_records[1])
    assert torch.equal(ring[0, 1:], before[0, 1:]) and torch.equal(ring[1, 2:], before[1, 2:])
    assert torch.equal(ring[1, 0], before[1, 0])
    # A fully padded chunk writes its current bytes back unchanged.
    all_pad = ring.clone()
    M.write_window_ring(ring, padded_records, torch.tensor([-1, -1, -1, -1]),
                        torch.zeros(4, dtype=torch.int64))
    assert torch.equal(ring, all_pad)


def test_sparse_selected_slots_prefill_1024_matches_full_causal_oracle():
    """Sparse layers select prior groups + the own causal group; at 1024 tokens
    the selected-slot page tables must reproduce the full causal attention result."""
    from b12x.attention import dense_mla

    from hyperflare_recipes.recipes.hy41.decoder import RECORD_WIDTH, SM_SCALE

    gen = torch.Generator().manual_seed(904)
    tokens = 1024
    records = (torch.randn(tokens, RECORD_WIDTH, generator=gen) * 0.3).to(torch.float16).to(torch.bfloat16)
    pages = torch.arange(tokens // PAGE_TOKENS, dtype=torch.int32).view(1, -1)
    table = pages.expand(tokens, -1).clone()  # rows=1 prefill: every token shares the request pages
    # Each query's own causal group (kpool=4) plus no prior groups: its own group
    # spans a *global* group id that must map through the shared page table.
    positions = torch.arange(tokens, dtype=torch.int64)
    groups = torch.full((tokens, INDEX_GROUP_TOPK), -1, dtype=torch.int32)
    selected = torch.full((tokens, INDEX_TOPK), -1, dtype=torch.int64)
    M.expand_selected_slots(groups, positions, selected)
    # Row 900 also recalls a complete prior group (group 50 = positions 200..203)
    # that lives in a *different* logical page than the query's own group.
    groups[900, 0] = 50
    M.expand_selected_slots(groups, positions, selected)
    slots, lengths = M.sparse_slot_table(selected, table)
    assert lengths[:4].tolist() == [1, 2, 3, 4]
    assert lengths[5].item() == 2 and lengths[513].item() == 2  # own-group only: pos%4 + 1 tokens
    others = torch.cat((lengths[:900], lengths[901:]))
    assert (others <= 4).all()
    # Row 900: prior group 50 (4 tokens, page 1) then own causal group (1 token, page 7).
    assert lengths[900].item() == 5
    assert slots[900, :5].tolist() == [1 * PAGE_TOKENS + 72, 1 * PAGE_TOKENS + 73,
                                        1 * PAGE_TOKENS + 74, 1 * PAGE_TOKENS + 75,
                                        7 * PAGE_TOKENS + 4]

    q = torch.randn(tokens, 2, RECORD_WIDTH, generator=gen).to(torch.bfloat16)
    starts = torch.arange(tokens + 1, dtype=torch.int32)
    got, _ = dense_mla.reference(q, records.view(tokens, 1, RECORD_WIDTH), slots, lengths, starts,
                                 sm_scale=SM_SCALE, window_size=None, causal=True)
    # Oracle: extent of the selected slots (own causal group, plus recalled group 50 at row 900).
    for row in (3, 513, 900, 1023):
        begin = row - (row % INDEX_KPOOL)
        visible = torch.arange(begin, row + 1, dtype=torch.int32)
        if row == 900:
            visible = torch.cat((torch.arange(200, 204, dtype=torch.int32), visible))
        oracle, _ = dense_mla.reference(
            q[row:row + 1], records.view(tokens, 1, RECORD_WIDTH), visible.view(1, -1),
            torch.tensor([int(visible.numel())], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32), sm_scale=SM_SCALE, causal=True)
        cos = torch.nn.functional.cosine_similarity(
            got[row].float().reshape(-1), oracle[0].float().reshape(-1), dim=0).item()
        assert cos > 0.9999, f"sparse row={row} cos={cos}"


def _prefill_chunk(start, live, cap, records, q, ring, row):
    """One captured prefill chunk of a 1-request prompt, with real metadata semantics.

    ``metadata.starts`` is the packed row offset (always 0 for the single prefill
    row); absolute positions live only in ``metadata.positions`` (chunk 2 starts at
    2048). Returns the chunk's sliding-layer latent attention output.
    """
    from b12x.attention import dense_mla

    from hyperflare_recipes.recipes.hy41.decoder import RECORD_WIDTH, SM_SCALE

    positions = torch.full((cap,), -1, dtype=torch.int64)
    positions[:live] = torch.arange(start, start + live)
    rec = torch.zeros(cap, RECORD_WIDTH, dtype=torch.bfloat16)
    rec[:live] = records[start:start + live]
    slab = torch.zeros(512 + cap, RECORD_WIDTH, dtype=torch.bfloat16)
    ps = M.prefill_start(positions)
    assert ps.item() == start
    M.stage_prefill_window(ring, slab, rec, positions, ps, row)
    M.write_window_ring(ring, rec, positions, torch.full((cap,), row.item(), dtype=torch.int64))
    table, lengths = M.prefill_window_table(positions, ps, cap)
    qq = torch.zeros(cap, 2, RECORD_WIDTH, dtype=torch.bfloat16)
    qq[:live] = q[start:start + live]
    got, _ = dense_mla.reference(
        qq[:live], slab.view(-1, 1, RECORD_WIDTH), table[:live], lengths[:live],
        torch.arange(live + 1, dtype=torch.int32), sm_scale=SM_SCALE, window_size=512, causal=True)
    return got


@pytest.mark.parametrize("chunk", [2048, 1024])
def test_cross_chunk_prefill_4096_attends_needle_and_tail(chunk):
    """A 4096-token prompt prefill in chunks: chunk 2/3 queries must attend their
    own records and the rotated ring history. Regression for the chunk-boundary
    cliff where chunk 2 used ``metadata.starts[0] == 0`` as its absolute start."""
    from b12x.attention import dense_mla

    from hyperflare_recipes.recipes.hy41.decoder import RECORD_WIDTH, SM_SCALE

    gen = torch.Generator().manual_seed(905)
    total = 4096
    records = (torch.randn(total, RECORD_WIDTH, generator=gen) * 0.3).to(torch.float16).to(torch.bfloat16)
    # Put a distinctive "needle" record at ~3800 tokens.
    needle = 3800
    records[needle] = (torch.randn(RECORD_WIDTH, generator=gen) * 2.0 + 5.0).to(torch.float16).to(torch.bfloat16)
    q = torch.randn(total, 2, RECORD_WIDTH, generator=gen).to(torch.bfloat16)
    ring = torch.zeros(2, 512, RECORD_WIDTH, dtype=torch.bfloat16)
    row = torch.tensor(1)

    outputs = {}
    for start in range(0, total, chunk):
        live = min(chunk, total - start)
        cap = chunk
        got = _prefill_chunk(start, live, cap, records, q, ring, row)
        for r in (start, start + 1, start + live // 2, start + live - 1):
            if r < total:
                outputs[r] = got[r - start]

    # Oracle for every sampled row (including the needle-adjacent row ~3900 and tail).
    for r, got_row in outputs.items():
        vis = torch.arange(max(0, r - 511), r + 1, dtype=torch.int32)
        oracle, _ = dense_mla.reference(
            q[r:r + 1], records.view(total, 1, RECORD_WIDTH), vis.view(1, -1),
            torch.tensor([len(vis)], dtype=torch.int32), torch.tensor([0, 1], dtype=torch.int32),
            sm_scale=SM_SCALE, window_size=512, causal=True)
        cos = torch.nn.functional.cosine_similarity(
            got_row.float().reshape(-1), oracle[0].float().reshape(-1), dim=0).item()
        assert cos > 0.9999, f"chunk={chunk} row={r} cos={cos}"
    # Chunk 2 began at absolute 2048 while metadata.starts[0] is 0: the ring history
    # (positions 1536..2047) and the chunk's own records must both be in the slab.
    slab = torch.zeros(512 + chunk, RECORD_WIDTH, dtype=torch.bfloat16)
    positions = torch.arange(2048, 2048 + chunk)
    M.stage_prefill_window(ring, slab, records[2048:2048 + chunk], positions,
                           M.prefill_start(positions), row)
    assert torch.equal(slab[512], records[2048])
    assert torch.equal(slab[512 + chunk - 1], records[2048 + chunk - 1])
    # Fresh ring after chunk 1 (positions 0..2047): chunk 2's history is 1536..2047.
    fresh_ring = torch.zeros(2, 512, RECORD_WIDTH, dtype=torch.bfloat16)
    first = torch.zeros(2048, RECORD_WIDTH, dtype=torch.bfloat16)
    first[:] = records[:2048]
    first_positions = torch.arange(2048)
    M.write_window_ring(fresh_ring, first, first_positions,
                        torch.full((2048,), row.item(), dtype=torch.int64))
    slab2 = torch.zeros(512 + chunk, RECORD_WIDTH, dtype=torch.bfloat16)
    M.stage_prefill_window(fresh_ring, slab2, records[2048:2048 + chunk], positions,
                           M.prefill_start(positions), row)
    assert torch.equal(slab2[:512], records[1536:2048])
    assert torch.equal(slab2[512], records[2048])


def test_prefill_start_ignores_packed_row_offset():
    """``starts[0]`` is the packed row offset (0), not the prompt position."""
    positions = torch.full((256,), -1, dtype=torch.int64)
    positions[:202] = torch.arange(2048, 2250)
    assert M.prefill_start(positions).item() == 2048
    assert M.prefill_start(torch.tensor([0, 1, 2])).item() == 0
    assert M.prefill_start(torch.tensor([-1, -1])).item() == 0


def test_write_records_uses_the_current_metadata_not_the_captured_template():
    """The captured metadata template is replaced by the functional batch metadata each call."""
    from hyperflare_recipes.recipes.hy41 import model as mm

    obj = mm.PreparedHy41Layer.__new__(mm.PreparedHy41Layer)
    obj.sparse = True
    obj.caches = SimpleNamespace(latent_flat=torch.zeros(4 * PAGE_TOKENS, mm.RECORD_WIDTH, dtype=torch.bfloat16))
    template = _metadata(1, 1, 1, starts=[0], lengths=[1], state_rows=[0], pages=[0]).__class__(
        token_ids=torch.tensor([0]), sample_indices=torch.tensor([0]),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        state_rows=torch.tensor([0]), starts=torch.tensor([0]),
        lengths=torch.tensor([1], dtype=torch.int32), requests=torch.tensor([0]),
        positions=torch.tensor([-1]), page_table=torch.tensor([[0]], dtype=torch.int32),
        token_page_table=torch.tensor([[0]], dtype=torch.int32),
        live_counts=torch.tensor([0, 0], dtype=torch.int32), max_query_tokens=1)
    obj.metadata = template
    # pages=[2] and position=5 -> record lands at page 2 slot 5.
    live = _metadata(1, 1, 8, starts=[0], lengths=[1], state_rows=[0],
                     pages=[2, 0, 0, 0, 0, 0, 0, 0])
    live.positions.fill_(5)
    record = torch.arange(mm.RECORD_WIDTH, dtype=torch.bfloat16).unsqueeze(0)
    obj._write_records(record, live)
    slot = 2 * PAGE_TOKENS + 5
    assert torch.equal(obj.caches.latent_flat[slot], record[0])
    assert torch.count_nonzero(obj.caches.latent_flat[:slot]) == 0


def _write_keys_indexer(seed: int, *, plane_flat, tail_region):
    """Single-token indexer stub whose tail is the recipe's 384-bf16-slot strided view."""
    from hyperflare_recipes.recipes.hy41 import model as mm
    from hyperflare_recipes.recipes.hy41.indexer import indexer_inv_freq

    gen = torch.Generator().manual_seed(seed)
    obj = mm.PreparedHy41Indexer.__new__(mm.PreparedHy41Indexer)
    obj.tokens = 1
    obj.rows = 1
    obj.eps = 1e-5
    obj.theta = 1e7
    obj.device = torch.device("cpu")
    obj.token_key = (torch.randn(1, INDEX_HEAD_DIM, generator=gen) * 0.4).to(torch.bfloat16)
    obj.w = {
        "k_norm": torch.randn(INDEX_HEAD_DIM, generator=gen),
        "value_proj": torch.randn(INDEX_HEAD_DIM, INDEX_HEAD_DIM, generator=gen) * 0.05,
        "gate_proj": torch.randn(INDEX_HEAD_DIM, INDEX_HEAD_DIM, generator=gen) * 0.05,
        "ape": torch.randn(INDEX_KPOOL, INDEX_HEAD_DIM, generator=gen) * 0.1,
        "key_norm": torch.randn(INDEX_HEAD_DIM, generator=gen) * 0.1 + 1.0,
    }
    obj.plane_flat = plane_flat
    obj.plane = plane_flat.view(-1, POOLED_PER_PAGE, INDEX_HEAD_DIM)
    obj.tail_keys = tail_region.view(tail_region.shape[0], INDEX_KPOOL, -1)[:, :, :INDEX_HEAD_DIM]
    obj.tail_rope = tail_region.view(torch.float32).view(
        tail_region.shape[0], INDEX_KPOOL, -1)[:, :, 64:192]
    obj.inv_freq = indexer_inv_freq(obj.theta, "cpu")
    obj.wk = lambda hidden: obj.token_key.copy_(hidden.to(torch.bfloat16))
    obj._wk_scratch = tuple(
        torch.empty(1, *shape, dtype=dtype) for shape, dtype in (
            ((INDEX_KPOOL, INDEX_HEAD_DIM), torch.float32),
            ((INDEX_KPOOL, INDEX_HEAD_DIM), torch.float32),
            ((INDEX_KPOOL, INDEX_HEAD_DIM), torch.float32),
            ((INDEX_HEAD_DIM,), torch.float32),
        ))
    obj.decoder = SimpleNamespace(
        tokens=1, rows=1, page_blocks=8, examples={}, device=torch.device("cpu"),
        mode="decode")
    return obj


def _three_axis_cross_path_case():
    """Prefill stores the first token's 3-axis cos/sin in tail slot 0; a decode step
    completing that group rotates the pooled key with those angles, in both the
    torch and the Triton decode path."""
    from hyperflare_recipes.recipes.hy41.indexer import (
        indexer_rope_cos_sin, rotate_indexer_tail,
    )

    gen = torch.Generator().manual_seed(1407)
    slot_elems = INDEX_HEAD_DIM + 256
    prefill_rotary = torch.tensor([[5, 5, 9], [6, 6, 10], [7, 7, 11]], dtype=torch.int64)
    hidden = (torch.randn(4, INDEX_HEAD_DIM, generator=gen) * 0.4).to(torch.bfloat16)

    def shared_region():
        return torch.zeros(2, INDEX_KPOOL * slot_elems, dtype=torch.bfloat16)

    def prefill(region):
        obj = _indexer_stub(3)
        obj.tail_keys = region.view(2, INDEX_KPOOL, -1)[:, :, :INDEX_HEAD_DIM]
        obj.tail_rope = region.view(torch.float32).view(2, INDEX_KPOOL, -1)[:, :, 64:192]
        obj.w = {
            "k_norm": torch.ones(INDEX_HEAD_DIM, dtype=torch.float32),
            "value_proj": torch.eye(INDEX_HEAD_DIM, dtype=torch.float32),
            "gate_proj": torch.zeros(INDEX_HEAD_DIM, INDEX_HEAD_DIM, dtype=torch.float32),
            "ape": torch.zeros(INDEX_KPOOL, INDEX_HEAD_DIM, dtype=torch.float32),
            "key_norm": torch.ones(INDEX_HEAD_DIM, dtype=torch.float32),
        }
        from dataclasses import replace
        m = replace(
            _metadata(3, 1, 8, starts=[0], lengths=[3], state_rows=[0],
                      pages=[0, 0, 0, 0, 0, 0, 0, 0]),
            rotary_positions=prefill_rotary)
        obj.write_keys(hidden[:3], m)
        return obj

    def decode_stub(region, plane):
        return _write_keys_indexer(1, plane_flat=plane, tail_region=region)

    m_decode = _metadata(1, 1, 8, starts=[3], lengths=[1], state_rows=[0],
                         pages=[0, 0, 0, 0, 0, 0, 0, 0])

    region = shared_region()
    prefill_obj = prefill(region)
    # Expected pooled key of group 0 rotated at token 0's three-axis position
    # (5, 5, 9): tokens 0..2 come from the prefill tail (BF16 key bytes), token 3
    # is the decode token. Uniform gates -> mean of the four normalized keys.
    tail_keys = prefill_obj.tail_keys[0, :3].float()
    last = hidden[3].float()
    last = last * torch.rsqrt(last.pow(2).mean() + 1e-5)
    pooled = torch.cat((tail_keys, last.unsqueeze(0)), dim=0).mean(dim=0)
    pooled = pooled * torch.rsqrt(pooled.square().mean() + 1e-5)
    cos, sin = indexer_rope_cos_sin(prefill_rotary[:1], 1e6)
    expected = rotate_indexer_tail(pooled.unsqueeze(0), cos, sin)[0].to(torch.float16)
    text_cos, text_sin = indexer_rope_cos_sin(torch.zeros(1, 3, dtype=torch.int64), 1e6)
    text_expected = rotate_indexer_tail(pooled.unsqueeze(0), text_cos, text_sin)[0].to(torch.float16)
    assert not torch.equal(expected, text_expected)
    plane_ref = torch.zeros(8 * POOLED_PER_PAGE, INDEX_HEAD_DIM, dtype=torch.float16)
    ref = decode_stub(region, plane_ref)
    ref.w = prefill_obj.w  # decode normalizes with the same k_norm as prefill
    ref.wk(hidden[3:4])
    ref._write_keys_torch(m_decode)  # torch decode path
    plane_triton = torch.zeros(8 * POOLED_PER_PAGE, INDEX_HEAD_DIM, dtype=torch.float16)
    got = decode_stub(region, plane_triton)
    got.w = prefill_obj.w
    got.wk(hidden[3:4])
    got.write_keys(hidden[3:4], m_decode)  # Triton path under TRITON_INTERPRET=1
    assert torch.equal(got.plane_flat, ref.plane_flat), "decode plane mismatch"
    assert torch.allclose(plane_ref[0].float(), expected.float(), atol=1e-3), (
        "plane row must rotate at token 0's three-axis angles")


def _write_keys_triton_cases():
    """Triton write_keys decode path matches the torch reference bit-exactly."""
    from hyperflare_recipes.recipes.hy41.indexer import indexer_inv_freq

    hidden = (torch.randn(1, INDEX_HEAD_DIM, generator=torch.Generator().manual_seed(7))
              * 0.4).to(torch.bfloat16)
    # Completing (pos % 4 == 3) and non-completing (pos % 4 == 1) decode positions.
    for pos in (5003, 5001):
        gen = torch.Generator().manual_seed(100 + pos % 4)
        plane = torch.zeros(8 * POOLED_PER_PAGE, INDEX_HEAD_DIM, dtype=torch.float16)
        # Real layout: 4 slots x (128 key BF16 + 256 cos/sin BF16) per row.
        slot_elems = INDEX_HEAD_DIM + 256
        tail_start = (torch.randn(3, INDEX_KPOOL * slot_elems, generator=gen) * 0.3).to(torch.bfloat16)
        # The rope half of every slot is FP32 angles, not arbitrary bits: zero it
        # (random bf16 reinterpreted as FP32 is often NaN/huge), then seed row 1
        # slot 0 with the real group-start angles (position pos - pos % 4) that the
        # completing row rotates its pooled key with.
        rope_view = tail_start.view(torch.float32).view(3, INDEX_KPOOL, -1)[:, :, 64:192]
        rope_view.zero_()
        inv = indexer_inv_freq(1e7, "cpu")
        g_ang = float(pos - pos % INDEX_KPOOL) * inv
        rope_view[1, 0].copy_(torch.cat((g_ang.cos().repeat_interleave(2),
                                         g_ang.sin().repeat_interleave(2))))
        ref_region = tail_start.clone()
        got_region = tail_start.clone()
        m = _metadata(1, 1, 8, starts=[pos], lengths=[1], state_rows=[1],
                      pages=[2, 0, 0, 0, 0, 0, 0, 0])
        ref = _write_keys_indexer(pos, plane_flat=plane.clone(), tail_region=ref_region)
        got = _write_keys_indexer(pos, plane_flat=plane.clone(), tail_region=got_region)
        ref.wk(hidden)  # the wk projection feeds both paths the same token key
        ref._write_keys_torch(m)
        got.write_keys(hidden, m)  # dispatches to the Triton path under TRITON_INTERPRET=1
        assert torch.equal(got.plane_flat, ref.plane_flat), f"pos={pos} plane mismatch"
        assert torch.equal(got.tail_keys, ref.tail_keys), f"pos={pos} tail mismatch"
        # tl.cos/tl.sin under the CPU interpreter differ from torch's libm by <= 2 ulp;
        # the GPU kernel is bit-exact.
        assert torch.allclose(got.tail_rope, ref.tail_rope, rtol=0, atol=2e-6), f"pos={pos} tail rope mismatch"
        # Only state row 1's slot changed: key AND the token's doubled cos/sin.
        # Compare bitwise: an FP32 angle reinterpreted as bf16 can be a NaN bit
        # pattern, for which value equality is false even for identical bytes.
        start_view = tail_start.view(torch.int16).view(3, INDEX_KPOOL, -1)
        got_view = got_region.view(torch.int16).view(3, INDEX_KPOOL, -1)
        assert torch.equal(got_view[0], start_view[0]) and torch.equal(got_view[2], start_view[2])
        changed = [s for s in range(INDEX_KPOOL) if not torch.equal(got_view[1, s], start_view[1, s])]
        assert changed == [pos % INDEX_KPOOL]
        # The written cos/sin pair is round(cos(pos*inv)), round(sin(pos*inv)).
        inv = ref.inv_freq
        ang = float(pos) * inv
        cos = ang.cos().repeat_interleave(2)
        sin = ang.sin().repeat_interleave(2)
        rope = got.tail_rope[1, pos % INDEX_KPOOL]
        assert torch.allclose(rope[:64], cos, rtol=0, atol=2e-6)
        assert torch.allclose(rope[64:], sin, rtol=0, atol=2e-6)
    _three_axis_cross_path_case()


def _window_ring_triton_cases():
    """Decode ring writer matches the torch reference exactly for T=1 and T=8."""
    gen = torch.Generator().manual_seed(21)
    for tokens in (1, 8):
        ring = (torch.randn(8, M.WINDOW, M.RECORD_WIDTH, generator=gen) * 0.3).to(torch.bfloat16)
        records = (torch.randn(tokens, M.RECORD_WIDTH, generator=gen) * 0.3).to(torch.bfloat16)
        positions = torch.tensor([5000 + i for i in range(tokens)], dtype=torch.int64)
        rows = torch.arange(tokens, dtype=torch.int64)
        ref = ring.clone()
        got = ring.clone()
        M.write_window_ring(ref, records, positions, rows)  # torch reference
        M.write_window_ring(got, records, positions, rows, decode=True)
        assert torch.equal(got, ref), f"tokens={tokens} ring mismatch"
    # Padded decode rows are no-ops (the torch reference duplicates the last live row).
    ring = (torch.randn(8, M.WINDOW, M.RECORD_WIDTH, generator=gen) * 0.3).to(torch.bfloat16)
    records = torch.zeros(8, M.RECORD_WIDTH, dtype=torch.bfloat16) + 5
    positions = torch.tensor([5000, 5001, -1, -1, -1, -1, -1, -1], dtype=torch.int64)
    rows = torch.tensor([3, 4, 4, 4, 4, 4, 4, 4], dtype=torch.int64)
    ref = ring.clone()
    got = ring.clone()
    M.write_window_ring(ref, records, positions, rows)
    M.write_window_ring(got, records, positions, rows, decode=True)
    assert torch.equal(got, ref)


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1",
                    reason="Triton kernels run through the CPU interpreter")
def test_write_keys_and_window_ring_triton_parity_interpreter():
    _write_keys_triton_cases()
    _window_ring_triton_cases()


def test_write_keys_and_window_ring_triton_parity_subprocess():
    if os.environ.get("TRITON_INTERPRET") == "1":
        _write_keys_triton_cases()
        _window_ring_triton_cases()
        return
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--hy41-slots-cases"],
        env=env, text=True, capture_output=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") == "1",
                    reason="offline PTX compilation is unavailable under TRITON_INTERPRET")
def test_write_keys_ring_kernels_compile_offline():
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton import compile as triton_compile

    target = GPUTarget("cuda", 120, 32)
    cases = (
        (M._wk_norm_keys4,
         {"KEY_RAW": "*bf16", "K_NORM": "*fp32", "POS": "*i64", "ROPE_POS": "*i64",
          "QSL": "*i32", "REQ": "*i64", "STATE_ROWS": "*i64", "TAIL": "*bf16",
          "KEYS4": "*fp32", "INV_FREQ": "*fp32", "TAIL_ROPE": "*fp32"},
         dict(D=INDEX_HEAD_DIM, KPOOL=INDEX_KPOOL, EPS=1e-5, T=1,
              NTAIL_ROWS=1024, TAIL_ROW=3072, TAIL_SLOT=768,
              ROPE_DIM=M.ROPE_DIM, TAIL_ROPE_ROW=1536, TAIL_ROPE_SLOT=384)),
        (M._wk_pool,
         {"KEYS4": "*fp32", "VALUES": "*fp32", "GATES": "*fp32", "APE": "*fp32",
          "KEY_NORM": "*fp32", "POOLED_F32": "*fp32"},
         dict(D=INDEX_HEAD_DIM, KPOOL=INDEX_KPOOL, EPS=1e-5)),
        (M._wk_rope_scatter,
         {"POOLED_F32": "*fp32", "POS": "*i64", "TPT": "*i32", "PLANE": "*fp16",
          "TAIL_ROPE": "*fp32", "STATE_ROWS": "*i64", "REQ": "*i64"},
         dict(D=INDEX_HEAD_DIM, KPOOL=INDEX_KPOOL, POOLED=POOLED_PER_PAGE,
              TABLE_COLS=2048, TPT_STRIDE=8192, PLANE_GROUPS=8192, ROPE_DIM=M.ROPE_DIM,
              TAIL_ROPE_ROW=1536, TAIL_ROPE_SLOT=384, NTAIL_ROWS=1024)),
        (M._ring_write_kernel,
         {"RING": "*bf16", "RECORD": "*bf16", "POS": "*i64", "ROWS": "*i64", "n_rows": "i32"},
         dict(ROW_STRIDE=M.WINDOW * M.RECORD_WIDTH, RING_ROWS=1024, WINDOW=M.WINDOW,
              RECORD_WIDTH=M.RECORD_WIDTH, BLOCK=1024)),
    )
    for fn, signature, constexprs in cases:
        triton_compile(ASTSource(fn=fn, signature=signature, constexprs=constexprs), target=target)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--hy41-slots-cases":
    _write_keys_triton_cases()
    _window_ring_triton_cases()

def test_indexer_tail_region_strided_slot_layout():
    """indexer_tail rows are 4 slots x (128 key BF16 + 128 cos/sin BF16); the key view
    must take the first 128 BF16 of each 384-bf16 slot (not a contiguous 4x128 block)."""
    from hyperflare_recipes.recipes.hy41 import config as C
    from hyperflare_recipes.recipes.hy41 import model as mm

    rows, head, kpool = 2, C.INDEX_HEAD_DIM, C.INDEX_KPOOL
    slot_elems = head + 128 * 2  # key 128 bf16 + cos/sin 128 fp32 = 256 bf16
    region = torch.arange(rows * kpool * slot_elems, dtype=torch.float32).to(torch.bfloat16)
    region = region.view(rows, kpool, slot_elems)
    # Build the same view the recipe builds from the reserved region.
    tail_keys = region.view(rows, kpool, -1)[:, :, :head]
    for r in range(2):
        for s in range(kpool):
            assert torch.equal(tail_keys[r, s], region[r, s, :head])
    # An in-place copy into the strided view must land in slot s's key block only.
    fresh = torch.full((rows, kpool, head), 7.0, dtype=torch.bfloat16)
    tail_keys.copy_(fresh)
    for r in range(2):
        for s in range(kpool):
            assert torch.equal(region[r, s, :head], fresh[r, s])
            # the cos/sin half of the slot is untouched
            assert bool((region[r, s, head:] != fresh[0, 0, 0]).all())


# --------------------------------------------------------------------------
# Decode glue kernels: select_slots, sparse _write_records, engram history
# --------------------------------------------------------------------------
def _select_slots_stub(tokens: int, page_blocks: int, seed: int = 31):
    """Indexer stub with real decode shapes; projections are no-ops."""
    from hyperflare_recipes.recipes.hy41 import model as mm
    from hyperflare_recipes.recipes.hy41.indexer import indexer_inv_freq

    gen = torch.Generator().manual_seed(seed)
    obj = mm.PreparedHy41Indexer.__new__(mm.PreparedHy41Indexer)
    obj.tokens = tokens
    obj.eps = 1e-5
    obj.theta = 1e6
    obj.decoder = SimpleNamespace(
        tokens=tokens, rows=tokens, page_blocks=page_blocks, examples={}, device=torch.device("cpu"))
    obj.query_raw = (torch.randn(tokens, 16 * INDEX_HEAD_DIM, generator=gen) * 0.5).to(torch.bfloat16)
    obj.head_weight_raw = torch.randn(tokens, 16, generator=gen).to(torch.bfloat16)
    obj.query = torch.zeros(tokens, 16, INDEX_HEAD_DIM, dtype=torch.float32)
    obj.head_weights = torch.zeros(tokens, 16, dtype=torch.float32)
    obj.page_table = torch.zeros(tokens, page_blocks, dtype=torch.int32)
    obj.groups = torch.full((tokens, INDEX_GROUP_TOPK), -1, dtype=torch.int32)
    obj.parts = torch.full((tokens, mm.INDEX_SPLITS, INDEX_GROUP_TOPK), -1, dtype=torch.int64)
    obj.selected = torch.full((tokens, INDEX_TOPK), -1, dtype=torch.int64)
    obj.plane_flat = torch.zeros(8 * POOLED_PER_PAGE, INDEX_HEAD_DIM, dtype=torch.float16)
    obj.inv_freq = indexer_inv_freq(obj.theta, "cpu")
    obj.wq = lambda q: None
    obj.wp = lambda h: None
    return obj


def _select_slots_triton_cases():
    """select_slots decode glue kernel matches the torch glue at real shapes."""
    from hyperflare_recipes.recipes.hy41 import model as mm
    from hyperflare_recipes.recipes.hy41.indexer import apply_indexer_rope, scale_head_weights

    # Real page-table width for the 1,048,576-token context: 8192 pages of 128.
    page_blocks = 8192
    gen = torch.Generator().manual_seed(41)
    token_page_table = torch.randint(0, 600, (1, page_blocks), generator=gen, dtype=torch.int32)
    for pos in (5003, 1024, 130, 123456, 1048575):
        meta = SimpleNamespace(
            positions=torch.tensor([pos], dtype=torch.int64),
            token_page_table=token_page_table,
            requests=torch.zeros(1, dtype=torch.int64),
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32))
        got = _select_slots_stub(1, page_blocks)
        ref = _select_slots_stub(1, page_blocks)
        # Torch reference glue, verbatim from select_slots' non-decode branch.
        rope_pos = meta.positions.repeat_interleave(16)
        ref.query.copy_(apply_indexer_rope(
            ref.query_raw.float().reshape(16, INDEX_HEAD_DIM), rope_pos, ref.theta).view(1, 16, INDEX_HEAD_DIM))
        ref.head_weights.copy_(scale_head_weights(ref.head_weight_raw.float()))
        ref.page_table.copy_(meta.token_page_table[:, :page_blocks].to(torch.int32))
        # Only the glue is under test: skip the indexer scan/expansion.
        saved_select, saved_expand = mm.index_select_groups, mm.expand_selected_slots
        try:
            mm.index_select_groups = lambda *args, **kw: args[5]
            mm.expand_selected_slots = lambda *args, **kw: args[2]
            got.select_slots(torch.zeros(1, 3072, dtype=torch.bfloat16),
                             torch.zeros(1, 1024, dtype=torch.bfloat16), meta, decode=True)
        finally:
            mm.index_select_groups, mm.expand_selected_slots = saved_select, saved_expand
        assert torch.equal(got.head_weights, ref.head_weights), f"pos={pos} head weights"
        assert torch.equal(got.page_table, ref.page_table), f"pos={pos} page table"
        assert torch.equal(got.query[..., :64], ref.query[..., :64]), f"pos={pos} noPE channels"
        # The interleaved-RoPE tail is bit-exact on GPU (launched with
        # enable_fp_fusion=False) but the CPU Triton interpreter computes
        # tl.cos/tl.sin with numpy, which differs from torch's libm by <= 2 ulp.
        assert torch.allclose(got.query[..., 64:], ref.query[..., 64:], rtol=0, atol=2e-6), f"pos={pos} rope tail"
        assert (got.query[..., 64:] - ref.query[..., 64:]).abs().max() < 2e-6


def _sparse_write_records_triton_cases():
    """Sparse decode _write_records scatter matches the torch path (padded/invalid pages)."""
    from hyperflare_recipes.recipes.hy41 import model as mm

    gen = torch.Generator().manual_seed(42)
    pages = 64
    plane = (torch.randn(pages * PAGE_TOKENS, mm.RECORD_WIDTH, generator=gen) * 0.3).to(torch.bfloat16)
    table = torch.randint(-1, pages, (1, 64), generator=gen, dtype=torch.int32)
    table[0, 0] = 3
    table[0, 1] = -1
    table[0, 8] = 63  # logical page 8 (position 1031 -> page 8)
    table[0, 39] = 41  # logical page 39 (position 5003)
    cases = (
        (5003, table),   # position well past 1024, logical page 39 -> physical 41
        (1031, table),   # page boundary inside
        (130, table),    # logical page 1 -> physical -1 (invalid page: identity write)
        (-1, table),     # padded row: identity write
        (0, table),
    )
    for pos, tpt in cases:
        meta = SimpleNamespace(positions=torch.tensor([pos], dtype=torch.int64), token_page_table=tpt)
        record = (torch.randn(1, mm.RECORD_WIDTH, generator=gen) * 0.3).to(torch.bfloat16)
        obj = mm.PreparedHy41Layer.__new__(mm.PreparedHy41Layer)
        obj.sparse = True
        obj.metadata = meta
        obj.caches = SimpleNamespace(latent_flat=plane.clone())
        obj._write_records(record, meta)  # torch reference
        ref_plane = obj.caches.latent_flat
        obj.caches.latent_flat = plane.clone()
        obj._write_records(record, meta, decode=True)
        assert torch.equal(obj.caches.latent_flat, ref_plane), f"pos={pos} sparse record scatter"


def _engram_history_stub(tokens: int, history: torch.Tensor):
    from hyperflare_recipes.recipes.hy41 import model as mm

    dec = mm.PreparedHy41Decoder.__new__(mm.PreparedHy41Decoder)
    dec.tokens = tokens
    dec.weights = SimpleNamespace(config=SimpleNamespace(text={"engram_pad_id": 120002}))
    dec.history = history
    dec._history_out = torch.zeros(tokens, 2, dtype=torch.int64)
    return dec


def _engram_metadata(tokens: int, rows: int, lengths, state_rows, starts, token_ids):
    """Mutable stand-in for the frozen Metadata fields the history paths read."""
    lengths_t = torch.tensor(list(lengths), dtype=torch.int32)
    ends = lengths_t.long().cumsum(0)
    begins = ends - lengths_t.long()
    offsets = torch.arange(tokens)
    request = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=rows - 1)
    cols = offsets - begins[request]
    starts_t = torch.tensor(list(starts), dtype=torch.int64)
    positions = torch.where(offsets < ends[-1], starts_t[request] + cols,
                            torch.full((tokens,), -1))
    return SimpleNamespace(
        token_ids=torch.tensor(list(token_ids), dtype=torch.int64),
        query_start_loc=torch.nn.functional.pad(ends.to(torch.int32), (1, 0)),
        state_rows=torch.tensor(list(state_rows), dtype=torch.int64),
        requests=request,
        positions=positions,
        lengths=lengths_t,
        starts=starts_t,
    )


def _engram_history_triton_cases():
    """engram_history_tokens + commit_history decode kernels match the torch paths."""
    gen = torch.Generator().manual_seed(43)
    hist0 = torch.randint(0, 1000, (8, 2), generator=gen, dtype=torch.int64)
    # Single live decode row at positions below 1, 1, and well past 1024.
    for pos, row, tid in ((0, 2, 55), (1, 2, 55), (77, 3, 999), (5003, 4, 7)):
        m = _engram_metadata(1, 1, [1], [row], [pos], [tid])
        dec = _engram_history_stub(1, hist0.clone())
        got = dec.engram_history_tokens(m, decode=True).clone()
        expected = dec.engram_history_tokens(m)  # torch reference
        assert torch.equal(got, expected), f"hist pos={pos}"

    # Real decode batch layout: rows=capacity, padded rows carry length 0 and
    # state_row 0; live rows have distinct state rows. Two-token chunks live in
    # one request row (prompt chunk), plus duplicate padded state rows.
    cases = (
        (4, [1, 1, 0, 0], [2, 3, 0, 0], [10, 20, 0, 0], [11, 22, 0, 0]),
        (4, [0, 1, 0, 0], [0, 2, 0, 0], [0, 30, 0, 0], [0, 44, 0, 0]),
        (3, [2, 1, 0], [1, 2, 0], [5, 9, 0], [1, 2, 3]),
        (2, [128, 1], [1, 2], [5003, 7], list(range(129))),
    )
    for rows, lengths, srows, starts, tids in cases:
        tokens = sum(lengths)
        m = _engram_metadata(tokens, rows, lengths, srows, starts, tids[:tokens])
        dec = _engram_history_stub(tokens, hist0.clone())
        got = dec.engram_history_tokens(m, decode=True).clone()
        expected = dec.engram_history_tokens(m)
        assert torch.equal(got, expected), f"hist rows={lengths}"

        # commit_history: run both paths on identical histories.
        dec_k = _engram_history_stub(tokens, hist0.clone())
        dec_t = _engram_history_stub(tokens, hist0.clone())
        dec_k.commit_history(m, decode=True)
        dec_t.commit_history(m)
        assert torch.equal(dec_k.history, dec_t.history), f"commit rows={lengths}"
        # Padded rows (length 0) never write row 0.
        assert torch.equal(dec_k.history[0], hist0[0])


def test_decode_glue_kernels_triton_interpreter_parity():
    if os.environ.get("TRITON_INTERPRET") == "1":
        _select_slots_triton_cases()
        _sparse_write_records_triton_cases()
        _engram_history_triton_cases()
        return
    import subprocess
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--hy41-decode-glue-cases"],
        env=env, text=True, capture_output=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") == "1",
                    reason="offline PTX compilation is unavailable under TRITON_INTERPRET")
def test_decode_glue_kernels_compile_offline():
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton import compile as triton_compile

    target = GPUTarget("cuda", 120, 32)
    cases = (
        (M._select_slots_glue_kernel,
         {"QUERY_RAW": "*bf16", "HEAD_RAW": "*bf16", "TPT": "*i32", "POS": "*i64",
          "INV_FREQ": "*fp32", "QUERY": "*fp32", "HEAD_WEIGHTS": "*fp32", "PAGE_TABLE": "*i32"},
         dict(D=INDEX_HEAD_DIM, HEADS=16, TPT_STRIDE=8192, PAGE_BLOCKS=8192, BLOCK_PT=1024,
              HEAD_SCALE=16 ** -0.5, DIM_SCALE=INDEX_HEAD_DIM ** -0.5)),
        (M._sparse_write_records_kernel,
         {"RECORD": "*bf16", "POS": "*i64", "TPT": "*i32", "PLANE": "*bf16"},
         dict(WIDTH=M.RECORD_WIDTH, BLOCK=1024, PAGE_TOKENS=PAGE_TOKENS, TABLE_COLS=8192,
              TPT_STRIDE=8192)),
        (M._engram_history_tokens_kernel,
         {"TOKEN_IDS": "*i64", "QSL": "*i32", "REQ": "*i64", "STATE_ROWS": "*i64", "POS": "*i64",
          "HIST": "*i64", "OUT": "*i64", "PAD": "i32"},
         dict(T=1, HIST_ROWS=8)),
        (M._commit_history_kernel,
         {"TOKEN_IDS": "*i64", "QSL": "*i32", "LENGTHS": "*i32", "STATE_ROWS": "*i64", "HIST": "*i64"},
         dict(T=1, HIST_ROWS=8)),
    )
    for fn, signature, constexprs in cases:
        triton_compile(ASTSource(fn=fn, signature=signature, constexprs=constexprs), target=target)


def test_index_select_splits_memory_budget():
    """Prefill split factor stays within the parts scratch budget; decode is unchanged."""
    from hyperflare_recipes.recipes.hy41 import model as mm

    assert mm._index_select_splits(1) == mm.INDEX_SPLITS
    assert mm._index_select_splits(mm.INDEX_SPLIT_MAX_TOKENS) == mm.INDEX_SPLITS
    assert mm._index_select_splits(128) == mm.INDEX_PREFILL_SPLITS
    # Prefill chunk is 2048 tokens: 2048 * splits * 512 * 8 B <= 64 MiB.
    assert mm._index_select_splits(2048) == 8
    assert 2048 * 8 * mm.KERNEL_TOPK * 8 == 64 << 20
    # Beyond the prefill chunk the split count caps to hold the same budget,
    # with splits=1 (no merge) as the floor.
    for tokens in (65, 2048, 4096, 8192, 16384):
        parts = tokens * mm._index_select_splits(tokens) * mm.KERNEL_TOPK * 8
        assert parts <= mm.INDEX_PREFILL_PARTS_MAX_BYTES, f"tokens={tokens} parts={parts}"
    assert mm._index_select_splits(4096) == 4
    assert mm._index_select_splits(8192) == 2
    assert mm._index_select_splits(16384) == 1
    assert mm._index_select_splits(65536) == 1


def _index_select_prefill_triton_cases():
    """Prefill-sized split-K indexer selection matches the single-program scan."""
    from hyperflare_recipes.recipes.hy41 import model as mm

    gen = torch.Generator().manual_seed(1212)
    tokens, pages, table_width = 128, 48, 48
    plane_groups = pages * POOLED_PER_PAGE
    plane = (torch.randn(plane_groups, INDEX_HEAD_DIM, generator=gen) * 0.3).to(torch.float16)
    query = torch.randn(tokens, 16, INDEX_HEAD_DIM, generator=gen)
    head_weights = torch.randn(tokens, 16, generator=gen) * 0.1
    # Shallow (fewer than 511 prior groups), deep (> 511 prior groups), and
    # padded prefill rows; logical pages within the synthetic plane.
    positions = torch.full((tokens,), -1, dtype=torch.int64)
    positions[0] = 4 + 7 * 4  # 8 prior groups, 1 visible page
    positions[1] = 6000  # 1500 prior groups -> 47 visible pages
    table = torch.randint(0, pages, (tokens, table_width), generator=gen, dtype=torch.int32)

    def run(splits: int) -> torch.Tensor:
        out = torch.full((tokens, mm.KERNEL_TOPK), -1, dtype=torch.int32)
        parts = torch.full((tokens, splits, mm.KERNEL_TOPK), -1, dtype=torch.int64)
        mm.index_select_groups(query, head_weights, table, plane, positions, out, parts)
        return out

    splits = mm._index_select_splits(tokens)
    assert splits == mm.INDEX_PREFILL_SPLITS == 8
    ref = run(1)
    got = run(splits)
    # Padded rows are all -1; live rows select the same group-id set. The packed
    # key is (score-order uint32 << 20) | (0x3FFFF - gid), so distinct gids never
    # tie and selection equality is exact, not tie-order dependent.
    for row in range(tokens):
        a = ref[row][ref[row] >= 0].sort().values
        b = got[row][got[row] >= 0].sort().values
        assert torch.equal(a, b), f"row={row} pos={int(positions[row])} ref_n={a.numel()} got_n={b.numel()}"
        if int(positions[row]) < 0:
            assert b.numel() == 0 and bool((got[row] == -1).all())
    assert int((got[0] >= 0).sum()) == 8
    assert int((got[1] >= 0).sum()) == mm.KERNEL_TOPK  # 1500 prior > 512 slots


def test_index_select_prefill_splits_triton_interpreter_parity():
    if os.environ.get("TRITON_INTERPRET") == "1":
        _index_select_prefill_triton_cases()
        return
    import subprocess
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--hy41-index-select-cases"],
        env=env, text=True, capture_output=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--hy41-decode-glue-cases":
    _select_slots_triton_cases()
    _sparse_write_records_triton_cases()
    _engram_history_triton_cases()

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--hy41-index-select-cases":
    _index_select_prefill_triton_cases()


def _run_sparse_write(positions, table, record, base, *, enforce_triton: bool):
    """Call PreparedHy41Layer._write_records in a chosen dispatch mode.

    ``enforce_triton`` leaves TRITON_INTERPRET=1 in place (kernel path) or pops
    it so the CPU torch fallback runs, then restores the environment.
    """
    from hyperflare_recipes.recipes.hy41 import model as mm

    saved = os.environ.get("TRITON_INTERPRET")
    if enforce_triton:
        os.environ["TRITON_INTERPRET"] = "1"
    else:
        os.environ.pop("TRITON_INTERPRET", None)
    try:
        obj = mm.PreparedHy41Layer.__new__(mm.PreparedHy41Layer)
        obj.sparse = True
        meta = SimpleNamespace(positions=positions, token_page_table=table)
        obj.metadata = meta
        obj.caches = SimpleNamespace(latent_flat=base.clone())
        obj._write_records(record, meta, decode=False)
        return obj.caches.latent_flat
    finally:
        if saved is None:
            os.environ.pop("TRITON_INTERPRET", None)
        else:
            os.environ["TRITON_INTERPRET"] = saved


def test_sparse_write_records_padded_row_never_clobbers_slot_zero():
    """A padded row (positions=-1) must not write plane[0] over a live record
    that targets physical slot 0 — in the CPU torch fallback and in the Triton
    path used by every CUDA mode (decode, multi-request decode, prefill, verify)."""
    from hyperflare_recipes.recipes.hy41 import model as mm

    gen = torch.Generator().manual_seed(19)
    pages = 8
    base = (torch.randn(pages * PAGE_TOKENS, mm.RECORD_WIDTH, generator=gen) * 0.2).to(torch.bfloat16)
    # rows=2: row 0 live at pos 0 (physical page 0 -> slot 0), row 1 padded.
    table = torch.zeros((2, 8), dtype=torch.int32)
    positions = torch.tensor([0, -1], dtype=torch.int64)
    record = (torch.randn(2, mm.RECORD_WIDTH, generator=gen) * 0.2).to(torch.bfloat16)

    def check(got, label):
        assert torch.equal(got[0], record[0]), f"{label}: live row lost slot 0"
        # Every other slot keeps its original bytes (the padded row wrote nothing).
        assert torch.equal(got[1:], base[1:]), f"{label}: padded row modified other slots"

    check(_run_sparse_write(positions, table, record, base, enforce_triton=False), "torch")
    if os.environ.get("TRITON_INTERPRET") == "1":
        check(_run_sparse_write(positions, table, record, base, enforce_triton=True), "triton")


def test_sparse_write_records_multitoken_rows_match_torch_reference():
    """The Triton sparse-writer kernel handles tokens>1 rows (prefill/verify) with
    the same result as the torch fallback: live rows land, padded rows no-op."""
    from hyperflare_recipes.recipes.hy41 import model as mm

    gen = torch.Generator().manual_seed(23)
    pages = 16
    base = torch.zeros(pages * PAGE_TOKENS, mm.RECORD_WIDTH, dtype=torch.bfloat16)
    table = torch.arange(pages, dtype=torch.int32).unsqueeze(0).expand(4, -1).clone()
    positions = torch.tensor([0, 3, 131, -1], dtype=torch.int64)
    record = (torch.randn(4, mm.RECORD_WIDTH, generator=gen) * 0.2).to(torch.bfloat16)

    ref = _run_sparse_write(positions, table, record, base, enforce_triton=False)
    # pos 0 -> page 0 slot 0; pos 3 -> page 0 slot 3; pos 131 -> logical page 1 -> page 1 + 3.
    assert torch.equal(ref[0], record[0])
    assert torch.equal(ref[3], record[1])
    assert torch.equal(ref[PAGE_TOKENS + 3], record[2])
    written = {0, 3, PAGE_TOKENS + 3}
    untouched = [i for i in range(ref.shape[0]) if i not in written]
    assert torch.count_nonzero(ref[untouched]) == 0
    if os.environ.get("TRITON_INTERPRET") == "1":
        got_t = _run_sparse_write(positions, table, record, base, enforce_triton=True)
        assert torch.equal(got_t, ref)


def test_dfly_anchor_layer_selections_do_not_alias(monkeypatch):
    """Blocker 2: PreparedHy41Indexer.selected must be per-layer (it is read after
    all layers run for the DFly2.1 anchor layers 25/29/33/37/41)."""
    import json
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.hy41 import config as C
    from hyperflare_recipes.recipes.hy41 import model as mm
    from hyperflare_recipes.recipes.hy41.pool import ContinuationPool

    class Stub:
        def __init__(self, *a, **k): pass
        def __call__(self, *a, **k): return a[0] if a else None
        def functional(self, *a, **k): return self
        def gates(self, *a, **k): return None
        def apply(self, *a, **k): return None

    class FakeSession:
        def prepare(self, requests, **kw): pass

    for name in ("PreparedHy41LayerAttention", "PreparedHy41DenseMLP", "PreparedHy41LatentMoE",
                 "PreparedHy41Engram", "PreparedTorchRMSNorm", "PreparedEmbedding",
                 "PreparedVocabularyProjection", "PreparedIHCHead", "PreparedIHC"):
        monkeypatch.setattr(mm, name, Stub)

    fixture = Path(__file__).resolve().parent / "fixtures" / "hy41_exl3_config.json"
    config = C.ModelConfig.from_dict(json.loads(fixture.read_text()))
    pool = ContinuationPool.allocate(config, 5, 2, torch.device("cpu"))
    meta = Metadata.allocate(1, 1, 8, torch.device("cpu"))

    idx_w = dict(
        wk=torch.zeros(128, 3072, dtype=torch.bfloat16),
        wq_b=torch.zeros(2048, 1024, dtype=torch.bfloat16),
        w_proj=torch.zeros(16, 3072, dtype=torch.bfloat16),
        k_norm=torch.ones(128), value_proj=torch.zeros(128, 128),
        gate_proj=torch.zeros(128, 128), ape=torch.zeros(4, 128), key_norm=torch.ones(128),
    )
    hc = lambda: SimpleNamespace(fn=torch.zeros(8, 12288), scale=torch.zeros(2), base=torch.zeros(8))

    def layer(i):
        sparse = i in C.SPARSE_LAYER_IDS
        return SimpleNamespace(
            layer=i, sparse=sparse,
            attention=SimpleNamespace(o_proj=SimpleNamespace(out_features=3072)),
            key_half=torch.zeros(1), value_half=torch.zeros(1),
            indexer=idx_w if sparse else None, attn_hc=hc(), ffn_hc=hc(),
            input_layernorm=torch.ones(3072), post_attention_layernorm=torch.ones(3072),
            post_proj_norm=torch.ones(3072),
            dense_mlp=object() if i == 0 else None,
            moe=dict(weights={}, experts=object(), top_k=16) if i != 0 else None,
            engram=None,
        )

    weights = mm.Hy41ModelWeights(
        config=SimpleNamespace(hidden=3072),
        embed_tokens=torch.zeros(128, 3072, dtype=torch.bfloat16),
        norm=torch.ones(3072),
        hc_head={"fn": torch.zeros(4, 12288), "scale": torch.zeros(1), "base": torch.zeros(4)},
        lm_head=SimpleNamespace(out_features=128),
        layers_raw=(), layers_static=[layer(i) for i in range(42)],
    )
    dec = mm.PreparedHy41Decoder(
        weights, mm.Hy41DecoderScratch({}), meta, pool, mode="decode",
        session=FakeSession(), name="d", workspace=None, sample=False)
    sparse = [i for i in C.SPARSE_LAYER_IDS if dec.layers[i].indexer is not None]
    assert len(sparse) == len(C.SPARSE_LAYER_IDS)
    ptrs = [dec.layers[i].indexer.selected.data_ptr() for i in sparse]
    assert len(set(ptrs)) == len(ptrs), "sparse layers alias one selected buffer"
    weights.draft = object()
    aux = dec._draft_auxiliary()
    assert len(aux) == len(C.DFLY_TARGET_KV_LAYERS) == 5
    assert len({t.data_ptr() for t in aux}) == 5, "DFly2.1 anchors alias a selected buffer"


def test_commit_history_padded_row_never_clobbers_live_row_zero():
    """Padded graph rows alias state_row 0; the live row's write must survive."""
    for mode in ("torch", "triton"):
        if mode == "triton" and os.environ.get("TRITON_INTERPRET") != "1":
            continue
        gen = torch.Generator().manual_seed(7)
        hist0 = torch.randint(0, 1000, (8, 2), generator=gen, dtype=torch.int64)
        # Row 0 is live (length 1, tokens 5, 9); rows 1-3 are padded (length 0,
        # state_row forced to 0 by Metadata.set) and alias the live row.
        m = _engram_metadata(1, 4, [1, 0, 0, 0], [0, 0, 0, 0], [42, 0, 0, 0], [9])
        stub = _engram_history_stub(1, hist0.clone())
        stub.commit_history(m, decode=False)
        # Live row: prev comes from history[0, 1], last from the token.
        assert stub.history[0, 0].item() == hist0[0, 1].item()
        assert stub.history[0, 1].item() == 9
        # Untouched rows are unchanged.
        assert torch.equal(stub.history[1:], hist0[1:])

    # A batch whose only live row is NOT row 0 must still not let padded rows
    # (which alias 0) modify row 0.
    hist1 = torch.randint(0, 1000, (8, 2), generator=torch.Generator().manual_seed(11), dtype=torch.int64)
    m2 = _engram_metadata(1, 3, [0, 1, 0], [0, 5, 0], [0, 3, 0], [77])
    stub2 = _engram_history_stub(1, hist1.clone())
    stub2.commit_history(m2, decode=False)
    assert torch.equal(stub2.history[0], hist1[0])
    assert stub2.history[5, 1].item() == 77
