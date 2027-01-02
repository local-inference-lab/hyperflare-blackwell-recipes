# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GPU check: ``PreparedHy41LayerAttention`` (dense_mla kernel) matches the latent oracle.

Run with ``CUDA_VISIBLE_DEVICES=1 FLARE_RUN_CUDA_TESTS=1``.
"""

from __future__ import annotations

import os

import pytest
import torch

from hyperflare_recipes.recipes.hy41 import reference as ref
from hyperflare_recipes.recipes.hy41.decoder import (
    KV_LORA_RANK,
    QK_NOPE_DIM,
    QK_ROPE_DIM,
    RECORD_WIDTH,
    SLIDING_WINDOW,
    SM_SCALE,
    VALUE_DIM,
    Hy41AttentionWeights,
    PreparedHy41LayerAttention,
    decode_attention_query,
    expand_values,
    selected_slot_page_table,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned GPU",
)


def _weights(heads, hidden, device, gen):
    def bf16(*shape, scale=0.02):
        return (torch.randn(shape, generator=gen) * scale).to(torch.bfloat16).to(device)

    return Hy41AttentionWeights(
        heads=heads,
        q_a_proj=bf16(1024, hidden),
        q_a_layernorm=(torch.randn(1024, generator=gen) * 0.1 + 1.0).to(device),
        q_b_proj=bf16(heads * 256, 1024),
        kv_a_proj_with_mqa=bf16(RECORD_WIDTH, hidden),
        kv_a_layernorm=(torch.randn(KV_LORA_RANK, generator=gen) * 0.1 + 1.0).to(device),
        kv_b_proj=(torch.randn(heads * (QK_NOPE_DIM + VALUE_DIM), KV_LORA_RANK, generator=gen) * 0.02).to(torch.float16).to(device),
        linear_gate=bf16(heads * VALUE_DIM, hidden),
        o_proj=bf16(hidden, heads * VALUE_DIM),
        sink=(torch.randn(heads, generator=gen) * 0.5).to(device),
    )


def _oracle_output(hidden, positions, weights, cache, pages, lengths, starts, layer, sink, rows, heads,
                   *, per_row_window=None):
    """CPU oracle: absorbed attention over ``cache`` -> expand -> gate -> o_proj -> CUDA."""
    from b12x.attention.compressed_sparse_mla import hy41

    projected = decode_attention_query(hidden, positions, weights)
    kb = weights.bf16_kv_b_proj()
    records = cache.view(-1, RECORD_WIDTH).cpu()
    if per_row_window is None:
        lat = hy41.hy41_latent_attention_reference(
            projected["q_abs"].float().cpu(), projected["q_rope"].float().cpu(),
            records[:, :KV_LORA_RANK], records[:, KV_LORA_RANK:],
            pages.to(torch.int64).cpu(), lengths.cpu(),
            weights.sink.cpu() if sink else None, sm_scale=SM_SCALE,
        )
    else:
        kv_len, window = per_row_window
        lat = torch.empty(rows, heads, KV_LORA_RANK, dtype=torch.float32)
        for r in range(rows):
            visible = kv_len - rows + r + 1
            begin = max(0, visible - window)
            idx = torch.arange(begin, visible, dtype=torch.int32).view(1, -1)
            lat[r] = hy41.hy41_latent_attention_reference(
                projected["q_abs"].float().cpu()[r:r + 1], projected["q_rope"].float().cpu()[r:r + 1],
                records[:, :KV_LORA_RANK], records[:, KV_LORA_RANK:],
                idx.to(torch.int64), torch.tensor([idx.shape[1]], dtype=torch.int32),
                weights.sink.cpu() if sink else None, sm_scale=SM_SCALE,
            )[0]
    values = expand_values(lat, kb.cpu()).to(hidden.device)
    gated = (values.float() * torch.sigmoid(projected["gate"].float())).to(torch.bfloat16)
    return gated.reshape(rows, -1).float() @ weights.o_proj.float().t()


def _run_prepared(weights, hidden, positions, cache, pages, lengths, starts, layer, sink, window, mode, device, tmp_path):
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    rows = int(hidden.shape[0])
    output_template = torch.empty(rows, weights.o_proj.shape[0], dtype=torch.bfloat16, device=device)
    with RecordedPreparationSession(device=device, checkpoint="hy41-decoder-cuda",
            workload_schema="hy41-decoder-cuda", numerical_policy="default") as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        op = PreparedHy41LayerAttention(
            weights, hidden, cache, output_template, pages, lengths, starts, layer=layer, mode=mode,
            session=session, name="hy41.layer", workspace=arena, attention_sink=sink,
            window_size=window,
        )
        session.tune(show_progress=False)
        arena.release_preparation()
        result = op(hidden, positions, cache=cache, page_table=pages, lengths=lengths, starts=starts)
        torch.cuda.synchronize()
    return result


def test_sparse_32head_selected_slots_and_sink(tmp_path):
    device = torch.device("cuda", 0)
    gen = torch.Generator().manual_seed(301)
    hidden, heads, rows, slots, topk = 64, 32, 2, 4096, 2048
    weights = _weights(heads, hidden, device, gen)
    hs = (torch.randn(rows, hidden, generator=gen) * 0.5).to(torch.bfloat16).to(device)
    positions = torch.tensor([100, 101], dtype=torch.int64, device=device)
    cache = (torch.randn(slots, RECORD_WIDTH, generator=gen) * 0.3).to(torch.float16).to(torch.bfloat16).contiguous().to(device).view(slots, 1, RECORD_WIDTH)
    sel = torch.stack([torch.randperm(slots, generator=gen)[:topk], torch.randperm(slots, generator=gen)[:topk]])
    sel[0, -3:] = -1
    pages_cpu, lengths_cpu = selected_slot_page_table(sel)
    pages, lengths = pages_cpu.to(device), lengths_cpu.to(device)
    starts = torch.arange(rows + 1, dtype=torch.int32, device=device)
    for sink in (True, False):
        expected = _oracle_output(hs, positions, weights, cache, pages, lengths, starts, 0, sink, rows, heads)
        got = _run_prepared(weights, hs, positions, cache, pages, lengths, starts, 0, sink, None, "decode", device, tmp_path)
        diff = (got.float() - expected.float()).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(got.float().reshape(-1), expected.float().reshape(-1), dim=0).item()
        print(f"prepared sparse32 sink={sink}: max_abs={diff:.6f} cos={cos:.7f} rel={(got.float()-expected.float()).norm().item()/expected.float().norm().item():.5f}")
        assert diff < 3e-2 and cos > 0.999


def test_sliding_64head_window_512_with_and_without_sink(tmp_path):
    device = torch.device("cuda", 0)
    gen = torch.Generator().manual_seed(302)
    hidden, heads, rows, kv_len = 64, 64, 4, 640
    n_pages = kv_len // 128
    weights = _weights(heads, hidden, device, gen)
    hs = (torch.randn(rows, hidden, generator=gen) * 0.5).to(torch.bfloat16).to(device)
    positions = torch.arange(kv_len - rows, kv_len, dtype=torch.int64, device=device)
    cache = (torch.randn(kv_len, RECORD_WIDTH, generator=gen) * 0.3).to(torch.float16).to(torch.bfloat16).contiguous().to(device).view(n_pages, 128, RECORD_WIDTH)
    pages = torch.arange(n_pages, dtype=torch.int32, device=device).view(1, n_pages)
    lengths = torch.tensor([kv_len], dtype=torch.int32, device=device)
    starts = torch.tensor([0, rows], dtype=torch.int32, device=device)
    for sink in (True, False):
        expected = _oracle_output(hs, positions, weights, cache, pages, lengths, starts, 2, sink,
                                  rows, heads, per_row_window=(kv_len, SLIDING_WINDOW))
        got = _run_prepared(weights, hs, positions, cache, pages, lengths, starts, 2, sink,
                            SLIDING_WINDOW, "extend", device, tmp_path)
        diff = (got.float() - expected.float()).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(got.float().reshape(-1), expected.float().reshape(-1), dim=0).item()
        print(f"prepared sliding64 sink={sink}: max_abs={diff:.6f} cos={cos:.7f} got_norm={got.float().norm().item():.4f} exp_norm={expected.float().norm().item():.4f} rel={(got.float()-expected.float()).norm().item()/expected.float().norm().item():.5f}")
        assert diff < 3e-2 and cos > 0.999


def test_prefill_1024_token_sliding_window_matches_oracle_at_900(tmp_path):
    """Full prefill over the 512-slot window: tokens=1024, query at position 900
    must attend exactly positions 389..900 via the ring-history staging slab and
    per-query page_size=1 window table (NOT the decode ring, which overwrote the
    head with positions 512..1023 and scrambled every sliding layer past 512)."""
    from hyperflare_recipes.recipes.hy41.model import prefill_window_table, stage_prefill_window

    device = torch.device("cuda", 0)
    gen = torch.Generator().manual_seed(303)
    hidden, heads, tokens = 64, 64, 1024
    weights = _weights(heads, hidden, device, gen)
    hs = (torch.randn(tokens, hidden, generator=gen) * 0.5).to(torch.bfloat16).to(device)
    positions = torch.arange(tokens, dtype=torch.int64, device=device)
    records = (torch.randn(tokens, RECORD_WIDTH, generator=gen) * 0.3).to(torch.float16).to(torch.bfloat16).contiguous().to(device)

    ring = torch.zeros(1, SLIDING_WINDOW, RECORD_WIDTH, dtype=torch.bfloat16, device=device)
    slab = torch.zeros(SLIDING_WINDOW + tokens, RECORD_WIDTH, dtype=torch.bfloat16, device=device)
    stage_prefill_window(ring, slab, records, positions, torch.tensor(0, device=device),
                         torch.tensor(0, device=device))
    table_cpu, lengths_cpu = prefill_window_table(positions.cpu(), 0, tokens)
    pages = table_cpu.to(device)
    lengths = lengths_cpu.to(device)
    starts = torch.arange(tokens + 1, dtype=torch.int32, device=device)
    cache = slab.view(-1, 1, RECORD_WIDTH)

    got = _run_prepared(weights, hs, positions, cache, pages, lengths, starts, 2, True,
                        SLIDING_WINDOW, "extend", device, tmp_path)

    # Oracle: row 900 sees records[389:901] (512 tokens) in order.
    row = 900
    from b12x.attention.compressed_sparse_mla import hy41 as hy41_ref
    projected = decode_attention_query(hs, positions, weights)
    kb = weights.bf16_kv_b_proj()
    rec_cpu = records.cpu()
    idx = torch.arange(row - SLIDING_WINDOW + 1, row + 1, dtype=torch.int32).view(1, -1).long()
    lat = hy41_ref.hy41_latent_attention_reference(
        projected["q_abs"].float().cpu()[row:row + 1], projected["q_rope"].float().cpu()[row:row + 1],
        rec_cpu[:, :KV_LORA_RANK], rec_cpu[:, KV_LORA_RANK:],
        idx, torch.tensor([SLIDING_WINDOW], dtype=torch.int32),
        weights.sink.cpu(), sm_scale=SM_SCALE,
    )
    values = expand_values(lat, kb.cpu()).to(device)
    gated = (values.float() * torch.sigmoid(projected["gate"].float()[row:row + 1])).to(torch.bfloat16)
    expected = gated.reshape(1, -1).float() @ weights.o_proj.float().t()
    got_row = got[row:row + 1].float()
    cos = torch.nn.functional.cosine_similarity(got_row.reshape(-1), expected.reshape(-1), dim=0).item()
    diff = (got_row - expected).abs().max().item()
    print(f"prepared prefill1024 sliding row={row}: max_abs={diff:.6f} cos={cos:.7f}")
    assert cos > 0.999 and diff < 3e-2


def test_cross_chunk_prefill_2200_sliding_window_matches_oracle(tmp_path):
    """Chunked prefill across the 2048-token chunk boundary (C=8, prefill_chunk=2048).

    Chunk 1 = positions 0..2047 (full prefill2048 graph), chunk 2 = positions
    2048..2249 (terminal_prefill256 graph, padded rows). Chunk 2's metadata has
    ``starts[0] == 0`` (packed row offset) while ``positions[0] == 2048``; it must
    stage the ring's rotated history (1536..2047) and its own records
    (2048..2249) into the slab and attend query 2200 over 1689..2200 exactly.
    """
    from hyperflare_recipes.recipes.hy41.model import (
        prefill_start, prefill_window_table, stage_prefill_window, write_window_ring,
    )

    device = torch.device("cuda", 0)
    gen = torch.Generator().manual_seed(304)
    hidden, heads, total = 64, 64, 2250
    weights = _weights(heads, hidden, device, gen)
    hs = (torch.randn(total, hidden, generator=gen) * 0.5).to(torch.bfloat16).to(device)
    records = (torch.randn(total, RECORD_WIDTH, generator=gen) * 0.3).to(torch.float16).to(torch.bfloat16).contiguous().to(device)
    # Distinctive needle record ~2200 tokens in (chunk 2's own records).
    records[2200] = (torch.randn(RECORD_WIDTH, generator=gen) * 2.0 + 5.0).to(torch.float16).to(torch.bfloat16).to(device)
    ring = torch.zeros(1, SLIDING_WINDOW, RECORD_WIDTH, dtype=torch.bfloat16, device=device)

    def run_chunk(start, live, cap):
        positions = torch.full((cap,), -1, dtype=torch.int64, device=device)
        positions[:live] = torch.arange(start, start + live, device=device)
        rec = torch.zeros(cap, RECORD_WIDTH, dtype=torch.bfloat16, device=device)
        rec[:live] = records[start:start + live]
        slab = torch.zeros(SLIDING_WINDOW + cap, RECORD_WIDTH, dtype=torch.bfloat16, device=device)
        ps = prefill_start(positions)
        # Order matters: stage reads the pre-chunk ring history, then the chunk
        # updates the ring for the next chunk/decode.
        stage_prefill_window(ring, slab, rec, positions, ps, torch.tensor(0, device=device))
        if live:
            write_window_ring(ring, rec[:live], positions[:live],
                              torch.zeros(live, dtype=torch.int64, device=device))
        table, lengths = prefill_window_table(positions, ps, cap)
        hcap = torch.zeros(cap, hidden, dtype=torch.bfloat16, device=device)
        hcap[:live] = hs[start:start + live]
        # Full graph-capacity rows, exactly as the captured prefill graph passes
        # them (padded rows have positions=-1, lengths=0).
        starts = torch.arange(cap + 1, dtype=torch.int32, device=device)
        got = _run_prepared(weights, hcap, positions, slab.view(-1, 1, RECORD_WIDTH),
                            table, lengths, starts, 2, True, SLIDING_WINDOW, "extend", device, tmp_path)
        return got

    run_chunk(0, 2048, 2048)
    got2 = run_chunk(2048, 202, 256)

    from b12x.attention.compressed_sparse_mla import hy41 as hy41_ref
    row_abs = 2200  # last live token of chunk 2 (needle record)
    row = row_abs - 2048
    projected = decode_attention_query(hs[row_abs:row_abs + 1], torch.tensor([row_abs], dtype=torch.int64, device=device), weights)
    kb = weights.bf16_kv_b_proj()
    rec_cpu = records.cpu()
    idx = torch.arange(row_abs - SLIDING_WINDOW + 1, row_abs + 1, dtype=torch.int32).view(1, -1).long()
    lat = hy41_ref.hy41_latent_attention_reference(
        projected["q_abs"].float().cpu(), projected["q_rope"].float().cpu(),
        rec_cpu[:, :KV_LORA_RANK], rec_cpu[:, KV_LORA_RANK:],
        idx, torch.tensor([SLIDING_WINDOW], dtype=torch.int32),
        weights.sink.cpu(), sm_scale=SM_SCALE,
    )
    values = expand_values(lat, kb.cpu()).to(device)
    gated = (values.float() * torch.sigmoid(projected["gate"].float())).to(torch.bfloat16)
    expected = gated.reshape(1, -1).float() @ weights.o_proj.float().t()
    got_row = got2[row:row + 1].float()
    cos = torch.nn.functional.cosine_similarity(got_row.reshape(-1), expected.reshape(-1), dim=0).item()
    diff = (got_row - expected).abs().max().item()
    print(f"prepared cross-chunk chunk2 row_abs={row_abs}: max_abs={diff:.6f} cos={cos:.7f}")
    assert cos > 0.999 and diff < 3e-2
