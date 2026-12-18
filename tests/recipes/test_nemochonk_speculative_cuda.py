# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GB300 CUDA tests for fused NemoChonk speculative round metadata and state-commit kernels."""

from __future__ import annotations

import os

import pytest
import torch
import triton

from hyperflare_recipes.recipes.nemochonk.config import PAGE_TOKENS
from hyperflare_recipes.recipes.nemochonk.speculative import (
    _HIDDEN_PACK_BLOCK,
    _INVALID_INPUT_ERROR_CODE,
    _PAGE_COPY_BLOCK,
    _nemochonk_round_begin_kernel,
    _pack_absorb_and_save_hidden_kernel,
    _prepare_absorb_meta_kernel,
    _prepare_draft_step_meta_kernel,
    _prepare_target_step_meta_kernel,
    _update_draft_rng_kernel,
)
from hyperflare_recipes.components.speculation import DRAFT_RNG_DOMAIN
from ignition.components.sampling import ERROR, RUNNING

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or os.environ.get("FLARE_RUN_CUDA_TESTS", "1") == "0",
    reason="requires CUDA GPU",
)


def _run_round_begin(
    *,
    batch: int = 4,
    width: int = 4,
    capacity: int = 8,
    blocks: int = 64,
    vocab: int = 262144,
    max_states: int = 64,
    max_pages: int = 32,
):
    device = torch.device("cuda", 0)
    row_slots = torch.tensor([0, 1, 2, 3][:batch], dtype=torch.int64, device=device)
    row_gens = torch.ones(batch, dtype=torch.int64, device=device)
    query_lengths = torch.full((batch,), width, dtype=torch.int32, device=device)
    live_rows = torch.tensor([batch], dtype=torch.int32, device=device)

    req_gen = torch.ones(capacity, dtype=torch.int64, device=device)
    req_status = torch.full((capacity,), RUNNING, dtype=torch.int32, device=device)
    req_err = torch.zeros(capacity, dtype=torch.int32, device=device)
    consumed = torch.full((capacity,), 130, dtype=torch.int64, device=device)
    pending = torch.full((capacity,), 42, dtype=torch.int64, device=device)
    req_seed = torch.arange(100, 100 + capacity, dtype=torch.int64, device=device)
    draft_offset = torch.full((capacity,), 12, dtype=torch.int64, device=device)
    draft_gen = torch.ones(capacity, dtype=torch.int64, device=device)

    page_tables = torch.full((capacity, blocks), -1, dtype=torch.int32, device=device)
    draft_tables = torch.full((capacity, blocks), -1, dtype=torch.int32, device=device)
    for s in range(capacity):
        page_tables[s, :4] = torch.tensor([s * 2, s * 2 + 1, 16, 17], dtype=torch.int32, device=device)
        draft_tables[s, :4] = torch.tensor([20, 21, 22, 23], dtype=torch.int32, device=device)

    state_rows = torch.zeros((capacity, 8), dtype=torch.int64, device=device)
    for s in range(capacity):
        state_rows[s, :width] = torch.arange(1 + s * width, 1 + (s + 1) * width, dtype=torch.int64, device=device)

    mem_cap = torch.tensor([max_states, max_pages], dtype=torch.int64, device=device)
    target_bt = torch.full((batch, blocks), -99, dtype=torch.int32, device=device)
    draft_bt = torch.full((batch, blocks), -99, dtype=torch.int32, device=device)

    out_active = torch.zeros(batch, dtype=torch.bool, device=device)
    out_before = torch.zeros(batch, dtype=torch.int64, device=device)
    out_pending = torch.zeros(batch, dtype=torch.int64, device=device)
    out_base_off = torch.zeros(batch, dtype=torch.int64, device=device)
    out_seed = torch.zeros(batch, dtype=torch.int64, device=device)
    out_gather = torch.zeros(batch, dtype=torch.int64, device=device)

    return dict(
        row_slots=row_slots,
        row_gens=row_gens,
        query_lengths=query_lengths,
        live_rows=live_rows,
        req_gen=req_gen,
        req_status=req_status,
        req_err=req_err,
        consumed=consumed,
        pending=pending,
        req_seed=req_seed,
        draft_offset=draft_offset,
        draft_gen=draft_gen,
        page_tables=page_tables,
        draft_tables=draft_tables,
        state_rows=state_rows,
        mem_cap=mem_cap,
        target_bt=target_bt,
        draft_bt=draft_bt,
        out_active=out_active,
        out_before=out_before,
        out_pending=out_pending,
        out_base_off=out_base_off,
        out_seed=out_seed,
        out_gather=out_gather,
        capacity=capacity,
        batch=batch,
        width=width,
        blocks=blocks,
        vocab=vocab,
    )


def _launch_begin(d: dict) -> None:
    _nemochonk_round_begin_kernel[(d["batch"],)](
        d["row_slots"],
        d["row_gens"],
        d["query_lengths"],
        d["live_rows"],
        d["req_gen"],
        d["req_status"],
        d["req_err"],
        d["consumed"],
        d["pending"],
        d["req_seed"],
        d["draft_offset"],
        d["draft_gen"],
        d["page_tables"],
        d["draft_tables"],
        d["state_rows"],
        d["mem_cap"],
        d["target_bt"],
        d["draft_bt"],
        d["out_active"],
        d["out_before"],
        d["out_pending"],
        d["out_base_off"],
        d["out_seed"],
        d["out_gather"],
        CAPACITY=d["capacity"],
        BATCH=d["batch"],
        WIDTH=d["width"],
        BLOCKS=d["blocks"],
        PAGE_TOKENS_C=PAGE_TOKENS,
        VOCAB=d["vocab"],
        RUNNING_CODE=RUNNING,
        ERROR_CODE=ERROR,
        INVALID_ERR=_INVALID_INPUT_ERROR_CODE,
        RNG_DOMAIN=DRAFT_RNG_DOMAIN,
        BLOCK_P=_PAGE_COPY_BLOCK,
        num_warps=4,
    )
    torch.cuda.synchronize()


def test_round_begin_valid_prefix_copy_and_inactive_isolation() -> None:
    """Valid rows copy only required page prefixes; inactive rows beyond live_rows mutate nothing."""
    d = _run_round_begin(batch=4, width=4)
    d["live_rows"][0] = 2  # rows 2 and 3 inactive
    d["consumed"][0] = 130  # end = 134 -> 3 KV pages, draft_end = 133 -> 3 draft pages
    d["draft_gen"][1] = 0  # generation mismatch resets base_offset to 0
    _launch_begin(d)

    assert d["out_active"].tolist() == [True, True, False, False]
    assert d["out_base_off"][:2].tolist() == [12, 0]
    assert d["out_seed"][0].item() == (100 ^ DRAFT_RNG_DOMAIN)
    assert d["out_gather"].tolist() == [1, 5, 0, 0]
    # Required prefix [0:3] copied; untouched tail remains -99
    assert d["target_bt"][0, :3].tolist() == [0, 1, 16]
    assert d["target_bt"][0, 3].item() == -99
    assert d["draft_bt"][0, :3].tolist() == [20, 21, 22]
    assert d["draft_bt"][0, 3].item() == -99
    assert d["req_status"].tolist() == [RUNNING] * d["capacity"]


def test_round_begin_rejects_duplicate_slot_duplicate_state_and_bad_page() -> None:
    """Duplicate slots, duplicate verification state rows, and out-of-range pages mark ERROR without affecting valid rows."""
    # Case 1: duplicate slot on rows 0 and 1, bad draft page on row 2, valid row 3
    d = _run_round_begin(batch=4, width=4)
    d["row_slots"][1] = 0  # duplicate slot 0
    d["draft_tables"][2, 2] = 999  # out-of-range draft page for end-1=133 -> page 2
    _launch_begin(d)

    assert d["out_active"].tolist() == [False, False, False, True]
    assert d["req_status"][0].item() == ERROR
    assert d["req_err"][0].item() == _INVALID_INPUT_ERROR_CODE
    assert d["req_status"][2].item() == ERROR
    assert d["req_status"][3].item() == RUNNING

    # Case 2: duplicate state row between row 0 step 2 and row 1 step 1
    d2 = _run_round_begin(batch=4, width=4)
    d2["state_rows"][1, 1] = d2["state_rows"][0, 2]
    _launch_begin(d2)
    assert d2["out_active"].tolist() == [False, False, True, True]
    assert d2["req_status"][0].item() == ERROR
    assert d2["req_status"][1].item() == ERROR
    assert d2["req_status"][2].item() == RUNNING
    assert d2["req_status"][3].item() == RUNNING


def test_draft_target_absorb_meta_and_hidden_pack_kernels() -> None:
    """Fused draft, RNG-update, target, absorb-meta, and hidden-pack kernels produce exact indices and state updates."""
    device = torch.device("cuda", 0)
    batch, width, blocks, dim, cap = 2, 4, 8, 64, 4

    active = torch.tensor([True, False], dtype=torch.bool, device=device)
    limits = torch.tensor([4, 4], dtype=torch.int32, device=device)
    before = torch.tensor([65, 10], dtype=torch.int64, device=device)  # page 1, offset 1
    pending = torch.tensor([111, 222], dtype=torch.int64, device=device)
    drafts = torch.tensor([[112, 113, 114], [0, 0, 0]], dtype=torch.int64, device=device)
    row_slots = torch.tensor([2, 3], dtype=torch.int64, device=device)
    base_offset = torch.tensor([8, 4], dtype=torch.int64, device=device)
    req_gen = torch.tensor([1, 1, 7, 9], dtype=torch.int64, device=device)
    draft_offset = torch.zeros(cap, dtype=torch.int64, device=device)
    draft_gen = torch.zeros(cap, dtype=torch.int64, device=device)

    target_bt = torch.full((batch, blocks), -1, dtype=torch.int32, device=device)
    draft_bt = torch.full((batch, blocks), -1, dtype=torch.int32, device=device)
    target_bt[0, 0] = 3
    target_bt[0, 1] = 5
    draft_bt[0, 0] = 6
    draft_bt[0, 1] = 7

    # Draft step 0 (before-1 = 64 -> draft page 1 = phys 7, slot = 7*64 + 0 = 448)
    d_pos = torch.zeros(batch, dtype=torch.int32, device=device)
    d_req = torch.zeros(batch, dtype=torch.int32, device=device)
    d_pad = torch.zeros(batch, dtype=torch.bool, device=device)
    d_seq = torch.zeros(batch, dtype=torch.int32, device=device)
    d_slot = torch.zeros(batch, dtype=torch.int32, device=device)
    d_tok = torch.zeros(batch, dtype=torch.int64, device=device)
    _prepare_draft_step_meta_kernel[(1,)](
        active, limits, before, pending, drafts, draft_bt,
        d_pos, d_req, d_pad, d_seq, d_slot, d_tok,
        STEP_IDX=0, WIDTH_MINUS_1=width - 1, BATCH=batch, BLOCKS=blocks, PAGE_TOKENS_C=PAGE_TOKENS, BLOCK_B=16,
    )
    # RNG update
    _update_draft_rng_kernel[(batch,)](
        active, row_slots, base_offset, req_gen, draft_offset, draft_gen,
        DELTA=12, CAPACITY=cap, BATCH=batch,
    )
    torch.cuda.synchronize()
    assert d_pos.tolist() == [64, -1]
    assert d_req.tolist() == [0, -1]
    assert d_pad.tolist() == [False, True]
    assert d_seq.tolist() == [65, 0]
    assert d_slot.tolist() == [7 * PAGE_TOKENS, -1]
    assert d_tok.tolist() == [111, 0]
    assert draft_offset[2].item() == 20 and draft_gen[2].item() == 7
    assert draft_offset[3].item() == 0 and draft_gen[3].item() == 0

    # Target step meta
    state_rows = torch.zeros((cap, 8), dtype=torch.int64, device=device)
    state_rows[2, :4] = torch.tensor([10, 11, 12, 13], dtype=torch.int64, device=device)
    cands = torch.zeros((batch, width), dtype=torch.int64, device=device)
    t_pos = torch.zeros(batch * width, dtype=torch.int32, device=device)
    t_req = torch.zeros(batch * width, dtype=torch.int32, device=device)
    t_pad = torch.zeros(batch * width, dtype=torch.bool, device=device)
    t_seq = torch.zeros(batch, dtype=torch.int32, device=device)
    t_slot = torch.zeros(batch * width, dtype=torch.int32, device=device)
    t_ginit = torch.zeros(batch, dtype=torch.int32, device=device)
    t_gstep = torch.zeros((batch, width), dtype=torch.int32, device=device)
    t_tok = torch.zeros(batch * width, dtype=torch.int64, device=device)
    _prepare_target_step_meta_kernel[(batch,)](
        active, row_slots, limits, before, pending, drafts, state_rows, target_bt,
        cands, t_pos, t_req, t_pad, t_seq, t_slot, t_ginit, t_gstep, t_tok,
        CAPACITY=cap, BATCH=batch, WIDTH=width, BLOCKS=blocks, PAGE_TOKENS_C=PAGE_TOKENS, HAS_STEPS=True,
    )
    torch.cuda.synchronize()
    assert cands[0].tolist() == [111, 112, 113, 114]
    assert t_pos[:4].tolist() == [65, 66, 67, 68]
    assert t_slot[:4].tolist() == [5 * PAGE_TOKENS + 1, 5 * PAGE_TOKENS + 2, 5 * PAGE_TOKENS + 3, 5 * PAGE_TOKENS + 4]
    assert t_ginit.tolist() == [10, -1]
    assert t_gstep[0].tolist() == [10, 11, 12, 13]
    assert t_gstep[1].tolist() == [-1, -1, -1, -1]

    # Absorb meta + hidden pack (row 0 accepts 3 tokens, row 1 accepts 0)
    counts = torch.tensor([3, 0], dtype=torch.int32, device=device)
    a_pos = torch.zeros(batch * width, dtype=torch.int32, device=device)
    a_req = torch.zeros(batch * width, dtype=torch.int32, device=device)
    a_pad = torch.zeros(batch * width, dtype=torch.bool, device=device)
    a_seq = torch.zeros(batch, dtype=torch.int32, device=device)
    a_slot = torch.zeros(batch * width, dtype=torch.int32, device=device)
    _prepare_absorb_meta_kernel[(batch,)](
        active, before, counts, draft_bt, a_pos, a_req, a_pad, a_seq, a_slot,
        BATCH=batch, WIDTH=width, BLOCKS=blocks, PAGE_TOKENS_C=PAGE_TOKENS,
    )
    prev = torch.randn((batch, dim), dtype=torch.bfloat16, device=device)
    hidden = torch.randn((batch * width, dim), dtype=torch.bfloat16, device=device)
    pool_lh = torch.zeros((16, dim + 16), dtype=torch.bfloat16, device=device)[:, :dim]  # non-contiguous row stride
    abs_h = torch.full((batch * width, dim), 7.0, dtype=torch.bfloat16, device=device)
    _pack_absorb_and_save_hidden_kernel[(batch, triton.cdiv(dim, _HIDDEN_PACK_BLOCK))](
        active, row_slots, counts, state_rows, prev, hidden, pool_lh, abs_h, pool_lh.stride(0),
        CAPACITY=cap, BATCH=batch, WIDTH=width, DIM=dim, BLOCK_D=_HIDDEN_PACK_BLOCK,
    )
    torch.cuda.synchronize()
    assert a_pos[:4].tolist() == [64, 65, 66, -1]
    assert a_pad[:4].tolist() == [False, False, False, True]
    assert a_seq.tolist() == [67, 0]
    assert torch.equal(pool_lh[10], hidden[2])  # count=3 -> hidden[0, 2] saved to live row 10
    assert torch.equal(abs_h[0], prev[0])
    assert torch.equal(abs_h[1], hidden[0])
    assert torch.equal(abs_h[2], hidden[1])
    assert abs_h[3].abs().max().item() == 0.0
    assert abs_h[4:].abs().max().item() == 0.0


def test_run_linear_into_rejects_non_contiguous_output() -> None:
    """Guard against column-sliced non-contiguous GEMM outputs (e.g. MTP cache_only _wkv_buf)."""
    from hyperflare_recipes.recipes.nemochonk.linear_dispatch import run_linear_into
    from hyperflare_recipes.recipes.nemochonk.weights import LinearWeight

    device = torch.device("cuda", 0)
    x = torch.randn((32, 128), dtype=torch.bfloat16, device=device)
    lw = LinearWeight(weight=torch.randn((256, 128), dtype=torch.bfloat16, device=device))
    strided_out = torch.empty((32, 1024), dtype=torch.bfloat16, device=device)[:, :256]
    assert not strided_out.is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        run_linear_into(x, lw, strided_out)

    # Reshaped prefix view of the larger buffer is contiguous and succeeds.
    contig_out = torch.empty((32, 1024), dtype=torch.bfloat16, device=device).reshape(-1)[: 32 * 256].view(32, 256)
    assert contig_out.is_contiguous()
    run_linear_into(x, lw, contig_out)
    torch.cuda.synchronize()
    assert torch.allclose(contig_out, x @ lw.weight.T, atol=1e-1, rtol=1e-2)
