# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 single-GPU and multi-GPU TP CUDA parity tests for GlobalKVTap, GlobalKVIndexState, and tree KV commit."""

from __future__ import annotations

from contextlib import ExitStack
from datetime import timedelta
import math
import os
import random
import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from ignition.preparation.collectives import CollectivePreparation
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession
from hyperflare_recipes.components.collectives import (
    create_result_broadcast_runtime,
    create_sm_all_gather_runtime,
    enter_runtime_capture,
)
from hyperflare_recipes.components.global_kv_index import (
    GlobalKVIndexState,
    PreparedGlobalKVIndexBroadcast,
)
from hyperflare_recipes.components.global_kv_tap import (
    _GLOBAL_KV_TAP_EXTEND_MIN_ROWS,
    PreparedGlobalKVTap,
    _draft_collapse_and_rmsnorm,
    dequantize_packed_global_kv_cpu,
)
from hyperflare_recipes.components.global_kv_tap_weights import GlobalKVTapWeights
from hyperflare_recipes.components.tree_kv_commit import (
    TreeKVStageRecord,
    commit_tree_global_kv_batched,
    commit_tree_global_kv_layer,
)

pytestmark = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)


def test_global_kv_tap_cuda_index_commit_and_dequant_parity():
    """CUDA GlobalKVIndexState commits (including topk>1024, BF16 scores, maintenance) and fallback match CPU oracle."""
    device = torch.device("cuda:0")
    torch.manual_seed(11)
    dim, num_heads, head_dim, q_rank, o_rank = 256, 4, 64, 64, 64
    prefix = "tap"
    tensors = {
        f"{prefix}.in_norm.weight": torch.ones(dim, dtype=torch.bfloat16, device=device),
        f"{prefix}.q_down.weight": (torch.randn(q_rank, dim, device=device) * 0.05).bfloat16(),
        f"{prefix}.q_norm.weight": torch.ones(q_rank, dtype=torch.bfloat16, device=device),
        f"{prefix}.q_up.weight": (torch.randn(num_heads * head_dim, q_rank, device=device) * 0.05).bfloat16(),
        f"{prefix}.attn_sink": torch.zeros(num_heads, dtype=torch.float32, device=device),
        f"{prefix}.o_down.weight": (torch.randn(o_rank, num_heads * head_dim, device=device) * 0.05).bfloat16(),
        f"{prefix}.o_up.weight": (torch.randn(dim, o_rank, device=device) * 0.05).bfloat16(),
    }
    w = GlobalKVTapWeights.from_tensors(
        tensors, device, prefix=prefix, head_dim=head_dim, kv_source_layer=20, index_source_layer=36
    )
    freqs = torch.zeros((32,), dtype=torch.float32, device=device)
    latent_page = torch.zeros((2, 64 * 288), dtype=torch.uint8, device=device)
    tap = PreparedGlobalKVTap(w, latent_page, freqs, page_size=64, rope_dim=64)

    hidden = torch.randn((4, dim), dtype=torch.bfloat16, device=device)
    pos = torch.arange(4, dtype=torch.int64, device=device)
    kv = torch.randn((2, 8, head_dim), dtype=torch.bfloat16, device=device) * 0.2
    kv_valid = torch.ones((2, 8), dtype=torch.int8, device=device)
    out_cuda = tap.forward_with_dequantized_kv(hidden, positions=pos, kv=kv, kv_valid=kv_valid)

    w_cpu = GlobalKVTapWeights.from_tensors(
        {k: v.cpu() for k, v in tensors.items()},
        "cpu",
        prefix=prefix,
        head_dim=head_dim,
        kv_source_layer=20,
        index_source_layer=36,
    )
    tap_cpu = PreparedGlobalKVTap(w_cpu, latent_page.cpu(), freqs.cpu(), page_size=64, rope_dim=64)
    out_cpu = tap_cpu.forward_with_dequantized_kv(hidden.cpu(), positions=pos.cpu(), kv=kv.cpu(), kv_valid=kv_valid.cpu())
    torch.testing.assert_close(out_cuda.cpu(), out_cpu, rtol=2e-2, atol=2e-2)

    state = GlobalKVIndexState.allocate(slots=4, device=device, topk=8)
    sel = torch.arange(32, dtype=torch.int32, device=device).view(4, 8)
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32, device=device),
        state_rows=torch.tensor([1, 2], dtype=torch.int32, device=device),
    )
    accepted_path = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device=device)
    state.commit(sel, torch.tensor([2, 1], dtype=torch.int32, device=device), meta, accepted_path=accepted_path)
    assert state.indices[1].cpu().tolist() == list(range(8, 16))
    assert state.indices[2].cpu().tolist() == list(range(24, 32))

    # Tiled CUDA commit for topk > 1024 without clobbering active rows when OOB/inactive rows overlap.
    state_big = GlobalKVIndexState.allocate(slots=4, device=device, topk=2048)
    sel_big = (
        torch.arange(2048, dtype=torch.int32, device=device)[None, :]
        + torch.arange(4, dtype=torch.int32, device=device)[:, None] * 10000
    ).contiguous()
    meta_big = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32, device=device),
        state_rows=torch.tensor([3, 99, 3, -2], dtype=torch.int32, device=device),
    )
    state_big.commit(sel_big, torch.tensor([1, 1, 0, 1], dtype=torch.int32, device=device), meta_big)
    assert torch.equal(state_big.indices[3].cpu(), sel_big[0].cpu())
    assert (state_big.indices[0] == -1).all()

    # Non-FP32 (BF16) scores widen cleanly on CUDA via explicit float32 cast before bitcast.
    state_bf16 = GlobalKVIndexState.allocate(slots=4, device=device, topk=16, widen_width=3)
    sel_bf = torch.tensor([[19, 20, 29] + [-1] * 13], dtype=torch.int32, device=device)
    scr_bf = torch.tensor([[1.0, 5.0, 4.0] + [-10.0] * 13], dtype=torch.bfloat16, device=device)
    meta_bf = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=device),
        state_rows=torch.tensor([1], dtype=torch.int32, device=device),
        starts=torch.tensor([29], dtype=torch.int64, device=device),
    )
    state_bf16.commit(sel_bf, torch.tensor([1], dtype=torch.int32, device=device), meta_bf, scores=scr_bf)
    expected_bf = _right_widen_reference(sel_bf[0].cpu().tolist(), scr_bf[0].float().cpu().tolist(), 30, 3, k=16)
    assert state_bf16.indices[1].cpu().tolist() == expected_bf

    # Strided from_buffer + memory_capacity + TP>1 unbroadcast invalidation + apply_maintenance under CUDA graph.
    backing = torch.full((8, 64), -99, dtype=torch.int32, device=device)
    view = backing[:, 8:24]  # [8, 16] strided view
    mem_cap = torch.tensor([4, 0], dtype=torch.int64, device=device)
    st_buf = GlobalKVIndexState.from_buffer(view, widen_width=1, world_size=4, memory_capacity=mem_cap, allow_zero=False)
    st_buf.reset()
    assert (view[:4] == -1).all() and (view[4:] == -99).all()
    view[0].fill_(777)
    view[1].copy_(torch.arange(16, dtype=torch.int32, device=device))
    view[2].copy_(torch.arange(100, 116, dtype=torch.int32, device=device))
    meta_inv = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
        state_rows=torch.tensor([1, 2], dtype=torch.int32, device=device),
    )
    st_buf.commit(
        torch.zeros((2, 16), dtype=torch.int32, device=device),
        torch.tensor([1, 0], dtype=torch.int32, device=device),
        meta_inv,
        broadcast_indices_fn=None,
    )
    assert (view[1] == -1).all()  # active row invalidated under world_size > 1 without broadcast
    assert view[2].cpu().tolist() == list(range(100, 116))  # inactive row preserved
    assert (view[0] == 777).all()  # allow_zero=False preserves null row 0

    view[3].zero_()
    cmds = SimpleNamespace(
        source_slots=torch.tensor([2, -1], dtype=torch.int32, device=device),
        destination_slots=torch.tensor([1, 3], dtype=torch.int32, device=device),
        operation=torch.tensor([0, 1], dtype=torch.int32, device=device),
        errors=torch.tensor([0, 0], dtype=torch.int32, device=device),
        num_ops=torch.tensor([2], dtype=torch.int32, device=device),
    )
    st_buf.apply_maintenance(cmds, init_only=True)
    assert (view[3] == -1).all()
    assert (view[1] == -1).all()  # copy skipped under init_only=True
    g_maint = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_maint):
        st_buf.apply_maintenance(cmds, init_only=False)
    view[3].zero_()
    g_maint.replay()
    torch.cuda.synchronize()
    assert (view[3] == -1).all()
    assert view[1].cpu().tolist() == list(range(100, 116))
    g_maint.reset()


def test_batched6_tree_global_kv_commit_matches_serial_per_layer_commit():
    """Batched 6-layer tree global-KV commit matches 6 serial commits and clamps invalid paths/widths."""
    device = torch.device("cuda:0")
    torch.manual_seed(23)
    batch, width, slots, pages = 2, 4, 4, 8

    def _make_layer(ratio: int, pending_width: int = 512):
        rec_per_page = 128 // ratio
        lat = torch.randint(0, 255, (pages, rec_per_page * 288), dtype=torch.uint8, device=device)
        idx = torch.randint(0, 255, (pages, rec_per_page * 68), dtype=torch.uint8, device=device)
        stage_phys = (pages - 1) * rec_per_page + torch.arange(batch * width, dtype=torch.int32, device=device)
        vals = torch.randn((batch * width, pending_width), dtype=torch.float32, device=device)
        gates = torch.randn((batch * width, pending_width), dtype=torch.float32, device=device) if ratio == 2 else None
        pv = torch.zeros((slots, pending_width), dtype=torch.float32, device=device)
        pg = torch.zeros((slots, pending_width), dtype=torch.float32, device=device)
        pp = torch.full((slots,), -1, dtype=torch.int64, device=device)
        comp = SimpleNamespace(_resolve_pending_views=lambda pv=pv, pg=pg, pp=pp: (pv, pg, pp))
        gkv = SimpleNamespace(ratio=ratio, writer=SimpleNamespace(cache=lat), compressor=comp)
        rec = TreeKVStageRecord(values=vals, gates=gates, stage_physical_slots=stage_phys)
        indexer = SimpleNamespace(cache=idx)
        return gkv, rec, indexer, (pv, pg, pp)

    r2_batched = [_make_layer(2) for _ in range(3)]
    r1_batched = [_make_layer(1) for _ in range(3)]
    r2_before = [(g.writer.cache.clone(), i.cache.clone(), tuple(t.clone() for t in p)) for g, _, i, p in r2_batched]
    r1_before = [(g.writer.cache.clone(), i.cache.clone()) for g, _, i, _ in r1_batched]
    r2_serial = []
    for gkv, rec, ind, (pv, pg, pp) in r2_batched:
        lat_c, idx_c = gkv.writer.cache.clone(), ind.cache.clone()
        pv_c, pg_c, pp_c = pv.clone(), pg.clone(), pp.clone()
        comp_c = SimpleNamespace(_resolve_pending_views=lambda pv=pv_c, pg=pg_c, pp=pp_c: (pv, pg, pp))
        r2_serial.append(
            (SimpleNamespace(ratio=2, writer=SimpleNamespace(cache=lat_c), compressor=comp_c), rec, SimpleNamespace(cache=idx_c), (pv_c, pg_c, pp_c))
        )
    r1_serial = []
    for gkv, rec, ind, (pv, pg, pp) in r1_batched:
        lat_c, idx_c = gkv.writer.cache.clone(), ind.cache.clone()
        r1_serial.append((SimpleNamespace(ratio=1, writer=SimpleNamespace(cache=lat_c), compressor=None), rec, SimpleNamespace(cache=idx_c), (pv, pg, pp)))

    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, width, 2 * width], dtype=torch.int32, device=device),
        starts=torch.tensor([4, 7], dtype=torch.int64, device=device),
        state_rows=torch.tensor([1, 2], dtype=torch.int32, device=device),
        page_table=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device),
    )
    counts = torch.tensor([3, 2], dtype=torch.int32, device=device)
    path = torch.tensor([[0, 2, 3, -1], [0, 1, -1, -1]], dtype=torch.int32, device=device)

    launched = commit_tree_global_kv_batched(
        [(g, r, i) for g, r, i, _ in r2_batched],
        [(g, r, i) for g, r, i, _ in r1_batched],
        counts,
        meta,
        path,
    )
    assert launched is True

    for g, r, i, pviews in r2_serial:
        commit_tree_global_kv_layer(
            g.writer.cache,
            r.stage_physical_slots,
            counts,
            meta,
            path,
            ratio=2,
            indexer_cache=i.cache,
            values=r.values,
            gates=r.gates,
            pending_views=pviews,
        )
    for g, r, i, _ in r1_serial:
        commit_tree_global_kv_layer(
            g.writer.cache,
            r.stage_physical_slots,
            counts,
            meta,
            path,
            ratio=1,
            indexer_cache=i.cache,
        )

    for (gb, _, ib, pvb), (gs, _, is_, pvs), (lat0, idx0, pv0) in zip(
        r2_batched, r2_serial, r2_before, strict=True
    ):
        assert not torch.equal(gb.writer.cache, lat0)
        assert not torch.equal(ib.cache, idx0)
        assert torch.equal(gb.writer.cache, gs.writer.cache)
        assert torch.equal(ib.cache, is_.cache)
        for tb, ts, t0 in zip(pvb, pvs, pv0, strict=True):
            assert not torch.equal(tb, t0)
            assert torch.equal(tb, ts)
    for (gb, _, ib, _), (gs, _, is_, _), (lat0, idx0) in zip(
        r1_batched, r1_serial, r1_before, strict=True
    ):
        assert not torch.equal(gb.writer.cache, lat0)
        assert not torch.equal(ib.cache, idx0)
        assert torch.equal(gb.writer.cache, gs.writer.cache)
        assert torch.equal(ib.cache, is_.cache)

    # Parameterized pending_width=256 + sentinel/OOB path clamping (count > max_path & local_node = -1).
    g256, r256, i256, pviews256 = _make_layer(2, pending_width=256)
    bad_path = torch.tensor([[0, -1, 99, 1], [0, 1, -1, -1]], dtype=torch.int32, device=device)
    over_counts = torch.tensor([6, 2], dtype=torch.int32, device=device)  # > max_path=4
    commit_tree_global_kv_layer(
        g256.writer.cache,
        r256.stage_physical_slots,
        over_counts,
        meta,
        bad_path,
        ratio=2,
        indexer_cache=i256.cache,
        values=r256.values,
        gates=r256.gates,
        pending_views=pviews256,
    )
    torch.cuda.synchronize()
    # Req 0: last_step clamped to 3, last_pos = 4+3 = 7 (odd -> pending position -1).
    assert int(pviews256[2][1].item()) == -1
    # Req 1: last_step = 1, last_pos = 7+1 = 8 (even), node 1 -> src_tok = 4 + 1 = 5.
    assert int(pviews256[2][2].item()) == 8
    assert torch.equal(pviews256[0][2], r256.values[5])
    assert torch.equal(pviews256[1][2], r256.gates[5])

    # Out-of-bounds logical pages (pos // 128 >= MAX_BLOCKS and pos < 0) and out-of-bounds physical
    # pages (dst_page >= NUM_PAGES and src_page >= NUM_PAGES) must skip without mutating pages 0 or MAX_BLOCKS - 1.
    for ratio_oob in (2, 1):
        g_oob, r_oob, i_oob, pviews_oob = _make_layer(ratio_oob)
        lat_before = g_oob.writer.cache.clone()
        idx_before = i_oob.cache.clone()
        oob_meta = SimpleNamespace(
            query_start_loc=torch.tensor([0, width, 2 * width], dtype=torch.int32, device=device),
            starts=torch.tensor([256, -4], dtype=torch.int64, device=device),  # page 2 >= MAX_BLOCKS=2 and pos < 0
            state_rows=torch.tensor([1, 2], dtype=torch.int32, device=device),
            page_table=torch.tensor([[0, 1], [0, 1]], dtype=torch.int32, device=device),
        )
        commit_tree_global_kv_layer(
            g_oob.writer.cache,
            r_oob.stage_physical_slots,
            torch.tensor([3, 3], dtype=torch.int32, device=device),
            oob_meta,
            torch.tensor([[0, 1, 2, -1], [0, 1, 2, -1]], dtype=torch.int32, device=device),
            ratio=ratio_oob,
            indexer_cache=i_oob.cache,
            values=r_oob.values if ratio_oob == 2 else None,
            gates=r_oob.gates if ratio_oob == 2 else None,
            pending_views=pviews_oob if ratio_oob == 2 else None,
        )
        torch.cuda.synchronize()
        assert torch.equal(g_oob.writer.cache, lat_before)
        assert torch.equal(i_oob.cache, idx_before)
        if ratio_oob == 2:
            assert int(pviews_oob[2][2].item()) == -1

        # Out-of-bounds physical dst_page and src_page (>= NUM_PAGES) skip cleanly without OOB memory access.
        bad_phys_meta = SimpleNamespace(
            query_start_loc=torch.tensor([0, width, 2 * width], dtype=torch.int32, device=device),
            starts=torch.tensor([1, 1], dtype=torch.int64, device=device),
            state_rows=torch.tensor([1, 2], dtype=torch.int32, device=device),
            page_table=torch.tensor([[pages + 5, 1], [0, 1]], dtype=torch.int32, device=device),
        )
        rec_per_page = 128 // ratio_oob
        bad_stage = r_oob.stage_physical_slots.clone()
        bad_stage[width:] = (pages + 3) * rec_per_page  # req 1 has src_page >= NUM_PAGES
        commit_tree_global_kv_layer(
            g_oob.writer.cache,
            bad_stage,
            torch.tensor([2, 2], dtype=torch.int32, device=device),
            bad_phys_meta,
            torch.tensor([[0, 1, -1, -1], [0, 1, -1, -1]], dtype=torch.int32, device=device),
            ratio=ratio_oob,
            indexer_cache=i_oob.cache,
        )
        torch.cuda.synchronize()
        assert torch.equal(g_oob.writer.cache, lat_before)
        assert torch.equal(i_oob.cache, idx_before)

    r2_oob = [_make_layer(2) for _ in range(3)]
    r1_oob = [_make_layer(1) for _ in range(3)]
    r2_oob_before = [(g.writer.cache.clone(), i.cache.clone()) for g, _, i, _ in r2_oob]
    r1_oob_before = [(g.writer.cache.clone(), i.cache.clone()) for g, _, i, _ in r1_oob]
    oob_meta_b6 = SimpleNamespace(
        query_start_loc=torch.tensor([0, width, 2 * width], dtype=torch.int32, device=device),
        starts=torch.tensor([256, -4], dtype=torch.int64, device=device),
        state_rows=torch.tensor([1, 2], dtype=torch.int32, device=device),
        page_table=torch.tensor([[0, 1], [0, 1]], dtype=torch.int32, device=device),
    )
    assert (
        commit_tree_global_kv_batched(
            [(g, r, i) for g, r, i, _ in r2_oob],
            [(g, r, i) for g, r, i, _ in r1_oob],
            torch.tensor([3, 3], dtype=torch.int32, device=device),
            oob_meta_b6,
            torch.tensor([[0, 1, 2, -1], [0, 1, 2, -1]], dtype=torch.int32, device=device),
        )
        is True
    )
    torch.cuda.synchronize()
    for (g, _, i, _), (lat0, idx0) in zip(r2_oob + r1_oob, r2_oob_before + r1_oob_before, strict=True):
        assert torch.equal(g.writer.cache, lat0)
        assert torch.equal(i.cache, idx0)

    # Non-unit inner stride rejected cleanly without launching kernel.
    bad_vals = r256.values.T.contiguous().T  # stride(1) != 1
    with pytest.raises(ValueError, match="unit inner stride"):
        commit_tree_global_kv_layer(
            g256.writer.cache,
            r256.stage_physical_slots,
            counts,
            meta,
            path,
            ratio=2,
            indexer_cache=i256.cache,
            values=bad_vals,
            gates=r256.gates,
            pending_views=pviews256,
        )


def _right_widen_reference(
    raw_indices: list[int],
    raw_scores: list[float],
    lim: int,
    width: int,
    *,
    k: int = 512,
    short_ctx_bypass: bool = False,
) -> list[int]:
    """Exact Python reference for score-ranked deduplicated right-widening."""
    if width <= 1 or lim <= k or short_ctx_bypass:
        return list(raw_indices[:k]) + [-1] * max(0, k - len(raw_indices))
    best_by_pos: dict[int, float] = {}
    for p_val, s_val in zip(raw_indices[:k], raw_scores[:k]):
        p_int = int(p_val)
        s_flt = float(s_val)
        if 0 <= p_int < lim and not math.isnan(s_flt) and s_flt > float("-inf"):
            s_norm = 0.0 if s_flt == 0.0 else s_flt
            prev = best_by_pos.get(p_int)
            if prev is None or s_norm > prev:
                best_by_pos[p_int] = s_norm
    ordered_peaks = sorted(best_by_pos.items(), key=lambda item: (-item[1], item[0]))
    seen: set[int] = set()
    out: list[int] = []
    for p_int, _ in ordered_peaks:
        for off in range(width):
            nxt = p_int + off
            if nxt >= lim:
                break
            if nxt not in seen:
                seen.add(nxt)
                out.append(nxt)
                if len(out) >= k:
                    return out
    if len(out) < k:
        out.extend([-1] * (k - len(out)))
    return out


class _RecordingOverrideBroadcast:
    """Test double that records the pre-broadcast widened tensor and returns an override."""

    def __init__(self, override: torch.Tensor) -> None:
        self.override = override
        self.last_input: torch.Tensor | None = None

    def __call__(self, term_sel: torch.Tensor) -> torch.Tensor:
        self.last_input = term_sel.clone()
        return self.override


def test_global_kv_index_gather_widen_cuda_parity_adversarial_and_graph():
    """CUDA flare::global_kv_index_gather_widen matches Python reference bit-exactly across 1,000+ rows."""
    device = torch.device("cuda:0")
    topk = 512
    rng = random.Random(20261220)

    def _run_case(
        *,
        batch: int,
        width: int,
        widen_width: int,
        rows_sel: list[list[int]],
        rows_scr: list[list[float]],
        starts_list: list[int],
        counts_list: list[int],
        accepted_path_list: list[list[int]] | None = None,
        broadcast_override: torch.Tensor | None = None,
        tag: str = "",
    ) -> None:
        total_rows = batch * width
        sel = torch.full((total_rows, topk), -1, dtype=torch.int32, device=device)
        scr = torch.full((total_rows, topk), -1.0e9, dtype=torch.float32, device=device)
        qsl = torch.arange(0, total_rows + 1, width, dtype=torch.int32, device=device)
        starts = torch.tensor(starts_list, dtype=torch.int64, device=device)
        counts = torch.tensor(counts_list, dtype=torch.int32, device=device)
        srows = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
        meta = SimpleNamespace(query_start_loc=qsl, state_rows=srows, starts=starts)
        has_path = accepted_path_list is not None
        acc_path = (
            torch.tensor(accepted_path_list, dtype=torch.int32, device=device)
            if has_path
            else None
        )
        for b in range(batch):
            cnt = counts_list[b]
            if cnt > 0:
                node_idx = accepted_path_list[b][cnt - 1] if has_path else (cnt - 1)
                row_idx = b * width + node_idx
                sel[row_idx] = torch.tensor(rows_sel[b], dtype=torch.int32, device=device)
                scr[row_idx] = torch.tensor(rows_scr[b], dtype=torch.float32, device=device)

        state = GlobalKVIndexState.allocate(slots=batch + 4, device=device, topk=topk, widen_width=widen_width)
        state.indices.fill_(-777)
        bcast = _RecordingOverrideBroadcast(broadcast_override) if broadcast_override is not None else None
        state.commit(sel, counts, meta, scores=scr, accepted_path=acc_path, broadcast_indices_fn=bcast)

        for b in range(batch):
            cnt = counts_list[b]
            got = state.indices[b + 1].cpu().tolist()
            if cnt <= 0:
                assert got == [-777] * topk, f"{tag} b={b}: inactive request mutated state row"
                continue
            lim = starts_list[b] + cnt
            short_bypass = (starts_list[b] <= topk or lim <= topk) if has_path else (lim <= topk)
            expected = _right_widen_reference(
                rows_sel[b], rows_scr[b], lim, widen_width, k=topk, short_ctx_bypass=short_bypass
            )
            if bcast is not None:
                assert bcast.last_input is not None
                assert bcast.last_input[b].cpu().tolist() == expected
                assert got == broadcast_override[b].cpu().tolist()
            else:
                assert got == expected, f"{tag} b={b} lim={lim} w={widen_width}"

    cases_checked = 0
    for lim in (1, 17, 511, 512, 513, 600, 2048, 32768):
        for widen_width in (1, 3, 4, 8, 16):
            adversarial_rows = [
                ([i if i < lim else -1 for i in range(topk)], [float(topk - i) for i in range(topk)]),
                ([rng.randrange(0, lim) for _ in range(topk)], [1.25] * topk),
                (
                    [max(0, lim - 1 - (i % min(lim, 24))) for i in range(topk)],
                    [-0.0 if (i % 2 == 0) else 0.0 for i in range(topk)],
                ),
                (
                    [
                        -1
                        if (i % 7 == 0)
                        else (lim + 5 if (i % 19 == 0) else ((i * 3) % max(1, min(lim, 90))))
                        for i in range(topk)
                    ],
                    [
                        float("nan")
                        if (i % 13 == 0)
                        else (float("-inf") if (i % 17 == 0) else float((i * 37) % 11 - 5))
                        for i in range(topk)
                    ],
                ),
            ]
            for start_v, cnt_v in ((0, lim), (max(0, lim - 1), 1)):
                if cnt_v <= 0 or (start_v == 0 and cnt_v > 64):
                    continue
                _run_case(
                    batch=4,
                    width=max(1, cnt_v),
                    widen_width=widen_width,
                    rows_sel=[r[0] for r in adversarial_rows],
                    rows_scr=[r[1] for r in adversarial_rows],
                    starts_list=[start_v] * 4,
                    counts_list=[cnt_v] * 4,
                    tag=f"adv_lim{lim}_w{widen_width}_s{start_v}",
                )
                cases_checked += 4

    for cnt_v in (512, 513, 1024):
        _run_case(
            batch=1,
            width=cnt_v,
            widen_width=8,
            rows_sel=[[((i * 11) % cnt_v) for i in range(topk)]],
            rows_scr=[[float((i * 29) % 97) * 0.1 for i in range(topk)]],
            starts_list=[0],
            counts_list=[cnt_v],
            tag=f"prefill_s0_c{cnt_v}",
        )
        cases_checked += 1

    # Tree-verify path bypass at start=512 vs widen at start=513 and inactive request cnt=0.
    _run_case(
        batch=4,
        width=8,
        widen_width=8,
        rows_sel=[
            [((i * 13) % 512) for i in range(topk)],
            [((i * 17) % 513) for i in range(topk)],
            [0] * topk,
            [((i * 23) % 2048) for i in range(topk)],
        ],
        rows_scr=[[float(rng.randint(-20, 20)) * 0.25 for _ in range(topk)] for _ in range(4)],
        starts_list=[512, 513, 2000, 2040],
        counts_list=[4, 5, 0, 8],
        accepted_path_list=[
            [0, 3, 5, 7, 0, 0, 0, 0],
            [0, 2, 6, 4, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 4, 7, 2, 5, 6, 3],
        ],
        tag="tree_verify_has_path",
    )
    cases_checked += 4

    # Rank-0 widen-before-broadcast path for B=8.
    override_b8 = (
        torch.arange(topk, dtype=torch.int32, device=device)[None, :]
        + torch.arange(8, dtype=torch.int32, device=device)[:, None] * 1000
    ).contiguous()
    _run_case(
        batch=8,
        width=8,
        widen_width=8,
        rows_sel=[[rng.randrange(0, 4096) for _ in range(topk)] for _ in range(8)],
        rows_scr=[[rng.uniform(-5.0, 5.0) for _ in range(topk)] for _ in range(8)],
        starts_list=[4096] * 8,
        counts_list=[1, 2, 3, 4, 5, 6, 7, 8],
        broadcast_override=override_b8,
        tag="b8_broadcast",
    )
    cases_checked += 8

    lims_pool = (1, 17, 511, 512, 513, 700, 2048, 8192, 32768)
    widths_pool = (1, 3, 4, 8, 16)
    batches_pool = (1, 2, 4, 8)
    for trial in range(260):
        batch = batches_pool[trial % len(batches_pool)]
        widen_width = widths_pool[trial % len(widths_pool)]
        has_path = trial % 3 == 0
        rows_sel_t, rows_scr_t, starts_t, counts_t, paths_t = [], [], [], [], []
        for _ in range(batch):
            lim = rng.choice(lims_pool)
            cnt = 0 if rng.random() < 0.08 else rng.randint(1, min(8, lim))
            start = max(0, lim - max(1, cnt))
            mode = rng.randrange(4)
            if mode == 0:
                r_sel = [rng.randrange(0, lim) if rng.random() > 0.05 else -1 for _ in range(topk)]
                r_scr = [rng.uniform(-10.0, 10.0) for _ in range(topk)]
            elif mode == 1:
                base = rng.randrange(0, max(1, lim - 64))
                r_sel = [min(lim - 1, base + rng.randrange(0, min(lim, 128))) for _ in range(topk)]
                r_scr = [float(rng.randint(-4, 4)) for _ in range(topk)]
            elif mode == 2:
                lo = max(0, lim - 32)
                r_sel = [rng.randrange(lo, lim) for _ in range(topk)]
                r_scr = [rng.uniform(-1.0, 1.0) for _ in range(topk)]
            else:
                if lim >= topk:
                    r_sel = rng.sample(range(lim), topk)
                else:
                    r_sel = list(range(lim)) + [-1] * (topk - lim)
                    rng.shuffle(r_sel)
                r_scr = [rng.uniform(-50.0, 50.0) for _ in range(topk)]
            rows_sel_t.append(r_sel)
            rows_scr_t.append(r_scr)
            starts_t.append(start)
            counts_t.append(cnt)
            perm = list(range(8))
            rng.shuffle(perm)
            paths_t.append(perm)
        _run_case(
            batch=batch,
            width=8,
            widen_width=widen_width,
            rows_sel=rows_sel_t,
            rows_scr=rows_scr_t,
            starts_list=starts_t,
            counts_list=counts_t,
            accepted_path_list=paths_t if has_path else None,
            tag=f"rand_{trial}",
        )
        cases_checked += batch
    assert cases_checked >= 1000

    # CUDA graph capture and multi-replay with mutated inputs.
    batch, width = 8, 8
    sel_g = torch.randint(0, 4096, (batch * width, topk), dtype=torch.int32, device=device)
    scr_g = torch.randn((batch * width, topk), dtype=torch.float32, device=device)
    qsl_g = torch.arange(0, batch * width + 1, width, dtype=torch.int32, device=device)
    starts_g = torch.full((batch,), 4096, dtype=torch.int64, device=device)
    counts_g = torch.full((batch,), 4, dtype=torch.int32, device=device)
    srows_g = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
    meta_g = SimpleNamespace(query_start_loc=qsl_g, state_rows=srows_g, starts=starts_g)
    state_g = GlobalKVIndexState.allocate(slots=16, device=device, topk=topk, widen_width=8)
    state_g.commit(sel_g, counts_g, meta_g, scores=scr_g)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        state_g.commit(sel_g, counts_g, meta_g, scores=scr_g)
    torch.cuda.synchronize()
    for step in range(3):
        new_lim = 2048 + step * 1000
        sel_g.copy_(torch.randint(0, new_lim, sel_g.shape, dtype=torch.int32, device=device))
        scr_g.copy_(torch.randn(scr_g.shape, dtype=torch.float32, device=device))
        starts_g.fill_(new_lim - 5)
        counts_g.fill_(5)
        graph.replay()
        torch.cuda.synchronize()
        for b in range(batch):
            exp = _right_widen_reference(
                sel_g[b * width + 4].cpu().tolist(),
                scr_g[b * width + 4].cpu().tolist(),
                new_lim,
                8,
                k=topk,
            )
            assert state_g.indices[b + 1].cpu().tolist() == exp
    graph.reset()


def _seed_nvfp4_latent_pages(num_pages: int, page_size: int, device: torch.device, seed: int) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    pages = torch.empty((num_pages, page_size, 288), dtype=torch.uint8, device=device)
    pages[:, :, :256] = torch.randint(0, 256, (num_pages, page_size, 256), dtype=torch.uint8, device=device, generator=gen)
    scales_f = (0.05 + 0.35 * torch.rand((num_pages, page_size, 32), device=device, generator=gen)).to(torch.float8_e4m3fn)
    pages[:, :, 256:288] = scales_f.view(torch.uint8)
    return pages.reshape(num_pages, page_size * 288).contiguous()


def _fp32_tap_delta_reference(
    w: GlobalKVTapWeights,
    freqs: torch.Tensor,
    x_norm: torch.Tensor,
    *,
    positions: torch.Tensor,
    kv: torch.Tensor,
    kv_valid: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    batch, k_sel = int(kv.shape[0]), int(kv.shape[1])
    total_rows = int(x_norm.shape[0])
    m_len = total_rows // batch
    pos64 = positions.to(torch.int64)
    x_f = torch.where((pos64 >= 0).unsqueeze(-1), x_norm.float(), torch.zeros_like(x_norm.float()))
    q_low = x_f @ w.q_down.float().T
    q_low = q_low * torch.rsqrt(q_low.square().mean(-1, keepdim=True) + eps) * w.q_norm.float()
    q = (q_low @ w.q_up.float().T).view(total_rows, w.num_heads, w.head_dim)

    def _rope(t: torch.Tensor, inv: bool) -> torch.Tensor:
        out = t.clone()
        ang = pos64.clamp_min(0).float()[:, None] * freqs[None, :].float()
        cos = torch.cos(ang)[:, None, :]
        sin = torch.sin(ang)[:, None, :] * (-1.0 if inv else 1.0)
        rope = out[..., -64:]
        a, b = rope[..., 0::2], rope[..., 1::2]
        out[..., -64:] = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)
        return out

    q = _rope(q, inv=False).view(batch, m_len, w.num_heads, w.head_dim)
    kv_f = kv.float()
    scores = torch.einsum("bmhd,bkd->bmhk", q, kv_f) * (w.head_dim ** -0.5)
    live = pos64.view(batch, m_len) >= 0
    vk = kv_valid.bool()[:, None, :] & live[:, :, None]
    scores = scores.masked_fill(~vk.unsqueeze(2), -float("inf"))
    sink = w.attn_sink.float().view(1, 1, w.num_heads, 1).expand(batch, m_len, w.num_heads, 1)
    probs = torch.softmax(torch.cat((scores, sink), dim=-1), dim=-1)[..., :k_sel]
    attended = torch.einsum("bmhk,bkd->bmhd", probs, kv_f).reshape(total_rows, w.num_heads, w.head_dim)
    attended = _rope(attended, inv=True).reshape(total_rows, w.num_heads * w.head_dim)
    delta = (attended @ w.o_down.float().T) @ w.o_up.float().T
    return torch.where((pos64 >= 0).unsqueeze(-1), delta, torch.zeros_like(delta))


def _make_prod_tap_weights(device: torch.device, *, placement: str, seed: int = 2026) -> GlobalKVTapWeights:
    dim, num_heads, head_dim, q_rank, o_rank = 5120, 16, 512, 256, 256
    gen_w = torch.Generator(device=device).manual_seed(seed)
    prefix = "mtp.2.global_kv_tap"
    tensors = {
        f"{prefix}.in_norm.weight": (0.8 + 0.4 * torch.rand((dim,), dtype=torch.bfloat16, device=device, generator=gen_w)),
        f"{prefix}.q_down.weight": (torch.randn((q_rank, dim), dtype=torch.bfloat16, device=device, generator=gen_w) * (dim ** -0.5)),
        f"{prefix}.q_norm.weight": (0.8 + 0.4 * torch.rand((q_rank,), dtype=torch.bfloat16, device=device, generator=gen_w)),
        f"{prefix}.q_up.weight": (torch.randn((num_heads * head_dim, q_rank), dtype=torch.bfloat16, device=device, generator=gen_w) * (q_rank ** -0.5)),
        f"{prefix}.attn_sink": (torch.randn((num_heads,), dtype=torch.float32, device=device, generator=gen_w) * 0.5 - 1.0),
        f"{prefix}.o_down.weight": (torch.randn((o_rank, num_heads * head_dim), dtype=torch.bfloat16, device=device, generator=gen_w) * ((num_heads * head_dim) ** -0.5)),
        f"{prefix}.o_up.weight": (torch.randn((dim, o_rank), dtype=torch.bfloat16, device=device, generator=gen_w) * (o_rank ** -0.5) * 4.0),
    }
    return GlobalKVTapWeights.from_tensors(
        tensors,
        device,
        prefix=prefix,
        head_dim=head_dim,
        kv_source_layer=20,
        index_source_layer=36,
        placement=placement,
        index_widen_width=8,
    )


@torch.no_grad()
def test_global_kv_tap_pre_ffn_4lane_cuda_parity_and_graph():
    """INJECT_4LANE and forward_pre_ffn_4lane match FP32 reference across M in [1..128], overlap, and CUDA graphs."""
    assert _GLOBAL_KV_TAP_EXTEND_MIN_ROWS == 65
    device = torch.device("cuda:0")
    dim, page_size, num_pages, k_sel, eps = 5120, 128, 8, 512, 1e-6

    tap_w = _make_prod_tap_weights(device, placement="pre_mtp2_ffn", seed=2026)
    freqs = (10000.0 ** (-torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0)).contiguous()
    latent_page = _seed_nvfp4_latent_pages(num_pages, page_size, device, seed=555)

    for batch, block_size, overlap in (
        (1, 1, False),
        (1, 4, False),
        (1, 8, False),
        (1, 8, True),
        (2, 8, False),
        (4, 8, False),
        (8, 8, False),
        (8, 8, True),
        (16, 8, False),
    ):
        head_rows = batch * block_size
        arena = ScratchArena(device, overlap=overlap)
        idx_state = GlobalKVIndexState.allocate(slots=batch + 4, device=device, topk=k_sel, widen_width=8)
        gen = torch.Generator(device=device).manual_seed(1000 + head_rows + int(overlap))
        for b in range(batch):
            row_idx = torch.randperm(600, device=device, generator=gen)[:k_sel].to(torch.int32)
            row_idx[-16:] = -1
            idx_state.indices[b + 1].copy_(row_idx)
        starts = torch.full((batch,), 600, dtype=torch.int64, device=device)
        srows = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
        pt = torch.arange(num_pages, dtype=torch.int32, device=device)[None, :].expand(batch, num_pages).contiguous()
        positions = (
            torch.arange(600, 600 + block_size, dtype=torch.int64, device=device)[None, :]
            .expand(batch, block_size)
            .reshape(-1)
            .contiguous()
        )
        has_pad = block_size >= 4
        if has_pad:
            positions[-1] = -1
        res4 = (torch.randn((head_rows, 4, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.6).contiguous()
        mix = torch.softmax(
            torch.randn((head_rows, 4), dtype=torch.float32, device=device, generator=gen), dim=-1
        ).contiguous()
        _, x_norm = _draft_collapse_and_rmsnorm(res4, mix, tap_w.in_norm, eps, positions=positions)

        with RecordedPreparationSession(
            device=device,
            checkpoint="test-pre-ffn-4lane",
            workload_schema=f"pre-ffn-4lane-b{batch}-m{block_size}-ov{int(overlap)}",
            numerical_policy="checkpoint",
            compile_workers=4,
            autotune_effort="off",
        ) as session:
            session.register_scratch(arena)
            tap = PreparedGlobalKVTap(
                tap_w,
                latent_page,
                freqs,
                eps=eps,
                page_size=page_size,
                session=session,
                name=f"tap_b{batch}_m{block_size}_ov{int(overlap)}",
                workspace=arena,
                max_rows=head_rows,
                k_sel=k_sel,
            )
            session.tune(show_progress=False)

            assert tap._use_fused_small_m is (head_rows <= 64)
            out4 = tap.forward_pre_ffn_4lane(
                x_norm,
                res4,
                positions=positions,
                starts=starts,
                page_table=pt,
                index_table=idx_state.indices,
                state_rows=srows,
            )
            sel_b = idx_state.indices.index_select(0, srows)
            kv_ref, kv_valid_ref = dequantize_packed_global_kv_cpu(
                latent_page.cpu(), pt.cpu(), sel_b.cpu(), starts.cpu(), page_size=page_size
            )
            delta_ref = _fp32_tap_delta_reference(
                tap_w, freqs, x_norm, positions=positions, kv=kv_ref.to(device), kv_valid=kv_valid_ref.to(device), eps=eps
            )
            expected4 = (res4.float() + delta_ref.unsqueeze(1)).to(torch.bfloat16)
            delta_live_max = float(delta_ref[:-1].abs().max().item()) if has_pad else float(delta_ref.abs().max().item())
            assert delta_live_max > 0.05
            if has_pad:
                assert torch.equal(out4[-1], res4[-1])
            max_err = float((out4.float() - expected4.float()).abs().max().item())
            rel_err = float(
                ((out4.float() - expected4.float()).norm() / expected4.float().norm().clamp_min(1e-6)).item()
            )
            assert max_err < 0.04 and rel_err < 5e-3

            # Non-contiguous x_norm slice must produce identical output on fused small-M.
            if head_rows == 8 and not overlap:
                x_padded = torch.zeros((head_rows * 2, dim), dtype=torch.bfloat16, device=device)
                x_padded[::2].copy_(x_norm)
                x_strided = x_padded[::2]
                assert not x_strided.is_contiguous()
                out4_nc = tap.forward_pre_ffn_4lane(
                    x_strided,
                    res4,
                    positions=positions,
                    starts=starts,
                    page_table=pt,
                    index_table=idx_state.indices,
                    state_rows=srows,
                )
                assert torch.equal(out4_nc, out4)

            # Verify device-side VMM memory_capacity and allow_zero=False clamping on both overlap modes.
            if head_rows == 8:
                # Row 1 exceeds memory_capacity[0]=1 -> masked to -1 -> zero delta; row 0 rejected by allow_zero=False.
                vmm_cap_1 = torch.tensor([1], dtype=torch.int32, device=device)
                out4_vmm_cap = tap.forward_pre_ffn_4lane(
                    x_norm,
                    res4,
                    positions=positions,
                    starts=starts,
                    page_table=pt,
                    index_table=idx_state.indices,
                    state_rows=srows,
                    index_memory_capacity=vmm_cap_1,
                    index_allow_zero=False,
                )
                assert torch.equal(out4_vmm_cap, res4)
                idx_row0 = idx_state.indices.clone()
                idx_row0[0].copy_(idx_state.indices[1])
                vmm_cap_2 = torch.tensor([2], dtype=torch.int32, device=device)
                out4_vmm_zero = tap.forward_pre_ffn_4lane(
                    x_norm,
                    res4,
                    positions=positions,
                    starts=starts,
                    page_table=pt,
                    index_table=idx_row0,
                    state_rows=torch.zeros_like(srows),
                    index_memory_capacity=vmm_cap_2,
                    index_allow_zero=False,
                )
                assert torch.equal(out4_vmm_zero, res4)
                out4_vmm_live = tap.forward_pre_ffn_4lane(
                    x_norm,
                    res4,
                    positions=positions,
                    starts=starts,
                    page_table=pt,
                    index_table=idx_state.indices,
                    state_rows=srows,
                    index_memory_capacity=vmm_cap_2,
                    index_allow_zero=False,
                )
                assert torch.equal(out4_vmm_live, out4)

            # Capture and replay CUDA graphs for BOTH overlap=False and overlap=True.
            if head_rows in (8, 64):
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with session.capture(), torch.cuda.graph(g):
                    out_g = tap.forward_pre_ffn_4lane(
                        x_norm,
                        res4,
                        positions=positions,
                        starts=starts,
                        page_table=pt,
                        index_table=idx_state.indices,
                        state_rows=srows,
                    )
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(out_g, out4)
                g.reset()


@torch.no_grad()
def test_global_kv_tap_fused_draft_tail_cuda_parity_and_graph():
    """forward_fused_draft_tail matches FP32 reference across fused small-M, overlap, extend, and _mla=None fallback."""
    device = torch.device("cuda:0")
    dim, page_size, num_pages, k_sel, eps = 5120, 128, 8, 512, 1e-6

    tap_w = _make_prod_tap_weights(device, placement="post_mtp2", seed=2027)
    freqs = (10000.0 ** (-torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0)).contiguous()
    latent_page = _seed_nvfp4_latent_pages(num_pages, page_size, device, seed=777)
    draft_norm_w = (0.9 + 0.2 * torch.rand((dim,), dtype=torch.bfloat16, device=device)).contiguous()

    for batch, block_size, overlap, use_mla in (
        (1, 1, False, True),
        (1, 8, False, True),
        (1, 8, True, True),
        (8, 8, False, True),
        (8, 8, True, True),
        (16, 8, False, True),  # extend mode (M=128 >= 65 -> _can_use_fused_draft_tail is False)
        (1, 128, False, True),  # extend mode with M=128 > 16 (tl.range(0, M) slot mapping)
        (1, 8, False, False),  # _mla is None gather-dequantize fallback
    ):
        head_rows = batch * block_size
        idx_state = GlobalKVIndexState.allocate(slots=batch + 4, device=device, topk=k_sel, widen_width=8)
        gen = torch.Generator(device=device).manual_seed(3000 + head_rows + int(overlap) + int(use_mla) * 10)
        for b in range(batch):
            row_idx = torch.randperm(600, device=device, generator=gen)[:k_sel].to(torch.int32)
            row_idx[-16:] = -1
            idx_state.indices[b + 1].copy_(row_idx)
        starts = torch.full((batch,), 600, dtype=torch.int64, device=device)
        srows = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
        pt = torch.arange(num_pages, dtype=torch.int32, device=device)[None, :].expand(batch, num_pages).contiguous()
        positions = (
            torch.arange(600, 600 + block_size, dtype=torch.int64, device=device)[None, :]
            .expand(batch, block_size)
            .reshape(-1)
            .contiguous()
        )
        has_pad = block_size >= 4
        if has_pad:
            positions[-1] = -1
        res4 = (torch.randn((head_rows, 4, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.6).contiguous()
        mix = torch.softmax(
            torch.randn((head_rows, 4), dtype=torch.float32, device=device, generator=gen), dim=-1
        ).contiguous()

        with ExitStack() as stack:
            session = None
            if use_mla:
                arena = ScratchArena(device, overlap=overlap)
                session = stack.enter_context(
                    RecordedPreparationSession(
                        device=device,
                        checkpoint="test-fused-draft-tail",
                        workload_schema=f"draft-tail-b{batch}-m{block_size}-ov{int(overlap)}",
                        numerical_policy="checkpoint",
                        compile_workers=4,
                        autotune_effort="off",
                    )
                )
                session.register_scratch(arena)
                tap = PreparedGlobalKVTap(
                    tap_w,
                    latent_page,
                    freqs,
                    eps=eps,
                    page_size=page_size,
                    session=session,
                    name=f"tail_b{batch}_m{block_size}_ov{int(overlap)}",
                    workspace=arena,
                    max_rows=head_rows,
                    k_sel=k_sel,
                )
                session.tune(show_progress=False)
                assert tap._can_use_fused_draft_tail(head_rows, k_sel) is (head_rows <= 64)
            else:
                tap = PreparedGlobalKVTap(tap_w, latent_page, freqs, eps=eps, page_size=page_size)
                assert tap._mla is None
                assert tap._can_use_fused_draft_tail(head_rows, k_sel) is False

            head_out, hidden_out = tap.forward_fused_draft_tail(
                res4,
                mix,
                draft_norm_weight=draft_norm_w,
                positions=positions,
                starts=starts,
                page_table=pt,
                index_table=idx_state.indices,
                state_rows=srows,
            )
            head_in_ref, x_norm_ref = _draft_collapse_and_rmsnorm(res4, mix, tap_w.in_norm, eps, positions=positions)
            sel_b = idx_state.indices.index_select(0, srows)
            kv_ref, kv_valid_ref = dequantize_packed_global_kv_cpu(
                latent_page.cpu(), pt.cpu(), sel_b.cpu(), starts.cpu(), page_size=page_size
            )
            delta_ref = _fp32_tap_delta_reference(
                tap_w, freqs, x_norm_ref, positions=positions, kv=kv_ref.to(device), kv_valid=kv_valid_ref.to(device), eps=eps
            )
            expected_head = (head_in_ref.float() + delta_ref.float()).to(torch.bfloat16)
            exp_hf = expected_head.float()
            expected_hidden = (
                exp_hf * torch.rsqrt(exp_hf.square().mean(-1, keepdim=True) + eps) * draft_norm_w.float()
            ).to(torch.bfloat16)

            if has_pad:
                assert torch.equal(head_out[-1], head_in_ref[-1])
            max_h = float((head_out.float() - expected_head.float()).abs().max().item())
            rel_h = float(((head_out.float() - expected_head.float()).norm() / expected_head.float().norm().clamp_min(1e-6)).item())
            max_n = float((hidden_out.float() - expected_hidden.float()).abs().max().item())
            rel_n = float(((hidden_out.float() - expected_hidden.float()).norm() / expected_hidden.float().norm().clamp_min(1e-6)).item())
            assert max_h < 0.04 and rel_h < 5e-3
            assert max_n < 0.05 and rel_n < 5e-3

            if use_mla and head_rows in (8, 64, 128):
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with session.capture(), torch.cuda.graph(g):
                    head_g, hid_g = tap.forward_fused_draft_tail(
                        res4,
                        mix,
                        draft_norm_weight=draft_norm_w,
                        positions=positions,
                        starts=starts,
                        page_table=pt,
                        index_table=idx_state.indices,
                        state_rows=srows,
                    )
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(head_g, head_out)
                assert torch.equal(hid_g, hidden_out)
                g.reset()

    # Zero-row forward_fused_draft_tail returns empty CUDA tensors without launching a (0,) Triton grid.
    tap_zero = PreparedGlobalKVTap(tap_w, latent_page, freqs, eps=eps, page_size=page_size)
    empty_head, empty_hidden = tap_zero.forward_fused_draft_tail(
        torch.empty((0, 4, dim), dtype=torch.bfloat16, device=device),
        torch.empty((0, 4), dtype=torch.float32, device=device),
        draft_norm_weight=draft_norm_w,
        positions=torch.empty((0,), dtype=torch.int64, device=device),
        starts=torch.full((1,), 600, dtype=torch.int64, device=device),
        page_table=torch.zeros((1, num_pages), dtype=torch.int32, device=device),
        selected_indices=torch.full((1, k_sel), -1, dtype=torch.int32, device=device),
    )
    torch.cuda.synchronize()
    assert empty_head.shape == (0, dim) and empty_head.dtype == torch.bfloat16 and empty_head.is_cuda
    assert empty_hidden.shape == (0, dim) and empty_hidden.dtype == torch.bfloat16 and empty_hidden.is_cuda


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _tp_global_kv_worker(rank: int, world_size: int, port: int) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(minutes=10),
    )
    group = dist.group.WORLD
    coordinator = CollectivePreparation(group)

    topk = 512
    # DcpAllToAll result runtime sized for B=8 single-chunk (16 KiB = 32 rows of 512 B); B=16 exercises chunking.
    dcp_rt = create_result_broadcast_runtime(
        group,
        device,
        layouts=[{"idx": ((8, topk), torch.int32)}],
    )
    # SmP2PAllGather sized for B=4 single-chunk per rank (shard_capacity = 8192 B); B=16 exercises 4-chunk path.
    sm_rt = create_sm_all_gather_runtime(group, device, max_bytes=world_size * 4 * topk * 4)

    dim, page_size, num_pages, eps = 5120, 128, 8, 1e-6
    tap_batch, block_size = 4, 2
    head_rows = tap_batch * block_size
    tap_w = _make_prod_tap_weights(device, placement="post_mtp2", seed=4242)
    freqs = (10000.0 ** (-torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0)).contiguous()
    latent_page = _seed_nvfp4_latent_pages(num_pages, page_size, device, seed=888)
    draft_norm_w = torch.ones((dim,), dtype=torch.bfloat16, device=device)
    arena = ScratchArena(device, overlap=True)

    def _make_rank_divergent_inputs(batch: int, width: int, seed_base: int):
        gen_r = torch.Generator(device=device).manual_seed(seed_base + rank * 97)
        sel = torch.randint(0, 4096, (batch * width, topk), dtype=torch.int32, device=device, generator=gen_r)
        scr = torch.randn((batch * width, topk), dtype=torch.float32, device=device, generator=gen_r)
        qsl = torch.arange(0, batch * width + 1, width, dtype=torch.int32, device=device)
        starts = torch.full((batch,), 4096, dtype=torch.int64, device=device)
        counts = torch.tensor([(b % width) + 1 for b in range(batch)], dtype=torch.int32, device=device)
        srows = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
        return sel, scr, counts, SimpleNamespace(query_start_loc=qsl, state_rows=srows, starts=starts)

    try:
        assert PreparedGlobalKVIndexBroadcast.fits(8, topk, dcp_rt) is True
        assert PreparedGlobalKVIndexBroadcast.fits(16, topk, dcp_rt) is False
        assert PreparedGlobalKVIndexBroadcast.fits(16, topk, dcp_rt, allow_chunked=True) is True
        assert PreparedGlobalKVIndexBroadcast.fits(4, topk, sm_rt) is True
        assert PreparedGlobalKVIndexBroadcast.fits(16, topk, sm_rt) is False
        assert PreparedGlobalKVIndexBroadcast.fits(16, topk, sm_rt, allow_chunked=True) is True

        with RecordedPreparationSession(
            device=device,
            checkpoint="test-tp-global-kv",
            workload_schema=f"tp-gkv-w{world_size}",
            numerical_policy="checkpoint",
            coordinator=coordinator,
            compile_workers=max(world_size, 4),
            autotune_effort="off",
        ) as session:
            session.register_scratch(arena)
            bcast_dcp_8 = PreparedGlobalKVIndexBroadcast(
                8, topk, device, runtime=dcp_rt, session=session, coordinator=coordinator, name="gkv.dcp.b8"
            )
            bcast_dcp_16 = PreparedGlobalKVIndexBroadcast(
                16, topk, device, runtime=dcp_rt, session=session, coordinator=coordinator, name="gkv.dcp.b16"
            )
            bcast_sm_4 = PreparedGlobalKVIndexBroadcast(
                4, topk, device, runtime=sm_rt, session=session, coordinator=coordinator, name="gkv.sm.b4"
            )
            bcast_sm_16 = PreparedGlobalKVIndexBroadcast(
                16, topk, device, runtime=sm_rt, session=session, coordinator=coordinator, name="gkv.sm.b16"
            )
            assert bcast_dcp_8._direct_gather is True and bcast_dcp_16._direct_gather is True
            assert bcast_sm_4._sm_p2p is True and bcast_sm_16._sm_p2p is True
            assert len(bcast_sm_4._sm_p2p_parts) == 1 and len(bcast_sm_16._sm_p2p_parts) == 4

            tap = PreparedGlobalKVTap(
                tap_w,
                latent_page,
                freqs,
                eps=eps,
                page_size=page_size,
                session=session,
                name="tp_tap",
                workspace=arena,
                max_rows=head_rows,
                k_sel=topk,
            )
            session.tune(show_progress=False)

            captured_cases = []
            g_tap = None
            try:
                # Capture rank-0 widened commit + broadcast on DcpAllToAll (B=8, B=16) and SmP2PAllGather (B=4, B=16).
                for case_idx, (label, batch, bcast, use_sm_capture) in enumerate(
                    (
                        ("dcp8", 8, bcast_dcp_8, False),
                        ("dcp16", 16, bcast_dcp_16, False),
                        ("sm4", 4, bcast_sm_4, True),
                        ("sm16", 16, bcast_sm_16, True),
                    )
                ):
                    width = 4
                    sel, scr, counts, meta = _make_rank_divergent_inputs(
                        batch, width, seed_base=5000 + batch * 100 + case_idx * 313
                    )
                    state = GlobalKVIndexState.allocate(
                        slots=batch + 4, device=device, topk=topk, widen_width=8, world_size=world_size
                    )
                    state.indices.fill_(-777)

                    dist.barrier(group=group)
                    state.commit(sel, counts, meta, scores=scr, broadcast_indices_fn=bcast)
                    torch.cuda.synchronize(device)

                    g = torch.cuda.CUDAGraph()
                    dist.barrier(group=group)
                    with session.capture(), torch.cuda.graph(g):
                        if use_sm_capture:
                            with enter_runtime_capture(sm_rt, stream=torch.cuda.current_stream(device)):
                                state.commit(sel, counts, meta, scores=scr, broadcast_indices_fn=bcast)
                        else:
                            state.commit(sel, counts, meta, scores=scr, broadcast_indices_fn=bcast)
                    captured_cases.append((case_idx, label, batch, width, sel, scr, counts, state, g))

                # Capture replicated PreparedGlobalKVTap consensus after rank-0 broadcast into GlobalKVIndexState.
                sel_t, scr_t, cnt_t, meta_t = _make_rank_divergent_inputs(tap_batch, 4, seed_base=15000)
                sel_t.remainder_(600)
                meta_t.starts.fill_(600)
                idx_st = GlobalKVIndexState.allocate(slots=8, device=device, topk=topk, widen_width=8, world_size=world_size)

                gen_in = torch.Generator(device=device).manual_seed(7007)
                res4 = (torch.randn((head_rows, 4, dim), dtype=torch.bfloat16, device=device, generator=gen_in) * 0.5).contiguous()
                mix = torch.softmax(torch.randn((head_rows, 4), dtype=torch.float32, device=device, generator=gen_in), dim=-1).contiguous()
                positions = (
                    torch.arange(600, 600 + block_size, dtype=torch.int64, device=device)[None, :]
                    .expand(tap_batch, block_size)
                    .reshape(-1)
                    .contiguous()
                )
                pt = torch.arange(num_pages, dtype=torch.int32, device=device)[None, :].expand(tap_batch, num_pages).contiguous()
                _, x_norm = _draft_collapse_and_rmsnorm(res4, mix, tap_w.in_norm, eps, positions=positions)

                dist.barrier(group=group)
                idx_st.commit(sel_t, cnt_t, meta_t, scores=scr_t, broadcast_indices_fn=bcast_sm_4)
                out4_warm = tap.forward_pre_ffn_4lane(
                    x_norm,
                    res4,
                    positions=positions,
                    starts=meta_t.starts,
                    page_table=pt,
                    index_table=idx_st.indices,
                    state_rows=meta_t.state_rows,
                )
                head_warm, hidden_warm = tap.forward_fused_draft_tail(
                    res4,
                    mix,
                    draft_norm_weight=draft_norm_w,
                    positions=positions,
                    starts=meta_t.starts,
                    page_table=pt,
                    index_table=idx_st.indices,
                    state_rows=meta_t.state_rows,
                )
                torch.cuda.synchronize(device)

                g_tap = torch.cuda.CUDAGraph()
                dist.barrier(group=group)
                with session.capture(), torch.cuda.graph(g_tap):
                    with enter_runtime_capture(sm_rt, stream=torch.cuda.current_stream(device)):
                        idx_st.commit(sel_t, cnt_t, meta_t, scores=scr_t, broadcast_indices_fn=bcast_sm_4)
                    out4_g = tap.forward_pre_ffn_4lane(
                        x_norm,
                        res4,
                        positions=positions,
                        starts=meta_t.starts,
                        page_table=pt,
                        index_table=idx_st.indices,
                        state_rows=meta_t.state_rows,
                    )
                    head_g, hidden_g = tap.forward_fused_draft_tail(
                        res4,
                        mix,
                        draft_norm_weight=draft_norm_w,
                        positions=positions,
                        starts=meta_t.starts,
                        page_table=pt,
                        index_table=idx_st.indices,
                        state_rows=meta_t.state_rows,
                    )

                # Verify TP>1 unbroadcast commit invalidates active rows to -1 across every rank (zero divergence).
                sel_inv, scr_inv, counts_inv, meta_inv = _make_rank_divergent_inputs(4, 4, seed_base=12000)
                counts_inv[2] = 0  # inactive row 3 must remain untouched
                state_inv = GlobalKVIndexState.allocate(slots=8, device=device, topk=topk, widen_width=8, world_size=world_size)
                state_inv.indices.fill_(123)
                state_inv.commit(sel_inv, counts_inv, meta_inv, scores=scr_inv, broadcast_indices_fn=None)
                torch.cuda.synchronize(device)
                for b in range(4):
                    got = state_inv.indices[b + 1]
                    if b == 2:
                        assert (got == 123).all()
                    else:
                        assert (got == -1).all()

                session.freeze()

                # Mutate rank-divergent inputs and replay every captured broadcast graph under the frozen session.
                for case_idx, label, batch, width, sel, scr, counts, state, g in captured_cases:
                    sel2, scr2, _, _ = _make_rank_divergent_inputs(
                        batch, width, seed_base=9000 + batch * 100 + case_idx * 313
                    )
                    sel.copy_(sel2)
                    scr.copy_(scr2)
                    state.indices.fill_(-777)
                    dist.barrier(group=group)
                    g.replay()
                    torch.cuda.synchronize(device)

                    rank0_sel_cpu = sel.detach().cpu()
                    rank0_scr_cpu = scr.detach().cpu()
                    dist.broadcast(rank0_sel_cpu, src=0, group=group)
                    dist.broadcast(rank0_scr_cpu, src=0, group=group)
                    for b in range(batch):
                        cnt = int(counts[b].item())
                        term = b * width + cnt - 1
                        exp = _right_widen_reference(
                            rank0_sel_cpu[term].tolist(),
                            rank0_scr_cpu[term].tolist(),
                            4096 + cnt,
                            8,
                            k=topk,
                        )
                        assert state.indices[b + 1].cpu().tolist() == exp, f"{label} rank={rank} b={b}"

                # Replay captured commit + tap graph with fresh rank-divergent inputs and verify bit-exact consensus.
                sel_t2, scr_t2, _, _ = _make_rank_divergent_inputs(tap_batch, 4, seed_base=19000)
                sel_t.copy_(sel_t2.remainder(600))
                scr_t.copy_(scr_t2)
                idx_st.indices.fill_(-777)
                dist.barrier(group=group)
                g_tap.replay()
                torch.cuda.synchronize(device)

                for name_t, tensor in (
                    ("out4_warm", out4_warm),
                    ("head_warm", head_warm),
                    ("hidden_warm", hidden_warm),
                    ("out4_g", out4_g),
                    ("head_g", head_g),
                    ("hidden_g", hidden_g),
                ):
                    got_cpu = tensor.detach().cpu()
                    ref_cpu = got_cpu.clone()
                    dist.broadcast(ref_cpu, src=0, group=group)
                    assert torch.equal(got_cpu, ref_cpu), f"TP rank={rank} diverged from rank 0 on {name_t}"
            finally:
                if g_tap is not None:
                    g_tap.reset()
                for item in captured_cases:
                    item[-1].reset()
                captured_cases.clear()
    finally:
        sm_rt.close()
        dcp_rt.close()
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1"
    or torch.cuda.device_count() < 2,
    reason="requires FLARE_RUN_CUDA_TESTS=1, FLARE_RUN_TP_CUDA_TESTS=1, and >= 2 CUDA GPUs",
)
def test_global_kv_index_broadcast_and_tap_tp_cuda_graph():
    """Multi-rank TP (up to TP=4) CUDA graph test for DcpAllToAll, SmP2PAllGather, and PreparedGlobalKVTap consensus."""
    world_size = min(4, torch.cuda.device_count())
    port = _free_port()
    mp.spawn(_tp_global_kv_worker, args=(world_size, port), nprocs=world_size, join=True)
