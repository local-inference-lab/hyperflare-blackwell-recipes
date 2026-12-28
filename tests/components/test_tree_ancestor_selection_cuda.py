# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA tests for tree global-KV geometry and MXFP4 tree ancestor selection."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.tree_ancestor_selection import (
    DEFAULT_PAGE_TOKENS,
    TreeGlobalKVGeometry,
    _gather_tree_ratio2_pairs_kernel,
    _merge_tree_ancestors_into_selected,
    _pin_hierarchical_tree_newest_blocks_kernel,
    _pin_tree_candidates,
    build_tree_global_kv_geometry,
)

pytestmark = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)


@pytest.mark.parametrize("ratio", [1, 2])
def test_build_tree_global_kv_geometry_cuda(ratio: int):
    """build_tree_global_kv_geometry computes collision-free staging slots and ancestor masks."""
    device = torch.device("cuda:0")
    meta = SimpleNamespace(
        positions=torch.tensor([10, 11, 11, 12], dtype=torch.int64, device=device),
        requests=torch.tensor([0, 0, 0, 0], dtype=torch.int32, device=device),
        starts=torch.tensor([10], dtype=torch.int64, device=device),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32, device=device),
        state_rows=torch.tensor([0], dtype=torch.int64, device=device),
        page_table=torch.tensor([[0, 1]], dtype=torch.int32, device=device),
        max_query_tokens=4,
    )
    tree_parents = torch.tensor([-1, 0, 0, 2], dtype=torch.int32, device=device)
    geom = build_tree_global_kv_geometry(
        meta, ratio=ratio, tree_parents=tree_parents, scratch_page_id=1
    )
    assert isinstance(geom, TreeGlobalKVGeometry)
    assert geom.ratio == ratio
    assert geom.uses_scratch_page is True
    assert geom.physical_slots.shape == (4,)
    assert geom.logical_slots.shape == (4,)
    assert geom.anc_logical_slots.shape == (4, 4)
    assert geom.anc_physical_slots.shape == (4, 4)

    # Verify CUDA Triton geometry matches CPU reference bit-for-bit.
    meta_cpu = SimpleNamespace(
        positions=meta.positions.cpu(),
        requests=meta.requests.cpu(),
        starts=meta.starts.cpu(),
        query_start_loc=meta.query_start_loc.cpu(),
        state_rows=meta.state_rows.cpu(),
        page_table=meta.page_table.cpu(),
        max_query_tokens=4,
    )
    geom_cpu = build_tree_global_kv_geometry(
        meta_cpu, ratio=ratio, tree_parents=tree_parents.cpu(), scratch_page_id=1
    )
    assert torch.equal(geom.physical_slots.cpu(), geom_cpu.physical_slots)
    assert torch.equal(geom.logical_slots.cpu(), geom_cpu.logical_slots)
    assert torch.equal(geom.anc_logical_slots.cpu(), geom_cpu.anc_logical_slots)
    assert torch.equal(geom.anc_physical_slots.cpu(), geom_cpu.anc_physical_slots)
    assert torch.equal(geom.anc_counts.cpu(), geom_cpu.anc_counts)
    assert torch.equal(geom.merged_index_lengths.cpu(), geom_cpu.merged_index_lengths)
    # Sibling nodes 1 and 2 both emit at pos=11 and must receive distinct staging slots.
    p_slots = geom.physical_slots.cpu().tolist()
    assert p_slots[1] >= 0 and p_slots[2] >= 0 and p_slots[1] != p_slots[2]

    # Parallel tail clearing when query_start_loc[ROWS] < TOTAL_TOKENS across multiple 16-token tiles.
    total_tokens = 40
    pos_tail = torch.full((total_tokens,), 99, dtype=torch.int64, device=device)
    pos_tail[:8] = torch.tensor(
        [10, 11, 11, 12, 20, 21, 22, -1], dtype=torch.int64, device=device
    )
    req_tail = torch.zeros((total_tokens,), dtype=torch.int32, device=device)
    req_tail[4:8] = 1
    meta_tail_g = SimpleNamespace(
        positions=pos_tail,
        requests=req_tail,
        starts=torch.tensor([10, 20], dtype=torch.int64, device=device),
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32, device=device),
        state_rows=torch.tensor([0, 1], dtype=torch.int64, device=device),
        page_table=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device),
        max_query_tokens=4,
    )
    meta_tail_c = SimpleNamespace(
        **{
            k: (v.cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in meta_tail_g.__dict__.items()
        }
    )
    parents_tail = torch.full((total_tokens,), -1, dtype=torch.int32, device=device)
    parents_tail[:8] = torch.tensor(
        [-1, 0, 0, 2, -1, 0, 1, -1], dtype=torch.int32, device=device
    )
    geom_tail_g = build_tree_global_kv_geometry(
        meta_tail_g, ratio=ratio, tree_parents=parents_tail, scratch_page_id=1
    )
    geom_tail_c = build_tree_global_kv_geometry(
        meta_tail_c, ratio=ratio, tree_parents=parents_tail.cpu(), scratch_page_id=1
    )
    assert torch.equal(geom_tail_g.physical_slots.cpu(), geom_tail_c.physical_slots)
    assert torch.equal(geom_tail_g.logical_slots.cpu(), geom_tail_c.logical_slots)
    assert torch.equal(geom_tail_g.pair_even_tok.cpu(), geom_tail_c.pair_even_tok)
    assert torch.equal(geom_tail_g.pair_use_pending.cpu(), geom_tail_c.pair_use_pending)
    assert torch.equal(geom_tail_g.comp_pos.cpu(), geom_tail_c.comp_pos)
    assert torch.equal(
        geom_tail_g.committed_lengths.cpu(), geom_tail_c.committed_lengths
    )
    assert torch.equal(
        geom_tail_g.merged_index_lengths.cpu(), geom_tail_c.merged_index_lengths
    )
    assert torch.equal(
        geom_tail_g.anc_logical_slots.cpu(), geom_tail_c.anc_logical_slots
    )
    assert torch.equal(
        geom_tail_g.anc_physical_slots.cpu(), geom_tail_c.anc_physical_slots
    )
    assert torch.equal(geom_tail_g.anc_counts.cpu(), geom_tail_c.anc_counts)
    assert (geom_tail_g.logical_slots[8:] == -1).all()
    assert (geom_tail_g.physical_slots[8:] == -1).all()
    assert (geom_tail_g.anc_counts[8:] == 0).all()
    assert (geom_tail_g.anc_logical_slots[8:] == -1).all()
    assert (geom_tail_g.anc_physical_slots[8:] == -1).all()


def test_gather_tree_ratio2_pairs_merge_and_pin_cuda():
    """Verify _gather_tree_ratio2_pairs_kernel, scored/unscored ancestor merge kernels, and newest-block pinning."""
    device = torch.device("cuda:0")
    torch.manual_seed(91)

    # 1. Ratio-2 pair gather covering root pending state, interior odd node, and non-emitting even/inactive rows.
    dim = 512
    tokens = 4
    values = torch.randn((tokens, dim), dtype=torch.bfloat16, device=device)
    gates = torch.randn((tokens, dim), dtype=torch.bfloat16, device=device)
    pending_v = torch.randn((3, dim), dtype=torch.bfloat16, device=device)
    pending_g = torch.randn((3, dim), dtype=torch.bfloat16, device=device)
    requests = torch.zeros((tokens,), dtype=torch.int32, device=device)
    state_rows = torch.tensor([2], dtype=torch.int64, device=device)
    phys_slots = torch.tensor([10, -1, 11, -1], dtype=torch.int64, device=device)
    pair_even = torch.tensor([-1, -1, 1, -1], dtype=torch.int32, device=device)
    pair_use_pend = torch.tensor([1, 0, 0, 0], dtype=torch.int32, device=device)
    comp_pos = torch.tensor([10, 0, 12, 0], dtype=torch.int64, device=device)

    out_v = torch.empty((2 * tokens, dim), dtype=torch.bfloat16, device=device)
    out_g = torch.empty((2 * tokens, dim), dtype=torch.bfloat16, device=device)
    out_slots = torch.empty((2 * tokens,), dtype=torch.int64, device=device)
    out_starts = torch.empty((tokens,), dtype=torch.int64, device=device)
    _gather_tree_ratio2_pairs_kernel[(tokens,)](
        values,
        gates,
        pending_v,
        pending_g,
        requests,
        state_rows,
        phys_slots,
        pair_even,
        pair_use_pend,
        comp_pos,
        out_v,
        out_g,
        out_slots,
        out_starts,
        VAL_STRIDE=values.stride(0),
        GATE_STRIDE=gates.stride(0),
        PV_STRIDE=pending_v.stride(0),
        PG_STRIDE=pending_g.stride(0),
        OUT_V_STRIDE=out_v.stride(0),
        OUT_G_STRIDE=out_g.stride(0),
        DIM=dim,
        num_warps=4,
    )
    assert out_slots.cpu().tolist() == [-1, 10, -1, -1, -1, 11, -1, -1]
    assert out_starts.cpu().tolist() == [10, 0, 12, 0]
    torch.testing.assert_close(out_v[0], pending_v[2])
    torch.testing.assert_close(out_v[1], values[0])
    torch.testing.assert_close(out_v[4], values[1])
    torch.testing.assert_close(out_v[5], values[2])
    assert (out_v[2:4] == 0).all() and (out_v[6:8] == 0).all()

    # 2. Unscored, two-kernel scored, and fused scored tree-ancestor merges into top-512 selection.
    meta_gpu = SimpleNamespace(
        positions=torch.tensor([10, 11, 11, -1], dtype=torch.int64, device=device),
        requests=torch.tensor([0, 0, 0, 0], dtype=torch.int32, device=device),
        starts=torch.tensor([10], dtype=torch.int64, device=device),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32, device=device),
        state_rows=torch.tensor([1], dtype=torch.int64, device=device),
        page_table=torch.tensor([[0, 1]], dtype=torch.int32, device=device),
        max_query_tokens=4,
    )
    meta_cpu = SimpleNamespace(
        **{
            k: (v.cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in meta_gpu.__dict__.items()
        }
    )
    parents = torch.tensor([-1, 0, 0, -1], dtype=torch.int32, device=device)
    geom_gpu = build_tree_global_kv_geometry(
        meta_gpu, ratio=2, tree_parents=parents, scratch_page_id=1
    )
    geom_cpu = build_tree_global_kv_geometry(
        meta_cpu, ratio=2, tree_parents=parents.cpu(), scratch_page_id=1
    )

    selected = torch.full((tokens, 512), -1, dtype=torch.int32, device=device)
    selected[:, :5] = torch.arange(5, dtype=torch.int32, device=device)
    merged_unscored_g = _merge_tree_ancestors_into_selected(
        selected, meta_gpu, tree_parents=parents, tree_plan=geom_gpu
    )
    merged_unscored_c = _merge_tree_ancestors_into_selected(
        selected.cpu(), meta_cpu, tree_parents=parents.cpu(), tree_plan=geom_cpu
    )
    assert torch.equal(merged_unscored_g.cpu(), merged_unscored_c)
    assert (merged_unscored_g[3] == -1).all()

    # Scored two-kernel vs fused-score merge on synthetic 32-head MXFP4 cache (ratio=2 -> 64 records/page).
    page_recs = DEFAULT_PAGE_TOKENS // 2
    num_pages = 2
    cache_bytes = page_recs * 64 + page_recs * 4
    index_cache = torch.zeros(
        (num_pages, cache_bytes), dtype=torch.uint8, device=device
    )
    index_cache[:, : page_recs * 64] = 0x22  # E2M1 +1.0 nibbles
    index_cache[:, page_recs * 64 :] = 127  # UE8M0 scale = 1.0
    q_mxfp4 = torch.full((tokens, 32, 64), 0x22, dtype=torch.uint8, device=device)
    q_scales = torch.full((tokens, 32, 4), 127, dtype=torch.uint8, device=device)
    i_weights = torch.ones((tokens, 32), dtype=torch.bfloat16, device=device)

    merged_two = _merge_tree_ancestors_into_selected(
        selected,
        meta_gpu,
        tree_parents=parents,
        tree_plan=geom_gpu,
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        index_weights=i_weights,
        index_k_cache=index_cache,
    )
    committed_scores = torch.full(
        (tokens, 512), -float("inf"), dtype=torch.float32, device=device
    )
    committed_scores[:, :5] = 1.0
    anc_ord = torch.zeros((tokens, geom_gpu.max_anc), dtype=torch.uint16, device=device)
    merged_fused = _merge_tree_ancestors_into_selected(
        selected,
        meta_gpu,
        tree_parents=parents,
        tree_plan=geom_gpu,
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        index_weights=i_weights,
        index_k_cache=index_cache,
        committed_scores=committed_scores,
        anc_scores_ord_out=anc_ord,
    )
    assert (merged_two[3] == -1).all() and (merged_fused[3] == -1).all()
    # Both scored merges include each active node's own staged ancestor logical slot.
    for t in (1, 2):
        anc_slot = int(geom_gpu.logical_slots[t].item())
        assert anc_slot in merged_two[t].cpu().tolist()
        assert anc_slot in merged_fused[t].cpu().tolist()

    # 3. Newest-block pinning kernel evicts lowest-score block when total_v > 16384 crosses an 8-key boundary.
    n_blocks = 2048
    c_len = 16384  # b_c = 2047; anc_cnt = 1 -> total_v = 16385 -> b_v = 2048 > b_c
    for use_u16 in (True, False):
        cands = torch.arange(n_blocks * 8, dtype=torch.int32, device=device).unsqueeze(
            0
        )
        cand_cnts = torch.tensor([n_blocks * 8], dtype=torch.int32, device=device)
        bv16 = torch.full(
            (1, n_blocks), 0x4000, dtype=torch.uint16, device=device
        )  # +2.0 in BF16
        bv16[0, 5] = 0x3F80  # +1.0 in BF16 -> lowest block (victim)
        bv32 = torch.full((1, n_blocks), 2.0, dtype=torch.float32, device=device)
        bv32[0, 5] = 1.0
        anc_s = torch.full((1, 4), 0xC000, dtype=torch.uint16, device=device)
        pt = torch.zeros((1, 260), dtype=torch.int32, device=device)
        _pin_hierarchical_tree_newest_blocks_kernel[(1,)](
            cands,
            cand_cnts,
            bv16,
            bv32,
            anc_s,
            torch.tensor([32768], dtype=torch.int64, device=device),
            torch.tensor([0], dtype=torch.int32, device=device),
            pt,
            torch.tensor([c_len], dtype=torch.int32, device=device),
            torch.tensor([1], dtype=torch.int32, device=device),
            q_mxfp4[:1],
            q_scales[:1],
            i_weights[:1],
            index_cache,
            num_pages,
            CAND_STRIDE=cands.stride(0),
            BV16_STRIDE=bv16.stride(0),
            BV32_STRIDE=bv32.stride(0),
            ANC_S_STRIDE=anc_s.stride(0),
            PT_STRIDE=pt.stride(0),
            MAX_BLOCKS=int(pt.shape[1]),
            QM_S0=q_mxfp4.stride(0),
            QM_S1=q_mxfp4.stride(1),
            QS_S0=q_scales.stride(0),
            QS_S1=q_scales.stride(1),
            IW_STRIDE=i_weights.stride(0),
            CACHE_STRIDE=index_cache.stride(0),
            PAGE_SIZE=page_recs,
            MAX_ANC=4,
            USE_U16_MAP=use_u16,
            num_warps=8,
        )
        assert int(cand_cnts[0].item()) == (n_blocks - 1) * 8
        # Victim block 5 (tokens 40..47) was evicted and compacted; tail slot 2047 is -1.
        assert (cands[0, (n_blocks - 1) * 8 :] == -1).all()
        assert 40 not in cands[0, : (n_blocks - 1) * 8].cpu().tolist()


def _bf16_ord_u16(val: float) -> int:
    bits = int(torch.tensor([val], dtype=torch.bfloat16).view(torch.uint16).item())
    if bits & 0x8000:
        return (bits ^ 0xFFFF) & 0xFFFF
    return bits ^ 0x8000


def _ref_scored_merge_row(
    base_sel: list[int],
    committed_len: int,
    c_ords: list[int],
    anc_slots: list[int],
    anc_ords: list[int],
    max_anc: int,
) -> list[int]:
    c_valid = [
        (i < committed_len) and (base_sel[i] >= 0) and (c_ords[i] > 0x007F)
        for i in range(512)
    ]
    c_keys = [((c_ords[i] << 10) | (1023 - i)) if c_valid[i] else 0 for i in range(512)]
    a_valid = [
        (anc_slots[a] >= 0) and (anc_ords[a] > 0x007F) for a in range(len(anc_slots))
    ]
    a_keys = [
        ((anc_ords[a] << 10) | (1023 - (512 + a))) if a_valid[a] else 0
        for a in range(len(anc_slots))
    ]
    if not a_keys or (max(a_keys) <= min(c_keys) and min(c_keys) >= 131072):
        return list(base_sel)
    c_keep = list(c_valid)
    a_keep = [False] * len(anc_slots)
    for _ in range(max_anc):
        max_a = max(a_keys)
        min_c = min(c_keys)
        if max_a <= min_c:
            break
        best_a = a_keys.index(max_a)
        victim_c = c_keys.index(min_c)
        c_keep[victim_c] = False
        c_keys[victim_c] = 0x7FFFFFFF
        a_keep[best_a] = True
        a_keys[best_a] = 0
    out = [base_sel[i] for i in range(512) if c_keep[i]] + [
        anc_slots[a] for a in range(len(anc_slots)) if a_keep[a]
    ]
    out.extend([-1] * (512 - len(out)))
    return out


def test_scored_tree_ancestor_merge_eviction_and_hierarchical_pin_cuda(monkeypatch):
    """Exercise real >512 scored MXFP4 eviction, non-zero anc_ord, c_mod!=0/n_mid>0 pinning, and flare::pin_tree_candidates."""
    import b12x.preparation.types as b12x_types

    device = torch.device("cuda:0")
    page_recs = DEFAULT_PAGE_TOKENS // 2  # ratio=2 -> 64 records/page
    num_pages = 9  # 8 committed pages (512 records) + scratch page 8
    cache_bytes = page_recs * 64 + page_recs * 4
    index_cache = torch.zeros(
        (num_pages, cache_bytes), dtype=torch.uint8, device=device
    )
    # E2M1 0x22 (+1.0) with UE8M0 scale 127 (1.0) -> 32 heads * 128 dims = exact score 4096.0.
    index_cache[:, : page_recs * 64] = 0x22
    index_cache[:, page_recs * 64 :] = 127

    def _set_slot_scale(phys_slot: int, exp_u8: int) -> None:
        pg = phys_slot // page_recs
        off = phys_slot % page_recs
        index_cache[pg, page_recs * 64 + off * 4 : page_recs * 64 + off * 4 + 4] = (
            exp_u8
        )

    # Committed victims: slot 193 -> 256.0 (exp 123), slot 17 -> 512.0 (exp 124), slot 411 -> 1024.0 (exp 125).
    _set_slot_scale(193, 123)
    _set_slot_scale(17, 124)
    _set_slot_scale(411, 125)
    # Staged ancestors on scratch page 8 (phys slots 512, 513, 514):
    # slot 512 (tok 1) -> 8192.0 (exp 128), slot 513 (tok 2) -> 128.0 (exp 122), slot 514 (tok 3) -> 16384.0 (exp 129).
    _set_slot_scale(8 * page_recs + 0, 128)
    _set_slot_scale(8 * page_recs + 1, 122)
    _set_slot_scale(8 * page_recs + 2, 129)

    tokens = 5
    meta = SimpleNamespace(
        positions=torch.tensor(
            [1024, 1025, 1025, 1027, -1], dtype=torch.int64, device=device
        ),
        requests=torch.zeros((tokens,), dtype=torch.int32, device=device),
        starts=torch.tensor([1024], dtype=torch.int64, device=device),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32, device=device),
        state_rows=torch.tensor([0], dtype=torch.int64, device=device),
        page_table=torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(
            0
        ),
        max_query_tokens=tokens,
    )
    parents = torch.tensor([-1, 0, 0, 1, -1], dtype=torch.int32, device=device)
    geom = build_tree_global_kv_geometry(
        meta, ratio=2, tree_parents=parents, scratch_page_id=8
    )
    assert geom.committed_lengths[:4].cpu().tolist() == [512, 512, 512, 512]
    assert geom.anc_counts.cpu().tolist() == [0, 1, 1, 2, 0]

    selected = (
        torch.arange(512, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(tokens, 512)
        .contiguous()
    )
    q_mxfp4 = torch.full((tokens, 32, 64), 0x22, dtype=torch.uint8, device=device)
    q_scales = torch.full((tokens, 32, 4), 127, dtype=torch.uint8, device=device)
    i_weights = torch.ones((tokens, 32), dtype=torch.bfloat16, device=device)

    merged_two = _merge_tree_ancestors_into_selected(
        selected,
        meta,
        tree_parents=parents,
        tree_plan=geom,
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        index_weights=i_weights,
        index_k_cache=index_cache,
    )

    committed_scores = torch.full(
        (tokens, 512), 4096.0, dtype=torch.float32, device=device
    )
    committed_scores[:, 193] = 256.0
    committed_scores[:, 17] = 512.0
    committed_scores[:, 411] = 1024.0
    anc_ord = torch.zeros((tokens, geom.max_anc), dtype=torch.uint16, device=device)
    merged_fused = _merge_tree_ancestors_into_selected(
        selected,
        meta,
        tree_parents=parents,
        tree_plan=geom,
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        index_weights=i_weights,
        index_k_cache=index_cache,
        committed_scores=committed_scores,
        anc_scores_ord_out=anc_ord,
    )

    assert torch.equal(merged_two, merged_fused)
    assert (merged_two[4] == -1).all()
    assert torch.equal(merged_two[0], selected[0])

    # Verify exact non-zero anc_ord encodings from hardware MXFP4 scoring.
    ord_8192 = _bf16_ord_u16(8192.0)
    ord_128 = _bf16_ord_u16(128.0)
    ord_16384 = _bf16_ord_u16(16384.0)
    assert int(anc_ord[1, 0].item()) == ord_8192 and ord_8192 != 0
    assert int(anc_ord[2, 0].item()) == ord_128 and ord_128 != 0
    assert anc_ord[3, :2].cpu().tolist() == [ord_8192, ord_16384]

    # Exact parity against CPU reference eviction order.
    c_ords_ref = [_bf16_ord_u16(float(v)) for v in committed_scores[0].cpu().tolist()]
    base_list = list(range(512))
    ref_tok1 = _ref_scored_merge_row(
        base_list, 512, c_ords_ref, [512], [ord_8192], geom.max_anc
    )
    ref_tok2 = _ref_scored_merge_row(
        base_list, 512, c_ords_ref, [513], [ord_128], geom.max_anc
    )
    ref_tok3 = _ref_scored_merge_row(
        base_list,
        512,
        c_ords_ref,
        [512, 514],
        [ord_8192, ord_16384],
        geom.max_anc,
    )
    assert merged_two[1].cpu().tolist() == ref_tok1
    assert merged_two[2].cpu().tolist() == ref_tok2
    assert merged_two[3].cpu().tolist() == ref_tok3
    # Tok 1 evicted lowest victim 193; tok 2 evicted nothing (128 < 256); tok 3 evicted 193 & 17, keeping 411.
    assert 193 not in ref_tok1 and 512 in ref_tok1
    assert ref_tok2 == base_list
    assert 193 not in ref_tok3 and 17 not in ref_tok3 and 411 in ref_tok3
    assert 512 in ref_tok3 and 514 in ref_tok3

    # Hierarchical newest-block pinning with c_mod != 0 (c_len=16381 -> c_mod=5, rem_in_bc=3, last_blk_size=5)
    # and n_mid > 0 (anc_cnt=12 -> total_v=16393 -> b_v=2049, b_c=2047 -> n_mid=1), plus flare::pin_tree_candidates.
    n_blocks = 2048
    c_len = 16381  # b_c = 2047, c_mod = 5, last_blk_size = 5
    anc_cnt_pin = 12  # total_v = 16393, b_v = 2049 -> n_mid = 1
    # Make page 0 MXFP4 score = 32.0 (exp 120 -> ord 0xC200) so AncScoresOrd[0, 2] = 64.0 raises bc_true_ord.
    pin_cache = torch.zeros((2, cache_bytes), dtype=torch.uint8, device=device)
    pin_cache[:, : page_recs * 64] = 0x22
    pin_cache[:, page_recs * 64 :] = 120  # score = 32.0
    pt_pin = torch.zeros((1, 260), dtype=torch.int32, device=device)

    for use_u16 in (True, False):
        cands = torch.arange(n_blocks * 8, dtype=torch.int32, device=device).unsqueeze(
            0
        )
        cands[0, c_len:] = -1
        cand_cnts = torch.tensor([c_len], dtype=torch.int32, device=device)
        bv16 = torch.full(
            (1, n_blocks),
            int(torch.tensor([256.0], dtype=torch.bfloat16).view(torch.uint16).item()),
            dtype=torch.uint16,
            device=device,
        )
        bv16[0, 5] = int(
            torch.tensor([16.0], dtype=torch.bfloat16).view(torch.uint16).item()
        )
        bv32 = torch.full((1, n_blocks), 256.0, dtype=torch.float32, device=device)
        bv32[0, 5] = 16.0
        anc_s = torch.zeros((1, 16), dtype=torch.uint16, device=device)
        anc_s[0, 2] = _bf16_ord_u16(
            64.0
        )  # rem_in_bc raises b_c score from 32.0 to 64.0
        anc_s[0, 5] = _bf16_ord_u16(
            128.0
        )  # b_mid=2048 beats b_c (64.0) -> evicts partial tail block 2047!

        # Invoke through flare::pin_tree_candidates custom op with mocked b12x scratch layout views.
        view_tensor = bv16.view(torch.bfloat16) if use_u16 else bv32
        view_name = "block_values_u16" if use_u16 else "block_values"
        raw_bytes = view_tensor.contiguous().view(-1).view(torch.uint8)
        scratch_buf = torch.zeros(
            (raw_bytes.numel() + 512,), dtype=torch.uint8, device=device
        )
        adj = (-scratch_buf.data_ptr()) % 256
        scratch_buf[adj : adj + raw_bytes.numel()].copy_(raw_bytes)
        fake_state = SimpleNamespace(
            layout=SimpleNamespace(
                views=(
                    (
                        view_name,
                        tuple(view_tensor.shape),
                        view_tensor.dtype,
                        0,
                        raw_bytes.numel(),
                    ),
                )
            ),
            caps=SimpleNamespace(candidate_topk_blocks=n_blocks),
        )
        monkeypatch.setattr(b12x_types, "plan_from_handle", lambda h: h)
        monkeypatch.setattr(b12x_types, "require_prepared", lambda p, op, d: fake_state)

        _pin_tree_candidates(
            cands,
            cand_cnts,
            scratch_buf,
            anc_s,
            torch.tensor([32768], dtype=torch.int64, device=device),
            torch.tensor([0], dtype=torch.int32, device=device),
            pt_pin,
            torch.tensor([c_len], dtype=torch.int32, device=device),
            torch.tensor([anc_cnt_pin], dtype=torch.int32, device=device),
            q_mxfp4[:1],
            q_scales[:1],
            i_weights[:1],
            pin_cache,
            page_recs,
            16,
            999,
        )
        # Victim #1 = block 5 (8 tokens) for b_v; Victim #2 = partial tail block 2047 (5 tokens) for b_mid -> 13 dropped.
        assert int(cand_cnts[0].item()) == c_len - 13
        assert (cands[0, (n_blocks - 2) * 8 :] == -1).all()
        kept = set(cands[0, : (n_blocks - 2) * 8].cpu().tolist())
        assert 40 not in kept and 16376 not in kept and 0 in kept

        # Verify rem_in_bc actually raised b_c to 64.0: with b_mid = 48.0 (< 64.0, > 32.0), only block 5 is evicted.
        cands2 = torch.arange(n_blocks * 8, dtype=torch.int32, device=device).unsqueeze(
            0
        )
        cands2[0, c_len:] = -1
        cand_cnts2 = torch.tensor([c_len], dtype=torch.int32, device=device)
        anc_s2 = torch.zeros((1, 16), dtype=torch.uint16, device=device)
        anc_s2[0, 2] = _bf16_ord_u16(64.0)
        anc_s2[0, 5] = _bf16_ord_u16(48.0)
        _pin_tree_candidates(
            cands2,
            cand_cnts2,
            scratch_buf,
            anc_s2,
            torch.tensor([32768], dtype=torch.int64, device=device),
            torch.tensor([0], dtype=torch.int32, device=device),
            pt_pin,
            torch.tensor([c_len], dtype=torch.int32, device=device),
            torch.tensor([anc_cnt_pin], dtype=torch.int32, device=device),
            q_mxfp4[:1],
            q_scales[:1],
            i_weights[:1],
            pin_cache,
            page_recs,
            16,
            999,
        )
        assert int(cand_cnts2[0].item()) == c_len - 8
        assert 16376 in set(cands2[0, : (n_blocks - 1) * 8].cpu().tolist())
