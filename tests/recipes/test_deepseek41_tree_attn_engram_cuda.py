# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, register-budget, graph-capture, and FakeTensor tests for DeepSeek V4.1 attention and Engram."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from b12x.gemm.blockscaled._linear import MXFP8LinearWeight
from b12x.quantization import mxfp8
from b12x.sequence import engram as b12x_engram

from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition
from hyperflare_recipes.components.linear import (
    QuantizedProjection,
    UnquantizedProjection,
)
from hyperflare_recipes.components.mxfp4_indexer import (
    PreparedMXFP4Indexer,
    _dispatch_select as _dispatch_mxfp4_select,
    _quantize as _index_quantize,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.projection_overlap import ConcurrentAttentionAux
from hyperflare_recipes.components.rotary import CompressedRotary
from hyperflare_recipes.components.tree_ancestor_selection import (
    _build_tree_global_kv_geometry,
    _fused_score_and_merge_tree_ancestors_kernel,
    _merge_tree_ancestors_into_selected,
    _pin_tree_candidates,
    _run_selector_with_scores,
    _score_tree_merge_candidates_kernel,
)
from hyperflare_recipes.recipes.deepseek41.attention import (
    AttentionIndices,
    PreparedGlobalKV,
    _ConcurrentAttentionAuxIndexed,
)
from hyperflare_recipes.recipes.deepseek41.engram import (
    PreparedTableRequests,
    Tables,
)
from ignition.components.engram import EngramInputs
from ignition.components.readiness import ReadinessTimings
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="CUDA verification tests require CUDA and FLARE_RUN_CUDA_TESTS=1",
)


def _new_session(device: torch.device, tag: str) -> RecordedPreparationSession:
    return RecordedPreparationSession(
        device=device,
        checkpoint=f"test-attn-engram-{tag}",
        workload_schema="test-attn-engram",
        numerical_policy="checkpoint",
        compile_workers=1,
        autotune_effort="off",
    )


def _exact_mxfp4_ordered_scores(
    q_packed: torch.Tensor,
    q_scales: torch.Tensor,
    cache_buf: torch.Tensor,
    page_size: int,
    total_keys: int,
    w_row: torch.Tensor,
) -> list[int]:
    """Compute reference BF16 ordered-uint16 scores matching b12x MXFP4 indexer arithmetic."""
    device = q_packed.device
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=device,
        dtype=torch.float32,
    )
    q_lo = lut[(q_packed & 15).long()]
    q_hi = lut[((q_packed >> 4) & 15).long()]
    q_sf = torch.where(
        q_scales == 0,
        torch.full_like(q_scales, 2.0**-127, dtype=torch.float32),
        (q_scales.to(torch.int32) << 23).view(torch.float32),
    )
    q_f = (
        torch.stack((q_lo, q_hi), dim=-1).reshape(32, 4, 32) * q_sf.unsqueeze(-1)
    ).reshape(32, 128)
    n_pg = (total_keys + page_size - 1) // page_size
    k_data = cache_buf[:n_pg, : page_size * 64].reshape(n_pg * page_size, 64)[
        :total_keys
    ]
    k_sc = cache_buf[:n_pg, page_size * 64 :].reshape(n_pg * page_size, 4)[:total_keys]
    k_lo = lut[(k_data & 15).long()]
    k_hi = lut[((k_data >> 4) & 15).long()]
    k_sf = torch.where(
        k_sc == 0,
        torch.full_like(k_sc, 2.0**-127, dtype=torch.float32),
        (k_sc.to(torch.int32) << 23).view(torch.float32),
    )
    k_f = (
        torch.stack((k_lo, k_hi), dim=-1).reshape(total_keys, 4, 32)
        * k_sf.unsqueeze(-1)
    ).reshape(total_keys, 128)
    q_g = q_f.view(32, 2, 64)
    k_g = k_f.view(total_keys, 2, 64)
    d = torch.matmul(q_g[:, 0, :], k_g[:, 0, :].t()) + torch.matmul(
        q_g[:, 1, :], k_g[:, 1, :].t()
    )
    prod = (torch.relu(d).bfloat16() * w_row[:, None]).float().view(4, 4, 2, total_keys)
    tot_r = torch.zeros((4, total_keys), device=device, dtype=torch.float32)
    for ht in range(4):
        tot_r = (tot_r + prod[ht, :, 0, :]) + prod[ht, :, 1, :]
    tot = ((tot_r[0] + tot_r[1]) + (tot_r[2] + tot_r[3])).bfloat16()
    bits = tot.view(torch.uint16).to(torch.int32)
    neg = (bits & 0x8000) != 0
    ord_u16 = torch.where(neg, (bits ^ 0xFFFF) & 0xFFFF, bits ^ 0x8000)
    return ord_u16.cpu().tolist()


def _make_tree_chain(tree_w: int, start_pos: int, device: torch.device):
    """Build a branching tree of width ``tree_w`` with root at ``start_pos``."""
    parents = [-1]
    depths = [0]
    for u in range(1, tree_w):
        p = u - 1 if u < min(tree_w // 2 + 1, 8) else max(0, (u - 1) // 2)
        parents.append(p)
        depths.append(depths[p] + 1)
    positions = torch.tensor(
        [start_pos + d for d in depths], dtype=torch.int64, device=device
    )
    tree_parents = torch.tensor(parents, dtype=torch.int32, device=device)
    return positions, tree_parents


# ---------------------------------------------------------------------------
# Fused dot_scaled tree merge and low-register fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "committed_len,tree_w,ratio",
    [
        (16, 8, 2),
        (511, 8, 2),
        (512, 8, 1),
        (513, 8, 2),
        (16384, 8, 1),
        (32768, 8, 2),
        (1024, 20, 1),
    ],
)
def test_fused_and_fallback_tree_merge_exact_parity_vs_b12x(
    committed_len: int, tree_w: int, ratio: int
):
    """Verify fused single-launch and fallback two-kernel tree merges match b12x scores across all regimes."""
    device = torch.device("cuda")
    torch.manual_seed(100 + committed_len + tree_w * 7 + ratio)
    page_size = 128 // ratio
    start_pos = committed_len * ratio + (1 if ratio == 2 else 0)
    positions, tree_parents = _make_tree_chain(tree_w, start_pos, device)

    num_comm_pages = (committed_len + page_size - 1) // page_size + 2
    scratch_page_idx = num_comm_pages
    total_pages = scratch_page_idx + 2
    cache_bytes = page_size * 68

    tree_cache = torch.zeros(
        (total_pages, cache_bytes), dtype=torch.uint8, device=device
    )
    ref_cache = torch.zeros(
        (total_pages, cache_bytes), dtype=torch.uint8, device=device
    )
    pt_req = torch.arange(total_pages, dtype=torch.int32, device=device).unsqueeze(0)
    pt_tok = pt_req.expand(tree_w, total_pages).contiguous()

    meta = SimpleNamespace(
        positions=positions,
        starts=torch.tensor([start_pos], dtype=torch.int64, device=device),
        query_start_loc=torch.tensor([0, tree_w], dtype=torch.int32, device=device),
        page_table=pt_req,
        requests=torch.zeros((tree_w,), dtype=torch.int32, device=device),
        max_query_tokens=tree_w,
    )
    tree_plan = _build_tree_global_kv_geometry(
        meta, ratio=ratio, tree_parents=tree_parents, scratch_page_id=scratch_page_idx
    )
    assert tree_plan.uses_scratch_page is True

    q_bf16 = torch.randn((tree_w, 32, 128), dtype=torch.bfloat16, device=device)
    w_bf16 = (
        torch.randn((tree_w, 32), dtype=torch.bfloat16, device=device) * 0.25
    ).contiguous()
    sel_out = torch.empty((tree_w, 512), dtype=torch.int32, device=device)
    ref_out = torch.empty((1, 512), dtype=torch.int32, device=device)

    sess = _new_session(device, f"m1-{committed_len}-{tree_w}-{ratio}")
    arena = ScratchArena(device)
    tree_sel = PreparedMXFP4Indexer(
        q_bf16,
        w_bf16,
        tree_cache,
        pt_req,
        tree_plan.committed_lengths,
        tree_plan.active_width,
        sel_out,
        page_size=page_size,
        session=sess,
        name="tree_sel",
        workspace=arena,
        request_ids=meta.requests,
        token_pages=pt_tok,
        mode="decode",
    ).functional(session=sess)
    ref_len_decl = torch.tensor(
        [committed_len + tree_w], dtype=torch.int32, device=device
    )
    ref_sel = PreparedMXFP4Indexer(
        q_bf16[:1],
        w_bf16[:1],
        ref_cache,
        pt_req,
        ref_len_decl,
        ref_len_decl,
        ref_out,
        page_size=page_size,
        session=sess,
        name="ref_sel",
        workspace=arena,
        mode="decode",
    ).functional(session=sess)
    sess.tune()

    # Populate committed keys.
    comm_keys = (
        torch.randn((committed_len, 128), dtype=torch.bfloat16, device=device) * 0.8
    )
    comm_slots = torch.arange(committed_len, dtype=torch.int64, device=device)
    tree_sel.write_keys(comm_keys, comm_slots)
    ref_cache.copy_(tree_cache)

    # Run committed selector once with output_scores capture.
    use_req = tree_sel.uses_multiquery
    comm_sel, comm_scores, _scratch, (q_packed, q_scales), _, _ = (
        _run_selector_with_scores(
            tree_sel,
            q_bf16,
            w_bf16,
            pt_req if use_req else pt_tok,
            tree_plan.committed_lengths,
            tree_plan.active_width,
            request_ids=meta.requests if use_req else None,
            token_pages=pt_tok if use_req else None,
        )
    )

    anc_l_cpu = tree_plan.anc_logical_slots.cpu().tolist()
    anc_p_cpu = tree_plan.anc_physical_slots.cpu().tolist()
    anc_c_cpu = tree_plan.anc_counts.cpu().tolist()
    phys_to_tok = {
        int(tree_plan.physical_slots[u].item()): u
        for u in range(tree_w)
        if int(tree_plan.physical_slots[u].item()) >= 0
    }

    # Test high-scoring ancestors (evicting committed keys) and low-scoring ancestors (fast exit).
    for scale_label, k_scale in (("high", 2.5), ("low", 0.01)):
        staged_keys = (
            torch.randn((tree_w, 128), dtype=torch.bfloat16, device=device) * k_scale
        )
        tree_sel.write_keys(staged_keys, tree_plan.physical_slots)

        anc_ord_out = torch.zeros(
            (tree_w, tree_plan.max_anc), dtype=torch.uint16, device=device
        )
        merged_fused = _merge_tree_ancestors_into_selected(
            comm_sel,
            meta,
            tree_parents=tree_parents,
            tree_plan=tree_plan,
            q_mxfp4=q_packed,
            q_scales=q_scales,
            index_weights=w_bf16,
            index_k_cache=tree_cache,
            committed_scores=comm_scores,
            anc_scores_ord_out=anc_ord_out,
        )
        merged_fallback = _merge_tree_ancestors_into_selected(
            comm_sel,
            meta,
            tree_parents=tree_parents,
            tree_plan=tree_plan,
            q_mxfp4=q_packed,
            q_scales=q_scales,
            index_weights=w_bf16,
            index_k_cache=tree_cache,
            committed_scores=None,
        )
        assert torch.equal(merged_fused, merged_fallback), (
            f"fused vs fallback mismatch for committed={committed_len} scale={scale_label}"
        )

        # Spot-check against stock b12x on independent causal branches.
        check_toks = sorted({0, tree_w // 2, tree_w - 1})
        for tok in check_toks:
            acnt = anc_c_cpu[tok]
            if acnt > 0:
                branch_keys = torch.stack(
                    [staged_keys[phys_to_tok[anc_p_cpu[tok][k]]] for k in range(acnt)],
                    dim=0,
                )
                ref_slots = torch.arange(
                    committed_len,
                    committed_len + acnt,
                    dtype=torch.int64,
                    device=device,
                )
                ref_sel.write_keys(branch_keys, ref_slots)
            ref_len = torch.tensor(
                [committed_len + acnt], dtype=torch.int32, device=device
            )
            expected = (
                ref_sel(
                    q_bf16[tok : tok + 1],
                    w_bf16[tok : tok + 1],
                    pt_req,
                    ref_len,
                    ref_len,
                )[0]
                .cpu()
                .tolist()
            )
            anc_map = {anc_l_cpu[tok][k]: committed_len + k for k in range(acnt)}
            got = [anc_map.get(v, v) for v in merged_fused[tok].cpu().tolist()]
            got_valid = [v for v in got if v >= 0]
            exp_valid = [v for v in expected if v >= 0]
            assert got_valid == sorted(set(got_valid))
            assert len(got_valid) == len(exp_valid)
            if got != expected:
                all_ord = _exact_mxfp4_ordered_scores(
                    q_packed[tok],
                    q_scales[tok],
                    ref_cache,
                    page_size,
                    committed_len + acnt,
                    w_bf16[tok],
                )
                assert sorted(all_ord[v] for v in got_valid) == sorted(
                    all_ord[v] for v in exp_valid
                )
            if committed_len + acnt > 512 and acnt > 0:
                all_ord = _exact_mxfp4_ordered_scores(
                    q_packed[tok],
                    q_scales[tok],
                    ref_cache,
                    page_size,
                    committed_len + acnt,
                    w_bf16[tok],
                )
                got_anc_ord = anc_ord_out[tok, :acnt].cpu().tolist()
                exp_anc_ord = [all_ord[committed_len + k] for k in range(acnt)]
                assert got_anc_ord == exp_anc_ord


def test_tree_merge_kernel_register_pressure():
    """Verify both tree-merge scoring kernels stay well below 96 registers/thread with zero spills."""
    device = torch.device("cuda")
    tokens, max_anc, page_size = 8, 8, 64
    sel = (
        torch.arange(512, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(tokens, 512)
        .contiguous()
    )
    cscores = torch.ones((tokens, 512), dtype=torch.float32, device=device)
    out = torch.empty_like(sel)
    anc_out = torch.empty((tokens, max_anc), dtype=torch.uint16, device=device)
    pos = torch.arange(32768, 32768 + tokens, dtype=torch.int64, device=device)
    reqs = torch.zeros((tokens,), dtype=torch.int32, device=device)
    pt = torch.arange(16, dtype=torch.int32, device=device).unsqueeze(0)
    clen = torch.full((tokens,), 1024, dtype=torch.int32, device=device)
    anc_l = (
        torch.arange(1024, 1024 + max_anc, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(tokens, max_anc)
        .contiguous()
    )
    anc_p = (
        torch.arange(max_anc, dtype=torch.int64, device=device)
        .unsqueeze(0)
        .expand(tokens, max_anc)
        .contiguous()
    )
    anc_c = torch.full((tokens,), 4, dtype=torch.int32, device=device)
    q_u8 = torch.zeros((tokens, 32, 64), dtype=torch.uint8, device=device)
    qs_u8 = torch.full((tokens, 32, 4), 127, dtype=torch.uint8, device=device)
    iw = torch.ones((tokens, 32), dtype=torch.bfloat16, device=device)
    cache = torch.zeros((16, page_size * 68), dtype=torch.uint8, device=device)
    scores_ord = torch.empty((tokens, 17 * 32), dtype=torch.uint16, device=device)

    compiled_score = _score_tree_merge_candidates_kernel[(tokens, 17)](
        sel,
        pos,
        reqs,
        pt,
        clen,
        anc_p,
        anc_c,
        q_u8,
        qs_u8,
        iw,
        cache,
        scores_ord,
        16,
        SEL_IN_STRIDE=512,
        PT_STRIDE=16,
        MAX_BLOCKS=16,
        ANC_P_STRIDE=max_anc,
        QM_S0=q_u8.stride(0),
        QM_S1=q_u8.stride(1),
        QS_S0=qs_u8.stride(0),
        QS_S1=qs_u8.stride(1),
        IW_STRIDE=32,
        CACHE_STRIDE=cache.stride(0),
        OUT_SCORE_STRIDE=scores_ord.stride(0),
        PAGE_SIZE=page_size,
        MAX_ANC=max_anc,
        num_warps=4,
    )
    compiled_fused = _fused_score_and_merge_tree_ancestors_kernel[(tokens,)](
        sel,
        cscores,
        out,
        anc_out,
        pos,
        clen,
        anc_l,
        anc_p,
        anc_c,
        q_u8,
        qs_u8,
        iw,
        cache,
        16,
        SEL_IN_STRIDE=512,
        CSCORE_STRIDE=512,
        SEL_OUT_STRIDE=512,
        ANC_OUT_STRIDE=max_anc,
        ANC_L_STRIDE=max_anc,
        ANC_P_STRIDE=max_anc,
        QM_S0=q_u8.stride(0),
        QM_S1=q_u8.stride(1),
        QS_S0=qs_u8.stride(0),
        QS_S1=qs_u8.stride(1),
        IW_STRIDE=32,
        CACHE_STRIDE=cache.stride(0),
        PAGE_SIZE=page_size,
        MAX_ANC=max_anc,
        ANC_TILE=16,
        SAVE_ANC_SCORES=True,
        num_warps=4,
    )
    torch.cuda.synchronize()
    assert compiled_score.n_regs <= 96 and compiled_score.n_spills == 0
    assert compiled_fused.n_regs <= 96 and compiled_fused.n_spills == 0


def test_fused_tree_merge_cuda_graph_and_fake_tensor():
    """Verify CUDA graph replay across 0K and 32K lengths plus FakeTensor tracing of fused merge."""
    device = torch.device("cuda")
    torch.manual_seed(77)
    tree_w, ratio, page_size = 8, 2, 64
    max_keys = 2048
    n_pages = max_keys // page_size + 4
    cache = torch.zeros((n_pages, page_size * 68), dtype=torch.uint8, device=device)
    pt_req = torch.arange(n_pages, dtype=torch.int32, device=device).unsqueeze(0)
    pt_tok = pt_req.expand(tree_w, n_pages).contiguous()

    positions, tree_parents = _make_tree_chain(tree_w, 16 * ratio + 1, device)
    starts = torch.tensor([16 * ratio + 1], dtype=torch.int64, device=device)
    qsl = torch.tensor([0, tree_w], dtype=torch.int32, device=device)
    reqs = torch.zeros((tree_w,), dtype=torch.int32, device=device)
    meta = SimpleNamespace(
        positions=positions,
        starts=starts,
        query_start_loc=qsl,
        page_table=pt_req,
        requests=reqs,
        max_query_tokens=tree_w,
    )
    q_bf16 = torch.randn((tree_w, 32, 128), dtype=torch.bfloat16, device=device)
    w_bf16 = torch.randn((tree_w, 32), dtype=torch.bfloat16, device=device) * 0.25
    sel_out = torch.empty((tree_w, 512), dtype=torch.int32, device=device)

    sess = _new_session(device, "m1-graph")
    arena = ScratchArena(device)
    clen_decl = torch.full((tree_w,), 16, dtype=torch.int32, device=device)
    act_decl = torch.tensor([16], dtype=torch.int32, device=device)
    selector = PreparedMXFP4Indexer(
        q_bf16,
        w_bf16,
        cache,
        pt_req,
        clen_decl,
        act_decl,
        sel_out,
        page_size=page_size,
        session=sess,
        name="sel",
        workspace=arena,
        request_ids=reqs,
        token_pages=pt_tok,
        mode="decode",
    ).functional(session=sess)
    sess.tune()

    keys = torch.randn((max_keys, 128), dtype=torch.bfloat16, device=device)
    selector.write_keys(keys, torch.arange(max_keys, dtype=torch.int64, device=device))

    def step():
        plan = _build_tree_global_kv_geometry(
            meta, ratio=ratio, tree_parents=tree_parents, scratch_page_id=n_pages - 1
        )
        use_req = selector.uses_multiquery
        s_out, s_sc, _, (qp, qs), _, _ = _run_selector_with_scores(
            selector,
            q_bf16,
            w_bf16,
            pt_req if use_req else pt_tok,
            plan.committed_lengths,
            plan.active_width,
            request_ids=reqs if use_req else None,
            token_pages=pt_tok if use_req else None,
        )
        return _merge_tree_ancestors_into_selected(
            s_out,
            meta,
            tree_parents=tree_parents,
            tree_plan=plan,
            q_mxfp4=qp,
            q_scales=qs,
            index_weights=w_bf16,
            index_k_cache=cache,
            committed_scores=s_sc,
        )

    # Warmup & capture at 0K regime.
    eager_0k = step()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        graph_out = step()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(graph_out, eager_0k)

    # Replay the SAME captured graph at >512 saturated regime.
    new_pos, _ = _make_tree_chain(tree_w, 1500 * ratio + 1, device)
    positions.copy_(new_pos)
    starts.fill_(1500 * ratio + 1)
    g.replay()
    torch.cuda.synchronize()
    eager_sat = step()
    # b12x parallel emit can break exact BF16 cutoff ties across launch order; verify exact score multiset & ordering.
    _build_tree_global_kv_geometry(
        meta, ratio=ratio, tree_parents=tree_parents, scratch_page_id=n_pages - 1
    )
    q_p_ref = torch.empty((tree_w, 32, 64), dtype=torch.uint8, device=device)
    q_s_ref = torch.empty((tree_w, 32, 4), dtype=torch.uint8, device=device)
    _index_quantize(q_bf16, q_p_ref, q_s_ref, selector.plan.handle)
    for tok in range(tree_w):
        got_l = [v for v in graph_out[tok].cpu().tolist() if v >= 0]
        exp_l = [v for v in eager_sat[tok].cpu().tolist() if v >= 0]
        assert got_l == sorted(set(got_l)) and len(got_l) == len(exp_l) == 512
        if got_l != exp_l:
            all_ord = _exact_mxfp4_ordered_scores(
                q_p_ref[tok], q_s_ref[tok], cache, page_size, max_keys, w_bf16[tok]
            )
            got_sc = sorted(all_ord[v] for v in got_l if v < max_keys)
            exp_sc = sorted(all_ord[v] for v in exp_l if v < max_keys)
            assert got_sc == exp_sc

    # FakeTensor tracing of custom op and merge wrapper.
    with FakeTensorMode(allow_non_fake_inputs=True):
        f_q = torch.empty((tree_w, 32, 64), dtype=torch.uint8, device=device)
        f_qs = torch.empty((tree_w, 32, 4), dtype=torch.uint8, device=device)
        f_w = torch.empty((tree_w, 32), dtype=torch.bfloat16, device=device)
        f_cache = torch.empty(
            (n_pages, page_size * 68), dtype=torch.uint8, device=device
        )
        f_pt = torch.empty((1, n_pages), dtype=torch.int32, device=device)
        f_len = torch.empty((tree_w,), dtype=torch.int32, device=device)
        f_act = torch.empty((1,), dtype=torch.int32, device=device)
        f_out = torch.empty((tree_w, 512), dtype=torch.int32, device=device)
        f_sc = torch.empty((tree_w, 512), dtype=torch.float32, device=device)
        f_scratch = torch.empty(
            selector.scratch_layout[0][0],
            dtype=selector.scratch_layout[0][1],
            device=device,
        )
        f_req = torch.empty((tree_w,), dtype=torch.int32, device=device)
        _dispatch_mxfp4_select(
            f_q,
            f_qs,
            f_w,
            f_cache,
            f_pt,
            f_len,
            f_act,
            f_out,
            f_scratch,
            None,
            None,
            None,
            None,
            f_req,
            selector.plan.handle,
            output_scores=f_sc,
        )
        assert f_out.shape == (tree_w, 512) and f_sc.shape == (tree_w, 512)


# ---------------------------------------------------------------------------
# Layer 20 >16K hierarchical newest-block pinning
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("committed_len", [16376, 16383, 16384, 16390, 32768])
def test_layer20_hierarchical_newest_block_pinning_exact(committed_len: int):
    """Verify candidate-source >16K newest-block pinning matches stock b12x committed candidates exactly."""
    device = torch.device("cuda")
    torch.manual_seed(2026 + committed_len)
    page_size = 128  # ratio=1 (layer 20)
    anc_cnt_list = [1, 2, 3, 4, 8, 9, 10, 12]
    tree_w = len(anc_cnt_list)
    max_anc = max(anc_cnt_list)
    max_total = committed_len + max_anc

    n_comm_pages = (max_total + page_size - 1) // page_size + 2
    scratch_page_id = n_comm_pages
    total_pages = scratch_page_id + 2
    cache = torch.zeros((total_pages, page_size * 68), dtype=torch.uint8, device=device)
    ref_cache = torch.zeros(
        (total_pages, page_size * 68), dtype=torch.uint8, device=device
    )
    pt_req = torch.arange(total_pages, dtype=torch.int32, device=device).unsqueeze(0)
    pt_tok = pt_req.expand(tree_w, total_pages).contiguous()

    q_bf16 = torch.randn((tree_w, 32, 128), dtype=torch.bfloat16, device=device)
    w_bf16 = (
        torch.randn((tree_w, 32), dtype=torch.bfloat16, device=device) * 0.25
    ).contiguous()
    sel_out = torch.empty((tree_w, 512), dtype=torch.int32, device=device)
    cand_out = torch.empty((tree_w, 16384), dtype=torch.int32, device=device)
    cnt_out = torch.empty((tree_w,), dtype=torch.int32, device=device)
    ref_sel_out = torch.empty((tree_w, 512), dtype=torch.int32, device=device)
    ref_cand_out = torch.empty((tree_w, 16384), dtype=torch.int32, device=device)
    ref_cnt_out = torch.empty((tree_w,), dtype=torch.int32, device=device)

    clen_t = torch.full((tree_w,), committed_len, dtype=torch.int32, device=device)
    act_t = torch.tensor([committed_len], dtype=torch.int32, device=device)
    reqs = torch.zeros((tree_w,), dtype=torch.int32, device=device)
    anc_counts = torch.tensor(anc_cnt_list, dtype=torch.int32, device=device)
    ref_vis = clen_t + anc_counts
    ref_act = torch.tensor([max_total], dtype=torch.int32, device=device)
    pos = torch.arange(
        committed_len, committed_len + tree_w, dtype=torch.int64, device=device
    )

    sess = _new_session(device, f"m2-{committed_len}")
    arena = ScratchArena(device)
    l20_sel = PreparedMXFP4Indexer(
        q_bf16,
        w_bf16,
        cache,
        pt_req,
        clen_t,
        act_t,
        sel_out,
        page_size=page_size,
        session=sess,
        name="l20_tree",
        workspace=arena,
        candidates_out=cand_out,
        counts_out=cnt_out,
        request_ids=reqs,
        token_pages=pt_tok,
        mode="decode",
    ).functional(session=sess)
    # Prepare l20_ref with the same multi-query decode geometry as l20_sel so both
    # select MultiQueryHierarchicalMXFP4 on SM120 and SM121 (on SM121, 1-row
    # request_ids=None dispatches to streaming HierarchicalFusedMXFP4, which uses
    # truncated FP32>>16 binning and concurrent _smem_xadd boundary tie-breaks).
    l20_ref = PreparedMXFP4Indexer(
        q_bf16,
        w_bf16,
        ref_cache,
        pt_req,
        ref_vis,
        ref_act,
        ref_sel_out,
        page_size=page_size,
        session=sess,
        name="l20_ref",
        workspace=arena,
        candidates_out=ref_cand_out,
        counts_out=ref_cnt_out,
        request_ids=reqs,
        token_pages=pt_tok,
        mode="decode",
    ).functional(session=sess)
    sess.tune()

    # Populate committed keys (chunked to keep peak memory small).
    for off in range(0, committed_len, 4096):
        end = min(committed_len, off + 4096)
        k_chunk = torch.randn((end - off, 128), dtype=torch.bfloat16, device=device)
        l20_sel.write_keys(
            k_chunk, torch.arange(off, end, dtype=torch.int64, device=device)
        )
    ref_cache.copy_(cache)

    # Stage 12 ancestor keys on the scratch page; each token tok sees anc_cnt_list[tok] of them.
    anc_keys = torch.randn((max_anc, 128), dtype=torch.bfloat16, device=device) * 1.8
    anc_phys_base = scratch_page_id * page_size
    anc_phys_slots_1d = torch.arange(
        anc_phys_base, anc_phys_base + max_anc, dtype=torch.int64, device=device
    )
    l20_sel.write_keys(anc_keys, anc_phys_slots_1d)
    l20_ref.write_keys(
        anc_keys,
        torch.arange(
            committed_len, committed_len + max_anc, dtype=torch.int64, device=device
        ),
    )

    anc_logical = torch.full((tree_w, max_anc), -1, dtype=torch.int32, device=device)
    anc_physical = torch.full((tree_w, max_anc), -1, dtype=torch.int64, device=device)
    for tok, ac in enumerate(anc_cnt_list):
        anc_logical[tok, :ac] = torch.arange(
            anc_phys_base, anc_phys_base + ac, dtype=torch.int32, device=device
        )
        anc_physical[tok, :ac] = anc_phys_slots_1d[:ac]

    tree_plan = SimpleNamespace(
        ratio=1,
        committed_lengths=clen_t,
        anc_logical_slots=anc_logical,
        anc_physical_slots=anc_physical,
        anc_counts=anc_counts,
        max_anc=max_anc,
    )
    meta = SimpleNamespace(positions=pos, page_table=pt_req, requests=reqs)

    use_req = l20_sel.uses_multiquery
    c_sel, c_scores, c_scratch, (q_p, q_s), cands, cnts = _run_selector_with_scores(
        l20_sel,
        q_bf16,
        w_bf16,
        pt_req if use_req else pt_tok,
        clen_t,
        act_t,
        request_ids=reqs if use_req else None,
        token_pages=pt_tok if use_req else None,
    )
    anc_ord = torch.empty((tree_w, max_anc), dtype=torch.uint16, device=device)
    _merge_tree_ancestors_into_selected(
        c_sel,
        meta,
        tree_parents=None,
        tree_plan=tree_plan,
        q_mxfp4=q_p,
        q_scales=q_s,
        index_weights=w_bf16,
        index_k_cache=cache,
        committed_scores=c_scores,
        anc_scores_ord_out=anc_ord,
    )
    _pin_tree_candidates(
        cands,
        cnts,
        c_scratch,
        anc_ord,
        pos,
        reqs,
        pt_req,
        clen_t,
        anc_counts,
        q_p,
        q_s,
        w_bf16,
        cache,
        page_size,
        max_anc,
        l20_sel.plan.handle,
    )

    use_ref_req = l20_ref.uses_multiquery
    assert use_ref_req == use_req, (
        f"c_len={committed_len}: l20_ref uses_multiquery={use_ref_req} != l20_sel {use_req}"
    )
    _, exp_cands_all, exp_cnt_all = l20_ref(
        q_bf16,
        w_bf16,
        pt_req if use_ref_req else pt_tok,
        ref_vis,
        ref_act,
        request_ids=reqs if use_ref_req else None,
        token_pages=pt_tok if use_ref_req else None,
    )
    for tok, ac in enumerate(anc_cnt_list):
        exp_committed = [
            v
            for v in exp_cands_all[tok, : int(exp_cnt_all[tok].item())].cpu().tolist()
            if 0 <= v < committed_len
        ]
        got_cnt = int(cnts[tok].item())
        got_committed = cands[tok, :got_cnt].cpu().tolist()
        assert got_cnt == len(exp_committed), (
            f"c_len={committed_len} tok={tok} ac={ac}: count {got_cnt} vs {len(exp_committed)}"
        )
        assert got_committed == exp_committed, (
            f"c_len={committed_len} tok={tok} ac={ac}: diff "
            f"only_got={set(got_committed) - set(exp_committed)} "
            f"only_exp={set(exp_committed) - set(got_committed)}"
        )


def test_layer20_pin_tree_candidates_cuda_graph_and_fake_tensor():
    """Verify CUDA graph capture/replay across 0K and >16K plus FakeTensor tracing for _pin_tree_candidates."""
    device = torch.device("cuda")
    torch.manual_seed(99)
    page_size, tree_w, max_anc = 128, 4, 8
    max_len = 16400
    n_pages = max_len // page_size + 4
    cache = torch.zeros((n_pages, page_size * 68), dtype=torch.uint8, device=device)
    pt_req = torch.arange(n_pages, dtype=torch.int32, device=device).unsqueeze(0)
    pt_tok = pt_req.expand(tree_w, n_pages).contiguous()
    q_bf16 = torch.randn((tree_w, 32, 128), dtype=torch.bfloat16, device=device)
    w_bf16 = torch.randn((tree_w, 32), dtype=torch.bfloat16, device=device) * 0.25
    sel_out = torch.empty((tree_w, 512), dtype=torch.int32, device=device)
    cand_out = torch.empty((tree_w, 16384), dtype=torch.int32, device=device)
    cnt_out = torch.empty((tree_w,), dtype=torch.int32, device=device)
    clen = torch.full((tree_w,), 16384, dtype=torch.int32, device=device)
    act = torch.tensor([16384], dtype=torch.int32, device=device)
    reqs = torch.zeros((tree_w,), dtype=torch.int32, device=device)
    pos = torch.arange(16384, 16384 + tree_w, dtype=torch.int64, device=device)
    anc_cnt = torch.tensor([1, 2, 4, 8], dtype=torch.int32, device=device)
    anc_base = (n_pages - 1) * page_size
    anc_l = (
        torch.arange(anc_base, anc_base + max_anc, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(tree_w, max_anc)
        .contiguous()
    )
    anc_p = anc_l.to(torch.int64)

    sess = _new_session(device, "m2-graph")
    arena = ScratchArena(device)
    l20_sel = PreparedMXFP4Indexer(
        q_bf16,
        w_bf16,
        cache,
        pt_req,
        clen,
        act,
        sel_out,
        page_size=page_size,
        session=sess,
        name="l20_g",
        workspace=arena,
        candidates_out=cand_out,
        counts_out=cnt_out,
        request_ids=reqs,
        token_pages=pt_tok,
        mode="decode",
    ).functional(session=sess)
    sess.tune()

    for off in range(0, 16384, 4096):
        l20_sel.write_keys(
            torch.randn((4096, 128), dtype=torch.bfloat16, device=device),
            torch.arange(off, off + 4096, dtype=torch.int64, device=device),
        )
    l20_sel.write_keys(
        torch.randn((max_anc, 128), dtype=torch.bfloat16, device=device),
        torch.arange(anc_base, anc_base + max_anc, dtype=torch.int64, device=device),
    )

    plan_ns = SimpleNamespace(
        ratio=1,
        committed_lengths=clen,
        anc_logical_slots=anc_l,
        anc_physical_slots=anc_p,
        anc_counts=anc_cnt,
        max_anc=max_anc,
    )
    meta_ns = SimpleNamespace(positions=pos, page_table=pt_req, requests=reqs)

    def run_step():
        use_req = l20_sel.uses_multiquery
        s_out, s_sc, s_scr, (qp, qs), cands, cnts = _run_selector_with_scores(
            l20_sel,
            q_bf16,
            w_bf16,
            pt_req if use_req else pt_tok,
            clen,
            act,
            request_ids=reqs if use_req else None,
            token_pages=pt_tok if use_req else None,
        )
        anc_ord = torch.empty((tree_w, max_anc), dtype=torch.uint16, device=device)
        _merge_tree_ancestors_into_selected(
            s_out,
            meta_ns,
            tree_parents=None,
            tree_plan=plan_ns,
            q_mxfp4=qp,
            q_scales=qs,
            index_weights=w_bf16,
            index_k_cache=cache,
            committed_scores=s_sc,
            anc_scores_ord_out=anc_ord,
        )
        _pin_tree_candidates(
            cands,
            cnts,
            s_scr,
            anc_ord,
            pos,
            reqs,
            pt_req,
            clen,
            anc_cnt,
            qp,
            qs,
            w_bf16,
            cache,
            page_size,
            max_anc,
            l20_sel.plan.handle,
        )
        return cands, cnts

    eager_cands, eager_cnts = run_step()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_cands, g_cnts = run_step()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_cands, eager_cands) and torch.equal(g_cnts, eager_cnts)

    # Replay at 0K (early exit path in same captured graph).
    clen.fill_(16)
    act.fill_(16)
    g.replay()
    torch.cuda.synchronize()
    eager_0k_cands, eager_0k_cnts = run_step()
    assert torch.equal(g_cands, eager_0k_cands) and torch.equal(g_cnts, eager_0k_cnts)

    with FakeTensorMode():
        fc = torch.empty((tree_w, 16384), dtype=torch.int32, device=device)
        fn = torch.empty((tree_w,), dtype=torch.int32, device=device)
        fs = torch.empty(
            l20_sel.scratch_layout[0][0],
            dtype=l20_sel.scratch_layout[0][1],
            device=device,
        )
        fa = torch.empty((tree_w, max_anc), dtype=torch.uint16, device=device)
        fp = torch.empty((tree_w,), dtype=torch.int64, device=device)
        fr = torch.empty((tree_w,), dtype=torch.int32, device=device)
        fpt = torch.empty((1, n_pages), dtype=torch.int32, device=device)
        fl = torch.empty((tree_w,), dtype=torch.int32, device=device)
        fac = torch.empty((tree_w,), dtype=torch.int32, device=device)
        fq = torch.empty((tree_w, 32, 64), dtype=torch.uint8, device=device)
        fqs = torch.empty((tree_w, 32, 4), dtype=torch.uint8, device=device)
        fiw = torch.empty((tree_w, 32), dtype=torch.bfloat16, device=device)
        fcache = torch.empty(
            (n_pages, page_size * 68), dtype=torch.uint8, device=device
        )
        _pin_tree_candidates(
            fc,
            fn,
            fs,
            fa,
            fp,
            fr,
            fpt,
            fl,
            fac,
            fq,
            fqs,
            fiw,
            fcache,
            page_size,
            max_anc,
            l20_sel.plan.handle,
        )


# ---------------------------------------------------------------------------
# Zero-MEMSET fused-alpha ConcurrentAttentionAuxIndexed and p0 guard
# ---------------------------------------------------------------------------


def test_concurrent_attn_aux_indexed_fast_parity_zero_memset_and_graph(tmp_path: Path):
    """Verify _ConcurrentAttentionAuxIndexed is bit-exact, captures zero MEMSET nodes, and traces cleanly."""
    device = torch.device("cuda")
    torch.manual_seed(303)
    tokens = 8
    iw_scale = float(128**-0.5 * 32**-0.5)

    query_low = torch.randn((tokens, 1280), dtype=torch.bfloat16, device=device)
    source = torch.randn((tokens, 5120), dtype=torch.bfloat16, device=device)
    layer_angles = torch.randn((tokens, 64), dtype=torch.float32, device=device)
    index_angles = torch.randn((tokens, 64), dtype=torch.float32, device=device)

    def _make_mxfp8_weight(out_features: int, in_features: int) -> MXFP8LinearWeight:
        vals = (
            torch.randn(
                (out_features, in_features), dtype=torch.bfloat16, device=device
            )
            * 0.05
        ).to(torch.float8_e4m3fn)
        scale_rows = torch.full(
            (1, out_features, in_features // 32), 127, dtype=torch.uint8, device=device
        ).view(torch.float8_e8m0fnu)
        row_tiles = (out_features + 127) // 128
        k_tiles = (in_features + 127) // 128
        scale_mma_phys = torch.full(
            (1, row_tiles, k_tiles, 32, 4, 4), 127, dtype=torch.uint8, device=device
        )
        scale_mma = scale_mma_phys.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
        return MXFP8LinearWeight(
            weight=mxfp8.MXFP8Rows(
                values=vals, scale_rows=scale_rows, scale_mma=scale_mma
            ),
            out_features=out_features,
            in_features=in_features,
            padded_in_features=in_features,
        )

    qb_w = _make_mxfp8_weight(8192, 1280)
    iq_w = _make_mxfp8_weight(4096, 1280)
    iw_w = (
        torch.randn((32, 5120), dtype=torch.bfloat16, device=device) * 0.05
    ).contiguous()

    # Build a minimal parallel plan (dummy index cache + selector).
    page_size = 64
    cache = torch.zeros((4, page_size * 68), dtype=torch.uint8, device=device)
    pt = (
        torch.arange(4, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(tokens, 4)
        .contiguous()
    )
    lens = torch.full((tokens,), 16, dtype=torch.int32, device=device)
    act = torch.tensor([16], dtype=torch.int32, device=device)

    def build_aux(fast: bool, tag: str):
        sess = _new_session(device, tag)
        arena = ScratchArena(device)
        q_out = torch.empty((tokens, 8192), dtype=torch.bfloat16, device=device)
        iq_out = torch.empty((tokens, 4096), dtype=torch.bfloat16, device=device)
        iw_out = torch.empty((tokens, 32), dtype=torch.bfloat16, device=device)
        sel_out = torch.empty((tokens, 512), dtype=torch.int32, device=device)

        q_b = QuantizedProjection(
            query_low,
            qb_w,
            q_out,
            session=sess,
            name="qb",
            workspace=arena,
            activation_mode="auto",
        )
        iq = QuantizedProjection(
            query_low,
            iq_w,
            iq_out,
            session=sess,
            name="iq",
            workspace=arena,
            activation_mode="auto",
        )
        iw = UnquantizedProjection(
            source,
            iw_w,
            iw_out,
            session=sess,
            name="iw",
            alpha=iw_scale if fast else 1.0,
        )
        sel = PreparedMXFP4Indexer(
            iq_out.view(tokens, 32, 128),
            iw_out,
            cache,
            pt,
            lens,
            act,
            sel_out,
            page_size=page_size,
            session=sess,
            name="sel",
            workspace=arena,
            mode="decode",
        )
        cls = _ConcurrentAttentionAuxIndexed if fast else ConcurrentAttentionAux
        aux = cls(
            q_b,
            parallel_plans=(sel.plan,),
            session=sess,
            workspace=arena,
            index_query=iq,
            index_weight=iw,
            selectors=(sel,),
            selector_rows=tokens,
        ).functional(session=sess)
        sess.tune()
        return aux

    aux_ref = build_aux(False, "m3-ref")
    aux_fast = build_aux(True, "m3-fast")

    dep = torch.zeros((1,), dtype=torch.int32, device=device)

    def run_aux(aux):
        p = aux.start(query_low, source, layer_angles, index_angles=index_angles)
        iq_o, iw_o, qlist = aux.finish_indexer(p, dep)
        q_o = aux.finish(p, dep)
        return q_o, iq_o, iw_o, qlist[0][0], qlist[0][1]

    ref_q, ref_iq, ref_iw, ref_qp, ref_qs = run_aux(aux_ref)
    fast_q, fast_iq, fast_iw, fast_qp, fast_qs = run_aux(aux_fast)
    torch.cuda.synchronize()

    assert torch.equal(fast_iw, ref_iw), (
        f"iw max diff {(fast_iw - ref_iw).abs().max().item()}"
    )
    assert torch.equal(fast_iq, ref_iq)
    assert torch.equal(fast_q, ref_q)
    assert torch.equal(fast_qp, ref_qp)
    assert torch.equal(fast_qs, ref_qs)

    # Capture in CUDA Graph and inspect DOT dump to confirm zero MEMSET nodes and zero mul_ kernel.
    g = torch.cuda.CUDAGraph()
    g.enable_debug_mode()
    with torch.cuda.graph(g):
        g_q, g_iq, g_iw, g_qp, g_qs = run_aux(aux_fast)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_iw, ref_iw) and torch.equal(g_q, ref_q)

    dot_path = tmp_path / "aux_fast_graph.dot"
    g.debug_dump(str(dot_path))
    dot_text = dot_path.read_text()
    assert "MEMSET" not in dot_text.upper(), (
        f"Unexpected MEMSET node in captured graph:\n{dot_text}"
    )
    assert "vectorized_elementwise_kernel" not in dot_text, (
        f"Unexpected elementwise mul_ kernel in captured graph:\n{dot_text}"
    )

    # FakeTensor tracing check.
    with FakeTensorMode(allow_non_fake_inputs=True):
        fq = torch.empty_like(query_low)
        fs = torch.empty_like(source)
        fla = torch.empty_like(layer_angles)
        fia = torch.empty_like(index_angles)
        fdep = torch.empty_like(dep)
        fp = aux_fast.start(fq, fs, fla, index_angles=fia)
        fiq, fiw, _ = aux_fast.finish_indexer(fp, fdep)
        fqo = aux_fast.finish(fp, fdep)
        assert (
            fiw.shape == (tokens, 32)
            and fqo.shape == (tokens, 8192)
            and fiq.shape == (tokens, 4096)
        )


@pytest.mark.parametrize("ratio", [1, 2])
def test_tree_stage_p0_race_guard_scratch_vs_no_scratch(ratio: int):
    """Verify p0-shared tree staging defers index_k_cache writes to finish_stage_tree while scratch-page overlaps."""
    device = torch.device("cuda")
    torch.manual_seed(404 + ratio)
    tokens = 8
    page_size = 128 // ratio
    start_pos = 12  # shares page 0 with committed prefix
    positions, tree_parents = _make_tree_chain(tokens, start_pos, device)
    n_pages = 4
    pt = torch.arange(n_pages, dtype=torch.int32, device=device).unsqueeze(0)
    pt_tok = pt.expand(tokens, n_pages).contiguous()
    starts = torch.tensor([start_pos], dtype=torch.int64, device=device)
    qsl = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    reqs = torch.zeros((tokens,), dtype=torch.int32, device=device)
    state_rows = torch.tensor([1], dtype=torch.int64, device=device)
    live_counts = torch.tensor([tokens, 1], dtype=torch.int32, device=device)

    meta = SimpleNamespace(
        positions=positions,
        starts=starts,
        query_start_loc=qsl,
        page_table=pt,
        token_page_table=pt_tok,
        requests=reqs,
        state_rows=state_rows,
        live_counts=live_counts,
        lengths=torch.tensor([tokens], dtype=torch.int32, device=device),
        max_query_tokens=tokens,
    )
    plan_no_scratch = _build_tree_global_kv_geometry(
        meta, ratio=ratio, tree_parents=tree_parents, scratch_page_id=-1
    )
    plan_with_scratch = _build_tree_global_kv_geometry(
        meta, ratio=ratio, tree_parents=tree_parents, scratch_page_id=2
    )
    assert plan_no_scratch.uses_scratch_page is False
    assert plan_with_scratch.uses_scratch_page is True

    # Build a minimal PreparedGlobalKV + PreparedMXFP4Indexer to test start_stage_tree / finish_stage_tree.
    layer = 4 if ratio == 2 else 20
    config_text = {
        "compress_ratios": {layer: ratio},
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "compress_rope_theta": 10000.0,
        "rope_scaling": {
            "original_max_position_embeddings": 4096,
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 40.0,
        },
        "rope_dim": 64,
        "qk_rope_head_dim": 64,
    }
    latent_cache = torch.zeros(
        (n_pages, page_size * 576), dtype=torch.uint8, device=device
    )
    index_cache = torch.zeros(
        (n_pages, page_size * 68), dtype=torch.uint8, device=device
    )
    pending_v = torch.zeros((4, 512), dtype=torch.float32, device=device)
    pending_g = torch.zeros((4, 512), dtype=torch.float32, device=device)
    pending_p = torch.full((4, 1), -1, dtype=torch.int64, device=device)
    regions = {
        f"layer{layer}.pending_values": pending_v,
        f"layer{layer}.pending_gates": pending_g,
        f"layer{layer}.pending_position": pending_p,
    }
    cfg = SimpleNamespace(text=config_text)
    pool = SimpleNamespace(
        config=cfg,
        pages={
            f"layer{layer}.latent_page": latent_cache,
            f"layer{layer}.index_page": index_cache,
        },
        region=lambda k: regions[k],
    )
    rotary = CompressedRotary(cfg, device)
    indices = AttentionIndices(
        meta,
        mode="verify",
        tokens=tokens,
        page_size=128 + tokens,
        width=128,
        ratios=(ratio,),
    )
    source = torch.randn((tokens, 5120), dtype=torch.bfloat16, device=device) * 0.1
    comp_w = {
        "values": torch.randn((512, 5120), dtype=torch.bfloat16, device=device) * 0.05,
        "norm": torch.ones((512,), dtype=torch.float32, device=device),
    }
    if ratio == 2:
        comp_w["gates"] = (
            torch.randn((512, 5120), dtype=torch.bfloat16, device=device) * 0.05
        )
    weights = {
        "compressor": comp_w,
        "index_k": torch.randn((128, 512), dtype=torch.bfloat16, device=device) * 0.05,
        "index_norm": torch.ones((128,), dtype=torch.float32, device=device),
    }
    scratch = SimpleNamespace(
        index_keys=torch.empty((tokens, 128), dtype=torch.bfloat16, device=device),
        normalized_keys=torch.empty((tokens, 128), dtype=torch.bfloat16, device=device),
    )

    sess = _new_session(device, f"m3-p0-r{ratio}")
    arena = ScratchArena(device)
    gkv = PreparedGlobalKV(
        layer,
        weights,
        source,
        scratch,
        meta,
        pool,
        rotary,
        session=sess,
        name="gkv",
        indices=indices,
        deferred=True,
        workspace=arena,
        tree_verify=True,
    )
    iq_dummy = torch.randn((tokens, 32, 128), dtype=torch.bfloat16, device=device)
    iw_dummy = torch.randn((tokens, 32), dtype=torch.bfloat16, device=device)
    sel_out = torch.empty((tokens, 512), dtype=torch.int32, device=device)
    sel = PreparedMXFP4Indexer(
        iq_dummy,
        iw_dummy,
        index_cache,
        pt_tok,
        plan_no_scratch.committed_lengths,
        plan_no_scratch.active_width,
        sel_out,
        page_size=page_size,
        session=sess,
        name="idx",
        workspace=arena,
        mode="decode",
    ).functional(session=sess)
    sess.tune()

    assert gkv.supports_side_stream_tree_stage()
    side_stream = torch.cuda.Stream(device=device)
    stream_handle = int(side_stream.cuda_stream)
    dep = torch.zeros((1,), dtype=torch.int32, device=device)

    for plan in (plan_no_scratch, plan_with_scratch):
        index_cache.zero_()
        latent_cache.zero_()
        rec_ref = gkv.stage_tree(source, sel, meta, plan)
        ref_idx_cache = index_cache.clone()
        ref_lat_cache = latent_cache.clone()

        index_cache.zero_()
        latent_cache.zero_()
        pending = gkv.start_stage_tree(
            source, sel, meta, plan, stream_handle=stream_handle
        )
        side_stream.synchronize()
        if not plan.uses_scratch_page:
            # Before finish_stage_tree, index_cache MUST remain untouched on shared page p0!
            assert torch.all(index_cache == 0), (
                "index_cache was mutated concurrently on shared page p0"
            )
        rec_ov = gkv.finish_stage_tree(pending, dep)
        torch.cuda.synchronize()
        assert torch.equal(index_cache, ref_idx_cache)
        assert torch.equal(latent_cache, ref_lat_cache)
        assert torch.equal(rec_ov.stage_physical_slots, rec_ref.stage_physical_slots)

        # Verify CUDA graph capture/replay for both p0-deferred and scratch-page overlapped paths.
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            p_g = gkv.start_stage_tree(
                source, sel, meta, plan, stream_handle=stream_handle
            )
            gkv.finish_stage_tree(p_g, dep)
        index_cache.zero_()
        latent_cache.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(index_cache, ref_idx_cache)
        assert torch.equal(latent_cache, ref_lat_cache)

    # Verify FakeTensor tracing of start_stage_tree + finish_stage_tree for both modes.
    with FakeTensorMode(allow_non_fake_inputs=True):
        f_src = torch.empty_like(source)
        f_dep = torch.empty_like(dep)
        for plan in (plan_no_scratch, plan_with_scratch):
            f_p = gkv.start_stage_tree(
                f_src, sel, meta, plan, stream_handle=stream_handle
            )
            gkv.finish_stage_tree(f_p, f_dep)


# ---------------------------------------------------------------------------
# Fused and overlapped tree Engram publication
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world_size", [1, 4])
def test_fused_and_async_tree_engram_exact_parity_tp1_tp4(world_size: int):
    """Verify fused sync and async overlapped tree Engram match reference b12x hashing bit-for-bit."""
    device = torch.device("cuda")
    torch.manual_seed(505 + world_size * 10)
    vocab_size, comp_vocab = 4096, 2048
    token_map = tuple(i % comp_vocab for i in range(vocab_size))
    geometry = b12x_engram.build_geometry(
        layer_ids=(1, 14), base_table_size=1000, compressed_vocab_size=comp_vocab
    )

    B, W = 2, 8
    tokens = B * W
    staged_heads = 24 // world_size if world_size > 1 else 24
    shard = TensorParallelShard(rank=1 if world_size > 1 else 0, world_size=world_size)
    frame = torch.zeros((1,), dtype=torch.int32, device=device)
    timings = ReadinessTimings.allocate(frame, 2)
    seq = torch.tensor([77], dtype=torch.int64, device=device)

    inputs, mailboxes, prefetch_mbs, row_mapping = {}, {}, {}, {}
    for idx, layer in enumerate(geometry.layer_ids):
        rows = geometry.num_embeddings[idx]
        part = EmbeddingHeadPartition.for_rank(
            geometry.offsets[idx], rows, shard.rank, world_size
        )
        row_mapping[layer] = torch.tensor(
            part.row_mapping, dtype=torch.int64, device=device
        )
        inputs[layer] = EngramInputs.allocate(
            tokens, device, timings=timings, interval=idx, heads=staged_heads
        )
        mailboxes[layer] = SimpleNamespace(
            device_view=torch.zeros(
                (tokens * staged_heads + 1,), dtype=torch.int64, device=device
            )
        )
        prefetch_mbs[layer] = SimpleNamespace(
            device_view=torch.zeros(
                (tokens * staged_heads + 2,), dtype=torch.int64, device=device
            )
        )

    tables = Tables(
        geometry=geometry,
        token_map=token_map,
        sources={},
        inputs=inputs,
        mailboxes=mailboxes,
        sequence=seq,
        shard=shard,
        row_mapping=row_mapping,
        columns=torch.arange(staged_heads * 256, dtype=torch.int64, device=device),
        prefetch_mailboxes=prefetch_mbs,
    )
    token_ids = torch.randint(
        0, vocab_size + 50, (tokens,), dtype=torch.int64, device=device
    )
    token_ids[3] = -1
    token_ids[11] = vocab_size + 7
    starts = torch.tensor([1, 50], dtype=torch.int64, device=device)
    qsl = torch.tensor([0, W, 2 * W], dtype=torch.int32, device=device)
    live_counts = torch.tensor([tokens - 2, B], dtype=torch.int32, device=device)
    state_rows = torch.tensor([1, 2], dtype=torch.int64, device=device)
    tree_parents = torch.tensor(
        [-1, 0, 1, 1, 2, 3, 4, 0, -1, 0, 0, 1, 2, 3, 4, 5],
        dtype=torch.int32,
        device=device,
    )
    engram_hist = torch.randint(0, vocab_size, (4, 3), dtype=torch.int64, device=device)
    pool = SimpleNamespace(region=lambda name: engram_hist)
    meta = SimpleNamespace(
        token_ids=token_ids,
        starts=starts,
        query_start_loc=qsl,
        live_counts=live_counts,
        state_rows=state_rows,
        requests=torch.tensor([0] * W + [1] * W, dtype=torch.int32, device=device),
        lengths=torch.tensor([W, W - 2], dtype=torch.int32, device=device),
    )

    sess = _new_session(device, f"m4-{world_size}")
    ptr = PreparedTableRequests(
        tables, meta, pool, session=sess, name="engram_req", tree_verify=True
    )
    sess.tune()

    # 1. Compute reference by disabling the fused fast path on a shallow check.
    ptr._tree_fused_ready = False
    raw_ref = ptr.publish_tree_early(
        token_ids=token_ids,
        tree_parents=tree_parents,
        starts=starts,
        state_rows=state_rows,
        requests=meta.requests,
        query_start_loc=qsl,
        live_counts=live_counts,
    )
    ref_hashes = [inputs[lid].hashes.clone() for lid in geometry.layer_ids]
    ref_mbs = [mailboxes[lid].device_view.clone() for lid in geometry.layer_ids]

    # 2. Verify fused synchronous publish_tree_early.
    ptr._tree_fused_ready = True
    for lid in geometry.layer_ids:
        inputs[lid].hashes.fill_(-999)
        mailboxes[lid].device_view.fill_(-999)
    raw_fused = ptr.publish_tree_early(
        token_ids=token_ids,
        tree_parents=tree_parents,
        starts=starts,
        state_rows=state_rows,
        requests=meta.requests,
        query_start_loc=qsl,
        live_counts=live_counts,
    )
    assert torch.equal(raw_fused, raw_ref)
    for i, lid in enumerate(geometry.layer_ids):
        assert torch.equal(inputs[lid].hashes, ref_hashes[i])
        assert torch.equal(mailboxes[lid].device_view, ref_mbs[i])

    # 3. Verify async start_publish_tree_engram + join_publish_tree_engram on auxiliary stream.
    aux_stream = torch.cuda.Stream(device=device)
    aux_handle = int(aux_stream.cuda_stream)
    for lid in geometry.layer_ids:
        inputs[lid].hashes.fill_(-777)
        mailboxes[lid].device_view.fill_(-777)
    dep = torch.zeros((1,), dtype=torch.int32, device=device)
    pending = ptr.start_publish_tree_engram(
        token_ids=token_ids,
        tree_parents=tree_parents,
        starts=starts,
        state_rows=state_rows,
        auxiliary_stream_handle=aux_handle,
        requests=meta.requests,
        query_start_loc=qsl,
        live_counts=live_counts,
    )
    raw_async = ptr.join_publish_tree_engram(pending, dep)
    torch.cuda.synchronize()
    assert torch.equal(raw_async, raw_ref)
    for i, lid in enumerate(geometry.layer_ids):
        assert torch.equal(inputs[lid].hashes, ref_hashes[i])
        assert torch.equal(mailboxes[lid].device_view, ref_mbs[i])

    # 4. Verify lookahead + async publish preserves lookahead publication before real release.
    la_tokens = torch.randint(
        0, vocab_size, (tokens,), dtype=torch.int64, device=device
    )
    la_lens = torch.tensor([W, W], dtype=torch.int32, device=device)
    for lid in geometry.layer_ids:
        prefetch_mbs[lid].device_view.zero_()
    pending_la = ptr.start_publish_tree_engram(
        token_ids=token_ids,
        tree_parents=tree_parents,
        starts=starts,
        state_rows=state_rows,
        auxiliary_stream_handle=aux_handle,
        requests=meta.requests,
        query_start_loc=qsl,
        live_counts=live_counts,
        lengths=meta.lengths,
        lookahead_token_ids=la_tokens,
        lookahead_query_lengths=la_lens,
    )
    ptr.join_publish_tree_engram(pending_la, dep)
    torch.cuda.synchronize()
    for lid in geometry.layer_ids:
        assert int(prefetch_mbs[lid].device_view[-1].item()) == 77
        assert int(mailboxes[lid].device_view[-1].item()) == 77


def test_async_tree_engram_cuda_graph_overlap_and_fake_tensor():
    """Verify async tree Engram hides behind main-stream Layer 0 work in CUDA Graph and traces under FakeTensor."""
    device = torch.device("cuda")
    torch.manual_seed(606)
    vocab_size, comp_vocab = 4096, 2048
    token_map = tuple(i % comp_vocab for i in range(vocab_size))
    geometry = b12x_engram.build_geometry(
        layer_ids=(1, 14), base_table_size=1000, compressed_vocab_size=comp_vocab
    )
    B, W, world_size = 1, 8, 4
    tokens = B * W
    staged_heads = 24 // world_size
    shard = TensorParallelShard(rank=0, world_size=world_size)
    frame = torch.zeros((1,), dtype=torch.int32, device=device)
    timings = ReadinessTimings.allocate(frame, 2)
    seq = torch.tensor([1], dtype=torch.int64, device=device)

    inputs, mailboxes, row_mapping = {}, {}, {}
    for idx, layer in enumerate(geometry.layer_ids):
        rows = geometry.num_embeddings[idx]
        part = EmbeddingHeadPartition.for_rank(
            geometry.offsets[idx], rows, shard.rank, world_size
        )
        row_mapping[layer] = torch.tensor(
            part.row_mapping, dtype=torch.int64, device=device
        )
        inputs[layer] = EngramInputs.allocate(
            tokens, device, timings=timings, interval=idx, heads=staged_heads
        )
        mailboxes[layer] = SimpleNamespace(
            device_view=torch.zeros(
                (tokens * staged_heads + 1,), dtype=torch.int64, device=device
            )
        )

    tables = Tables(
        geometry=geometry,
        token_map=token_map,
        sources={},
        inputs=inputs,
        mailboxes=mailboxes,
        sequence=seq,
        shard=shard,
        row_mapping=row_mapping,
        columns=torch.arange(staged_heads * 256, dtype=torch.int64, device=device),
    )
    token_ids = torch.randint(
        0, vocab_size, (tokens,), dtype=torch.int64, device=device
    )
    starts = torch.tensor([64], dtype=torch.int64, device=device)
    qsl = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    live_counts = torch.tensor([tokens, B], dtype=torch.int32, device=device)
    state_rows = torch.tensor([1], dtype=torch.int64, device=device)
    tree_parents = torch.tensor(
        [-1, 0, 1, 2, 0, 4, 5, 1], dtype=torch.int32, device=device
    )
    engram_hist = torch.randint(0, vocab_size, (4, 3), dtype=torch.int64, device=device)
    pool = SimpleNamespace(region=lambda name: engram_hist)
    meta = SimpleNamespace(
        token_ids=token_ids,
        starts=starts,
        query_start_loc=qsl,
        live_counts=live_counts,
        state_rows=state_rows,
        requests=torch.zeros((tokens,), dtype=torch.int32, device=device),
        lengths=torch.tensor([tokens], dtype=torch.int32, device=device),
    )

    sess = _new_session(device, "m4-graph")
    ptr = PreparedTableRequests(
        tables, meta, pool, session=sess, name="engram_g", tree_verify=True
    )
    sess.tune()

    aux_stream = torch.cuda.Stream(device=device)
    aux_handle = int(aux_stream.cuda_stream)
    # Dummy Layer 0 main-stream compute (~80-120 us).
    a = torch.randn((512, 1024), dtype=torch.bfloat16, device=device)
    b = torch.randn((1024, 1024), dtype=torch.bfloat16, device=device)
    c = torch.empty((512, 1024), dtype=torch.bfloat16, device=device)

    # Warmup and capture overlapped graph.
    def step_overlap():
        pend = ptr.start_publish_tree_engram(
            token_ids=token_ids,
            tree_parents=tree_parents,
            starts=starts,
            state_rows=state_rows,
            auxiliary_stream_handle=aux_handle,
            query_start_loc=qsl,
            live_counts=live_counts,
            anchors=(a,),
        )
        torch.matmul(a, b, out=c)
        return ptr.join_publish_tree_engram(pend, c)

    step_overlap()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_raw = step_overlap()

    # Mutate tokens and sequence number and replay.
    token_ids.copy_(
        torch.randint(0, vocab_size, (tokens,), dtype=torch.int64, device=device)
    )
    seq.fill_(99)
    g.replay()
    torch.cuda.synchronize()
    got_mbs = [mailboxes[lid].device_view.clone() for lid in geometry.layer_ids]
    got_raw = g_raw.clone()

    # Verify against fresh synchronous publish on the mutated tokens.
    ref_raw = ptr.publish_tree_early(
        token_ids=token_ids,
        tree_parents=tree_parents,
        starts=starts,
        state_rows=state_rows,
        query_start_loc=qsl,
        live_counts=live_counts,
    )
    assert torch.equal(got_raw, ref_raw)
    for i, lid in enumerate(geometry.layer_ids):
        assert torch.equal(got_mbs[i], mailboxes[lid].device_view)
        assert int(got_mbs[i][-1].item()) == 99

    # FakeTensor tracing of sync and async start/join.
    with FakeTensorMode(allow_non_fake_inputs=True):
        f_tok = torch.empty_like(token_ids)
        f_par = torch.empty_like(tree_parents)
        f_st = torch.empty_like(starts)
        f_sr = torch.empty_like(state_rows)
        f_qsl = torch.empty_like(qsl)
        f_lc = torch.empty_like(live_counts)
        f_c = torch.empty_like(c)
        f_raw1 = ptr.publish_tree_early(
            token_ids=f_tok,
            tree_parents=f_par,
            starts=f_st,
            state_rows=f_sr,
            query_start_loc=f_qsl,
            live_counts=f_lc,
        )
        f_pend = ptr.start_publish_tree_engram(
            token_ids=f_tok,
            tree_parents=f_par,
            starts=f_st,
            state_rows=f_sr,
            auxiliary_stream_handle=aux_handle,
            query_start_loc=f_qsl,
            live_counts=f_lc,
        )
        f_raw2 = ptr.join_publish_tree_engram(f_pend, f_c)
        assert f_raw1.shape == (B, 3) and f_raw2.shape == (B, 3)
