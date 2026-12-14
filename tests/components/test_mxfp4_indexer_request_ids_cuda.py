# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA-graph parity and zero-allocation checks for MXFP4 request page tables."""

import os

import pytest
import torch

from hyperflare_recipes.components import mxfp4_indexer
from hyperflare_recipes.components.mxfp4_indexer import PreparedMXFP4Indexer
from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


@pytest.mark.skipif(
    not mxfp4_indexer.supports_mxfp4_request_ids(),
    reason="requires public b12x dsa.bind request_ids support",
)
@pytest.mark.parametrize("hierarchical", [False, True], ids=["B2_mq_dense", "B2_mq_hier"])
@torch.no_grad()
def test_mxfp4_indexer_request_ids_cudagraph_zero_hidden_allocs(hierarchical):
    """Multi-request MXFP4 selection runs with zero custom-op allocations and exact top-512 parity."""
    torch._dynamo.reset()
    device = torch.device("cuda:0")
    rows, num_requests, page_size, width = 32, 4, 64, 2048
    blocks = width // page_size
    total_pages = num_requests * blocks
    heads, head_dim = 32, 128

    # Map each request to a distinct, non-identity physical page range so page-table aliasing fails loudly.
    request_pages = torch.stack(
        [torch.arange((num_requests - 1 - r) * blocks, (num_requests - r) * blocks, dtype=torch.int32, device=device)
         for r in range(num_requests)],
        dim=0,
    ).contiguous()
    req_ids = (torch.arange(rows, dtype=torch.int32, device=device) // (rows // num_requests)).contiguous()
    token_pages = request_pages[req_ids.long()].contiguous()

    index_cache = torch.empty((total_pages, page_size * 68), dtype=torch.uint8, device=device)
    query = torch.full((rows, heads, head_dim), 0.5, dtype=torch.bfloat16, device=device)
    weights = torch.full((rows, heads), 1.0 / heads, dtype=torch.bfloat16, device=device)
    lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
    active_width = torch.tensor([width], dtype=torch.int32, device=device)

    cand_kwargs = {}
    if hierarchical:
        cand_kwargs = dict(
            candidates_out=torch.empty((rows, 16384), dtype=torch.int32, device=device),
            counts_out=torch.empty((rows,), dtype=torch.int32, device=device),
        )

    arena = ScratchArena(device, overlap=False)
    with RecordedPreparationSession(
        device=device,
        checkpoint=f"mxfp4-reqids-{'hier' if hierarchical else 'dense'}",
        workload_schema="mxfp4-reqids",
        numerical_policy="default",
        autotune_effort="default",
    ) as session:
        session.register_scratch(arena)
        selector = PreparedMXFP4Indexer(
            query, weights, index_cache, request_pages, lengths, active_width,
            torch.empty((rows, 512), dtype=torch.int32, device=device),
            page_size=page_size, session=session, name="cand", workspace=arena,
            mode="decode", request_ids=req_ids, token_pages=token_pages, **cand_kwargs,
        )
        ref_kwargs = {}
        if hierarchical:
            ref_kwargs = dict(
                candidates_out=torch.empty((rows, 16384), dtype=torch.int32, device=device),
                counts_out=torch.empty((rows,), dtype=torch.int32, device=device),
            )
        ref_selector = PreparedMXFP4Indexer(
            query, weights, index_cache, token_pages, lengths, active_width,
            torch.empty((rows, 512), dtype=torch.int32, device=device),
            page_size=page_size, session=session, name="ref", workspace=arena,
            mode="decode", **ref_kwargs,
        )
        selector.functional(session=session)
        ref_selector.functional(session=session)
        session.tune(show_progress=False)
        arena.release_preparation()

        if hierarchical:
            assert selector.uses_multiquery

        # Populate each request's physical pages so request r uniquely maximizes positions [r*512, (r+1)*512).
        keys = torch.full((total_pages * page_size, head_dim), -0.25, dtype=torch.bfloat16, device=device)
        for r in range(num_requests):
            phys_start = (num_requests - 1 - r) * blocks * page_size
            keys[phys_start + r * 512 : phys_start + (r + 1) * 512].fill_(1.0)
        selector.write_keys(keys, torch.arange(total_pages * page_size, device=device))

        # Verify _select itself performs zero dynamic GPU allocations for the chosen runtime path.
        p_layout = selector.layouts["q_mxfp4"]
        s_layout = selector.layouts["q_scales"]
        o_layout = selector.layouts["output_indices"]
        direct_packed = torch.empty_strided(p_layout[0], p_layout[1], dtype=p_layout[2], device=device)
        direct_scales = torch.empty_strided(s_layout[0], s_layout[1], dtype=s_layout[2], device=device)
        direct_out = torch.empty_strided(o_layout[0], o_layout[1], dtype=o_layout[2], device=device)
        direct_scratch, = (torch.empty(shape, dtype=dtype, device=device) for shape, dtype in selector.scratch_layout)
        direct_co = (
            torch.empty_strided(
                selector.layouts["candidate_output"][0],
                selector.layouts["candidate_output"][1],
                dtype=selector.layouts["candidate_output"][2],
                device=device,
            )
            if hierarchical
            else None
        )
        direct_cl = (
            torch.empty_strided(
                selector.layouts["candidate_output_lengths"][0],
                selector.layouts["candidate_output_lengths"][1],
                dtype=selector.layouts["candidate_output_lengths"][2],
                device=device,
            )
            if hierarchical
            else None
        )
        mxfp4_indexer._quantize(query, direct_packed, direct_scales, selector.plan.handle)
        active_pages = request_pages if selector.uses_multiquery else token_pages
        active_req_ids = req_ids if selector.uses_multiquery else None
        # Warm one direct call, then verify zero GPU allocations inside _select.
        mxfp4_indexer._select(
            direct_packed, direct_scales, weights, index_cache, active_pages, lengths, active_width,
            direct_out, direct_scratch, None, None, direct_co, direct_cl, active_req_ids, selector.plan.handle,
        )
        torch.cuda.synchronize()
        alloc_before_select = torch.cuda.memory_stats()["allocation.all.allocated"]
        mxfp4_indexer._select(
            direct_packed, direct_scales, weights, index_cache, active_pages, lengths, active_width,
            direct_out, direct_scratch, None, None, direct_co, direct_cl, active_req_ids, selector.plan.handle,
        )
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc_before_select

        out_cand = torch.empty((rows, 512), dtype=torch.int32, device=device)
        out_ref = torch.empty((rows, 512), dtype=torch.int32, device=device)

        def forward_cand():
            res = selector(
                query, weights,
                request_pages if selector.uses_multiquery else token_pages,
                lengths, active_width,
                request_ids=req_ids if selector.uses_multiquery else None,
            )
            out_cand.copy_(res[0] if hierarchical else res)

        def forward_ref():
            res = ref_selector(query, weights, token_pages, lengths, active_width)
            out_ref.copy_(res[0] if hierarchical else res)

        compiled_cand = compile_forward(forward_cand)
        compiled_ref = compile_forward(forward_ref)
        compiled_cand()
        compiled_ref()
        torch.cuda.synchronize()

        g_cand = torch.cuda.CUDAGraph()
        g_ref = torch.cuda.CUDAGraph()
        before_cand_cap = torch.cuda.memory_stats()["allocation.all.allocated"]
        with session.capture(), torch.cuda.graph(g_cand):
            compiled_cand()
        cand_capture_allocs = torch.cuda.memory_stats()["allocation.all.allocated"] - before_cand_cap

        before_ref_cap = torch.cuda.memory_stats()["allocation.all.allocated"]
        with session.capture(), torch.cuda.graph(g_ref):
            compiled_ref()
        ref_capture_allocs = torch.cuda.memory_stats()["allocation.all.allocated"] - before_ref_cap
        # Candidate capture must not perform extra hidden allocations beyond the per-token reference graph.
        assert cand_capture_allocs <= ref_capture_allocs

        session.freeze()
        try:
            schedules = [
                [r // (rows // num_requests) for r in range(rows)],
                [(r // (rows // num_requests) + 1) % num_requests for r in range(rows)],
                [(num_requests - 1 - (r // (rows // num_requests))) for r in range(rows)],
                [r % num_requests for r in range(rows)],
                [(3 * r + 1) % num_requests for r in range(rows)],
            ]
            for sched in schedules:
                req_ids.copy_(torch.tensor(sched, dtype=torch.int32, device=device))
                token_pages.copy_(request_pages[req_ids.long()])
                out_cand.fill_(-1)
                out_ref.fill_(-1)
                torch.cuda.synchronize()
                before = torch.cuda.memory_stats()
                g_cand.replay()
                torch.cuda.synchronize()
                after = torch.cuda.memory_stats()
                for field in (
                    "allocation.all.allocated",
                    "allocation.all.freed",
                    "segment.all.allocated",
                    "segment.all.freed",
                ):
                    assert after[field] == before[field]
                g_ref.replay()
                torch.cuda.synchronize()

                bad_req_rows = 0
                cand_cpu = out_cand.cpu().tolist()
                ref_cpu = out_ref.cpu().tolist()
                for i, r in enumerate(sched):
                    expected = set(range(r * 512, (r + 1) * 512))
                    if set(cand_cpu[i]) != expected or set(cand_cpu[i]) != set(ref_cpu[i]):
                        bad_req_rows += 1
                assert bad_req_rows == 0
        finally:
            g_cand.reset()
            g_ref.reset()


@torch.no_grad()
def test_mxfp4_indexer_prefill_query_rows_tunes_without_deadlock():
    """Prefill MXFP4 selection at ds_attention.INDEXER_QUERY_ROWS tunes cleanly without SM120 deadlock."""
    device = torch.device("cuda:0")
    rows = ds_attention.INDEXER_QUERY_ROWS
    records, page_size = 16384, 64
    pages = records // page_size
    heads, head_dim = 32, 128

    query = torch.randn((rows, heads, head_dim), dtype=torch.bfloat16, device=device) * 0.2
    weights = torch.full((rows, heads), 1.0 / heads, dtype=torch.bfloat16, device=device)
    index_cache = torch.empty((pages, page_size * 68), dtype=torch.uint8, device=device)
    page_table = torch.arange(pages, dtype=torch.int32, device=device).unsqueeze(0).expand(rows, -1).contiguous()
    lengths = torch.full((rows,), records, dtype=torch.int32, device=device)
    active_width = torch.tensor([records], dtype=torch.int32, device=device)
    output = torch.full((rows, 512), -1, dtype=torch.int32, device=device)

    arena = ScratchArena(device, overlap=False)
    with RecordedPreparationSession(
        device=device,
        checkpoint=f"mxfp4-prefill-{rows}",
        workload_schema="mxfp4-prefill",
        numerical_policy="default",
        autotune_effort="default",
    ) as session:
        session.register_scratch(arena)
        selector = PreparedMXFP4Indexer(
            query, weights, index_cache, page_table, lengths, active_width, output,
            page_size=page_size, session=session, name="prefill_idx", workspace=arena, mode="prefill",
        )
        session.tune(show_progress=False)
        keys = torch.randn((records, head_dim), dtype=torch.bfloat16, device=device) * 0.2
        selector.write_keys(keys, torch.arange(records, device=device))
        res = selector()
        torch.cuda.synchronize()
        assert res.shape == (rows, 512)
        assert int(res.min().item()) >= 0
        assert int(res.max().item()) < records


@pytest.mark.skipif(
    not mxfp4_indexer.supports_mxfp4_query_start_loc(),
    reason="requires public b12x dsa.bind query_start_loc support",
)
@pytest.mark.parametrize("hierarchical", [False, True], ids=["qstart_dense", "qstart_hier"])
@torch.no_grad()
def test_mxfp4_indexer_query_start_loc_cudagraph_zero_hidden_allocs(hierarchical):
    """Packed prefill MXFP4 selection with query_start_loc runs zero-alloc CUDA graphs across ragged schedules."""
    torch._dynamo.reset()
    device = torch.device("cuda:0")
    rows, num_requests, page_size, width = 64, 4, 64, 2048
    blocks = width // page_size
    total_pages = num_requests * blocks
    heads, head_dim = 32, 128

    request_pages = torch.stack(
        [torch.arange((num_requests - 1 - r) * blocks, (num_requests - r) * blocks, dtype=torch.int32, device=device)
         for r in range(num_requests)],
        dim=0,
    ).contiguous()
    qstart = torch.tensor([0, 16, 32, 48, 64], dtype=torch.int32, device=device)
    token_pages = torch.empty((rows, blocks), dtype=torch.int32, device=device)
    for r in range(num_requests):
        token_pages[r * 16 : (r + 1) * 16] = request_pages[r]

    index_cache = torch.empty((total_pages, page_size * 68), dtype=torch.uint8, device=device)
    query = torch.full((rows, heads, head_dim), 0.5, dtype=torch.bfloat16, device=device)
    weights = torch.full((rows, heads), 1.0 / heads, dtype=torch.bfloat16, device=device)
    lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
    active_width = torch.tensor([width], dtype=torch.int32, device=device)

    cand_kwargs = {}
    if hierarchical:
        cand_kwargs = dict(
            candidates_out=torch.empty((rows, 16384), dtype=torch.int32, device=device),
            counts_out=torch.empty((rows,), dtype=torch.int32, device=device),
        )

    arena = ScratchArena(device, overlap=False)
    with RecordedPreparationSession(
        device=device,
        checkpoint=f"mxfp4-qstart-{'hier' if hierarchical else 'dense'}",
        workload_schema="mxfp4-qstart",
        numerical_policy="default",
        autotune_effort="default",
    ) as session:
        session.register_scratch(arena)
        selector = PreparedMXFP4Indexer(
            query, weights, index_cache, request_pages, lengths, active_width,
            torch.empty((rows, 512), dtype=torch.int32, device=device),
            page_size=page_size, session=session, name="qstart_cand", workspace=arena,
            mode="prefill", query_start_loc=qstart, token_pages=token_pages, **cand_kwargs,
        )
        selector.functional(session=session)
        session.tune(show_progress=False)
        arena.release_preparation()
        assert selector.uses_multiquery

        keys = torch.full((total_pages * page_size, head_dim), -0.25, dtype=torch.bfloat16, device=device)
        for r in range(num_requests):
            phys_start = (num_requests - 1 - r) * blocks * page_size
            keys[phys_start + r * 512 : phys_start + (r + 1) * 512].fill_(1.0)
        selector.write_keys(keys, torch.arange(total_pages * page_size, device=device))

        out_cand = torch.empty((rows, 512), dtype=torch.int32, device=device)
        cand_out = torch.empty_like(cand_kwargs["candidates_out"]) if hierarchical else None
        cnt_out = torch.empty_like(cand_kwargs["counts_out"]) if hierarchical else None

        def forward_cand():
            res = selector(
                query, weights, request_pages, lengths, active_width,
                query_start_loc=qstart,
            )
            if hierarchical:
                out_cand.copy_(res[0])
                cand_out.copy_(res[1])
                cnt_out.copy_(res[2])
            else:
                out_cand.copy_(res)

        compiled_cand = compile_forward(forward_cand)
        compiled_cand()
        torch.cuda.synchronize()

        g_cand = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(g_cand):
            compiled_cand()
        session.freeze()
        try:
            # Replay across ragged, empty-request, and shrinking live-row schedules.
            schedules = [
                [0, 16, 32, 48, 64],
                [0, 3, 21, 21, 55],
                [0, 1, 2, 19, 25],
            ]
            for starts in schedules:
                qstart.copy_(torch.tensor(starts, dtype=torch.int32, device=device))
                lengths.zero_()
                for r in range(num_requests):
                    lengths[starts[r] : starts[r + 1]] = width
                out_cand.fill_(-7)
                if hierarchical:
                    cand_out.fill_(-7)
                    cnt_out.fill_(-7)
                torch.cuda.synchronize()
                before = torch.cuda.memory_stats()
                g_cand.replay()
                torch.cuda.synchronize()
                after = torch.cuda.memory_stats()
                for field in (
                    "allocation.all.allocated",
                    "allocation.all.freed",
                    "segment.all.allocated",
                    "segment.all.freed",
                ):
                    assert after[field] == before[field]
                got = out_cand.cpu().tolist()
                got_cand = cand_out.cpu().tolist() if hierarchical else None
                got_cnt = cnt_out.cpu().tolist() if hierarchical else None
                for r in range(num_requests):
                    expected = set(range(r * 512, (r + 1) * 512))
                    for row_i in range(starts[r], starts[r + 1]):
                        assert set(got[row_i]) == expected
                        if hierarchical:
                            assert got_cnt[row_i] >= 512
                            assert expected <= set(got_cand[row_i][: got_cnt[row_i]])
                for pad_i in range(starts[-1], rows):
                    assert all(x == -1 for x in got[pad_i])
                    if hierarchical:
                        assert got_cnt[pad_i] == 0
                        assert all(x == -1 for x in got_cand[pad_i])
        finally:
            g_cand.reset()
