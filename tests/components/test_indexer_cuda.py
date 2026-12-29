# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tuned sparse index selection preserves caller storage through native replay."""

import os

import pytest
import torch
from b12x.attention import dsa_indexer
from b12x.attention.dsa_indexer.reference import pack_index_k_cache_reference

from hyperflare_recipes.components.indexer import PreparedSparseIndexer, supports_fp8_request_ids
from ignition.preparation.compilation import compile_forward
from ignition.preparation.graphs import PreparedGraphBundle
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="explicit CUDA assignment required")


def _assert_selection(actual, actual_scores, expected, expected_scores):
    actual_ids, actual_order = actual.sort()
    expected_ids, expected_order = expected.sort()
    actual_scores = actual_scores.gather(1, actual_order)
    expected_scores = expected_scores.gather(1, expected_order)
    same = actual_ids == expected_ids
    torch.testing.assert_close(actual_scores[same], expected_scores[same], rtol=0, atol=0)
    for row in (~same).any(1).nonzero().flatten().tolist():
        a = dict(zip(actual_ids[row].tolist(), actual_scores[row].tolist()))
        b = dict(zip(expected_ids[row].tolist(), expected_scores[row].tolist()))
        assert len(a) == len(b)
        for index in a.keys() & b.keys():
            assert a[index] == b[index]
        cutoff = min(value for index, value in b.items() if index >= 0)
        assert all(a[index] == cutoff for index in a.keys() - b.keys())
        assert all(b[index] == cutoff for index in b.keys() - a.keys())


def _assert_grouped_selection(actual, actual_scores, expected, expected_scores, *, atol=1e-4, rtol=1e-4):
    # Compare grouped FP8 tensor-core (m16n8k32) selection against ungrouped paged_tiled/paged_fused.
    # Different FP32 accumulation orders can differ by a few ULPs (<= 1e-4) and swap cutoff ties.
    actual_ids, actual_order = actual.sort(dim=1)
    expected_ids, expected_order = expected.sort(dim=1)
    actual_scores = actual_scores.gather(1, actual_order)
    expected_scores = expected_scores.gather(1, expected_order)
    same = actual_ids == expected_ids
    same_valid = same & (actual_ids >= 0)
    if same_valid.any():
        torch.testing.assert_close(actual_scores[same_valid], expected_scores[same_valid], rtol=rtol, atol=atol)
    for row in (~same).any(1).nonzero().flatten().tolist():
        a = {idx: sc for idx, sc in zip(actual_ids[row].tolist(), actual_scores[row].tolist()) if idx >= 0}
        b = {idx: sc for idx, sc in zip(expected_ids[row].tolist(), expected_scores[row].tolist()) if idx >= 0}
        assert len(a) == len(b)
        shared = a.keys() & b.keys()
        if shared:
            a_shared = torch.tensor([a[idx] for idx in shared], dtype=torch.float32)
            b_shared = torch.tensor([b[idx] for idx in shared], dtype=torch.float32)
            torch.testing.assert_close(a_shared, b_shared, rtol=rtol, atol=atol)
        if b:
            cutoff = min(b.values())
            for idx in a.keys() - b.keys():
                assert abs(a[idx] - cutoff) <= atol + rtol * abs(cutoff)
            for idx in b.keys() - a.keys():
                assert abs(b[idx] - cutoff) <= atol + rtol * abs(cutoff)


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("mode,rows", [("decode", 2), ("prefill", 4096)])
@torch.no_grad()
def test_tuned_sparse_indexer_native_replay(mode, rows, functional):
    device = torch.device("cuda:0")
    pages, heads, topk = 32, 32, 512
    query = torch.randn((rows, heads, 128), device=device).to(torch.float8_e4m3fn)
    weights = torch.randn((rows, heads), device=device)
    cache = pack_index_k_cache_reference(torch.randn((pages * 64, 128), device=device))
    table = torch.randperm(pages, device=device, dtype=torch.int32).unsqueeze(0).expand(rows, -1)
    if mode == "decode":
        table = table.contiguous()
    lengths = torch.full((rows,), pages * 64, dtype=torch.int32, device=device)
    width = torch.tensor([pages * 64], dtype=torch.int32, device=device)
    output = torch.empty((rows, topk), dtype=torch.int32, device=device)
    scores = torch.empty((rows, topk), device=device)
    observed, observed_scores = torch.empty_like(output), torch.empty_like(scores)
    arena = ScratchArena(device)
    worker = None
    graph = torch.cuda.CUDAGraph()
    with RecordedPreparationSession(device=device, checkpoint="sparse-indexer-component",
            workload_schema="glm-indexer-v1", numerical_policy="default") as session:
        try:
            session.register_scratch(arena)
            caps = dsa_indexer.Caps(device=device, num_q_heads=heads, max_q_rows=rows,
                max_page_table_width=pages, topk=topk, mode=mode)
            indexer = PreparedSparseIndexer(query, weights, cache, table, lengths, width, output,
                caps=caps, session=session, name="indexer", workspace=arena, scores=scores)
            old_storage = arena.tensor
            arena.reserve(arena.nbytes + 1024)
            saved = tuple(tensor.clone() for tensor in (query, weights, cache, table, lengths, width))
            if functional:
                indexer.functional(session=session)
            session.tune()
            for actual, expected in zip((query, weights, cache, table, lengths, width), saved, strict=True):
                torch.testing.assert_close(actual.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)
            if functional:
                assert indexer.binding is indexer.output is indexer.scores is None
            else:
                assert indexer.binding.runtime.scratch.shared_scratch.data_ptr() == arena.tensor.data_ptr()
            assert arena.tensor.data_ptr() != old_storage.data_ptr()
            del old_storage, saved
            if functional:
                arena.release_preparation()

            def forward():
                if functional:
                    result, result_scores = indexer(query, weights, table, lengths, width)
                    observed.copy_(result)
                    observed_scores.copy_(result_scores)
                else:
                    observed.copy_(indexer())
                    observed_scores.copy_(scores)
                arena.tensor.fill_(255)

            compiled = compile_forward(forward)
            compiled()
            torch.cuda.synchronize(device)
            with session.capture(), torch.cuda.graph(graph):
                compiled()
            session.freeze()
            bundle = PreparedGraphBundle(device=0, graphs={mode: graph},
                buffers={"query": query, "cache": cache, "output": observed},
                resources=(indexer, compiled, arena, session))
            worker = bundle.start_worker()
            for count in (256, 1024, pages * 64):
                query.copy_(torch.randn(query.shape, device=device).to(query.dtype))
                weights.normal_()
                cache.copy_(pack_index_k_cache_reference(torch.randn((pages * 64, 128), device=device)))
                lengths.copy_((torch.arange(rows, device=device, dtype=torch.int32) // 4 + count).clamp_max(pages * 64))
                lengths[0] = 0
                forward()
                expected, expected_scores = observed.clone(), observed_scores.clone()
                observed.fill_(-42)
                observed_scores.fill_(42)
                torch.cuda.synchronize(device)
                before = torch.cuda.memory_stats(device)
                ticket = worker.submit(0, repetitions=3)
                completion = worker.poll(timeout_ms=120000)
                assert completion is not None and completion.ticket == ticket and completion.error is None
                after = torch.cuda.memory_stats(device)
                for key in ("allocation.all.allocated", "allocation.all.freed",
                            "segment.all.allocated", "segment.all.freed"):
                    assert before[key] == after[key]
                _assert_selection(observed, observed_scores, expected, expected_scores)
        finally:
            if worker is not None:
                worker.close()
            graph.reset()


@torch.no_grad()
def test_prefill_candidate_windows_preserve_full_context_native_selection():
    device = torch.device("cuda", 0)
    torch.manual_seed(6817)
    rows, records, heads = 4096, 262144, 64
    query = torch.randn((rows, heads, 128), device=device).to(torch.float8_e4m3fn)
    weights = torch.randn((rows, heads), device=device) / heads
    cache = pack_index_k_cache_reference(torch.randn((records, 128), device=device).bfloat16())
    table = torch.arange(records // 64, device=device, dtype=torch.int32)[None].expand(rows, -1)
    lengths = torch.full((rows,), 2048, device=device, dtype=torch.int32)
    active = torch.tensor([2048], device=device, dtype=torch.int32)
    arena = ScratchArena(device)
    outputs, scores, graphs, owners, operations = {}, {}, {}, [], {}
    worker = None
    with RecordedPreparationSession(device=device, checkpoint="fp8-full-context",
            workload_schema="prefill-candidate-windows-v1", numerical_policy="fp8") as session:
        session.register_scratch(arena)
        try:
            for width in (32768, 131072):
                outputs[width] = torch.empty((rows, 512), device=device, dtype=torch.int32)
                scores[width] = torch.empty((rows, 512), device=device)
                caps = dsa_indexer.Caps(device=device, num_q_heads=heads, max_q_rows=rows,
                    max_page_table_width=records // 64, topk=512, mode="prefill", supertile_k=width)
                operations[width] = PreparedSparseIndexer(query, weights, cache, table, lengths,
                    active, outputs[width], caps=caps, session=session, name=f"window{width}",
                    workspace=arena, scores=scores[width])
            session.tune()
            for width, operation in operations.items():
                def forward(operation=operation):
                    operation()
                    arena.tensor.fill_(255)

                compiled = compile_forward(forward)
                compiled()
                graph = torch.cuda.CUDAGraph()
                with session.capture(), torch.cuda.graph(graph):
                    compiled()
                graphs[str(width)] = graph
                owners.append(compiled)
            session.freeze()
            bundle = PreparedGraphBundle(device=0, graphs=graphs,
                buffers={"query": query, "cache": cache},
                resources=(operations, outputs, scores, arena, owners))
            worker = bundle.start_worker()
            for count in (1024, 32768, 131073, records, 2048):
                lengths.copy_((torch.arange(rows, device=device, dtype=torch.int32) // 4
                               + count - rows // 4).clamp(min=0, max=records))
                lengths[0] = 0
                lengths[1] = 127
                lengths[-1] = count
                active.fill_(count)
                # Rotate physical pages between launches while retaining logical index space.
                table[0].copy_(torch.roll(table[0], shifts=17))
                for width in operations:
                    outputs[width].fill_(-42)
                    scores[width].fill_(float("nan"))
                    arena.tensor.fill_(90)
                    torch.cuda.synchronize()
                    before = torch.cuda.memory_stats()
                    ticket = worker.submit(bundle.graph_indices[str(width)], repetitions=3)
                    completion = worker.poll(timeout_ms=120000)
                    assert completion is not None and completion.ticket == ticket and completion.error is None
                    after = torch.cuda.memory_stats()
                    for key in ("allocation.all.allocated", "allocation.all.freed",
                                "segment.all.allocated", "segment.all.freed"):
                        assert before[key] == after[key]
                    assert (arena.tensor == 255).all()
                    selected = outputs[width]
                    assert ((selected == -1) | ((selected >= 0) & (selected < lengths[:, None]))).all()
                    assert (selected[0] == -1).all()
                    assert (selected[1] >= 0).sum() == 127
                _assert_selection(outputs[131072], scores[131072], outputs[32768], scores[32768])
        finally:
            if worker is not None:
                worker.close()
            for graph in graphs.values():
                graph.reset()


@pytest.mark.parametrize("functional", [False, True])
@torch.no_grad()
def test_tuned_sparse_indexer_grouped_decode_cuda_graph_parity(functional):
    device = torch.device("cuda:0")
    torch.manual_seed(6102026)
    requests, width, heads, topk, max_pages = 4, 8, 4, 2048, 48
    rows = requests * width
    pool_pages = requests * max_pages

    query = torch.randn((rows, heads, 128), device=device).to(torch.float8_e4m3fn)
    weights = torch.randn((rows, heads), device=device, dtype=torch.float32) / heads
    cache = pack_index_k_cache_reference(torch.randn((pool_pages * 64, 128), device=device, dtype=torch.bfloat16))
    cache_alt = pack_index_k_cache_reference(torch.randn((pool_pages * 64, 128), device=device, dtype=torch.bfloat16))

    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=max_pages,
        topk=topk,
        mode="decode",
        page_size=64,
        cache_format="fp8",
    )
    if not supports_fp8_request_ids(caps, query=query, cache=cache):
        pytest.skip("installed b12x does not support grouped planar-FP8 decode with request_ids")

    # Distinct per-request shuffled physical page tables.
    perm = torch.randperm(pool_pages, dtype=torch.int32, device=device)
    req_table = perm.view(requests, max_pages).contiguous()
    req_ids = torch.arange(requests, dtype=torch.int32, device=device).repeat_interleave(width).contiguous()
    tok_table = req_table[req_ids.long()].contiguous()
    lengths = torch.full((rows,), max_pages * 64, dtype=torch.int32, device=device)
    active = torch.tensor([max_pages * 64], dtype=torch.int32, device=device)

    out_grp = torch.empty((rows, topk), dtype=torch.int32, device=device)
    scr_grp = torch.empty((rows, topk), dtype=torch.float32, device=device)
    out_ref = torch.empty((rows, topk), dtype=torch.int32, device=device)
    scr_ref = torch.empty((rows, topk), dtype=torch.float32, device=device)
    obs_grp, obs_scr_grp = torch.empty_like(out_grp), torch.empty_like(scr_grp)
    obs_ref, obs_scr_ref = torch.empty_like(out_ref), torch.empty_like(scr_ref)

    arena = ScratchArena(device)
    g_grp = torch.cuda.CUDAGraph()
    g_ref = torch.cuda.CUDAGraph()
    try:
        with RecordedPreparationSession(
            device=device,
            checkpoint="sparse-indexer-grouped-decode",
            workload_schema="grouped-decode-parity-v1",
            numerical_policy="fp8",
        ) as session:
            session.register_scratch(arena)
            op_grp = PreparedSparseIndexer(
                query, weights, cache, req_table, lengths, active, out_grp,
                caps=caps, session=session, name="grouped", workspace=arena,
                scores=scr_grp, request_ids=req_ids,
            )
            op_ref = PreparedSparseIndexer(
                query, weights, cache, tok_table, lengths, active, out_ref,
                caps=caps, session=session, name="ungrouped", workspace=arena,
                scores=scr_ref,
            )
            if functional:
                op_grp.functional(session=session)
                op_ref.functional(session=session)
            session.tune()

            assert op_grp.plan.query.operands.get("request_ids") is not None
            assert op_ref.plan.query.operands.get("request_ids") is None
            if not functional:
                assert op_grp.binding.runtime.route == "paged_grouped"
                assert op_ref.binding.runtime.route != "paged_grouped"

            def fwd_grp():
                if functional:
                    idx, vals = op_grp(query, weights, req_table, lengths, active, request_ids=req_ids)
                    obs_grp.copy_(idx)
                    obs_scr_grp.copy_(vals)
                else:
                    op_grp()
                    obs_grp.copy_(out_grp)
                    obs_scr_grp.copy_(scr_grp)
                arena.tensor.fill_(255)

            def fwd_ref():
                if functional:
                    idx, vals = op_ref(query, weights, tok_table, lengths, active)
                    obs_ref.copy_(idx)
                    obs_scr_ref.copy_(vals)
                else:
                    op_ref()
                    obs_ref.copy_(out_ref)
                    obs_scr_ref.copy_(scr_ref)
                arena.tensor.fill_(255)

            comp_grp = compile_forward(fwd_grp)
            comp_ref = compile_forward(fwd_ref)
            comp_grp()
            comp_ref()
            torch.cuda.synchronize()
            with session.capture(), torch.cuda.graph(g_grp):
                comp_grp()
            with session.capture(), torch.cuda.graph(g_ref):
                comp_ref()
            session.freeze()

            scenarios = [
                # 1. Mixed short (<topk) and long (>topk) requests with monotonic speculative offsets.
                (
                    torch.arange(requests, dtype=torch.int32, device=device).repeat_interleave(width),
                    torch.tensor(
                        [120 + i for i in range(width)]
                        + [1529 + i for i in range(width)]
                        + [2297 + i for i in range(width)]
                        + [3065 + i for i in range(width)],
                        dtype=torch.int32,
                        device=device,
                    ),
                    max_pages * 64,
                ),
                # 2. Permuted request_ids, inactive rows (cache_length=0 and request_id=-1), bounded active_width.
                (
                    torch.tensor(
                        [2, 0, 2, -1, 1, 3, 0, 1] * 4,
                        dtype=torch.int32,
                        device=device,
                    ),
                    torch.tensor(
                        [2450, 0, 2380, 128, 2450, 512, 2400, 0] * 4,
                        dtype=torch.int32,
                        device=device,
                    ),
                    2450,
                ),
                # 3. All rows inactive.
                (
                    torch.zeros((rows,), dtype=torch.int32, device=device),
                    torch.zeros((rows,), dtype=torch.int32, device=device),
                    0,
                ),
            ]

            for scen_rids, scen_lens, scen_width in scenarios:
                req_ids.copy_(scen_rids)
                safe_rids = scen_rids.clamp(0, requests - 1).long()
                tok_table.copy_(req_table[safe_rids])
                # Ungrouped route has no request_ids=-1 sentinel, so represent inactive rows via length=0.
                effective_lens = torch.where(scen_rids >= 0, scen_lens, torch.zeros_like(scen_lens))
                lengths.copy_(scen_lens)
                active.fill_(scen_width)

                for out_buf, scr_buf in ((out_grp, scr_grp), (obs_grp, obs_scr_grp)):
                    out_buf.fill_(-42)
                    scr_buf.fill_(float("nan"))
                arena.tensor.fill_(90)
                torch.cuda.synchronize()
                before = torch.cuda.memory_stats()
                g_grp.replay()
                torch.cuda.synchronize()
                after = torch.cuda.memory_stats()
                for key in (
                    "allocation.all.allocated",
                    "allocation.all.freed",
                    "segment.all.allocated",
                    "segment.all.freed",
                ):
                    assert before[key] == after[key]
                assert (arena.tensor == 255).all()

                # Run ungrouped reference with effective lengths.
                lengths.copy_(effective_lens)
                for out_buf, scr_buf in ((out_ref, scr_ref), (obs_ref, obs_scr_ref)):
                    out_buf.fill_(-42)
                    scr_buf.fill_(float("nan"))
                arena.tensor.fill_(90)
                g_ref.replay()
                torch.cuda.synchronize()

                _assert_grouped_selection(obs_grp, obs_scr_grp, obs_ref, obs_scr_ref)
                clamped = effective_lens.clamp(min=0, max=scen_width)
                for r in range(rows):
                    eff = int(clamped[r].item())
                    if eff == 0:
                        assert (obs_grp[r] == -1).all()
                    else:
                        valid = obs_grp[r] >= 0
                        assert int(valid.sum().item()) == min(eff, topk)
                        assert int(obs_grp[r][valid].max().item()) < eff

            # Verify rebind_cache preserves request_ids in bound mode.
            if not functional:
                req_ids.copy_(torch.arange(requests, dtype=torch.int32, device=device).repeat_interleave(width))
                tok_table.copy_(req_table[req_ids.long()])
                lengths.fill_(2304)
                active.fill_(2304)
                op_grp.rebind_cache(cache_alt)
                op_ref.rebind_cache(cache_alt)
                assert op_grp.binding.runtime.route == "paged_grouped"
                out_grp.fill_(-42)
                scr_grp.fill_(float("nan"))
                out_ref.fill_(-42)
                scr_ref.fill_(float("nan"))
                op_grp()
                op_ref()
                torch.cuda.synchronize()
                _assert_grouped_selection(out_grp, scr_grp, out_ref, scr_ref)
    finally:
        g_grp.reset()
        g_ref.reset()


@pytest.mark.parametrize("functional", [False, True])
@torch.no_grad()
def test_mistral5_prepared_dsa_indexer_grouped_verify_cuda_graph_parity(functional, monkeypatch):
    from hyperflare_recipes.recipes.mistral5 import attention as mistral5_attn
    from hyperflare_recipes.recipes.mistral5.attention import (
        DSAIndexerScratch,
        PreparedDSAIndexer,
        SparseMQAMetadata,
    )
    from hyperflare_recipes.recipes.mistral5.config import DSAConfig
    from hyperflare_recipes.recipes.mistral5.weights import DSAIndexerWeights

    device = torch.device("cuda:0")
    torch.manual_seed(610557)
    dim, heads, head_dim, topk = 512, 4, 128, 2048
    requests, width, max_pages = 16, 2, 512
    active_pages = 48
    tokens = requests * width
    pool_pages = requests * active_pages

    probe_caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=tokens,
        max_page_table_width=max_pages,
        topk=topk,
        mode="decode",
        page_size=64,
        cache_format="fp8",
    )
    if not supports_fp8_request_ids(probe_caps):
        pytest.skip("installed b12x does not support grouped planar-FP8 decode with request_ids")

    dsa_cfg = DSAConfig(
        topk=topk,
        n_heads=heads,
        head_dim=head_dim,
        rope_head_dim=64,
        match_nope=False,
        ssmax_scaling=False,
        norm_eps=1e-5,
        sharing=None,
        fp8_indexer=True,
        fp8_kv_cache=True,
    )
    weights = DSAIndexerWeights(
        q_input_norm_weight=torch.ones((dim,), dtype=torch.bfloat16, device=device),
        q_input_norm_bias=torch.zeros((dim,), dtype=torch.bfloat16, device=device),
        wq_b=(torch.randn((heads * head_dim, dim), dtype=torch.bfloat16, device=device) * 0.05).contiguous(),
        wk_weights_proj=(torch.randn((head_dim + heads, dim), dtype=torch.bfloat16, device=device) * 0.05).contiguous(),
        k_norm_weight=torch.ones((head_dim,), dtype=torch.bfloat16, device=device),
        k_norm_bias=torch.zeros((head_dim,), dtype=torch.bfloat16, device=device),
        head_dim=head_dim,
        n_heads=heads,
    )

    base_cache = pack_index_k_cache_reference(
        torch.randn((pool_pages * 64, head_dim), dtype=torch.bfloat16, device=device) * 0.25
    )
    cache_grp = base_cache.clone()
    cache_ref = base_cache.clone()

    source = (torch.randn((tokens, dim), dtype=torch.bfloat16, device=device) * 0.3).contiguous()
    source_dec = source[:16].contiguous()
    source_small = source[:16].contiguous()

    meta_grp = SparseMQAMetadata.allocate(tokens, requests, max_pages, device, shared_page_table=False)
    meta_ref = SparseMQAMetadata.allocate(tokens, requests, max_pages, device, shared_page_table=False)
    meta_dec = SparseMQAMetadata.allocate(16, 16, max_pages, device, shared_page_table=False)
    meta_small = SparseMQAMetadata.allocate(16, 4, max_pages, device, shared_page_table=False)
    meta_pre = SparseMQAMetadata.allocate(tokens, 1, max_pages, device, shared_page_table=True)

    scratch_grp = DSAIndexerScratch.allocate(tokens, dim, dsa_cfg, device)
    scratch_ref = DSAIndexerScratch.allocate(tokens, dim, dsa_cfg, device)
    scratch_dec = DSAIndexerScratch.allocate(16, dim, dsa_cfg, device)
    scratch_small = DSAIndexerScratch.allocate(16, dim, dsa_cfg, device)
    scratch_pre = DSAIndexerScratch.allocate(tokens, dim, dsa_cfg, device)

    obs_grp = torch.empty((tokens, topk), dtype=torch.int32, device=device)
    obs_ref = torch.empty((tokens, topk), dtype=torch.int32, device=device)
    arena = ScratchArena(device)
    g_grp = torch.cuda.CUDAGraph()
    g_ref = torch.cuda.CUDAGraph()
    try:
        with RecordedPreparationSession(
            device=device,
            checkpoint="mistral5-dsa-grouped-verify",
            workload_schema="mistral5-dsa-grouped-verify-v1",
            numerical_policy="fp8",
        ) as session:
            session.register_scratch(arena)
            # Default paths left completely unmocked.
            idx_grp = PreparedDSAIndexer(
                weights, dsa_cfg, source, scratch_grp, cache_grp, meta_grp,
                mode="decode", session=session, name="verify_grp", workspace=arena,
            )
            idx_dec = PreparedDSAIndexer(
                weights, dsa_cfg, source_dec, scratch_dec, cache_grp, meta_dec,
                mode="decode", session=session, name="decode_w1", workspace=arena,
            )
            idx_small = PreparedDSAIndexer(
                weights, dsa_cfg, source_small, scratch_small, cache_grp, meta_small,
                mode="decode", session=session, name="verify_small_b4", workspace=arena,
            )
            idx_pre = PreparedDSAIndexer(
                weights, dsa_cfg, source, scratch_pre, cache_grp, meta_pre,
                mode="prefill", session=session, name="prefill", workspace=arena,
            )
            # Only the comparison reference disables grouped selection.
            with monkeypatch.context() as mp:
                mp.setattr(mistral5_attn, "supports_fp8_request_ids", lambda *a, **kw: False)
                idx_ref = PreparedDSAIndexer(
                    weights, dsa_cfg, source, scratch_ref, cache_ref, meta_ref,
                    mode="decode", session=session, name="verify_ref", workspace=arena,
                )

            assert idx_grp._use_grouped_request_ids is True
            assert idx_dec._use_grouped_request_ids is False
            assert idx_small._use_grouped_request_ids is False
            assert idx_pre._use_grouped_request_ids is False
            assert idx_ref._use_grouped_request_ids is False

            if functional:
                idx_grp.functional(session=session)
                idx_ref.functional(session=session)

            session.tune()

            if not functional:
                assert idx_grp.selection.binding.runtime.route == "paged_grouped"
                assert idx_dec.selection.binding.runtime.route != "paged_grouped"
                assert idx_small.selection.binding.runtime.route != "paged_grouped"
                assert idx_ref.selection.binding.runtime.route != "paged_grouped"

            # Populate distinct shuffled active page tables for 16 requests (width=2):
            # Requests 0..7 (rows 0..15): 2 verify tokens at positions 2998..2999 (> topk=2048).
            # Requests 8..14 (rows 16..29): 2 verify tokens at positions 124..125 (< topk).
            # Request 15 (rows 30..31): 1 verify token at position 124 + 1 inactive row (slot=-1, len=0).
            active_perm = torch.randperm(pool_pages, dtype=torch.int32, device=device).view(requests, active_pages)
            perm = torch.zeros((requests, max_pages), dtype=torch.int32, device=device)
            perm[:, :active_pages].copy_(active_perm)
            rids = torch.arange(requests, dtype=torch.int32, device=device).repeat_interleave(width)
            pos_list = []
            len_list = []
            for req in range(requests):
                if req < 8:
                    pos_list.extend([2998, 2999])
                    len_list.extend([2999, 3000])
                elif req < 15:
                    pos_list.extend([124, 125])
                    len_list.extend([125, 126])
                else:
                    pos_list.extend([124, -1])
                    len_list.extend([125, 0])
            positions = torch.tensor(pos_list, dtype=torch.int64, device=device)
            lens = torch.tensor(len_list, dtype=torch.int32, device=device)
            page_cols = (positions.clamp_min(0) // 64).long()
            phys_pages = perm[rids.long(), page_cols].to(torch.int64)
            slots = torch.where(positions >= 0, phys_pages * 64 + (positions % 64), torch.full_like(positions, -1))

            for meta in (meta_grp, meta_ref):
                meta.page_table.copy_(perm)
                meta.token_page_table.copy_(perm[rids.long()])
                meta.request_ids.copy_(rids)
                meta.positions.copy_(positions)
                meta.slots.copy_(slots)
                meta.cache_lengths.copy_(lens)

            def fwd_grp():
                obs_grp.copy_(idx_grp(source))

            def fwd_ref():
                obs_ref.copy_(idx_ref(source))

            fwd_grp()
            fwd_ref()
            torch.cuda.synchronize()
            with session.capture(), torch.cuda.graph(g_grp):
                fwd_grp()
            with session.capture(), torch.cuda.graph(g_ref):
                fwd_ref()
            session.freeze()

            # Reset both caches identically, poison outputs, and verify CUDA-graph replay parity + zero allocs.
            cache_grp.copy_(base_cache)
            cache_ref.copy_(base_cache)
            obs_grp.fill_(-42)
            obs_ref.fill_(-42)
            torch.cuda.synchronize()
            before = torch.cuda.memory_stats()
            g_grp.replay()
            torch.cuda.synchronize()
            after = torch.cuda.memory_stats()
            for key in (
                "allocation.all.allocated",
                "allocation.all.freed",
                "segment.all.allocated",
                "segment.all.freed",
            ):
                assert before[key] == after[key]

            g_ref.replay()
            torch.cuda.synchronize()

            # Written index-K cache pages must be identical.
            assert torch.equal(cache_grp, cache_ref)
            # Inactive row 31 must be all -1.
            assert (obs_grp[31] == -1).all()
            assert (obs_ref[31] == -1).all()
            # Short request rows (16..30) must contain the exact prefix [0..len-1].
            for r in range(16, 31):
                valid_g = obs_grp[r][obs_grp[r] >= 0].sort().values
                valid_r = obs_ref[r][obs_ref[r] >= 0].sort().values
                assert torch.equal(valid_g, valid_r)
                assert int(valid_g.numel()) == int(lens[r].item())
            # Long request rows (0..15, >topk=2048): verify exact top-2048 index set parity against
            # independent FP32 reference scores so any mismatch is strictly a cutoff tie (within 1e-4).
            q_normed = torch.nn.functional.layer_norm(
                source.float(), (dim,), weights.q_input_norm_weight.float(), weights.q_input_norm_bias.float(), dsa_cfg.norm_eps
            ).to(torch.bfloat16)
            q_raw = (q_normed @ weights.wq_b.t()).view(tokens, heads, head_dim).float()
            kw_raw = (source @ weights.wk_weights_proj.t()).float()
            raw_w = kw_raw[:, head_dim:]
            amax = q_raw.abs().amax(dim=-1).clamp_min(1e-10)
            scale_u32 = (amax / 448.0).view(torch.int32)
            scale = ((scale_u32 + 0x7FFFFF) & 0x7F800000).view(torch.float32)
            q_fp8_ref = (q_raw / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
            w_ref = raw_w * scale * ((heads ** -0.5) * (head_dim ** -0.5))
            for r in range(16):
                set_g = set(obs_grp[r].cpu().tolist())
                set_r = set(obs_ref[r].cpu().tolist())
                assert -1 not in set_g and len(set_g) == topk
                assert -1 not in set_r and len(set_r) == topk
                diff = set_g ^ set_r
                if diff:
                    length = int(lens[r].item())
                    pages = meta_grp.token_page_table[r, : (length + 63) // 64].long()
                    k_raw = cache_grp[pages]
                    k_fp8 = k_raw[:, : 64 * 128].view(torch.float8_e4m3fn).reshape(-1, 128).float()[:length]
                    k_sc = k_raw[:, 64 * 128 :].view(torch.float32).reshape(-1)[:length]
                    scores_r = (w_ref[r, :, None] * torch.relu(q_fp8_ref[r] @ (k_fp8 * k_sc[:, None]).t())).sum(dim=0)
                    cutoff = float(scores_r.sort(descending=True).values[topk - 1].item())
                    tol = 1e-4 + 1e-4 * abs(cutoff)
                    for idx in diff:
                        val = float(scores_r[idx].item())
                        assert abs(val - cutoff) <= tol, (
                            f"row {r} non-tie top-{topk} mismatch at idx={idx}: score={val:.6g}, cutoff={cutoff:.6g}"
                        )
    finally:
        g_grp.reset()
        g_ref.reset()
