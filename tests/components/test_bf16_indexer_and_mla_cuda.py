# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA parity, RecordedPreparationSession + session.capture(), and regression tests
for All-BF16 DSA Sparse Indexer and Compressed Sparse MLA."""

from __future__ import annotations

import os

import pytest
import torch

_HAS_SM120 = (
    torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 12
)

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not _HAS_SM120,
    reason="requires FLARE_RUN_CUDA_TESTS=1 on an SM120+ CUDA GPU",
)


@torch.no_grad()
def test_bf16_compressed_mla_sm120_recorded_session_capture_and_parity() -> None:
    """Verify PreparedBF16CompressedMLA through real RecordedPreparationSession + session.tune()
    + torch.compile(fullgraph=True) + session.capture() + CUDAGraph replay across decode
    (Split-KV + PDL), extend (Split-D + unaligned BN32 fallback inside capture), permuted
    request_ids, and +inf sink / +inf KV logit edge cases."""
    from hyperflare_recipes.components.bf16_compressed_mla import (
        BF16_MLA_HEAD_DIM,
        BF16_MLA_RECORD_BYTES,
        PreparedBF16CacheWriter,
        PreparedBF16CompressedMLA,
        bf16_compressed_sparse_mla_reference,
    )
    from ignition.preparation.aot import rebase_view
    from ignition.preparation.tuning import RecordedPreparationSession

    torch.manual_seed(7)
    device = torch.device("cuda:0")

    for rows, mode in ((4, "decode"), (64, "extend")):
        heads = 16
        swa_ps, idx_ps = 132, 64
        swa_pages, idx_pages = rows, 8
        swa_cache = torch.zeros(
            (swa_pages, swa_ps * BF16_MLA_RECORD_BYTES),
            dtype=torch.uint8,
            device=device,
        )
        idx_cache = torch.zeros(
            (idx_pages, idx_ps * BF16_MLA_RECORD_BYTES),
            dtype=torch.uint8,
            device=device,
        )
        hist = torch.zeros(
            (rows + 2, 128 * BF16_MLA_RECORD_BYTES), dtype=torch.uint8, device=device
        )
        hist.view(torch.bfloat16).normal_()

        vals_swa = torch.randn(
            (rows * 2, BF16_MLA_HEAD_DIM), dtype=torch.bfloat16, device=device
        )
        slots_swa = torch.tensor(
            [r * swa_ps + 128 + j for r in range(rows) for j in range(2)],
            dtype=torch.int64,
            device=device,
        )
        hist_rows = torch.arange(1, rows + 1, dtype=torch.int64, device=device)

        vals_idx = torch.randn(
            (256, BF16_MLA_HEAD_DIM), dtype=torch.bfloat16, device=device
        )
        slots_idx = torch.arange(256, dtype=torch.int64, device=device)

        q = torch.randn(
            (rows, heads, BF16_MLA_HEAD_DIM), dtype=torch.bfloat16, device=device
        )
        sink = torch.randn((heads,), dtype=torch.float32, device=device)
        swa_indices = torch.full((rows, 128), -1, dtype=torch.int32, device=device)
        swa_lengths = torch.zeros((rows,), dtype=torch.int32, device=device)
        idx_indices = torch.full((rows, 512), -1, dtype=torch.int32, device=device)
        idx_lengths = torch.zeros((rows,), dtype=torch.int32, device=device)
        page_table = (
            torch.arange(4, dtype=torch.int32, device=device)[None, :]
            .expand(rows, -1)
            .contiguous()
        )
        for r in range(rows):
            sl = 0 if r == rows - 1 else (17 + (r * 13) % 110)
            swa_lengths[r] = sl
            if sl:
                swa_indices[r, :sl] = r * swa_ps + torch.arange(
                    sl, dtype=torch.int32, device=device
                )
            il = 0 if r == rows - 1 else min(256, 30 + (r * 29) % 220)
            idx_lengths[r] = il
            if il:
                idx_indices[r, :il] = torch.randperm(
                    256, dtype=torch.int32, device=device
                )[:il]

        out = torch.empty_like(q)
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"bf16-mla-{mode}",
            workload_schema=f"rows{rows}-heads{heads}-bf16",
            numerical_policy="checkpoint",
            compile_workers=2,
        ) as session:
            w_swa = PreparedBF16CacheWriter(
                vals_swa,
                swa_cache,
                slots_swa,
                page_size=swa_ps,
                kind="swa",
                session=session,
                name=f"gpu.swa.{mode}",
                history=hist,
                history_rows=hist_rows,
                snapshot_tokens=128,
            )
            w_idx = PreparedBF16CacheWriter(
                vals_idx,
                idx_cache,
                slots_idx,
                page_size=idx_ps,
                kind="indexed",
                session=session,
                name=f"gpu.idx.{mode}",
            )
            mla = PreparedBF16CompressedMLA(
                q,
                swa_cache,
                swa_indices,
                swa_lengths,
                sink,
                out,
                indexed=idx_cache,
                indexed_indices=idx_indices,
                indexed_lengths=idx_lengths,
                page_table=page_table,
                window_page_size=swa_ps,
                indexed_page_size=idx_ps,
                mode=mode,
                session=session,
                name=f"gpu.mla.{mode}",
                workspace=None,
            )
            assert mla.plan is not None
            session.tune(show_progress=False)

            w_swa(vals_swa, slots_swa)
            w_idx(vals_idx, slots_idx)

            def forward():
                return mla()

            with torch._inductor.config.patch(compile_threads=1):
                compiled = torch.compile(forward, fullgraph=True)
                compiled()
            torch.cuda.synchronize()

            ref = bf16_compressed_sparse_mla_reference(
                q,
                swa_cache,
                swa_indices,
                swa_lengths,
                sm_scale=BF16_MLA_HEAD_DIM**-0.5,
                attn_sink=sink,
                indexed_k_cache=idx_cache,
                indexed_indices=idx_indices,
                indexed_lengths=idx_lengths,
                page_table=page_table,
                swa_page_size=swa_ps,
                indexed_page_size=idx_ps,
            )
            torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

            # Capture directly under session.capture() (proves zero cold Triton JIT during capture)
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph):
                compiled()
            out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

            if mode == "extend":
                # Verify runtime 2B-shifted rebase_view fallback (Split-D -> BN32) also executes
                # cleanly under session.capture() with zero cold compilation!
                raw_2b = torch.empty(
                    (swa_pages * swa_ps * BF16_MLA_RECORD_BYTES + 2,),
                    dtype=torch.uint8,
                    device=device,
                )
                unaligned_swa = rebase_view(
                    raw_2b[2:].view(swa_pages, swa_ps * BF16_MLA_RECORD_BYTES)
                )
                unaligned_swa.copy_(swa_cache)
                assert (unaligned_swa.data_ptr() % 16) != 0 and (unaligned_swa.data_ptr() % 2) == 0
                graph_fb = torch.cuda.CUDAGraph()
                with session.capture(), torch.cuda.graph(graph_fb):
                    out_fb = mla(
                        q,
                        swa_indices,
                        swa_lengths,
                        indexed_indices=idx_indices,
                        indexed_lengths=idx_lengths,
                        page_table=page_table,
                        window=unaligned_swa,
                    )
                out_fb.zero_()
                graph_fb.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(out_fb, ref, atol=2e-2, rtol=2e-2)

            if mode == "decode":
                # Verify permuted request_ids on GPU matches reference
                req_pt = torch.tensor(
                    [[3, 2, 1, 0], [0, 1, 2, 3], [2, 0, 3, 1], [1, 3, 0, 2]],
                    dtype=torch.int32,
                    device=device,
                )
                req_ids = torch.tensor([2, 0, 2, 1], dtype=torch.int32, device=device)
                got_req = mla(
                    q,
                    swa_indices,
                    swa_lengths,
                    indexed_indices=idx_indices,
                    indexed_lengths=idx_lengths,
                    page_table=req_pt,
                    request_ids=req_ids,
                )
                ref_req = bf16_compressed_sparse_mla_reference(
                    q,
                    swa_cache,
                    swa_indices,
                    swa_lengths,
                    sm_scale=BF16_MLA_HEAD_DIM**-0.5,
                    attn_sink=sink,
                    indexed_k_cache=idx_cache,
                    indexed_indices=idx_indices,
                    indexed_lengths=idx_lengths,
                    page_table=req_pt.index_select(0, req_ids.to(torch.int64)),
                    swa_page_size=swa_ps,
                    indexed_page_size=idx_ps,
                )
                torch.testing.assert_close(got_req, ref_req, atol=2e-2, rtol=2e-2)

                # Verify sink == +inf with +inf KV logit produces NaN (matching reference),
                # while finite KV logit with sink == +inf produces 0.0
                q_inf = q.clone()
                q_inf[0, 0].fill_(float("inf"))
                sink_inf = sink.clone()
                sink_inf[0] = float("inf")
                sink_inf[1] = float("inf")
                mla.sink.copy_(sink_inf)
                got_inf = mla(
                    q_inf,
                    swa_indices,
                    swa_lengths,
                    indexed_indices=idx_indices,
                    indexed_lengths=idx_lengths,
                    page_table=page_table,
                )
                assert torch.isnan(got_inf[0, 0]).all()
                assert (got_inf[0, 1] == 0).all()


@torch.no_grad()
def test_bf16_dsa_indexer_sm120_recorded_session_capture_and_regressions() -> None:
    """Verify SM120 CuTeDSL BF16 DSA Sparse Indexer through real RecordedPreparationSession
    + custom_plan + session.tune() + session.capture() + CUDAGraph replay, plus regression tests
    for Triton SHORT_CTX_BYPASS leading invalid-page holes and write_keys odd-byte guard."""
    from hyperflare_recipes.components.bf16_dsa_indexer import (
        BF16_INDEX_BLOCK_SIZE,
        BF16_INDEX_CANDIDATE_BLOCKS,
        BF16_INDEX_HEAD_DIM,
        BF16_INDEX_NUM_HEADS,
        BF16_INDEX_RECORD_BYTES,
        BF16_INDEX_TOPK,
        PreparedBF16Indexer,
        bf16_dsa_indexer_reference,
    )
    from ignition.preparation.aot import rebase_view
    from ignition.preparation.tuning import RecordedPreparationSession

    torch.manual_seed(17)
    device = torch.device("cuda:0")

    page_size = 128
    vis_long = 20005
    num_pages = (vis_long + page_size - 1) // page_size + 2
    idx_cache = torch.zeros(
        (num_pages, page_size * BF16_INDEX_RECORD_BYTES),
        dtype=torch.uint8,
        device=device,
    )
    perm = torch.randperm(num_pages, dtype=torch.int32, device=device)
    keys = torch.randn(
        (vis_long, BF16_INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    keys[20000:20005].zero_()
    logical = torch.arange(vis_long, dtype=torch.int64, device=device)
    slots = perm[logical // page_size].to(torch.int64) * page_size + (
        logical % page_size
    )

    q = torch.randn(
        (2, BF16_INDEX_NUM_HEADS, BF16_INDEX_HEAD_DIM),
        dtype=torch.bfloat16,
        device=device,
    )
    w = torch.randn(
        (2, BF16_INDEX_NUM_HEADS), dtype=torch.bfloat16, device=device
    ) * float(128**-0.5 * 32**-0.5)
    pages = (
        perm[: (vis_long + page_size - 1) // page_size][None, :]
        .expand(2, -1)
        .contiguous()
    )
    lengths = torch.tensor([vis_long, 300], dtype=torch.int32, device=device)
    active = lengths.amax().view(1)
    out_sel = torch.full((2, BF16_INDEX_TOPK), -1, dtype=torch.int32, device=device)
    cand_out = torch.full(
        (2, BF16_INDEX_CANDIDATE_BLOCKS * BF16_INDEX_BLOCK_SIZE),
        -1,
        dtype=torch.int32,
        device=device,
    )
    cnt_out = torch.zeros((2,), dtype=torch.int32, device=device)
    out_cons = torch.full((2, BF16_INDEX_TOPK), -1, dtype=torch.int32, device=device)

    with RecordedPreparationSession(
        device=device,
        checkpoint="bf16-dsa-indexer",
        workload_schema="rows2-hier-consume-bf16",
        numerical_policy="checkpoint",
        compile_workers=2,
    ) as session:
        indexer = PreparedBF16Indexer(
            q,
            w,
            idx_cache,
            pages,
            lengths,
            active,
            out_sel,
            page_size=page_size,
            session=session,
            name="gpu.hier",
            workspace=None,
            candidates_out=cand_out,
            counts_out=cnt_out,
        )
        indexer_cons = PreparedBF16Indexer(
            q,
            w,
            idx_cache,
            pages,
            lengths,
            active,
            out_cons,
            page_size=page_size,
            session=session,
            name="gpu.cons",
            workspace=None,
            candidates=cand_out,
            counts=cnt_out,
        )
        assert indexer.plan is not None and indexer_cons.plan is not None
        session.tune(show_progress=False)

        indexer.write_keys(keys, slots)

        def forward():
            indexer()
            indexer_cons()
            return out_sel, out_cons

        with torch._inductor.config.patch(compile_threads=1):
            compiled = torch.compile(forward, fullgraph=True)
            compiled()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        out_sel.fill_(-1)
        out_cons.fill_(-1)
        graph.replay()
        torch.cuda.synchronize()

    ref_sel, _ref_cand, ref_cnt = bf16_dsa_indexer_reference(
        q,
        w,
        idx_cache,
        pages,
        lengths,
        page_size=page_size,
        produce_candidates=True,
    )
    torch.testing.assert_close(cnt_out, ref_cnt)
    for r in range(2):
        k_valid = min(BF16_INDEX_TOPK, int(lengths[r].item()))
        got_set = set(out_sel[r, :k_valid].tolist())
        ref_set = set(ref_sel[r, :k_valid].tolist())
        assert len(got_set & ref_set) >= k_valid - 2
        assert (out_sel[r, k_valid:] == -1).all()
        cons_set = set(out_cons[r, :k_valid].tolist())
        assert len(cons_set & ref_set) >= k_valid - 2
        assert (out_cons[r, k_valid:] == -1).all()
    assert cand_out[0, int(cnt_out[0].item()) - 5 : int(cnt_out[0].item())].tolist() == [
        20000,
        20001,
        20002,
        20003,
        20004,
    ]

    # Regression test: Triton SHORT_CTX_BYPASS=True with invalid/unmapped leading page
    # must emit contiguous valid IDs followed by contiguous -1 tail (never leading -1 holes)
    for rows_short in (2, 4):  # tests both partition scan (rows=2) and multiquery scan (rows=4)
        q_s = torch.randn(
            (rows_short, BF16_INDEX_NUM_HEADS, BF16_INDEX_HEAD_DIM),
            dtype=torch.bfloat16,
            device=device,
        )
        w_s = torch.ones(
            (rows_short, BF16_INDEX_NUM_HEADS), dtype=torch.bfloat16, device=device
        )
        # Page 0 is invalid (-1), page 1 is valid (0) -> valid tokens are [128..199] (72 tokens)
        pages_s = torch.tensor([[-1, 0]] * rows_short, dtype=torch.int32, device=device)
        lens_s = torch.full((rows_short,), 200, dtype=torch.int32, device=device)
        act_s = lens_s.amax().view(1)
        out_s = torch.full((rows_short, BF16_INDEX_TOPK), -1, dtype=torch.int32, device=device)
        idx_s = PreparedBF16Indexer(
            q_s,
            w_s,
            idx_cache,
            pages_s,
            lens_s,
            act_s,
            out_s,
            page_size=page_size,
            session=None,
            name=f"short_bypass_{rows_short}",
            workspace=None,
            short_ctx_bypass=True,
        )
        # Force Triton fallback to directly exercise both Triton SHORT_CTX_BYPASS kernels
        idx_s._cute_query = None
        idx_s()
        torch.cuda.synchronize()
        expected_ids = list(range(128, 200))
        for r in range(rows_short):
            assert out_s[r, :72].tolist() == expected_ids
            assert (out_s[r, 72:] == -1).all()

    # Regression test: odd-byte rebase_view rejected in write_keys
    raw_odd = torch.empty((2 * page_size * BF16_INDEX_RECORD_BYTES + 1,), dtype=torch.uint8, device=device)
    odd_cache = rebase_view(raw_odd[1:].view(2, page_size * BF16_INDEX_RECORD_BYTES))
    idx_odd = PreparedBF16Indexer(
        q, w, odd_cache, pages[:, :1].contiguous(), torch.tensor([64, 64], dtype=torch.int32, device=device),
        torch.tensor([64], dtype=torch.int32, device=device), out_sel,
        page_size=page_size, session=None, name="odd_wk", workspace=None,
    )
    with pytest.raises(ValueError, match="2-byte aligned"):
        idx_odd.write_keys(keys[:4], slots[:4])
