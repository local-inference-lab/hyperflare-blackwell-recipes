# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sparse latent attention survives arena replacement and native graph replay."""

import math
import os

import pytest
import torch
from b12x.attention import sparse_mla
from b12x.attention._shared.mla.reference import unpack_mla_kv_cache_reference

from hyperflare_recipes.components.sparse_mla import (
    PreparedGlmNsaLatentCacheWriter,
    PreparedLatentCacheWriter,
    PreparedSparseMLA,
)
from ignition.preparation.compilation import compile_forward
from ignition.preparation.graphs import PreparedGraphBundle
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="explicit CUDA assignment required")

_GLM_NSA_NOPE_DIM = 512
_GLM_NSA_ROPE_DIM = 64
_GLM_NSA_HEAD_DIM = _GLM_NSA_NOPE_DIM + _GLM_NSA_ROPE_DIM
_GLM_NSA_RECORD_BYTES = 656
_GLM_NSA_SCALE = _GLM_NSA_HEAD_DIM**-0.5
_LN2 = math.log(2.0)


def _dual_bank_glm_nsa_reference(
    q: torch.Tensor,
    main_cache: torch.Tensor,
    main_indices: torch.Tensor,
    main_lengths: torch.Tensor,
    extra_cache: torch.Tensor,
    extra_indices: torch.Tensor,
    extra_lengths: torch.Tensor,
    *,
    softmax_scale: float = _GLM_NSA_SCALE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 single-softmax reference over two 656-byte GLM_NSA cache banks."""
    main_kv = unpack_mla_kv_cache_reference(
        main_cache.reshape(-1, 1, _GLM_NSA_RECORD_BYTES)
    ).squeeze(1).to(torch.float32)
    extra_kv = unpack_mla_kv_cache_reference(
        extra_cache.reshape(-1, 1, _GLM_NSA_RECORD_BYTES)
    ).squeeze(1).to(torch.float32)
    rows, heads, _ = q.shape
    q_f = q.to(torch.float32)
    out = torch.zeros((rows, heads, _GLM_NSA_NOPE_DIM), dtype=torch.float32, device=q.device)
    lse_base2 = torch.full((rows, heads), float("-inf"), dtype=torch.float32, device=q.device)
    tiny = torch.finfo(torch.float32).tiny
    for row in range(rows):
        m_len = int(main_lengths[row].item())
        e_len = int(extra_lengths[row].item())
        m_idx = main_indices[row, :m_len].to(torch.long)
        e_idx = extra_indices[row, :e_len].to(torch.long)
        m_idx = m_idx[(m_idx >= 0) & (m_idx < main_kv.shape[0])]
        e_idx = e_idx[(e_idx >= 0) & (e_idx < extra_kv.shape[0])]
        k_parts = []
        v_parts = []
        if m_idx.numel() > 0:
            selected_main = main_kv.index_select(0, m_idx)
            k_parts.append(selected_main)
            v_parts.append(selected_main[:, :_GLM_NSA_NOPE_DIM])
        if e_idx.numel() > 0:
            selected_extra = extra_kv.index_select(0, e_idx)
            k_parts.append(selected_extra)
            v_parts.append(selected_extra[:, :_GLM_NSA_NOPE_DIM])
        if not k_parts:
            continue
        k_cat = torch.cat(k_parts, dim=0)
        v_cat = torch.cat(v_parts, dim=0)
        scores = torch.matmul(q_f[row], k_cat.transpose(0, 1)) * float(softmax_scale)
        row_max = scores.amax(dim=-1, keepdim=True)
        exp_scores = torch.exp(scores - row_max)
        denom = exp_scores.sum(dim=-1, keepdim=True)
        probs = exp_scores / denom.clamp_min(tiny)
        out[row] = torch.matmul(probs, v_cat)
        lse_base2[row] = (torch.log(denom) + row_max).squeeze(-1) / _LN2
    return out.to(torch.bfloat16), lse_base2


def _assert_matches_dual_reference(
    got_out: torch.Tensor,
    got_lse: torch.Tensor | None,
    ref_out: torch.Tensor,
    ref_lse: torch.Tensor,
) -> None:
    assert got_out.shape == ref_out.shape
    if got_lse is not None:
        assert got_lse.shape == ref_lse.shape
    for row in range(ref_out.shape[0]):
        if not torch.isfinite(ref_lse[row]).any():
            assert not got_out[row].count_nonzero()
            if got_lse is not None:
                assert torch.isneginf(got_lse[row]).all()
            continue
        cos = torch.nn.functional.cosine_similarity(
            got_out[row].float().flatten(),
            ref_out[row].float().flatten(),
            dim=0,
        ).item()
        max_abs = (got_out[row].float() - ref_out[row].float()).abs().max().item()
        assert cos > 0.998, f"row {row}: cosine similarity {cos:.6f} <= 0.998"
        assert max_abs < 3e-2, f"row {row}: max abs error {max_abs:.6f} >= 3e-2"
        if got_lse is not None:
            lse_err = (got_lse[row].float() - ref_lse[row].float()).abs().max().item()
            assert lse_err < 5e-2, f"row {row}: lse error {lse_err:.6f} >= 5e-2"


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("mode,rows,heads", [("decode", 2, 32), ("extend", 4096, 16)])
@torch.no_grad()
def test_native_sparse_attention_rebinds_selected_arena(mode, rows, heads, functional):
    device = torch.device("cuda:0")
    records = ((rows + 192 + 63) // 64) * 64
    source = torch.zeros((rows, 512), dtype=torch.bfloat16, device=device)
    query = torch.zeros((rows, heads, 512), dtype=torch.bfloat16, device=device)
    cache = torch.zeros((records // 64, 64, 528), dtype=torch.uint8, device=device)
    slots = torch.arange(rows, dtype=torch.int64, device=device)
    selected = torch.full((rows, 2051), -1, dtype=torch.int32, device=device)
    visible = min(rows, 2051)
    selected[:, :visible] = slots[:visible].to(torch.int32)
    lengths = torch.arange(1, rows + 1, dtype=torch.int32, device=device).clamp_max(2051)
    output = torch.empty_like(query)
    observed = torch.empty_like(query)
    arena = ScratchArena(device)
    worker = None
    graph = torch.cuda.CUDAGraph()
    with RecordedPreparationSession(device=device, checkpoint="sparse-mla-component",
            workload_schema="glm-latent-v1", numerical_policy="default") as session:
        try:
            session.register_scratch(arena)
            writer = PreparedLatentCacheWriter(source, cache, slots, session=session, name="cache-write")
            caps = sparse_mla.Caps(device=device, num_q_heads=heads, max_q_rows=rows, max_width=2051,
                softmax_scale=256**-.5, max_batch=rows, max_kv_rows=records, kv_dtype=torch.uint8,
                head_dim=512, v_head_dim=512, page_size=64, model_type=sparse_mla.ModelType.GLM_NEXT,
                cache_record_bytes=528, mode=mode)
            attention = PreparedSparseMLA(query, cache, selected, lengths, lengths, output,
                caps=caps, session=session, name="attention", workspace=arena)
            previous = arena.tensor
            arena.reserve(arena.nbytes + 1024)
            if functional:
                writer.functional(session=session)
                attention.functional(session=session)
            session.tune()
            if functional:
                assert attention.binding is attention.output is None
            else:
                assert attention.binding.runtime.scratch.shared_scratch.data_ptr() == arena.tensor.data_ptr()
            assert arena.tensor.data_ptr() != previous.data_ptr()
            del previous
            if functional:
                arena.release_preparation()

            def forward():
                if functional:
                    writer(source, slots)
                    result = attention(query, selected, lengths, lengths)
                else:
                    writer()
                    result = attention()
                arena.tensor.fill_(255)
                observed.copy_(result)

            compiled = compile_forward(forward)
            compiled()
            torch.cuda.synchronize(device)
            with session.capture(), torch.cuda.graph(graph):
                compiled()
            session.freeze()
            bundle = PreparedGraphBundle(device=0, graphs={mode: graph},
                buffers={"source": source, "query": query, "cache": cache, "output": observed},
                resources=(writer, attention, compiled, arena, session))
            worker = bundle.start_worker()
            for offset in (0, 64, 192):
                source.normal_(std=.1)
                query.normal_(std=.1)
                slots.copy_(torch.arange(rows, dtype=torch.int64, device=device) + offset)
                if mode == "decode":
                    slots[-1] = -1
                    lengths[-1] = 0
                selected[:, :visible] = slots[:visible].to(torch.int32)
                cache.zero_()
                forward()
                expected_output, expected_cache = observed.clone(), cache.clone()
                observed.fill_(42)
                cache.zero_()
                torch.cuda.synchronize(device)
                before = torch.cuda.memory_stats(device)
                ticket = worker.submit(0, repetitions=3)
                completion = worker.poll(timeout_ms=120000)
                assert completion is not None and completion.ticket == ticket and completion.error is None
                after = torch.cuda.memory_stats(device)
                for key in ("allocation.all.allocated", "allocation.all.freed",
                            "segment.all.allocated", "segment.all.freed"):
                    assert before[key] == after[key]
                torch.testing.assert_close(observed, expected_output, rtol=0, atol=0)
                torch.testing.assert_close(cache, expected_cache, rtol=0, atol=0)
                if mode == "decode":
                    assert not observed[-1].count_nonzero()
        finally:
            if worker is not None:
                worker.close()
            graph.reset()


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("mode,rows,heads", [("decode", 4, 8), ("extend", 128, 16)])
@torch.no_grad()
def test_glm_nsa_dual_bank_sparse_attention_graph_replay(mode, rows, heads, functional):
    device = torch.device("cuda:0")
    main_width = 256
    extra_width = 128
    write_tokens = max(rows, 192)
    initial_pages = ((write_tokens + 63) // 64) + 1
    rebound_pages = initial_pages + 3
    main_records = rebound_pages * 64

    main_latent = torch.zeros((write_tokens, _GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device)
    main_k_pe = torch.zeros((write_tokens, _GLM_NSA_ROPE_DIM), dtype=torch.bfloat16, device=device)
    extra_latent = torch.zeros((write_tokens, _GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device)
    extra_k_pe = torch.zeros((write_tokens, _GLM_NSA_ROPE_DIM), dtype=torch.bfloat16, device=device)
    main_cache = torch.zeros((initial_pages, 64, _GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    extra_cache = torch.zeros((initial_pages, 64, _GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    rebound_main_cache = torch.zeros((rebound_pages, 64, _GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    rebound_extra_cache = torch.zeros((rebound_pages, 64, _GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    main_slots = torch.arange(write_tokens, dtype=torch.int64, device=device)
    extra_slots = torch.arange(write_tokens, dtype=torch.int64, device=device)

    query = torch.zeros((rows, heads, _GLM_NSA_HEAD_DIM), dtype=torch.bfloat16, device=device)
    selected = torch.full((rows, main_width), -1, dtype=torch.int32, device=device)
    extra_selected = torch.full((rows, extra_width), -1, dtype=torch.int32, device=device)
    cache_lengths = torch.full((rows,), write_tokens, dtype=torch.int32, device=device)
    selected_lengths = torch.full((rows,), min(write_tokens, main_width), dtype=torch.int32, device=device)
    extra_selected_lengths = torch.full((rows,), min(write_tokens, extra_width), dtype=torch.int32, device=device)
    output = torch.empty((rows, heads, _GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device)
    observed = torch.empty_like(output)

    arena = ScratchArena(device)
    worker = None
    graph = torch.cuda.CUDAGraph()
    with RecordedPreparationSession(device=device, checkpoint="sparse-mla-dual-component",
            workload_schema="glm-nsa-dual-v1", numerical_policy="default") as session:
        try:
            session.register_scratch(arena)
            main_writer = PreparedGlmNsaLatentCacheWriter(
                main_latent, main_k_pe, main_cache, main_slots, session=session, name="main-cache-write")
            extra_writer = PreparedGlmNsaLatentCacheWriter(
                extra_latent, extra_k_pe, extra_cache, extra_slots, session=session, name="extra-cache-write")
            caps = sparse_mla.Caps(
                device=device, num_q_heads=heads, max_q_rows=rows, max_width=main_width,
                softmax_scale=_GLM_NSA_SCALE, max_batch=rows, max_kv_rows=main_records,
                kv_dtype=torch.uint8, head_dim=_GLM_NSA_HEAD_DIM, v_head_dim=_GLM_NSA_NOPE_DIM,
                page_size=64, model_type=sparse_mla.ModelType.GLM_NSA,
                cache_record_bytes=_GLM_NSA_RECORD_BYTES, has_extra_cache=True,
                max_extra_width=extra_width, extra_page_size=64, mode=mode,
            )
            attention = PreparedSparseMLA(
                query, main_cache, selected, cache_lengths, selected_lengths, output,
                caps=caps, session=session, name="dual-attention", workspace=arena,
                extra_cache=extra_cache, extra_selected=extra_selected,
                extra_selected_lengths=extra_selected_lengths,
            )
            previous = arena.tensor
            arena.reserve(arena.nbytes + 1024)
            if functional:
                main_writer.functional(session=session)
                extra_writer.functional(session=session)
                attention.functional(session=session)
            session.tune()
            if functional:
                assert attention.binding is attention.output is None
                assert main_writer.latent is main_writer.k_pe is main_writer.slots is None
                assert extra_writer.latent is extra_writer.k_pe is extra_writer.slots is None
            else:
                assert attention.binding.runtime.scratch.shared_scratch.data_ptr() == arena.tensor.data_ptr()
            assert arena.tensor.data_ptr() != previous.data_ptr()
            del previous
            if functional:
                arena.release_preparation()

            # Replace both banks with larger pools before compiling and capturing the graph.
            main_cache.zero_()
            extra_cache.zero_()
            main_writer.rebind_cache(rebound_main_cache)
            extra_writer.rebind_cache(rebound_extra_cache)
            attention.rebind_cache(rebound_main_cache)
            attention.rebind_extra_cache(rebound_extra_cache)
            if not functional:
                assert attention.binding.kv_cache is rebound_main_cache
                assert attention.binding.extra_kv_cache is rebound_extra_cache

            def forward():
                if functional:
                    main_writer(main_latent, main_k_pe, main_slots)
                    extra_writer(extra_latent, extra_k_pe, extra_slots)
                    result = attention(
                        query, selected, cache_lengths, selected_lengths,
                        extra_selected=extra_selected, extra_selected_lengths=extra_selected_lengths,
                    )
                else:
                    main_writer()
                    extra_writer()
                    result = attention()
                arena.tensor.fill_(255)
                observed.copy_(result)

            compiled = compile_forward(forward)
            compiled()
            torch.cuda.synchronize(device)
            with session.capture(), torch.cuda.graph(graph):
                compiled()
            session.freeze()
            bundle = PreparedGraphBundle(
                device=0,
                graphs={mode: graph},
                buffers={
                    "main_latent": main_latent,
                    "main_k_pe": main_k_pe,
                    "extra_latent": extra_latent,
                    "extra_k_pe": extra_k_pe,
                    "query": query,
                    "main_cache": rebound_main_cache,
                    "extra_cache": rebound_extra_cache,
                    "output": observed,
                },
                resources=(main_writer, extra_writer, attention, compiled, arena, session),
            )
            worker = bundle.start_worker()
            gen = torch.Generator(device="cpu").manual_seed(5400 + rows + heads)
            for offset in (0, 64):
                main_latent.copy_((torch.randn(main_latent.shape, generator=gen) * 0.25).to(device=device, dtype=torch.bfloat16))
                main_k_pe.copy_((torch.randn(main_k_pe.shape, generator=gen) * 0.30).to(device=device, dtype=torch.bfloat16))
                extra_latent.copy_((torch.randn(extra_latent.shape, generator=gen) * 0.40).to(device=device, dtype=torch.bfloat16))
                extra_k_pe.copy_((torch.randn(extra_k_pe.shape, generator=gen) * 0.35).to(device=device, dtype=torch.bfloat16))
                query.copy_((torch.randn(query.shape, generator=gen) * 0.25).to(device=device, dtype=torch.bfloat16))

                main_slots.copy_(torch.arange(write_tokens, dtype=torch.int64, device=device) + offset)
                extra_slots.copy_(torch.arange(write_tokens, dtype=torch.int64, device=device) + offset)
                # Negative slots are skipped by the writer.
                main_slots[-1] = -1
                extra_slots[-1] = -1
                valid_count = write_tokens - 1

                selected.fill_(-1)
                extra_selected.fill_(-1)
                main_lens_host = []
                extra_lens_host = []
                pattern_main = [min(valid_count, main_width), 64, 17, 0]
                pattern_extra = [min(valid_count, extra_width), 17, 1, 0]
                for row in range(rows):
                    if row < 4:
                        m_len = pattern_main[row]
                        e_len = pattern_extra[row]
                    else:
                        m_len = min(valid_count, 32 + (row % (main_width - 32)))
                        e_len = min(valid_count, (row * 13) % (extra_width + 1))
                    if m_len > 0:
                        selected[row, :m_len] = main_slots[:m_len].to(torch.int32)
                    if e_len > 0:
                        # Reuse the same slot offsets in Bank 1 to test overlapping indices across banks.
                        extra_selected[row, :e_len] = extra_slots[:e_len].to(torch.int32)
                    main_lens_host.append(m_len)
                    extra_lens_host.append(e_len)
                selected[0, 3:6] = -1
                extra_selected[0, 2:5] = -1
                cache_lengths.fill_(offset + valid_count)
                selected_lengths.copy_(torch.tensor(main_lens_host, dtype=torch.int32, device=device))
                extra_selected_lengths.copy_(torch.tensor(extra_lens_host, dtype=torch.int32, device=device))

                rebound_main_cache.zero_()
                rebound_extra_cache.zero_()
                forward()
                expected_output = observed.clone()
                expected_main_cache = rebound_main_cache.clone()
                expected_extra_cache = rebound_extra_cache.clone()

                observed.fill_(42)
                rebound_main_cache.zero_()
                rebound_extra_cache.zero_()
                torch.cuda.synchronize(device)
                before = torch.cuda.memory_stats(device)
                ticket = worker.submit(0, repetitions=3)
                completion = worker.poll(timeout_ms=120000)
                assert completion is not None and completion.ticket == ticket and completion.error is None
                after = torch.cuda.memory_stats(device)
                for key in ("allocation.all.allocated", "allocation.all.freed",
                            "segment.all.allocated", "segment.all.freed"):
                    assert before[key] == after[key]

                torch.testing.assert_close(observed, expected_output, rtol=0, atol=0)
                torch.testing.assert_close(rebound_main_cache, expected_main_cache, rtol=0, atol=0)
                torch.testing.assert_close(rebound_extra_cache, expected_extra_cache, rtol=0, atol=0)
                assert not main_cache.count_nonzero()
                assert not extra_cache.count_nonzero()
                assert not observed[3].count_nonzero()

                ref_out, ref_lse = _dual_bank_glm_nsa_reference(
                    query, rebound_main_cache, selected, selected_lengths,
                    rebound_extra_cache, extra_selected, extra_selected_lengths,
                )
                _assert_matches_dual_reference(observed, None, ref_out, ref_lse)
        finally:
            if worker is not None:
                worker.close()
            graph.reset()


@pytest.mark.parametrize("functional", [False, True])
@torch.no_grad()
def test_glm_nsa_dual_bank_lse_and_attend_in_scratch(functional):
    device = torch.device("cuda:0")
    rows, heads = 4, 8
    main_width, extra_width = 256, 128
    tokens = 256
    pages = tokens // 64

    gen = torch.Generator(device="cpu").manual_seed(6401 if functional else 6400)
    main_latent = (torch.randn((tokens, _GLM_NSA_NOPE_DIM), generator=gen) * 0.25).to(device=device, dtype=torch.bfloat16)
    main_k_pe = (torch.randn((tokens, _GLM_NSA_ROPE_DIM), generator=gen) * 0.30).to(device=device, dtype=torch.bfloat16)
    extra_latent = (torch.randn((tokens, _GLM_NSA_NOPE_DIM), generator=gen) * 0.45).to(device=device, dtype=torch.bfloat16)
    extra_k_pe = (torch.randn((tokens, _GLM_NSA_ROPE_DIM), generator=gen) * 0.35).to(device=device, dtype=torch.bfloat16)
    main_cache = torch.zeros((pages, 64, _GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    extra_cache = torch.zeros((pages, 64, _GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    slots = torch.arange(tokens, dtype=torch.int64, device=device)

    query = (torch.randn((rows, heads, _GLM_NSA_HEAD_DIM), generator=gen) * 0.25).to(device=device, dtype=torch.bfloat16)
    selected = torch.arange(main_width, dtype=torch.int32, device=device).unsqueeze(0).expand(rows, -1).contiguous()
    extra_selected = torch.arange(extra_width, dtype=torch.int32, device=device).unsqueeze(0).expand(rows, -1).contiguous()
    cache_lengths = torch.full((rows,), tokens, dtype=torch.int32, device=device)
    selected_lengths = torch.tensor([256, 128, 17, 0], dtype=torch.int32, device=device)
    extra_selected_lengths = torch.tensor([128, 65, 1, 0], dtype=torch.int32, device=device)
    output = torch.empty((rows, heads, _GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device)
    lse = torch.empty((rows, heads), dtype=torch.float32, device=device)
    observed_out = torch.empty_like(output)
    observed_lse = torch.empty_like(lse)

    arena = ScratchArena(device)
    graph = torch.cuda.CUDAGraph()
    with RecordedPreparationSession(device=device, checkpoint="sparse-mla-dual-lse",
            workload_schema="glm-nsa-dual-lse-v1", numerical_policy="default") as session:
        try:
            session.register_scratch(arena)
            main_writer = PreparedGlmNsaLatentCacheWriter(
                main_latent, main_k_pe, main_cache, slots, session=session, name="main-write")
            extra_writer = PreparedGlmNsaLatentCacheWriter(
                extra_latent, extra_k_pe, extra_cache, slots, session=session, name="extra-write")
            caps = sparse_mla.Caps(
                device=device, num_q_heads=heads, max_q_rows=rows, max_width=main_width,
                softmax_scale=_GLM_NSA_SCALE, max_batch=rows, max_kv_rows=tokens,
                kv_dtype=torch.uint8, head_dim=_GLM_NSA_HEAD_DIM, v_head_dim=_GLM_NSA_NOPE_DIM,
                page_size=64, model_type=sparse_mla.ModelType.GLM_NSA,
                cache_record_bytes=_GLM_NSA_RECORD_BYTES, has_extra_cache=True,
                max_extra_width=extra_width, extra_page_size=64, mode="decode", return_lse=True,
            )
            attention = PreparedSparseMLA(
                query, main_cache, selected, cache_lengths, selected_lengths, output,
                caps=caps, session=session, name="dual-decode-lse", workspace=arena, lse=lse,
                extra_cache=extra_cache, extra_selected=extra_selected,
                extra_selected_lengths=extra_selected_lengths,
            )
            if functional:
                main_writer.functional(session=session)
                extra_writer.functional(session=session)
                attention.functional(session=session)
            session.tune()
            if functional:
                arena.release_preparation()

            def forward():
                if functional:
                    main_writer(main_latent, main_k_pe, slots)
                    extra_writer(extra_latent, extra_k_pe, slots)
                    out_val, lse_val = attention(
                        query, selected, cache_lengths, selected_lengths,
                        extra_selected=extra_selected, extra_selected_lengths=extra_selected_lengths,
                    )
                    observed_out.copy_(out_val)
                    observed_lse.copy_(lse_val)
                else:
                    main_writer()
                    extra_writer()
                    attention()
                    observed_out.copy_(output)
                    observed_lse.copy_(lse)

            compiled = compile_forward(forward)
            compiled()
            torch.cuda.synchronize(device)
            with session.capture(), torch.cuda.graph(graph):
                compiled()
            session.freeze()

            observed_out.fill_(42)
            observed_lse.fill_(42)
            graph.replay()
            torch.cuda.synchronize(device)

            ref_out, ref_lse = _dual_bank_glm_nsa_reference(
                query, main_cache, selected, selected_lengths,
                extra_cache, extra_selected, extra_selected_lengths,
            )
            _assert_matches_dual_reference(observed_out, observed_lse, ref_out, ref_lse)

            if not functional:
                scratch_out, scratch_lse = attention.attend_in_scratch()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(scratch_out, observed_out, rtol=0, atol=0)
                torch.testing.assert_close(scratch_lse, observed_lse, rtol=0, atol=0)
        finally:
            graph.reset()


@torch.no_grad()
def test_glm_nsa_dual_bank_attend_and_expand_and_cache_overrides():
    device = torch.device("cuda:0")
    rows, heads, v_out_dim = 64, 16, 256
    main_width, extra_width = 256, 128
    tokens = 256
    pages = tokens // 64

    gen = torch.Generator(device="cpu").manual_seed(7400)
    main_latent = (torch.randn((tokens, _GLM_NSA_NOPE_DIM), generator=gen) * 0.25).to(device=device, dtype=torch.bfloat16)
    main_k_pe = (torch.randn((tokens, _GLM_NSA_ROPE_DIM), generator=gen) * 0.30).to(device=device, dtype=torch.bfloat16)
    extra_latent = (torch.randn((tokens, _GLM_NSA_NOPE_DIM), generator=gen) * 0.40).to(device=device, dtype=torch.bfloat16)
    extra_k_pe = (torch.randn((tokens, _GLM_NSA_ROPE_DIM), generator=gen) * 0.35).to(device=device, dtype=torch.bfloat16)
    bound_main_cache = torch.zeros((pages, 64, _GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    bound_extra_cache = torch.zeros((pages, 64, _GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    override_main_cache = torch.zeros((pages, 64, _GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    override_extra_cache = torch.zeros((pages, 64, _GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    slots = torch.arange(tokens, dtype=torch.int64, device=device)

    query = (torch.randn((rows, heads, _GLM_NSA_HEAD_DIM), generator=gen) * 0.25).to(device=device, dtype=torch.bfloat16)
    expand_weight = (torch.randn((heads, _GLM_NSA_NOPE_DIM, v_out_dim), generator=gen) * 0.05).to(
        device=device, dtype=torch.bfloat16)
    selected = torch.arange(main_width, dtype=torch.int32, device=device).unsqueeze(0).expand(rows, -1).contiguous()
    extra_selected = torch.arange(extra_width, dtype=torch.int32, device=device).unsqueeze(0).expand(rows, -1).contiguous()
    cache_lengths = torch.full((rows,), tokens, dtype=torch.int32, device=device)
    selected_lengths = torch.arange(1, rows + 1, dtype=torch.int32, device=device).clamp_max(main_width)
    extra_selected_lengths = torch.arange(0, rows, dtype=torch.int32, device=device).clamp_max(extra_width)
    output = torch.empty((rows, heads, _GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device)
    observed_attended = torch.empty_like(output)
    observed_expanded = torch.empty((rows, heads, v_out_dim), dtype=torch.bfloat16, device=device)

    arena = ScratchArena(device)
    graph = torch.cuda.CUDAGraph()
    with RecordedPreparationSession(device=device, checkpoint="sparse-mla-dual-expand",
            workload_schema="glm-nsa-dual-expand-v1", numerical_policy="default") as session:
        try:
            session.register_scratch(arena)
            writer = PreparedGlmNsaLatentCacheWriter(
                main_latent, main_k_pe, bound_main_cache, slots, session=session, name="writer")
            caps = sparse_mla.Caps(
                device=device, num_q_heads=heads, max_q_rows=rows, max_width=main_width,
                softmax_scale=_GLM_NSA_SCALE, max_batch=rows, max_kv_rows=tokens,
                kv_dtype=torch.uint8, head_dim=_GLM_NSA_HEAD_DIM, v_head_dim=_GLM_NSA_NOPE_DIM,
                page_size=64, model_type=sparse_mla.ModelType.GLM_NSA,
                cache_record_bytes=_GLM_NSA_RECORD_BYTES, has_extra_cache=True,
                max_extra_width=extra_width, extra_page_size=64, mode="extend",
            )
            attention = PreparedSparseMLA(
                query, bound_main_cache, selected, cache_lengths, selected_lengths, output,
                caps=caps, session=session, name="dual-extend-expand", workspace=arena,
                extra_cache=bound_extra_cache, extra_selected=extra_selected,
                extra_selected_lengths=extra_selected_lengths,
            )
            writer.functional(session=session)
            attention.functional(session=session)
            session.tune()
            arena.release_preparation()
            bound_main_cache.zero_()
            bound_extra_cache.zero_()

            def forward():
                writer(main_latent, main_k_pe, slots, cache=override_main_cache)
                writer(extra_latent, extra_k_pe, slots, cache=override_extra_cache)
                attended = attention(
                    query, selected, cache_lengths, selected_lengths,
                    cache=override_main_cache, extra_cache=override_extra_cache,
                    extra_selected=extra_selected, extra_selected_lengths=extra_selected_lengths,
                )
                expanded = attention.attend_and_expand(
                    query, selected, cache_lengths, selected_lengths, expand_weight,
                    cache=override_main_cache, extra_cache=override_extra_cache,
                    extra_selected=extra_selected, extra_selected_lengths=extra_selected_lengths,
                )
                observed_attended.copy_(attended)
                observed_expanded.copy_(expanded)

            compiled = compile_forward(forward)
            compiled()
            torch.cuda.synchronize(device)
            with session.capture(), torch.cuda.graph(graph):
                compiled()
            session.freeze()

            observed_attended.fill_(42)
            observed_expanded.fill_(42)
            override_main_cache.zero_()
            override_extra_cache.zero_()
            graph.replay()
            torch.cuda.synchronize(device)

            assert not bound_main_cache.count_nonzero()
            assert not bound_extra_cache.count_nonzero()
            expected_expanded = torch.bmm(
                observed_attended.transpose(0, 1), expand_weight
            ).transpose(0, 1)
            torch.testing.assert_close(observed_expanded, expected_expanded, rtol=0, atol=0)
            ref_out, ref_lse = _dual_bank_glm_nsa_reference(
                query, override_main_cache, selected, selected_lengths,
                override_extra_cache, extra_selected, extra_selected_lengths,
            )
            _assert_matches_dual_reference(observed_attended, None, ref_out, ref_lse)
        finally:
            graph.reset()


@torch.no_grad()
def test_dual_bank_sparse_mla_contract_validation():
    device = torch.device("cuda:0")
    rows, heads = 2, 8
    query = torch.zeros((rows, heads, _GLM_NSA_HEAD_DIM), dtype=torch.bfloat16, device=device)
    latent = torch.zeros((rows, _GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device)
    k_pe = torch.zeros((rows, _GLM_NSA_ROPE_DIM), dtype=torch.bfloat16, device=device)
    cache = torch.zeros((1, 64, _GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    extra_cache = torch.zeros((1, 64, _GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    slots = torch.arange(rows, dtype=torch.int64, device=device)
    selected = torch.zeros((rows, 64), dtype=torch.int32, device=device)
    extra_selected = torch.zeros((rows, 128), dtype=torch.int32, device=device)
    lengths = torch.full((rows,), rows, dtype=torch.int32, device=device)
    output = torch.empty((rows, heads, _GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device)
    expand_weight = torch.zeros((heads, _GLM_NSA_NOPE_DIM, 256), dtype=torch.bfloat16, device=device)

    single_caps = sparse_mla.Caps(
        device=device, num_q_heads=heads, max_q_rows=rows, max_width=64,
        softmax_scale=_GLM_NSA_SCALE, max_batch=rows, max_kv_rows=64,
        kv_dtype=torch.uint8, head_dim=_GLM_NSA_HEAD_DIM, v_head_dim=_GLM_NSA_NOPE_DIM,
        page_size=64, model_type=sparse_mla.ModelType.GLM_NSA,
        cache_record_bytes=_GLM_NSA_RECORD_BYTES, mode="decode",
    )
    dual_caps = sparse_mla.Caps(
        device=device, num_q_heads=heads, max_q_rows=rows, max_width=64,
        softmax_scale=_GLM_NSA_SCALE, max_batch=rows, max_kv_rows=64,
        kv_dtype=torch.uint8, head_dim=_GLM_NSA_HEAD_DIM, v_head_dim=_GLM_NSA_NOPE_DIM,
        page_size=64, model_type=sparse_mla.ModelType.GLM_NSA,
        cache_record_bytes=_GLM_NSA_RECORD_BYTES, has_extra_cache=True,
        max_extra_width=128, extra_page_size=64, mode="decode",
    )

    arena = ScratchArena(device)
    with RecordedPreparationSession(device=device, checkpoint="sparse-mla-validation",
            workload_schema="glm-nsa-validation-v1", numerical_policy="default") as session:
        session.register_scratch(arena)
        writer = PreparedGlmNsaLatentCacheWriter(latent, k_pe, cache, slots, session=session, name="writer")
        with pytest.raises(ValueError, match="non-None"):
            writer.rebind_cache(None)

        with pytest.raises(ValueError, match="extra_cache, extra_selected, and extra_selected_lengths"):
            PreparedSparseMLA(query, cache, selected, lengths, lengths, output,
                caps=dual_caps, session=session, name="missing-extra", workspace=arena)

        with pytest.raises(ValueError, match="caps.has_extra_cache=True"):
            PreparedSparseMLA(query, cache, selected, lengths, lengths, output,
                caps=single_caps, session=session, name="unexpected-extra", workspace=arena,
                extra_cache=extra_cache, extra_selected=extra_selected, extra_selected_lengths=lengths)

        single = PreparedSparseMLA(query, cache, selected, lengths, lengths, output,
            caps=single_caps, session=session, name="single", workspace=arena).functional(session=session)
        dual = PreparedSparseMLA(query, cache, selected, lengths, lengths, output,
            caps=dual_caps, session=session, name="dual", workspace=arena,
            extra_cache=extra_cache, extra_selected=extra_selected,
            extra_selected_lengths=lengths).functional(session=session)
        session.tune()

        with pytest.raises(ValueError, match="caps.has_extra_cache=True"):
            single.rebind_extra_cache(extra_cache)
        with pytest.raises(ValueError, match="non-None"):
            dual.rebind_extra_cache(None)
        with pytest.raises(ValueError, match="caps.has_extra_cache=True"):
            single(query, selected, lengths, lengths, extra_cache=extra_cache)
        with pytest.raises(ValueError, match="caps.has_extra_cache=True"):
            single.attend_and_expand(query, selected, lengths, lengths, expand_weight, extra_selected=extra_selected)
        with pytest.raises(ValueError, match="extra_selected and extra_selected_lengths"):
            dual(query, selected, lengths, lengths)
        with pytest.raises(ValueError, match="extra_selected and extra_selected_lengths"):
            dual.attend_and_expand(query, selected, lengths, lengths, expand_weight)
