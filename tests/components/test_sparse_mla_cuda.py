# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sparse latent attention survives arena replacement and native graph replay."""

import os

import pytest
import torch
from b12x.attention import sparse_mla

from hyperflare_recipes.components.sparse_mla import PreparedLatentCacheWriter, PreparedSparseMLA
from ignition.preparation.compilation import compile_forward
from ignition.preparation.graphs import PreparedGraphBundle
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="explicit CUDA assignment required")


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


@torch.no_grad()
def test_sparse_mla_decode_autotunes_with_zeroed_export_scratch():
    """Decode autotuning uses private full-width fixtures even when export-time lengths are zero."""
    from b12x.attention._shared.mla.reference import pack_mla_kv_cache_reference, sparse_mla_reference

    device = torch.device("cuda:0")
    rows, heads, width = 2, 32, 512
    pages = (width + 63) // 64
    query = torch.zeros((rows, heads, 512), dtype=torch.bfloat16, device=device)
    cache = torch.zeros((pages, 64, 528), dtype=torch.uint8, device=device)
    selected = torch.zeros((rows, width), dtype=torch.int32, device=device)
    cache_lengths = torch.zeros((rows,), dtype=torch.int32, device=device)
    selected_lengths = torch.zeros((rows,), dtype=torch.int32, device=device)
    output = torch.full((rows, heads, 512), -1.0, dtype=torch.bfloat16, device=device)
    arena = ScratchArena(device)

    with RecordedPreparationSession(
        device=device,
        checkpoint="sparse-mla-zero-export-scratch",
        workload_schema="glm-latent-v1",
        numerical_policy="default",
        autotune_effort="default",
    ) as session:
        session.register_scratch(arena)
        caps = sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=width,
            softmax_scale=256**-0.5,
            max_batch=rows,
            max_kv_rows=pages * 64,
            kv_dtype=torch.uint8,
            head_dim=512,
            v_head_dim=512,
            page_size=64,
            model_type=sparse_mla.ModelType.GLM_NEXT,
            cache_record_bytes=528,
            mode="decode",
        )
        attention = PreparedSparseMLA(
            query, cache, selected, cache_lengths, selected_lengths, output,
            caps=caps, session=session, name="attention", workspace=arena,
        )
        session.tune()

        assert attention.plan.selection.source == "tuned"
        assert attention.plan.selection.config.num_splits >= 1
        # Export-time zeroed buffers remain untouched during autotuning.
        assert not query.count_nonzero()
        assert not cache.count_nonzero()
        assert not selected.count_nonzero()
        assert not cache_lengths.count_nonzero()
        assert not selected_lengths.count_nonzero()
        assert (output == -1.0).all()

        # Verify tuned plan matches reference attention on populated non-zero inputs.
        gen = torch.Generator(device=device).manual_seed(20261223)
        query.copy_(torch.randn((rows, heads, 512), dtype=torch.bfloat16, device=device, generator=gen) * 0.25)
        k_nope = torch.randn((pages * 64, 512), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
        packed = pack_mla_kv_cache_reference(k_nope)
        cache.copy_(packed.view(pages, 64, 528))
        selected.copy_(torch.arange(width, dtype=torch.int32, device=device).unsqueeze(0).expand(rows, width))
        cache_lengths.fill_(pages * 64)
        selected_lengths.fill_(width)
        result = attention()
        torch.cuda.synchronize(device)
        ref = sparse_mla_reference(
            q_all=query,
            kv_cache=packed,
            page_table_1=selected,
            active_token_counts=selected_lengths,
            sm_scale=256**-0.5,
            v_head_dim=512,
        )
        assert torch.isfinite(result.float()).all() and result.abs().max().item() > 0
        torch.testing.assert_close(result.float(), ref.to(result.dtype).float(), rtol=5e-2, atol=5e-2)
