# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Numerical parity, CUDA graph replay, and NaN-safety tests for PreparedWidePagedDecode."""

from __future__ import annotations

import math
import os

import pytest
import torch

from hyperflare_recipes.components.wide_paged_decode import PreparedWidePagedDecode
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires explicit GPU assignment via FLARE_RUN_CUDA_TESTS=1",
)


def _reference_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_lo_cache: torch.Tensor,
    v_hi_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    *,
    softmax_scale: float,
    k_descale: float = 1.0,
    v_descale: float = 1.0,
) -> torch.Tensor:
    tokens, num_q_heads, dim = q.shape
    page_size = k_cache.shape[1]
    num_kv_heads = k_cache.shape[2]
    gqa = num_q_heads // num_kv_heads
    batch = cache_seqlens.numel()
    out = torch.zeros_like(q, dtype=torch.float32)
    scale = softmax_scale * k_descale
    for b in range(batch):
        q_start = int(cu_seqlens_q[b].item())
        q_end = int(cu_seqlens_q[b + 1].item())
        q_len = q_end - q_start
        seq_len = int(cache_seqlens[b].item())
        if q_len <= 0 or seq_len <= 0:
            continue
        num_pages = (seq_len + page_size - 1) // page_size
        pages = page_table[b, :num_pages].long()
        k_seq = k_cache[pages].reshape(num_pages * page_size, num_kv_heads, dim)[:seq_len].float()
        v_lo_seq = v_lo_cache[pages].reshape(num_pages * page_size, num_kv_heads, dim // 2)[:seq_len].float()
        v_hi_seq = v_hi_cache[pages].reshape(num_pages * page_size, num_kv_heads, dim // 2)[:seq_len].float()
        v_seq = torch.cat((v_lo_seq, v_hi_seq), dim=-1)
        k_rep = k_seq.repeat_interleave(gqa, dim=1)  # [S, Hq, D]
        v_rep = v_seq.repeat_interleave(gqa, dim=1)  # [S, Hq, D]
        q_req = q[q_start:q_end].float()  # [Q, Hq, D]
        scores = torch.einsum("qhd,khd->hqk", q_req, k_rep) * scale
        ctx = seq_len - q_len
        q_pos = torch.arange(q_len, device=q.device)[:, None] + ctx
        k_pos = torch.arange(seq_len, device=q.device)[None, :]
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        req_out = torch.einsum("hqk,khd->qhd", probs, v_rep) * v_descale
        out[q_start:q_end] = req_out
    return out.to(q.dtype)


def _make_caches(num_pages, page_size, num_kv_heads, device):
    gen = torch.Generator(device=device).manual_seed(12345)
    k = (torch.randn((num_pages, page_size, num_kv_heads, 512), device=device, generator=gen) * 0.25).to(
        torch.float8_e4m3fn
    )
    v_lo = (torch.randn((num_pages, page_size, num_kv_heads, 256), device=device, generator=gen) * 0.25).to(
        torch.float8_e4m3fn
    )
    v_hi = (torch.randn((num_pages, page_size, num_kv_heads, 256), device=device, generator=gen) * 0.25).to(
        torch.float8_e4m3fn
    )
    return k, v_lo, v_hi


@pytest.mark.parametrize(
    "num_q_heads,num_kv_heads,batch,width,seq_lens,q_lens",
    [
        (16, 2, 1, 1, [1], [1]),
        (16, 2, 1, 1, [129], [1]),
        (16, 2, 1, 1, [4097], [1]),
        (32, 4, 1, 6, [2050], [6]),
        (16, 2, 4, 1, [513, 0, 2048, 17], [1, 0, 1, 1]),
        (16, 2, 4, 6, [1030, 0, 256, 3000], [6, 0, 3, 2]),
        (16, 1, 2, 1, [300, 1500], [1, 1]),
        (8, 2, 2, 4, [200, 500], [4, 2]),
        (2, 1, 2, 1, [100, 300], [1, 1]),
        (16, 2, 2, 1, [0, 0], [0, 0]),
    ],
)
@torch.no_grad()
def test_wide_paged_decode_matches_reference(num_q_heads, num_kv_heads, batch, width, seq_lens, q_lens):
    device = torch.device("cuda", 0)
    page_size = 128
    max_pages = 64
    num_pages = 96
    tokens = batch * width
    k_cache, v_lo, v_hi = _make_caches(num_pages, page_size, num_kv_heads, device)

    q = torch.randn((tokens, num_q_heads, 512), dtype=torch.bfloat16, device=device) * 0.2
    output = torch.empty_like(q)
    # Shuffled non-contiguous page assignments.
    perm = torch.randperm(num_pages, dtype=torch.int32, device=device)
    page_table = torch.full((batch, max_pages), -1, dtype=torch.int32, device=device)
    cursor = 0
    for b, sl in enumerate(seq_lens):
        np = (sl + page_size - 1) // page_size
        if np > 0:
            page_table[b, :np] = perm[cursor : cursor + np]
            cursor += np
    cache_seqlens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    cu = [0]
    for ql in q_lens:
        cu.append(cu[-1] + ql)
    cu_seqlens_q = torch.tensor(cu, dtype=torch.int32, device=device)
    k_descale = torch.tensor([math.sqrt(512.0)], dtype=torch.float32, device=device)
    v_descale = torch.tensor([0.5], dtype=torch.float32, device=device)

    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint="test-wide-decode", workload_schema="test", numerical_policy="default",
        compile_workers=1, autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        op = PreparedWidePagedDecode(
            q,
            k_cache,
            v_lo,
            v_hi,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            output,
            width=width,
            k_descale=k_descale,
            v_descale=v_descale,
            session=session,
            workspace=arena,
            name="wide_decode_test",
        )
        fn = op.functional(session=session)
        session.tune(show_progress=False)
        session.freeze()

        actual = fn(q, page_table=page_table, cache_seqlens=cache_seqlens, cu_seqlens_q=cu_seqlens_q)
        expected = _reference_attention(
            q,
            k_cache,
            v_lo,
            v_hi,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            softmax_scale=512 ** -0.5,
            k_descale=math.sqrt(512.0),
            v_descale=0.5,
        )
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)


@torch.no_grad()
def test_wide_paged_decode_ignores_nan_tail_and_replays_in_cuda_graph():
    device = torch.device("cuda", 0)
    page_size = 128
    num_kv_heads = 2
    num_q_heads = 16
    batch = 1
    width = 1
    max_pages = 160
    num_pages = 160
    # Poison upper half of page 0 with NaNs, then test seq_len=64 (strictly lower half).
    k_cache, v_lo, v_hi = _make_caches(num_pages, page_size, num_kv_heads, device)
    k_cache.view(torch.uint8)[0, 64:, :, :] = 0x7F
    v_lo.view(torch.uint8)[0, 64:, :, :] = 0x7F
    v_hi.view(torch.uint8)[0, 64:, :, :] = 0x7F

    q = torch.randn((1, num_q_heads, 512), dtype=torch.bfloat16, device=device) * 0.2
    output = torch.zeros_like(q)
    page_table = torch.arange(max_pages, dtype=torch.int32, device=device).unsqueeze(0)
    cache_seqlens = torch.tensor([64], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device=device)
    k_descale = torch.tensor([math.sqrt(512.0)], dtype=torch.float32, device=device)
    v_descale = torch.tensor([1.0], dtype=torch.float32, device=device)

    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint="test-wide-graph", workload_schema="test", numerical_policy="default",
        compile_workers=1, autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        op = PreparedWidePagedDecode(
            q,
            k_cache,
            v_lo,
            v_hi,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            output,
            width=width,
            k_descale=k_descale,
            v_descale=v_descale,
            session=session,
            workspace=arena,
            name="wide_decode_graph",
        )
        session.tune(show_progress=False)
        session.freeze()

        # Warmup and capture CUDA graph at seq_len=64 (with poisoned NaN tail in [64..127]).
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            op()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            op()

        # 1. Replay at seq_len=64 (NaN tail check).
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        expected_64 = _reference_attention(
            q, k_cache, v_lo, v_hi, page_table, cache_seqlens, cu_seqlens_q,
            softmax_scale=512 ** -0.5, k_descale=math.sqrt(512.0),
        )
        assert torch.isfinite(output).all()
        torch.testing.assert_close(output.float(), expected_64.float(), rtol=2e-2, atol=2e-2)

        # 2. Replay the SAME captured graph at seq_len=16384 (using clean pages 1..128).
        page_table.copy_(torch.arange(1, max_pages + 1, dtype=torch.int32, device=device).clamp_max(num_pages - 1).unsqueeze(0))
        cache_seqlens.fill_(16384)
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        expected_16k = _reference_attention(
            q, k_cache, v_lo, v_hi, page_table, cache_seqlens, cu_seqlens_q,
            softmax_scale=512 ** -0.5, k_descale=math.sqrt(512.0),
        )
        assert torch.isfinite(output).all()
        torch.testing.assert_close(output.float(), expected_16k.float(), rtol=2e-2, atol=2e-2)
        graph.reset()


@pytest.mark.parametrize("width", [1, 6])
@torch.no_grad()
def test_bf16_kv_parity_and_cuda_graph_replay(width):
    """Verify BF16 K(512) + split V(256+256) parity and CUDA graph replay with unit scale."""
    device = torch.device("cuda")
    page_size = 128
    num_q_heads, num_kv_heads = 16, 4
    batch = 2
    num_pages = 32
    max_pages = 16

    gen = torch.Generator(device=device).manual_seed(777 + width)
    q = (torch.randn((batch * width, num_q_heads, 512), device=device, generator=gen) * 0.25).to(torch.bfloat16)
    k_cache = (torch.randn((num_pages, page_size, num_kv_heads, 512), device=device, generator=gen) * 0.25).to(torch.bfloat16)
    v_lo = (torch.randn((num_pages, page_size, num_kv_heads, 256), device=device, generator=gen) * 0.25).to(torch.bfloat16)
    v_hi = (torch.randn((num_pages, page_size, num_kv_heads, 256), device=device, generator=gen) * 0.25).to(torch.bfloat16)
    # Poison upper half of page 0 with NaN to ensure out-of-bounds masking on BF16 caches too.
    k_cache[0, page_size // 2 :] = float("nan")
    v_lo[0, page_size // 2 :] = float("nan")
    v_hi[0, page_size // 2 :] = float("nan")

    page_table = torch.zeros((batch, max_pages), dtype=torch.int32, device=device)
    page_table[0, 0] = 0
    page_table[1, :10] = torch.arange(1, 11, dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([64, 1200], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, width, 2 * width], dtype=torch.int32, device=device)
    output = torch.empty_like(q)

    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint=f"test-wide-bf16-{width}", workload_schema="test", numerical_policy="default",
        compile_workers=1, autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        op = PreparedWidePagedDecode(
            q,
            k_cache,
            v_lo,
            v_hi,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            output,
            width=width,
            softmax_scale=1.0,
            session=session,
            workspace=arena,
            name=f"wide_decode_bf16_{width}",
        )
        session.tune(show_progress=False)
        session.freeze()

        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            op()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            op()
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()

        expected = _reference_attention(
            q, k_cache, v_lo, v_hi, page_table, cache_seqlens, cu_seqlens_q,
            softmax_scale=1.0,
        )
        assert torch.isfinite(output).all()
        torch.testing.assert_close(output.float(), expected.float(), rtol=1e-2, atol=1e-2)
        graph.reset()


def test_wide_paged_decode_rejects_unaligned_page_size():
    device = torch.device("cuda", 0)
    q = torch.zeros((1, 16, 512), dtype=torch.bfloat16, device=device)
    k_cache = torch.zeros((2, 24, 2, 512), dtype=torch.float8_e4m3fn, device=device)
    v_lo = torch.zeros((2, 24, 2, 256), dtype=torch.float8_e4m3fn, device=device)
    v_hi = torch.zeros((2, 24, 2, 256), dtype=torch.float8_e4m3fn, device=device)
    page_table = torch.zeros((1, 2), dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([16], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device=device)
    output = torch.empty_like(q)
    with pytest.raises(ValueError, match="16-aligned page_size"):
        PreparedWidePagedDecode(
            q,
            k_cache,
            v_lo,
            v_hi,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            output,
            width=1,
            session=None,
            workspace=None,
            name="bad_page_size",
        )


@torch.no_grad()
def test_wide_paged_decode_functional_compiled_graph_and_fp8_page_size_16():
    from ignition.preparation.compilation import compile_forward

    device = torch.device("cuda")
    page_size = 16
    batch, width = 2, 4
    num_q_heads, num_kv_heads = 16, 2
    num_pages, max_pages = 16, 8
    gen = torch.Generator(device=device).manual_seed(901)
    q = (torch.randn((batch * width, num_q_heads, 512), device=device, generator=gen) * 0.25).to(torch.bfloat16)
    k_cache, v_lo, v_hi = _make_caches(num_pages, page_size, num_kv_heads, device)
    template_pt = torch.zeros((batch, max_pages), dtype=torch.int32, device=device)
    template_lens = torch.tensor([16, 32], dtype=torch.int32, device=device)
    template_cu = torch.tensor([0, width, 2 * width], dtype=torch.int32, device=device)
    template_out = torch.empty_like(q)

    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint="test-wide-functional-p16", workload_schema="test", numerical_policy="default",
        compile_workers=1, autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        op = PreparedWidePagedDecode(
            q,
            k_cache,
            v_lo,
            v_hi,
            template_pt,
            template_lens,
            template_cu,
            template_out,
            width=width,
            softmax_scale=512 ** -0.5,
            session=session,
            workspace=arena,
            name="wide_decode_functional_p16",
        ).functional(session=session)
        session.tune(show_progress=False)
        session.freeze()
        arena.release_preparation()
        assert arena.nbytes == 0
        assert op.arguments is op.scratch is None

        pt = torch.zeros((batch, max_pages), dtype=torch.int32, device=device)
        pt[0, :4] = torch.arange(0, 4, dtype=torch.int32, device=device)
        pt[1, :5] = torch.arange(5, 10, dtype=torch.int32, device=device)
        lens = torch.tensor([60, 75], dtype=torch.int32, device=device)
        cu = torch.tensor([0, width, 2 * width], dtype=torch.int32, device=device)
        output = torch.empty_like(q)

        def run_step():
            return output.copy_(op(q, page_table=pt, cache_seqlens=lens, cu_seqlens_q=cu))

        compiled = compile_forward(run_step)
        compiled()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            compiled()
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        expected = _reference_attention(q, k_cache, v_lo, v_hi, pt, lens, cu, softmax_scale=512 ** -0.5)
        assert torch.isfinite(output).all()
        torch.testing.assert_close(output.float(), expected.float(), rtol=2e-2, atol=2e-2)
        graph.reset()


@torch.no_grad()
def test_wide_paged_decode_clamps_seq_len_to_max_pages():
    device = torch.device("cuda")
    page_size = 16
    max_pages = 2
    q = torch.randn((1, 16, 512), dtype=torch.bfloat16, device=device) * 0.25
    k_cache, v_lo, v_hi = _make_caches(4, page_size, 2, device)
    pt = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    clamped_lens = torch.tensor([max_pages * page_size], dtype=torch.int32, device=device)
    oversized_lens = torch.tensor([999], dtype=torch.int32, device=device)
    cu = torch.tensor([0, 1], dtype=torch.int32, device=device)
    template_out = torch.empty_like(q)

    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint="test-wide-max-pages", workload_schema="test", numerical_policy="default",
        compile_workers=1, autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        op = PreparedWidePagedDecode(
            q,
            k_cache,
            v_lo,
            v_hi,
            pt,
            clamped_lens.clone(),
            cu,
            template_out,
            width=1,
            session=session,
            workspace=arena,
            name="wide_decode_max_pages",
        ).functional(session=session)
        session.tune(show_progress=False)
        session.freeze()

        bounded_out = op(q, page_table=pt, cache_seqlens=clamped_lens, cu_seqlens_q=cu)
        oversized_out = op(q, page_table=pt, cache_seqlens=oversized_lens, cu_seqlens_q=cu)
        torch.cuda.synchronize()
        assert torch.isfinite(oversized_out).all()
        torch.testing.assert_close(oversized_out, bounded_out, rtol=0, atol=0)


@pytest.mark.parametrize("max_pages", [1, 16])
@torch.no_grad()
def test_wide_paged_decode_functional_outer_strided_page_table(max_pages: int):
    """Verify functional dispatch honors outer-strided page_table views across Triton compilation."""
    device = torch.device("cuda")
    page_size = 16
    batch, width = 2, 1
    num_q_heads, num_kv_heads = 16, 2
    num_pages = 36

    gen = torch.Generator(device=device).manual_seed(2026 + max_pages)
    q = (torch.randn((batch * width, num_q_heads, 512), device=device, generator=gen) * 0.25).to(torch.bfloat16)
    k_cache, v_lo, v_hi = _make_caches(num_pages, page_size, num_kv_heads, device)
    # Give the final scratch page opposite-valued entries so reading off-stride columns fails parity.
    v_lo[-1].fill_(-0.5)
    v_hi[-1].fill_(-0.5)
    template_pt = torch.zeros((batch, max_pages), dtype=torch.int32, device=device)
    template_lens = torch.full((batch,), max_pages * page_size, dtype=torch.int32, device=device)
    template_cu = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    template_out = torch.empty_like(q)

    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint=f"test-wide-strided-pt-{max_pages}", workload_schema="test",
        numerical_policy="default", compile_workers=1, autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        op = PreparedWidePagedDecode(
            q,
            k_cache,
            v_lo,
            v_hi,
            template_pt,
            template_lens,
            template_cu,
            template_out,
            width=width,
            softmax_scale=512 ** -0.5,
            session=session,
            workspace=arena,
            name=f"wide_decode_strided_pt_{max_pages}",
        ).functional(session=session)
        session.tune(show_progress=False)
        session.freeze()

        pt_backing = torch.full((batch, max_pages + 3), num_pages - 1, dtype=torch.int32, device=device)
        pt_backing[0, :max_pages] = torch.arange(0, max_pages, dtype=torch.int32, device=device)
        pt_backing[1, :max_pages] = torch.arange(max_pages, 2 * max_pages, dtype=torch.int32, device=device)
        pt_slice = pt_backing[:, :max_pages]
        assert pt_slice.stride(1) == 1 and pt_slice.stride(0) > max_pages

        actual = op(q, page_table=pt_slice, cache_seqlens=template_lens, cu_seqlens_q=template_cu)
        torch.cuda.synchronize()
        expected = _reference_attention(
            q, k_cache, v_lo, v_hi, pt_slice, template_lens, template_cu, softmax_scale=512 ** -0.5
        )
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)


@torch.no_grad()
def test_wide_paged_decode_guards_runtime_q_bounds_and_sentinel_pages():
    """Verify split/merge bounds on cu_seqlens_q > width/tokens and -1-padded page tables."""
    device = torch.device("cuda")
    page_size = 16

    # 1. q_len > width on gqa_group=16 (12B geometry): row 1 is uncovered by Q_TILES=1 and must zero safely.
    q12 = torch.randn((2, 16, 512), dtype=torch.bfloat16, device=device) * 0.25
    k12, vlo12, vhi12 = _make_caches(4, page_size, 1, device)
    pt12 = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)
    lens12 = torch.tensor([24, 16], dtype=torch.int32, device=device)
    cu12_template = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    cu12_overflow = torch.tensor([0, 2, 2], dtype=torch.int32, device=device)
    out12 = torch.full_like(q12, float("nan"))

    arena1 = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint="test-wide-q-overflow", workload_schema="test", numerical_policy="default",
        compile_workers=1, autotune_effort="off",
    ) as session:
        session.register_scratch(arena1)
        op12 = PreparedWidePagedDecode(
            q12, k12, vlo12, vhi12, pt12, lens12, cu12_template, out12,
            width=1, softmax_scale=512 ** -0.5, session=session, workspace=arena1, name="wide_q_overflow",
        ).functional(session=session)
        session.tune(show_progress=False)
        session.freeze()
        actual12 = op12(q12, page_table=pt12, cache_seqlens=lens12, cu_seqlens_q=cu12_overflow)
        torch.cuda.synchronize()
        expected_row0 = _reference_attention(
            q12[:1], k12, vlo12, vhi12, pt12[:1], lens12[:1],
            torch.tensor([0, 1], dtype=torch.int32, device=device), softmax_scale=512 ** -0.5,
        )
        assert torch.isfinite(actual12).all()
        torch.testing.assert_close(actual12[:1].float(), expected_row0.float(), rtol=2e-2, atol=2e-2)
        assert not actual12[1:].count_nonzero()

    # 2a. cu_seqlens_q[-1] > tokens with width=2 clamps cleanly to [0, 2).
    q2 = torch.randn((2, 16, 512), dtype=torch.bfloat16, device=device) * 0.25
    k2, vlo2, vhi2 = _make_caches(2, page_size, 2, device)
    pt2 = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    lens2 = torch.tensor([24], dtype=torch.int32, device=device)
    cu_oversized = torch.tensor([0, 4], dtype=torch.int32, device=device)
    cu_exact = torch.tensor([0, 2], dtype=torch.int32, device=device)
    out2 = torch.empty_like(q2)

    arena2 = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint="test-wide-cu-oversized", workload_schema="test", numerical_policy="default",
        compile_workers=1, autotune_effort="off",
    ) as session:
        session.register_scratch(arena2)
        op2 = PreparedWidePagedDecode(
            q2, k2, vlo2, vhi2, pt2, lens2, cu_exact, out2, width=2, softmax_scale=512 ** -0.5,
            session=session, workspace=arena2, name="wide_cu_oversized",
        ).functional(session=session)
        session.tune(show_progress=False)
        session.freeze()
        actual2 = op2(q2, page_table=pt2, cache_seqlens=lens2, cu_seqlens_q=cu_oversized)
        torch.cuda.synchronize()
        expected2 = _reference_attention(q2, k2, vlo2, vhi2, pt2, lens2, cu_exact, softmax_scale=512 ** -0.5)
        assert torch.isfinite(actual2).all()
        torch.testing.assert_close(actual2.float(), expected2.float(), rtol=2e-2, atol=2e-2)

    # 2b. -1-padded page_table under oversized cache_seqlens skips invalid page tiles cleanly.
    q1 = torch.randn((1, 16, 512), dtype=torch.bfloat16, device=device) * 0.25
    pt_sentinel = torch.tensor([[0, -1]], dtype=torch.int32, device=device)
    lens_oversized = torch.tensor([999], dtype=torch.int32, device=device)
    lens_valid = torch.tensor([page_size], dtype=torch.int32, device=device)
    cu1 = torch.tensor([0, 1], dtype=torch.int32, device=device)
    out1 = torch.empty_like(q1)

    arena3 = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint="test-wide-sentinel-page", workload_schema="test", numerical_policy="default",
        compile_workers=1, autotune_effort="off",
    ) as session:
        session.register_scratch(arena3)
        op3 = PreparedWidePagedDecode(
            q1, k2, vlo2, vhi2, pt_sentinel, lens_valid, cu1, out1, width=1, softmax_scale=512 ** -0.5,
            session=session, workspace=arena3, name="wide_sentinel_page",
        ).functional(session=session)
        session.tune(show_progress=False)
        session.freeze()
        actual3 = op3(q1, page_table=pt_sentinel, cache_seqlens=lens_oversized, cu_seqlens_q=cu1)
        torch.cuda.synchronize()
        expected3 = _reference_attention(
            q1, k2, vlo2, vhi2, pt_sentinel[:, :1], lens_valid, cu1, softmax_scale=512 ** -0.5
        )
        assert torch.isfinite(actual3).all()
        torch.testing.assert_close(actual3.float(), expected3.float(), rtol=2e-2, atol=2e-2)


def test_wide_paged_decode_evict_first_ptx_and_register_contract():
    from hyperflare_recipes.components import wide_paged_decode as wpd

    device = torch.device("cuda:0")
    for width, block_q, expect_evict in ((1, 16, True), (8, 16, False)):
        q = torch.zeros((width, 16, 512), dtype=torch.bfloat16, device=device)
        k_cache = torch.zeros((4, 64, 2, 512), dtype=torch.float8_e4m3fn, device=device)
        v_lo = torch.zeros((4, 64, 2, 256), dtype=torch.float8_e4m3fn, device=device)
        v_hi = torch.zeros((4, 64, 2, 256), dtype=torch.float8_e4m3fn, device=device)
        page_table = torch.arange(4, dtype=torch.int32, device=device).view(1, 4)
        cache_seqlens = torch.tensor([256], dtype=torch.int32, device=device)
        cu_seqlens_q = torch.tensor([0, width], dtype=torch.int32, device=device)
        k_descale = torch.ones((1,), dtype=torch.float32, device=device)
        v_descale = torch.ones((1,), dtype=torch.float32, device=device)
        out = torch.empty_like(q)
        partial_out = torch.empty((width, 8, 16, 512), dtype=torch.float32, device=device)
        partial_lse = torch.empty((width, 8, 16), dtype=torch.float32, device=device)
        tensors = (q, k_cache, v_lo, v_hi, page_table, cache_seqlens, cu_seqlens_q, k_descale, v_descale, out)
        query = wpd.Query(
            operands=tuple(wpd.tensor_facts(t) for t in tensors),
            width=width,
            softmax_scale=1.0 / math.sqrt(512),
        )
        sg, sa, sc = wpd._split_args(tensors, partial_out, partial_lse, query, (8, block_q, 64, 4))
        compiled = wpd._wide_paged_decode_split_kernel[sg](*sa, **sc, num_warps=4, num_stages=2)
        ptx = compiled.asm["ptx"]
        evict_lines = [
            line for line in ptx.splitlines() if "evict_first" in line or "ld.global.cs" in line
        ]
        if expect_evict:
            assert sc["Q_TILES"] == 1
            assert len(evict_lines) > 0, "expected evict_first PTX loads for Q_TILES == 1"
        else:
            assert sc["Q_TILES"] > 1
            assert len(evict_lines) == 0, f"unexpected evict_first PTX loads for Q_TILES > 1: {evict_lines[:4]}"


def test_wide_paged_decode_merge_evict_first_ptx_and_parity():
    from hyperflare_recipes.components import wide_paged_decode as wpd

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(26021)
    batch, width, heads, splits, dim = 4, 2, 16, 8, 512
    tokens = batch * width
    partial_out = torch.randn((tokens, splits, heads, dim), dtype=torch.float32, device=device) * 0.5
    partial_lse = torch.randn((tokens, splits, heads), dtype=torch.float32, device=device) * 2.0
    partial_lse[0, :, 0] = -float("inf")
    cu_seqlens_q = torch.arange(0, (batch + 1) * width, width, dtype=torch.int32, device=device)
    v_descale = torch.tensor([1.25], dtype=torch.float32, device=device)
    out = torch.full((tokens, heads, dim), float("nan"), dtype=torch.bfloat16, device=device)

    compiled = wpd._wide_paged_decode_merge_kernel[(tokens, heads, 2)](
        partial_out,
        partial_lse,
        cu_seqlens_q,
        v_descale,
        out,
        partial_out.stride(0),
        partial_out.stride(1),
        partial_out.stride(2),
        partial_lse.stride(0),
        partial_lse.stride(1),
        out.stride(0),
        out.stride(1),
        BATCH=batch,
        BATCH_PAD=batch,
        WIDTH=width,
        NUM_SPLITS=splits,
        SPLIT_PAD=splits,
        HALF_DIM=dim // 2,
        num_warps=4,
    )
    torch.cuda.synchronize(device)
    ptx = compiled.asm["ptx"]
    assert any(
        "ld.global" in line and ("evict_first" in line or "L2::cache_hint" in line or ".cs" in line)
        for line in ptx.splitlines()
    )
    assert not any(
        "st.global" in line and ("evict_first" in line or "L2::cache_hint" in line or ".cs" in line)
        for line in ptx.splitlines()
    )

    m_max = partial_lse.max(dim=1, keepdim=True).values
    finite = torch.isfinite(m_max)
    w = torch.where(finite, torch.exp2(partial_lse - torch.where(finite, m_max, torch.zeros_like(m_max))), 0.0)
    w_sum = w.sum(dim=1, keepdim=True)
    ref = torch.where(
        w_sum.transpose(1, 2) > 0.0,
        (partial_out * w.unsqueeze(-1)).sum(dim=1) * (v_descale.item() / w_sum.transpose(1, 2).clamp(min=1e-30)),
        0.0,
    ).to(torch.bfloat16)
    torch.testing.assert_close(out.float(), ref.float(), rtol=1e-2, atol=1e-2)
    assert torch.count_nonzero(out[0, 0]) == 0


@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize("width", [1, 6])
@torch.no_grad()
def test_wide_paged_decode_default_tactics_parity(kv_dtype, width):
    from hyperflare_recipes.components import wide_paged_decode as wpd

    device = torch.device("cuda", torch.cuda.current_device())
    batch, num_q_heads, num_kv_heads, page_size, seq_len = 2, 16, 2, 128, 512
    pages_per_req = seq_len // page_size
    num_pages = batch * pages_per_req + 2
    tokens = batch * width
    sm_scale = 1.0 / math.sqrt(512.0)

    torch.manual_seed(3001 + width + (0 if kv_dtype == torch.float8_e4m3fn else 100))
    q = torch.randn((tokens, num_q_heads, 512), dtype=torch.bfloat16, device=device) * 0.2
    k_cache = (torch.randn((num_pages, page_size, num_kv_heads, 512), device=device) * 0.25).to(kv_dtype)
    v_lo = (torch.randn((num_pages, page_size, num_kv_heads, 256), device=device) * 0.25).to(kv_dtype)
    v_hi = (torch.randn((num_pages, page_size, num_kv_heads, 256), device=device) * 0.25).to(kv_dtype)
    page_table = torch.arange(batch * pages_per_req, dtype=torch.int32, device=device).view(batch, pages_per_req)
    cache_seqlens = torch.full((batch,), seq_len, dtype=torch.int32, device=device)
    cu_seqlens_q = torch.arange(0, batch + 1, dtype=torch.int32, device=device) * width
    k_descale = torch.ones((1,), dtype=torch.float32, device=device)
    v_descale = torch.ones((1,), dtype=torch.float32, device=device)
    out = torch.full_like(q, float("nan"))

    tensors = (q, k_cache, v_lo, v_hi, page_table, cache_seqlens, cu_seqlens_q, k_descale, v_descale, out)
    query = wpd.Query(
        operands=tuple(wpd.tensor_facts(t) for t in tensors),
        width=width,
        softmax_scale=sm_scale,
    )
    tactic = wpd._tactics(query)[0]
    assert tactic[1:] == (16, 32, 4), tactic
    num_splits, _bq, _bn, num_warps = tactic
    partial_out = torch.empty((tokens, num_splits, num_q_heads, 512), dtype=torch.float32, device=device)
    partial_lse = torch.empty((tokens, num_splits, num_q_heads), dtype=torch.float32, device=device)
    sg, sa, sc = wpd._split_args(tensors, partial_out, partial_lse, query, tactic)
    mg, ma, mc = wpd._merge_args(tensors, partial_out, partial_lse, query, num_splits)
    wpd._wide_paged_decode_split_kernel[sg[:2]](*sa, **sc, num_warps=num_warps, num_stages=2)
    wpd._wide_paged_decode_merge_kernel[mg](*ma, **mc, num_warps=4)
    torch.cuda.synchronize(device)

    expected = _reference_attention(
        q, k_cache, v_lo, v_hi, page_table, cache_seqlens, cu_seqlens_q, softmax_scale=sm_scale
    )
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), expected.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize("width", [1, 6])
@torch.no_grad()
def test_wide_paged_decode_default_tactics_sass_zero_spills(kv_dtype, width):
    import re
    import shutil
    import subprocess
    import tempfile
    from hyperflare_recipes.components import wide_paged_decode as wpd

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SASS check requires Triton JIT compiler")
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not os.path.isfile(cuobjdump):
        pytest.skip("cuobjdump not available")

    device = torch.device("cuda", torch.cuda.current_device())
    batch, num_q_heads, num_kv_heads, page_size, seq_len = 2, 16, 2, 128, 512
    pages_per_req = seq_len // page_size
    num_pages = batch * pages_per_req + 2
    tokens = batch * width
    sm_scale = 1.0 / math.sqrt(512.0)

    q = torch.zeros((tokens, num_q_heads, 512), dtype=torch.bfloat16, device=device)
    k_cache = torch.zeros((num_pages, page_size, num_kv_heads, 512), dtype=kv_dtype, device=device)
    v_lo = torch.zeros((num_pages, page_size, num_kv_heads, 256), dtype=kv_dtype, device=device)
    v_hi = torch.zeros((num_pages, page_size, num_kv_heads, 256), dtype=kv_dtype, device=device)
    page_table = torch.arange(batch * pages_per_req, dtype=torch.int32, device=device).view(batch, pages_per_req)
    cache_seqlens = torch.full((batch,), seq_len, dtype=torch.int32, device=device)
    cu_seqlens_q = torch.arange(0, batch + 1, dtype=torch.int32, device=device) * width
    k_descale = torch.ones((1,), dtype=torch.float32, device=device)
    v_descale = torch.ones((1,), dtype=torch.float32, device=device)
    out = torch.empty_like(q)

    tensors = (q, k_cache, v_lo, v_hi, page_table, cache_seqlens, cu_seqlens_q, k_descale, v_descale, out)
    query = wpd.Query(
        operands=tuple(wpd.tensor_facts(t) for t in tensors),
        width=width,
        softmax_scale=sm_scale,
    )
    tactic = wpd._tactics(query)[0]
    assert tactic[1:] == (16, 32, 4), tactic
    num_splits, _bq, _bn, num_warps = tactic
    partial_out = torch.empty((tokens, num_splits, num_q_heads, 512), dtype=torch.float32, device=device)
    partial_lse = torch.empty((tokens, num_splits, num_q_heads), dtype=torch.float32, device=device)
    sg, sa, sc = wpd._split_args(tensors, partial_out, partial_lse, query, tactic)
    compiled = wpd._wide_paged_decode_split_kernel[sg[:2]](*sa, **sc, num_warps=num_warps, num_stages=2)
    torch.cuda.synchronize(device)

    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(compiled.asm["cubin"])
        f.flush()
        ru = subprocess.run(
            [cuobjdump, "--dump-resource-usage", f.name],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        sass = subprocess.run(
            [cuobjdump, "--dump-sass", f.name],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    m_stk = re.search(r"STACK:(\d+)", ru)
    assert m_stk is not None, ru
    stack_bytes = int(m_stk.group(1))
    ops = re.findall(r"\*/\s*(?:@!?P\d+\s+)?([A-Z0-9_.]+)", sass)
    ldl = sum(1 for o in ops if o.startswith("LDL"))
    stl = sum(1 for o in ops if o.startswith("STL"))
    if kv_dtype == torch.float8_e4m3fn:
        assert stack_bytes == 0 and ldl == 0 and stl == 0, (ru, ldl, stl)
    else:
        # BF16 (16, 32, 4) reduces stack spills ~10x vs previous (32, 32, 8) (~384 B).
        assert stack_bytes <= 64 and ldl <= 16 and stl <= 16, (ru, ldl, stl)
