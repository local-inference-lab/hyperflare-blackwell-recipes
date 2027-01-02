"""Prepared circular staging preserves mutable metadata and exact FP8 output bytes."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.window_attention import stage_windows
from hyperflare_recipes.components.window_staging import PreparedWindowStaging
from ignition.preparation.compilation import compile_forward
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned GPU")


def _fixture(heads, dim, batch):
    device = torch.device("cuda:0")
    window, capacity = 2048, 2176
    backing = torch.randn((batch + 1, 2, window, heads, dim), device=device).to(torch.float8_e4m3fn)
    history = backing[:, 0], backing[:, 1]
    for h in history:
        h[0, 0].view(torch.uint8).flatten()[:min(256, heads * dim)].copy_(
            torch.arange(min(256, heads * dim), device=device).to(torch.uint8))
    values = tuple(torch.randn((batch * 8, heads, dim), device=device).bfloat16() for _ in range(2))
    special = torch.tensor([float('nan'), float('inf'), -float('inf'), -0., 0., 1.0625, 449., -449.], device=device).bfloat16()
    for t in values:
        t[0].flatten()[:8].copy_(special)
    output_storage = torch.full((2, batch, capacity, heads, dim + 4), 17., device=device, dtype=torch.float8_e4m3fn)
    outputs = output_storage[0, ..., :dim], output_storage[1, ..., :dim]
    m = SimpleNamespace(starts=torch.zeros(batch, device=device, dtype=torch.int64),
        state_rows=torch.arange(batch, device=device, dtype=torch.int64),
        query_start_loc=torch.arange(batch + 1, device=device, dtype=torch.int32) * 8,
        lengths=torch.full((batch,), 8, device=device, dtype=torch.int32))
    return history, values, outputs, m, output_storage


@pytest.mark.parametrize('heads,dim,batch', [(8, 128, 1), (8, 128, 4), (8, 128, 8), (16, 64, 2), (1, 128, 2), (2, 64, 1)])
def test_compiled_mutable_staging(heads, dim, batch):
    torch.manual_seed(823)
    history, values, outputs, m, storage = _fixture(heads, dim, batch)
    padding = storage[..., dim:].view(torch.uint8).clone()
    counts = m.lengths.clone()
    live = torch.ones_like(m.lengths)
    observed = tuple(torch.empty_like(t, dtype=torch.bfloat16) for t in outputs)
    references = tuple(torch.empty_like(t) for t in outputs)
    with RecordedPreparationSession(device=values[0].device, checkpoint="paired-window-staging",
            workload_schema="paired-window-staging", numerical_policy="exact", compile_workers=1) as session:
        operation = PreparedWindowStaging(*history, *values, *outputs, m, counts=counts,
            first_position=0, session=session, name="staging")
        session.tune()

        def forward():
            m.lengths.copy_(live * 8)
            operation()
            for out, consumed in zip(outputs, observed):
                consumed.copy_(out)

        compiled = compile_forward(forward)
        compiled()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            compiled()
        for mode in range(5):
            m.starts.fill_((0, 1, 2047, 2048, 4096)[mode])
            m.state_rows.copy_(torch.arange(batch - 1, -1, -1, device=live.device) - (batch + 1 if mode == 4 else 0))
            live.copy_(torch.tensor([int(mode != 0 and not (mode == 3 and r % 2)) for r in range(batch)], device=live.device))
            counts.fill_((0, 8, 3, 7, 8)[mode])
            for tensor in values:
                tensor[1:].normal_()
            for tensor in history:
                tensor[:, 2:4].copy_(torch.randn(tensor[:, 2:4].shape, device=live.device).to(tensor.dtype))
            original = tuple(t.clone() for t in (*history, *values))
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            for h, v, out, consumed, ref in zip(history, values, outputs, observed, references):
                stage_windows(h, v, ref, m, counts=counts)
                torch.testing.assert_close(out.view(torch.uint8), ref.view(torch.uint8), rtol=0, atol=0)
                torch.testing.assert_close(consumed, ref.bfloat16(), rtol=0, atol=0, equal_nan=True)
            torch.testing.assert_close(storage[..., dim:].view(torch.uint8), padding, rtol=0, atol=0)
            for t, saved in zip((*history, *values), original):
                torch.testing.assert_close(t.view(torch.uint8), saved.view(torch.uint8), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16], ids=["fp8", "bf16"])
@pytest.mark.parametrize("zero_pad", [False, True])
@torch.no_grad()
def test_mixed_staging_bound_and_functional_replay(dtype, zero_pad):
    """Both regions end inside a tile, so a missing capacity mask overwrites the next region."""
    from hyperflare_recipes.components.paged_batch import Metadata

    torch.manual_seed(824)
    device = torch.device("cuda:0")
    rows, window, heads, dim = 4, 32, 2, 128
    prefill, width, page_size = 48, 4, 16
    capacity, short = 80, 48
    pages = (capacity + (rows - 1) * short) // page_size
    tokens = prefill + (rows - 1) * width
    history = tuple(torch.randn(rows + 1, window, heads, dim, device=device).to(dtype) for _ in range(2))
    values = tuple(torch.randn(tokens, heads, dim, device=device).bfloat16() for _ in range(2))
    storage = torch.empty((2, pages + 2, page_size, heads, dim), dtype=dtype, device=device)
    outputs = tuple(t[1:-1] for t in storage)
    observed = tuple(torch.empty_like(t) for t in outputs)
    m = Metadata.allocate(tokens, rows, 1, device, max_query_tokens=prefill, mixed_decode_width=width)
    m.starts.copy_(torch.tensor([31, 0, 97, 53], device=device))
    m.state_rows.copy_(torch.tensor([3, 1, 4, 2], device=device))
    options = dict(short_capacity=short, zero_pad=zero_pad, session=None, name="mixed")
    bound = PreparedWindowStaging(*history, *values, *outputs, m, **options)
    functional = PreparedWindowStaging(*history, *values, *outputs, m, **options).functional(session=None)

    def forward():
        bound()
        key, value = functional(*values, metadata=m)
        observed[0].copy_(key)
        observed[1].copy_(value)

    compiled = compile_forward(forward)
    compiled()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    try:
        for role in (0, 1, 2, 3, -1):
            pr = max(role, 0)
            m.mixed_prompt_row.fill_(pr)
            m.lengths.fill_(width)
            if role >= 0:
                m.lengths[pr] = prefill
                m.lengths[(pr + 1) % rows] = 0
            m.query_start_loc[1:].copy_(m.lengths.cumsum(0))
            storage.view(torch.uint8).fill_(0xAB)
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            assert (storage.view(torch.uint8)[:, (0, -1)] == 0xAB).all()
            order = [pr, *(r for r in range(rows) if r != pr)]
            for ring, candidate, out, result in zip(history, values, outputs, observed, strict=True):
                ref = torch.empty((rows, capacity, heads, dim), dtype=dtype, device=device)
                stage_windows(ring, candidate, ref, m)
                base = 0
                for row in order:
                    size = capacity if row == pr else short
                    length = int(m.lengths[row])
                    live = min(int(m.starts[row]), window) + length if length else 0
                    compare = size if zero_pad else live
                    for staged in (out, result):
                        region = staged.flatten(0, 1)[base : base + compare]
                        assert torch.equal(region.view(torch.uint8), ref[row, :compare].view(torch.uint8))
                    if not zero_pad:
                        assert (out.flatten(0, 1)[base + live : base + size].view(torch.uint8) == 0xAB).all()
                    base += size
    finally:
        graph.reset()


@pytest.mark.parametrize('failure', ['misaligned', 'stride', 'overlap', 'external_overlap', 'empty', 'dtype', 'grid_y'])
def test_reject_unsupported_staging_views(failure):
    history, values, outputs, m, storage = _fixture(8, 128, 1)
    if failure == 'misaligned':
        outputs = storage[0, ..., 1:129], outputs[1]
    elif failure == 'stride':
        base = torch.empty((1, 2176, 8, 130), device='cuda', dtype=torch.float8_e4m3fn)
        outputs = base[..., :128], outputs[1]
    elif failure == 'overlap':
        outputs = outputs[0], outputs[0]
    elif failure == 'external_overlap':
        offset = outputs[1]
        outputs = offset, torch.from_dlpack(offset.view(torch.uint8)).view(torch.float8_e4m3fn)
        assert outputs[0].untyped_storage().data_ptr() != outputs[1].untyped_storage().data_ptr()
    elif failure == 'empty':
        values = values[0][:0], values[1][:0]
    elif failure == 'dtype':
        values = values[0].float(), values[1]
    elif failure == 'grid_y':
        device = values[0].device
        rows, heads, dim = 8192, 8, 4
        history = tuple(torch.zeros((1, 4, heads, dim), dtype=torch.float8_e4m3fn, device=device) for _ in range(2))
        values = tuple(torch.zeros((rows, heads, dim), dtype=torch.bfloat16, device=device) for _ in range(2))
        outputs = tuple(torch.zeros((rows, 4, heads, dim), dtype=torch.float8_e4m3fn, device=device) for _ in range(2))
        m = SimpleNamespace(
            starts=torch.zeros(rows, dtype=torch.int64, device=device),
            state_rows=torch.zeros(rows, dtype=torch.int64, device=device),
            query_start_loc=torch.arange(rows + 1, dtype=torch.int32, device=device),
            lengths=torch.ones(rows, dtype=torch.int32, device=device),
        )
    with pytest.raises(ValueError):
        PreparedWindowStaging(*history, *values, *outputs, m, session=None, name='invalid')


@pytest.mark.parametrize("causal", [False, True])
@torch.no_grad()
def test_zero_pad_false_nan_poisoned_paged_decode_parity(causal):
    """zero_pad=False skips tail/inactive writes and produces bit-exact PagedDecodeKernel attention even with NaN tails."""
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena

    from hyperflare_recipes.components.paged_attention import PreparedPagedAttention

    torch.cuda.set_device(0)
    torch.manual_seed(9101 + int(causal))
    device = torch.device("cuda:0")
    window, block, page_tokens = 2048, 8, 128
    q_heads, kv_heads, dim = 32, 8, 128
    # Mix inactive row, short/page-boundary lengths, full window, and circular wrap-around.
    case_starts = [0, 0, 1, 7, 15, 16, 17, 63, 64, 127, 128, 129, 384, 2047, 2048, 2055, 4096]
    case_lengths = [0] + [block] * (len(case_starts) - 1)
    batch = len(case_starts)
    pages_per_row = (window + block + page_tokens - 1) // page_tokens
    capacity = pages_per_row * page_tokens

    history_k = (torch.randn((batch + 1, window, kv_heads, dim), device=device) * 0.5).to(torch.float8_e4m3fn)
    history_v = (torch.randn((batch + 1, window, kv_heads, dim), device=device) * 0.5).to(torch.float8_e4m3fn)
    cand_k = (torch.randn((batch * block, kv_heads, dim), device=device) * 0.5).bfloat16()
    cand_v = (torch.randn((batch * block, kv_heads, dim), device=device) * 0.5).bfloat16()
    query = (torch.randn((batch * block, q_heads, dim), device=device) * 0.3).bfloat16()

    starts = torch.tensor(case_starts, dtype=torch.int64, device=device)
    state_rows = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
    query_start_loc = torch.arange(batch + 1, dtype=torch.int32, device=device) * block
    lengths = torch.tensor(case_lengths, dtype=torch.int32, device=device)
    metadata = SimpleNamespace(
        starts=starts,
        state_rows=state_rows,
        query_start_loc=query_start_loc,
        lengths=lengths,
    )
    kv_seqlens = torch.where(lengths > 0, starts.clamp(max=window) + lengths, 0).int()
    pages = torch.arange(batch * pages_per_row, dtype=torch.int32, device=device).view(batch, pages_per_row)

    # Poison staged buffers with FP8 NaN (0x7F) to prove unused tail/inactive slots are neither written nor read.
    staged_k = torch.empty((batch * pages_per_row, page_tokens, kv_heads, dim), dtype=torch.float8_e4m3fn, device=device)
    staged_v = torch.empty_like(staged_k)
    staged_k.view(torch.uint8).fill_(0x7F)
    staged_v.view(torch.uint8).fill_(0x7F)

    ref_k = torch.zeros_like(staged_k)
    ref_v = torch.zeros_like(staged_v)
    stage_windows(history_k, cand_k, ref_k, metadata)
    stage_windows(history_v, cand_v, ref_v, metadata)

    cand_out = torch.zeros((batch * block, q_heads, dim), dtype=torch.bfloat16, device=device)
    ref_out = torch.zeros_like(cand_out)

    with PreparationSession(device=device, autotune=False) as session:
        arena = ScratchArena(device)
        staging = PreparedWindowStaging(
            history_k, history_v, cand_k, cand_v, staged_k, staged_v, metadata,
            zero_pad=False, session=session, name="stage_nopad",
        )
        attn_cand = PreparedPagedAttention(
            query, staged_k, staged_v, pages, kv_seqlens, query_start_loc, cand_out,
            mode="verify", width=block, window=window - 1, causal=causal,
            session=session, workspace=arena, name="attn_cand",
        )
        attn_ref = PreparedPagedAttention(
            query, ref_k, ref_v, pages, kv_seqlens, query_start_loc, ref_out,
            mode="verify", width=block, window=window - 1, causal=causal,
            session=session, workspace=arena, name="attn_ref",
        )
        arena.finalize()
        assert attn_cand.decode is True

        staging()
        attn_cand()
        attn_ref()
        torch.cuda.synchronize()

        # Verify live staged slices match reference bit-for-bit and tail/inactive slots stayed 0x7F NaN.
        sk_view = staged_k.view(batch, capacity, kv_heads, dim).view(torch.uint8)
        sv_view = staged_v.view(batch, capacity, kv_heads, dim).view(torch.uint8)
        rk_view = ref_k.view(batch, capacity, kv_heads, dim).view(torch.uint8)
        rv_view = ref_v.view(batch, capacity, kv_heads, dim).view(torch.uint8)
        for row_idx in range(batch):
            live = int(kv_seqlens[row_idx].item())
            if live > 0:
                assert torch.equal(sk_view[row_idx, :live], rk_view[row_idx, :live])
                assert torch.equal(sv_view[row_idx, :live], rv_view[row_idx, :live])
            if live < capacity:
                assert bool((sk_view[row_idx, live:] == 0x7F).all())
                assert bool((sv_view[row_idx, live:] == 0x7F).all())

        # Active rows' attention output must match reference bit-for-bit with zero NaNs.
        active_out = cand_out[block:]
        ref_active_out = ref_out[block:]
        assert not bool(torch.isnan(active_out).any())
        assert torch.equal(active_out, ref_active_out)

        # Also verify functional zero_pad=False + PreparedPagedAttention under compiled CUDA graph with 0 alloc.
        func_staging = PreparedWindowStaging(
            history_k, history_v, cand_k, cand_v, staged_k, staged_v, metadata,
            zero_pad=False, session=session, name="stage_func",
        ).functional(session=session)
        func_attn = PreparedPagedAttention(
            query, staged_k, staged_v, pages, kv_seqlens, query_start_loc, cand_out,
            mode="verify", width=block, window=window - 1, causal=causal,
            session=session, workspace=arena, name="attn_func",
            caller_owned_placeholders=True,
        ).functional(session=session, k_cache=None, v_cache=None, cache_seqlens=None, cu_seqlens_q=None)
        graph_out = torch.empty_like(cand_out)

        def step():
            fk, fv = func_staging(cand_k, cand_v, metadata=metadata)
            res = func_attn(query, k_cache=fk, v_cache=fv, cache_seqlens=kv_seqlens, cu_seqlens_q=query_start_loc)
            graph_out.copy_(res)

        from tests.components._triton_test_support import assert_cuda_graph_zero_alloc_replay

        compiled = compile_forward(step)
        compiled()
        assert_cuda_graph_zero_alloc_replay(
            compiled,
            reset=graph_out.zero_,
            capture_context=session.capture(),
        )
        assert torch.equal(graph_out[block:], ref_active_out)


@pytest.mark.parametrize("zero_pad", [True, False])
@torch.no_grad()
def test_bf16_history_staging_matches_reference(zero_pad):
    """BF16 circular history saturates to FP8 identically to stage_windows across wrap-around and special values."""
    device = torch.device("cuda:0")
    torch.manual_seed(404 + int(zero_pad))
    batch, window, capacity, heads, dim, block = 2, 64, 128, 4, 64, 8
    history_k = (torch.randn((batch + 1, window, heads, dim), device=device) * 200.0).bfloat16()
    history_v = (torch.randn((batch + 1, window, heads, dim), device=device) * 200.0).bfloat16()
    special = torch.tensor([float("nan"), float("inf"), -float("inf"), -0.0, 0.0, 448.0, 449.0, -449.0],
                           dtype=torch.bfloat16, device=device)
    history_k[0, 5, 0, :8] = special
    history_v[1, 63, 1, :8] = special
    cand_k = (torch.randn((batch * block, heads, dim), device=device) * 200.0).bfloat16()
    cand_v = (torch.randn((batch * block, heads, dim), device=device) * 200.0).bfloat16()
    out_k = torch.empty((batch, capacity, heads, dim), dtype=torch.float8_e4m3fn, device=device)
    out_v = torch.empty_like(out_k)
    out_k.view(torch.uint8).fill_(0x5A)
    out_v.view(torch.uint8).fill_(0x5A)
    metadata = SimpleNamespace(
        starts=torch.tensor([10, 75], dtype=torch.int64, device=device),
        state_rows=torch.tensor([0, -2], dtype=torch.int64, device=device),
        query_start_loc=torch.tensor([0, block, 2 * block], dtype=torch.int32, device=device),
        lengths=torch.tensor([block, block], dtype=torch.int32, device=device),
    )
    staging = PreparedWindowStaging(
        history_k, history_v, cand_k, cand_v, out_k, out_v, metadata,
        zero_pad=zero_pad, session=None, name="bf16_hist",
    )
    staging()
    ref_k = torch.empty_like(out_k)
    ref_v = torch.empty_like(out_v)
    stage_windows(history_k, cand_k, ref_k, metadata)
    stage_windows(history_v, cand_v, ref_v, metadata)
    if zero_pad:
        assert torch.equal(out_k.view(torch.uint8), ref_k.view(torch.uint8))
        assert torch.equal(out_v.view(torch.uint8), ref_v.view(torch.uint8))
    else:
        for row_idx, live in enumerate((10 + block, window + block)):
            assert torch.equal(out_k[row_idx, :live].view(torch.uint8), ref_k[row_idx, :live].view(torch.uint8))
            assert torch.equal(out_v[row_idx, :live].view(torch.uint8), ref_v[row_idx, :live].view(torch.uint8))
            assert bool((out_k[row_idx, live:].view(torch.uint8) == 0x5A).all())
            assert bool((out_v[row_idx, live:].view(torch.uint8) == 0x5A).all())


@torch.no_grad()
def test_window_stage_zero_spills_and_mutated_tensors():
    """All target specializations compile with zero register spills and report exact output-only mutations."""
    from hyperflare_recipes.components.window_staging import _stage_config, _window_stage_kernel
    from tests.components._triton_test_support import triton_mutated_tensors

    device = torch.device("cuda:0")
    configs = [
        (1, 8, 128, 2176, 2048),
        (4, 8, 128, 2176, 2048),
        (8, 8, 128, 2176, 2048),
        (4, 4, 128, 2176, 2048),
        (8, 2, 128, 2176, 2048),
        (2, 1, 128, 2176, 2048),
        (2, 16, 64, 2176, 2048),
        (2, 4, 96, 128, 64),
        (2, 2, 256, 128, 64),
    ]
    checked_mutation = False
    for rows, heads, dim, capacity, window in configs:
        dim_block, block_p, num_warps = _stage_config(rows, heads, capacity, dim)
        for hist_fp8 in (True, False):
            hist_dtype = torch.float8_e4m3fn if hist_fp8 else torch.bfloat16
            hk = torch.empty((rows + 1, window, heads, dim), dtype=hist_dtype, device=device)
            hv = torch.empty_like(hk)
            key = torch.empty((rows * 8, heads, dim), dtype=torch.bfloat16, device=device)
            val = torch.empty_like(key)
            for out_fp8 in (True, False):
                out_dtype = torch.float8_e4m3fn if out_fp8 else torch.bfloat16
                ok = torch.empty((rows, capacity, heads, dim), dtype=out_dtype, device=device)
                ov = torch.empty_like(ok)
                starts = torch.zeros(rows, dtype=torch.int64, device=device)
                states = torch.zeros(rows, dtype=torch.int64, device=device)
                offsets = torch.zeros(rows + 1, dtype=torch.int32, device=device)
                lengths = torch.full((rows,), 8, dtype=torch.int32, device=device)
                for zero_pad in (False, True):
                    args = (
                        hk, hv, key, val, ok, ov,
                        starts, states, offsets, lengths, lengths,
                        hk.stride(0), hk.stride(1), hk.stride(2),
                        hv.stride(0), hv.stride(1), hv.stride(2),
                        key.stride(0), key.stride(1), val.stride(0), val.stride(1),
                        ok.stride(0), ok.stride(1), ok.stride(2),
                        ov.stride(0), ov.stride(1), ov.stride(2),
                        hk.shape[0], key.shape[0],
                        capacity, window, 0, heads, dim, dim_block, block_p, hist_fp8, zero_pad, out_fp8,
                        None, 1, 0,
                    )
                    grid = ((capacity + block_p - 1) // block_p, rows * heads, 2)
                    compiled = _window_stage_kernel[grid](*args, num_warps=num_warps)
                    assert compiled.n_spills == 0, (
                        f"spills={compiled.n_spills} for {(rows, heads, dim, hist_fp8, out_fp8, zero_pad)}"
                    )
                    if (rows, heads, dim, hist_fp8, zero_pad) == (8, 8, 128, True, False):
                        assert triton_mutated_tensors(_window_stage_kernel, args) == {"OK", "OV"}
                        checked_mutation += 1
    assert checked_mutation == 2


class _StagingAOTRunner:
    def __init__(self, staging, key, value, metadata):
        self.staging = staging
        self.key = key
        self.value = value
        self.metadata = metadata

    def __call__(self):
        return self.staging(self.key, self.value, metadata=self.metadata)


@pytest.mark.parametrize("mixed", [False, True])
@torch.no_grad()
def test_window_staging_tp_aot_guards_match_across_ranks(mixed):
    """Functional PreparedWindowStaging compiled via aot_compile shares guards across distinct TP ranks."""
    from tests.components._triton_test_support import compile_and_check_aot_guards

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    rows, window, page_tokens, local_heads, dim, block = 4, 2048, 128, 4, 128, 8
    max_query = 256 if mixed else block
    pages_per_row = (window + block + page_tokens - 1) // page_tokens
    pages = (window + max_query + page_tokens - 1) // page_tokens + (rows - 1) * pages_per_row

    def build_rank(rank):
        torch.manual_seed(5500 + rank)
        hk = torch.zeros((rows + 2, window, local_heads, dim), dtype=torch.float8_e4m3fn, device=device)
        hv = torch.zeros_like(hk)
        key = torch.randn((max_query + (rows - 1) * block, local_heads, dim), dtype=torch.bfloat16, device=device)
        val = torch.randn_like(key)
        ok = torch.empty((pages, page_tokens, local_heads, dim), dtype=torch.float8_e4m3fn, device=device)
        ov = torch.empty_like(ok)
        metadata = SimpleNamespace(
            starts=torch.full((rows,), 384, dtype=torch.int64, device=device),
            state_rows=torch.arange(1, rows + 1, dtype=torch.int64, device=device),
            query_start_loc=torch.arange(rows + 1, dtype=torch.int32, device=device) * block,
            lengths=torch.full((rows,), block, dtype=torch.int32, device=device),
            max_query_tokens=max_query,
            mixed_prompt_row=torch.tensor(rank, dtype=torch.int32, device=device) if mixed else None,
            mixed_decode_width=block if mixed else None,
        )
        staging = PreparedWindowStaging(
            hk, hv, key, val, ok, ov, metadata, zero_pad=False, session=None, name=f"stage_r{rank}",
            short_capacity=pages_per_row * page_tokens if mixed else None,
        ).functional(session=None)
        return _StagingAOTRunner(staging, key, val, metadata)

    r0, r1 = build_rank(0), build_rank(1)
    compile_and_check_aot_guards(r0, r1)


@pytest.mark.parametrize("pages,page_size", [(2, 128), (6, 64)])
@torch.no_grad()
def test_window_staging_non_divisible_page_output_shapes(pages, page_size):
    """Bound and functional staging preserve exact row strides when output.shape[0] < rows or is not divisible by rows."""
    device = torch.device("cuda:0")
    torch.manual_seed(7700 + pages)
    rows, window, heads, dim, block = 4, 64, 4, 64, 8
    capacity = pages * page_size // rows
    history_k = (torch.randn((rows + 1, window, heads, dim), device=device) * 0.5).to(torch.float8_e4m3fn)
    history_v = (torch.randn((rows + 1, window, heads, dim), device=device) * 0.5).to(torch.float8_e4m3fn)
    cand_k = (torch.randn((rows * block, heads, dim), device=device) * 0.5).bfloat16()
    cand_v = (torch.randn((rows * block, heads, dim), device=device) * 0.5).bfloat16()
    out_k = torch.empty((pages, page_size, heads, dim), dtype=torch.float8_e4m3fn, device=device)
    out_v = torch.empty_like(out_k)
    metadata = SimpleNamespace(
        starts=torch.tensor([0, 12, 55, 90], dtype=torch.int64, device=device),
        state_rows=torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device),
        query_start_loc=torch.arange(rows + 1, dtype=torch.int32, device=device) * block,
        lengths=torch.tensor([block, block, 0, block], dtype=torch.int32, device=device),
    )

    ref_k = torch.empty_like(out_k)
    ref_v = torch.empty_like(out_v)
    stage_windows(history_k, cand_k, ref_k, metadata)
    stage_windows(history_v, cand_v, ref_v, metadata)

    bound = PreparedWindowStaging(
        history_k, history_v, cand_k, cand_v, out_k, out_v, metadata,
        zero_pad=True, session=None, name="nondiv_bound",
    )
    bound()
    assert torch.equal(out_k.view(torch.uint8), ref_k.view(torch.uint8))
    assert torch.equal(out_v.view(torch.uint8), ref_v.view(torch.uint8))

    func = PreparedWindowStaging(
        history_k, history_v, cand_k, cand_v, out_k, out_v, metadata,
        zero_pad=True, session=None, name="nondiv_func",
    ).functional(session=None)
    fk, fv = func(cand_k, cand_v, metadata=metadata)
    assert torch.equal(fk.view(torch.uint8), ref_k.view(torch.uint8))
    assert torch.equal(fv.view(torch.uint8), ref_v.view(torch.uint8))
    assert fk.shape == (pages, page_size, heads, dim)
    assert fv.shape == (pages, page_size, heads, dim)
    assert capacity == pages * page_size // rows


@pytest.mark.parametrize(
    "case",
    [
        "missing_key", "missing_value", "missing_metadata",
        "key_shape", "value_shape", "key_dtype", "value_dtype",
        "key_device", "value_device", "key_stride", "value_stride",
        "meta_shape", "meta_dtype", "meta_device", "meta_noncontig",
        "counts_dtype", "counts_device", "counts_ndim", "counts_len", "counts_noncontig",
    ],
)
@torch.no_grad()
def test_functional_window_staging_rejects_invalid_runtime_operands(case):
    """Functional staging rejects runtime operands whose shape, dtype, device, or contiguity violates the kernel contract."""
    device = torch.device("cuda:0")
    rows, window, capacity, heads, dim, block = 2, 16, 32, 4, 32, 4
    hk = torch.zeros((rows + 1, window, heads, dim), dtype=torch.float8_e4m3fn, device=device)
    hv = torch.zeros_like(hk)
    key = torch.zeros((rows * block, heads, dim), dtype=torch.bfloat16, device=device)
    val = torch.zeros_like(key)
    ok = torch.empty((rows, capacity, heads, dim), dtype=torch.float8_e4m3fn, device=device)
    ov = torch.empty_like(ok)
    metadata = SimpleNamespace(
        starts=torch.zeros(rows, dtype=torch.int64, device=device),
        state_rows=torch.arange(rows, dtype=torch.int64, device=device),
        query_start_loc=torch.arange(rows + 1, dtype=torch.int32, device=device) * block,
        lengths=torch.full((rows,), block, dtype=torch.int32, device=device),
    )
    func = PreparedWindowStaging(hk, hv, key, val, ok, ov, metadata, session=None, name="func_val").functional(session=None)
    counts = None
    if case == "missing_key":
        key = None
    elif case == "missing_value":
        val = None
    elif case == "missing_metadata":
        metadata = None
    elif case == "key_shape":
        key = key[:-1]
    elif case == "value_shape":
        val = val[:-1]
    elif case == "key_dtype":
        key = key.float()
    elif case == "value_dtype":
        val = val.float()
    elif case == "key_device":
        key = key.cpu()
    elif case == "value_device":
        val = val.cpu()
    elif case == "key_stride":
        key = torch.zeros((rows * block, heads, dim * 2), dtype=torch.bfloat16, device=device)[..., ::2]
    elif case == "value_stride":
        val = torch.zeros((rows * block, heads, dim * 2), dtype=torch.bfloat16, device=device)[..., ::2]
    elif case == "meta_shape":
        metadata.starts = torch.zeros(rows + 1, dtype=torch.int64, device=device)
    elif case == "meta_dtype":
        metadata.starts = metadata.starts.int()
    elif case == "meta_device":
        metadata.starts = metadata.starts.cpu()
    elif case == "meta_noncontig":
        metadata.starts = torch.zeros(rows * 2, dtype=torch.int64, device=device)[::2]
    elif case == "counts_dtype":
        counts = torch.full((rows,), block, dtype=torch.int64, device=device)
    elif case == "counts_device":
        counts = torch.full((rows,), block, dtype=torch.int32)
    elif case == "counts_ndim":
        counts = torch.full((rows, 1), block, dtype=torch.int32, device=device)
    elif case == "counts_len":
        counts = torch.full((rows + 1,), block, dtype=torch.int32, device=device)
    elif case == "counts_noncontig":
        counts = torch.full((rows * 2,), block, dtype=torch.int32, device=device)[::2]
    with pytest.raises(ValueError):
        func(key, val, counts=counts, metadata=metadata)


@pytest.mark.parametrize("zero_pad", [True, False])
@torch.no_grad()
def test_window_staging_nonzero_first_position_parity(zero_pad):
    """Nonzero first_position matches window_attention.stage_windows across pre-start, straddling, and wrap-around rows."""
    device = torch.device("cuda:0")
    torch.manual_seed(6100 + int(zero_pad))
    first_position, window, capacity, heads, dim, block = 16, 32, 64, 4, 32, 8
    # Row 0: start+count <= first_position; Row 1: start < first_position < start+count;
    # Row 2: first_position < start < first_position+window; Row 3: start-window > first_position (wrap-around);
    # Row 4: inactive (length == 0).
    starts = torch.tensor([4, 12, 24, 60, 40], dtype=torch.int64, device=device)
    lengths = torch.tensor([block, block, block, block, 0], dtype=torch.int32, device=device)
    rows = starts.numel()
    history_k = (torch.randn((rows + 1, window, heads, dim), device=device) * 0.5).to(torch.float8_e4m3fn)
    history_v = (torch.randn((rows + 1, window, heads, dim), device=device) * 0.5).to(torch.float8_e4m3fn)
    cand_k = (torch.randn((rows * block, heads, dim), device=device) * 0.5).bfloat16()
    cand_v = (torch.randn((rows * block, heads, dim), device=device) * 0.5).bfloat16()
    metadata = SimpleNamespace(
        starts=starts,
        state_rows=torch.arange(1, rows + 1, dtype=torch.int64, device=device),
        query_start_loc=torch.arange(rows + 1, dtype=torch.int32, device=device) * block,
        lengths=lengths,
    )
    ref_k = torch.empty((rows, capacity, heads, dim), dtype=torch.float8_e4m3fn, device=device)
    ref_v = torch.empty_like(ref_k)
    stage_windows(history_k, cand_k, ref_k, metadata, first_position=first_position)
    stage_windows(history_v, cand_v, ref_v, metadata, first_position=first_position)

    out_k = torch.empty_like(ref_k)
    out_v = torch.empty_like(ref_v)
    out_k.view(torch.uint8).fill_(0x5A)
    out_v.view(torch.uint8).fill_(0x5A)
    bound = PreparedWindowStaging(
        history_k, history_v, cand_k, cand_v, out_k, out_v, metadata,
        first_position=first_position, zero_pad=zero_pad, session=None, name="fp_bound",
    )
    bound()
    func = PreparedWindowStaging(
        history_k, history_v, cand_k, cand_v, out_k.clone(), out_v.clone(), metadata,
        first_position=first_position, zero_pad=zero_pad, session=None, name="fp_func",
    ).functional(session=None)
    fk, fv = func(cand_k, cand_v, metadata=metadata)

    expected_live = [0, 4, 16, 40, 0]
    if zero_pad:
        assert torch.equal(out_k.view(torch.uint8), ref_k.view(torch.uint8))
        assert torch.equal(out_v.view(torch.uint8), ref_v.view(torch.uint8))
        assert torch.equal(fk.view(torch.uint8), ref_k.view(torch.uint8))
        assert torch.equal(fv.view(torch.uint8), ref_v.view(torch.uint8))
    else:
        for row_idx, live in enumerate(expected_live):
            if live > 0:
                assert torch.equal(out_k[row_idx, :live].view(torch.uint8), ref_k[row_idx, :live].view(torch.uint8))
                assert torch.equal(out_v[row_idx, :live].view(torch.uint8), ref_v[row_idx, :live].view(torch.uint8))
                assert torch.equal(fk[row_idx, :live].view(torch.uint8), ref_k[row_idx, :live].view(torch.uint8))
                assert torch.equal(fv[row_idx, :live].view(torch.uint8), ref_v[row_idx, :live].view(torch.uint8))
            assert bool((out_k[row_idx, live:].view(torch.uint8) == 0x5A).all())
            assert bool((out_v[row_idx, live:].view(torch.uint8) == 0x5A).all())


@pytest.mark.parametrize('history_dtype', [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    'heads,dim,batch,window,capacity',
    [
        (4, 128, 1, 2048, 2176),
        (4, 128, 4, 2048, 2176),
        (8, 128, 2, 2048, 2176),
        # capacity=65 exercises the BLOCK_P=32 tile tail guard on the third tile.
        (3, 128, 1, 64, 65),
    ],
)
def test_compiled_mutable_staging_bf16_lossless(history_dtype, heads, dim, batch, window, capacity):
    torch.manual_seed(941)
    device = torch.device("cuda:0")
    backing = torch.randn((batch + 1, 2, window, heads, dim), device=device).to(history_dtype)
    history = backing[:, 0], backing[:, 1]
    values = tuple(torch.randn((batch * 8, heads, dim), device=device).bfloat16() * 100.0 for _ in range(2))
    # Include magnitudes beyond FP8 E4M3 range (448) to verify lossless BF16 preservation.
    special = torch.tensor([float('nan'), float('inf'), -float('inf'), -0., 0., 1.0625, 1024., -2048.],
                           device=device).bfloat16()
    for t in values:
        t[0].flatten()[:8].copy_(special)
    if history_dtype == torch.bfloat16:
        for h in history:
            h[0, 0].flatten()[:8].copy_(special)
    output_storage = torch.full((2, batch, capacity, heads, dim + 4), 17., device=device, dtype=torch.bfloat16)
    outputs = output_storage[0, ..., :dim], output_storage[1, ..., :dim]
    padding = output_storage[..., dim:].view(torch.uint16).clone()
    m = SimpleNamespace(starts=torch.zeros(batch, device=device, dtype=torch.int64),
        state_rows=torch.arange(batch, device=device, dtype=torch.int64),
        query_start_loc=torch.arange(batch + 1, device=device, dtype=torch.int32) * 8,
        lengths=torch.full((batch,), 8, device=device, dtype=torch.int32))
    counts = m.lengths.clone()
    live = torch.ones_like(m.lengths)
    references = tuple(torch.empty_like(t) for t in outputs)
    with RecordedPreparationSession(device=device, checkpoint="paired-window-staging-bf16",
            workload_schema="paired-window-staging-bf16", numerical_policy="exact", compile_workers=1) as session:
        operation = PreparedWindowStaging(*history, *values, *outputs, m, counts=counts,
            first_position=0, session=session, name="staging_bf16")
        session.tune()

        def forward():
            m.lengths.copy_(live * 8)
            operation()

        compiled = compile_forward(forward)
        compiled()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            compiled()
        for mode in range(5):
            m.starts.fill_((0, 1, 2047, 2048, 4096)[mode])
            m.state_rows.copy_(torch.arange(batch - 1, -1, -1, device=live.device) - (batch + 1 if mode == 4 else 0))
            live.copy_(torch.tensor([int(mode != 0 and not (mode == 3 and r % 2)) for r in range(batch)], device=live.device))
            counts.fill_((0, 8, 3, 7, 8)[mode])
            graph.replay()
            torch.cuda.synchronize()
            for h, v, out, ref in zip(history, values, outputs, references):
                stage_windows(h, v, ref, m, counts=counts)
                torch.testing.assert_close(out.view(torch.uint16), ref.view(torch.uint16), rtol=0, atol=0)
            torch.testing.assert_close(output_storage[..., dim:].view(torch.uint16), padding, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("hist_dtype", "out_dtype"),
    [("float8_e4m3fn", "float8_e4m3fn"), ("bfloat16", "bfloat16")],
)
@pytest.mark.parametrize("zero_pad", [False, True], ids=["no_zero_pad", "zero_pad"])
def test_window_staging_evict_first_sass_and_zero_stack(tmp_path, hist_dtype, out_dtype, zero_pad):
    """Verify _window_stage_kernel emits LDG.EF, write-back live STG, zero-pad STG.EF, and STACK:0."""
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        for base in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
            if base:
                candidate = os.path.join(base, "bin", "cuobjdump")
                if os.path.exists(candidate):
                    cuobjdump = candidate
                    break
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    cache_dir = tmp_path / f"triton_ws_{hist_dtype}_{out_dtype}_{zero_pad}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dev_idx = torch.cuda.current_device()
    repo_root = Path(__file__).resolve().parents[2]
    script = f"""
from types import SimpleNamespace
import torch
from hyperflare_recipes.components.window_staging import PreparedWindowStaging
device = torch.device("cuda", {dev_idx})
torch.cuda.set_device(device)
batch, window, capacity, heads, dim, cand = 4, 1024, 1088, 8, 256, 8
hdt = torch.{hist_dtype}
odt = torch.{out_dtype}
hk = torch.zeros((batch + 1, window, heads, dim), dtype=hdt, device=device)
hv = torch.zeros_like(hk)
key = torch.zeros((batch * cand, heads, dim), dtype=torch.bfloat16, device=device)
val = torch.zeros_like(key)
ok = torch.zeros((batch * (capacity // 64), 64, heads, dim), dtype=odt, device=device)
ov = torch.zeros_like(ok)
m = SimpleNamespace(
    starts=torch.full((batch,), window + 17, dtype=torch.int64, device=device),
    state_rows=torch.arange(1, batch + 1, dtype=torch.int64, device=device),
    query_start_loc=torch.arange(batch + 1, dtype=torch.int32, device=device) * cand,
    lengths=torch.full((batch,), cand, dtype=torch.int32, device=device),
)
op = PreparedWindowStaging(hk, hv, key, val, ok, ov, m, zero_pad={zero_pad!r}, session=None, name="sass_audit")
op()
torch.cuda.synchronize(device)
"""
    env = dict(os.environ)
    env["TRITON_CACHE_DIR"] = str(cache_dir)
    env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    subprocess.run([sys.executable, "-c", script], cwd=str(tmp_path), env=env, check=True)

    cubins = sorted(cache_dir.rglob("*.cubin"))
    assert len(cubins) == 1, f"expected 1 compiled cubin, got {len(cubins)}"
    res = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(cubins[0])], text=True)
    assert "STACK:0" in res, f"unexpected stack spill in _window_stage_kernel:\n{res}"
    sass = subprocess.check_output([cuobjdump, "--dump-sass", str(cubins[0])], text=True)
    ldg_ef = len(re.findall(r"\bLDG\.E(?:\.[A-Z0-9]+)*\.EF\b", sass))
    stg_ef = len(re.findall(r"\bSTG\.E(?:\.[A-Z0-9]+)*\.EF\b", sass))
    stg_all = len(re.findall(r"\bSTG\.E\b|\bSTG\.E\.[A-Z0-9.]+\b", sass))
    assert ldg_ef > 0, "expected LDG.E*.EF in SASS"
    assert stg_all > stg_ef, "expected unhinted write-back STG instructions for live OK/OV outputs"
    if zero_pad:
        assert stg_ef > 0, "expected STG.E*.EF for dead zero-pad tail when zero_pad=True"
    else:
        assert stg_ef == 0, f"expected 0 STG.E*.EF when zero_pad=False, got {stg_ef}"
