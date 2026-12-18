# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 CUDA parity tests for full-row Markov scoring, ratio-2
compressor dual-GEMV, fused 4-stream collapse + RMSNorm, and DFly2 MTP norms.
"""

import os

import pytest
import torch
import triton

from hyperflare_recipes.components import sm103_projection
from hyperflare_recipes.components.markov_sampling import fp8_markov_head
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.vocabulary_sampling import (
    PreparedVocabularySoftmax,
    _score_tiles,
)
from hyperflare_recipes.recipes.deepseek41.attention import (
    PreparedCompressor,
    collapse_rmsnorm,
    normalize,
)
from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool
from ignition.components.sampling import DeviceRequestState, RUNNING

from .test_deepseek41_pool import config as ds41_config


cuda_only = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


def _reference_collapse_rmsnorm(residual, pre_mix, weight, eps, *, indices=None, slice_range=None):
    sel_res = residual if indices is None else residual[indices]
    sel_mix = pre_mix if indices is None else pre_mix[indices]
    collapsed = (sel_res.float() * sel_mix[:, :, None]).sum(1).bfloat16()
    if slice_range is not None:
        start, stop, block = slice_range
        head_in = collapsed.view(-1, block, collapsed.shape[-1])[:, start:stop].reshape(-1, collapsed.shape[-1])
    else:
        head_in = collapsed
    out = torch.empty_like(head_in)
    normalize(head_in, weight, out, eps)
    return collapsed, out


def _assert_within_one_bf16_ulp(actual: torch.Tensor, expected: torch.Tensor) -> None:
    lower = torch.nextafter(expected, torch.full_like(expected, -torch.inf))
    upper = torch.nextafter(expected, torch.full_like(expected, torch.inf))
    assert ((actual >= lower) & (actual <= upper)).all()
    assert (actual != expected).float().mean() < 0.01


@cuda_only
@pytest.mark.parametrize("rank", [64, 128, 256])
@pytest.mark.parametrize("block", [64, 128, 256])
@pytest.mark.parametrize("fp8", [True, False])
@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("tail_shard", [False, True])
@torch.no_grad()
def test_score_tiles_fullrow_markov_matches_fp64_oracle(rank, block, fp8, staged, tail_shard):
    device = torch.device("cuda:0")
    torch.manual_seed(500 + rank + block + int(fp8) * 7 + int(tail_shard) * 13)
    local = 32320 if (rank == 256 and block == 256 and fp8 and not staged and not tail_shard) else 521
    vocab_offset = 100 if tail_shard else 0
    vocab = vocab_offset + local - 17 if tail_shard else vocab_offset + local

    head_bf16 = torch.randn((local, rank), dtype=torch.bfloat16, device=device) * 0.25
    head = fp8_markov_head(head_bf16) if fp8 else head_bf16
    head_vals = head.values if fp8 else head
    head_scale = head.scale if fp8 else None
    embed_full = torch.randn((vocab, rank), dtype=torch.bfloat16, device=device) * 0.25
    pending_tok = min(17, vocab - 1)
    embed_arg = embed_full[pending_tok : pending_tok + 1].contiguous() if staged else embed_full

    state = DeviceRequestState.allocate("cuda", vocab_size=vocab, capacity=4)
    state.generation.fill_(1)
    state.status.fill_(RUNNING)
    state.parameters.copy_(torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device))

    voc_off = torch.tensor([vocab_offset], dtype=torch.int32, device=device)
    logits = torch.randn((1, 2, local), dtype=torch.bfloat16, device=device)
    probs = torch.empty((1, 2, local), dtype=torch.float32, device=device)
    pending = torch.tensor([pending_tok], dtype=torch.int64, device=device)
    drafts = torch.zeros((1, 2), dtype=torch.int64, device=device)
    slots = torch.tensor([0], dtype=torch.int32, device=device)
    gens = torch.tensor([1], dtype=torch.int64, device=device)
    live = torch.tensor([1], dtype=torch.int32, device=device)
    seeds = torch.tensor([999], dtype=torch.int64, device=device)
    offsets = torch.tensor([0], dtype=torch.int64, device=device)
    limits = torch.tensor([3], dtype=torch.int32, device=device)
    blocks = triton.cdiv(local, block)
    partials = torch.empty((1, 6, blocks), dtype=torch.float32, device=device)
    summary = torch.empty((1, 32), dtype=torch.float32, device=device)
    arrive = torch.zeros((1,), dtype=torch.int32, device=device)

    _score_tiles[(blocks, 1)](
        voc_off, logits, probs, partials, embed_arg, head_vals, head_scale,
        pending, drafts, state.histogram, slots, gens, live, state.generation, state.status,
        state.parameters, None, state.grammar_mask, state.grammar_enabled, seeds, offsets, limits,
        None, None, None,
        logits.stride(0), logits.stride(1), state.histogram.stride(0), state.grammar_mask.stride(0),
        None, None, summary, arrive, slots, slots, state.grammar_mask, 1,
        LOCAL=local, VOCAB=vocab, WIDTH=2, DRAFTS=2, PREFIX=0, BLOCKS=blocks, CAPACITY=4,
        BATCH=1, RUNNING=RUNNING, MARKOV=True, RANK=rank, FP8=fp8, SAMPLE=True, STEP=0,
        BLOCK=block, HAS_LIMITS=True, STAGED=staged, PARAMETERS=6, HAS_GATE=False,
        MARKOV_CHUNK=32, FUSE_SUMMARY=True, SUMMARY_PAD=triton.next_power_of_2(blocks),
        HAS_CONFIDENCE=True, num_warps=8, enable_fp_fusion=False,
    )
    torch.cuda.synchronize()
    assert int(arrive.item()) == 0

    valid_n = vocab - vocab_offset
    e_ref = embed_full[pending_tok].double()
    w_ref = head_vals[:valid_n].double()
    dot = e_ref @ w_ref.T
    if fp8:
        sc = head_scale[:valid_n].double()
        exact = logits[0, 0, :valid_n].double() + dot * sc
        abs_term = (e_ref.abs() @ w_ref.abs().T) * sc.abs()
        scale_term = dot.abs() * sc.abs()
    else:
        exact = logits[0, 0, :valid_n].double() + dot
        abs_term = e_ref.abs() @ w_ref.abs().T
        scale_term = dot.abs()
    u = 2.0**-24
    gamma = (rank - 1) * u / (1.0 - (rank - 1) * u)
    bound = gamma * abs_term + 2.0 * u * (scale_term + logits[0, 0, :valid_n].double().abs())
    actual = probs[0, 0, :valid_n].double()
    assert ((actual - exact).abs() <= bound + 2.0**-149).all()
    if tail_shard:
        assert torch.isneginf(probs[0, 0, valid_n:]).all()


@cuda_only
@torch.no_grad()
def test_prepared_vocabulary_softmax_markov_multistep_cuda():
    device = torch.device("cuda:0")
    torch.manual_seed(777)
    vocab, rank, depth = 1024, 256, 5
    head_fp8 = fp8_markov_head(torch.randn((vocab, rank), dtype=torch.bfloat16, device=device) * 0.25)
    embedding = torch.randn((vocab, rank), dtype=torch.bfloat16, device=device) * 0.25
    logits = torch.randn((1, depth, vocab), dtype=torch.bfloat16, device=device)
    probs = torch.empty((1, depth, vocab), dtype=torch.float32, device=device)
    valid = torch.empty((1, depth), dtype=torch.bool, device=device)
    tokens = torch.empty((1, depth), dtype=torch.int64, device=device)
    pending = torch.tensor([13], dtype=torch.int64, device=device)
    seeds = torch.tensor([123456], dtype=torch.int64, device=device)
    offsets = torch.tensor([0], dtype=torch.int64, device=device)
    limits = torch.tensor([depth + 1], dtype=torch.int32, device=device)
    state = DeviceRequestState.allocate("cuda", vocab_size=vocab, capacity=4)
    state.generation.fill_(1)
    state.status.fill_(RUNNING)
    state.parameters.copy_(torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device))
    slots = torch.tensor([0], dtype=torch.int32, device=device)
    gens = torch.tensor([1], dtype=torch.int64, device=device)
    live = torch.tensor([1], dtype=torch.int32, device=device)

    op = PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, gens, live, tokens,
        start=0, runtime=None, session=None, coordinator=None, name="markov.fullrow",
        embedding=embedding, head=head_fp8, pending=pending, seeds=seeds, offsets=offsets,
        tokens=tokens, token_limits=limits,
    )
    op.prepare()
    op()
    torch.cuda.synchronize()
    assert valid.all()
    assert torch.isfinite(probs).all()
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones((1, depth), device=device), rtol=1e-4, atol=1e-4)


@cuda_only
@pytest.mark.parametrize("tokens", [4, 5, 7, 8])
@torch.no_grad()
def test_compressor_ratio2_dual_gemv_parity_reuse_weights_and_graph(tokens):
    from b12x.gemm import bf16_gemv
    from b12x.preparation import PreparationSession

    device = torch.device("cuda:0")
    if sm103_projection.is_sm103(device) or torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("ratio-2 dual BF16 TC-GEMV compressor path targets SM120/SM121")
    if not getattr(bf16_gemv, "DUAL_TC_SUPPORTS_FP32_OUT_A", False):
        pytest.skip("b12x.gemm.bf16_gemv lacks DUAL_TC_SUPPORTS_FP32_OUT_A")
    torch.manual_seed(900 + tokens)
    cfg = ds41_config()
    pool = ContinuationPool.allocate(cfg, 4, 1, device)
    metadata = Metadata.allocate(tokens, 1, 1, device, samples=tokens)
    metadata.query_start_loc.copy_(torch.tensor([0, tokens], dtype=torch.int32, device=device))
    metadata.starts.fill_(128)
    metadata.lengths.fill_(tokens)
    metadata.state_rows.fill_(1)
    metadata.live_counts.copy_(torch.tensor([tokens, 1], dtype=torch.int32, device=device))
    slots = torch.arange(tokens, dtype=torch.int64, device=device)

    source = torch.randn((tokens, 5120), dtype=torch.bfloat16, device=device) * 0.125
    weights = {
        "values": torch.randn((512, 5120), dtype=torch.bfloat16, device=device) * 0.125,
        "gates": torch.randn((512, 5120), dtype=torch.bfloat16, device=device) * 0.125,
        "norm": torch.randn((512,), dtype=torch.float32, device=device),
    }

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        comp = PreparedCompressor(
            2, weights, source, metadata, pool, slots,
            session=session, name="comp.dual", deferred=True,
        ).functional(session=session)

    assert comp._dual_proj is not None
    assert comp.project_values is None
    assert comp.project_gates is None
    # Verify zero weight duplication (--reuse-weights binds weights in place).
    assert comp._dual_proj[0].data_ptr() == weights["values"].data_ptr()
    assert comp._dual_proj[1].data_ptr() == weights["gates"].data_ptr()

    values, gates = comp.project_shard(source)
    torch.cuda.synchronize()
    ref_values = (source.double() @ weights["values"].double().T).float()
    ref_gates = (source.double() @ weights["gates"].double().T).float()
    torch.testing.assert_close(values, ref_values, rtol=1e-3, atol=2e-3)
    torch.testing.assert_close(gates, ref_gates, rtol=1e-3, atol=2e-3)

    out, emitted_slots, (call_vals, call_gates) = comp(source, metadata, slots)
    torch.cuda.synchronize()
    assert out.shape == (tokens, 512) and torch.isfinite(out).all()
    assert emitted_slots.shape == (tokens,)
    torch.testing.assert_close(call_vals, ref_values, rtol=1e-3, atol=2e-3)
    torch.testing.assert_close(call_gates, ref_gates, rtol=1e-3, atol=2e-3)

    # Verify CUDA graph replay has zero allocations and self-resetting flags.
    flags = comp._dual_proj[2]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out, _, (g_vals, g_gates) = comp(source, metadata, slots)
    torch.cuda.synchronize()
    try:
        before_alloc = torch.cuda.memory_stats()["allocation.all.allocated"]
        for _ in range(20):
            source.neg_()
            graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before_alloc
        assert int(flags.sum().item()) == 0
        torch.testing.assert_close(
            g_vals, (source.double() @ weights["values"].double().T).float(), rtol=1e-3, atol=2e-3
        )
        torch.testing.assert_close(
            g_gates, (source.double() @ weights["gates"].double().T).float(), rtol=1e-3, atol=2e-3
        )
    finally:
        graph.reset()


@cuda_only
@pytest.mark.parametrize("rows,slice_range", [(4, None), (5, None), (7, None), (12, (0, 5, 6))])
@pytest.mark.parametrize("use_indices", [False, True])
@torch.no_grad()
def test_collapse_rmsnorm_cuda_parity_and_fullgraph_compile(rows, slice_range, use_indices):
    device = torch.device("cuda:0")
    torch.manual_seed(1100 + rows + int(use_indices))
    residual = torch.randn((rows, 4, 5120), dtype=torch.bfloat16, device=device)
    pre_mix = torch.randn((rows, 4), dtype=torch.float32, device=device)
    weight = torch.randn((5120,), dtype=torch.bfloat16, device=device)
    indices = torch.randperm(rows, dtype=torch.int64, device=device) if use_indices else None

    ref_unnormed, ref_out = _reference_collapse_rmsnorm(
        residual, pre_mix, weight, 1e-6, indices=indices, slice_range=slice_range
    )

    def fn(r, m, w, idx):
        return collapse_rmsnorm(
            r, m, w, 1e-6, indices=idx, write_unnormed=True, slice_range=slice_range
        )

    compiled = torch.compile(fn, fullgraph=True)
    unnormed, out = compiled(residual, pre_mix, weight, indices)
    torch.cuda.synchronize()
    _assert_within_one_bf16_ulp(unnormed, ref_unnormed)
    _assert_within_one_bf16_ulp(out, ref_out)


@cuda_only
@pytest.mark.parametrize("reason", ["missing_flag", "sm103"])
@torch.no_grad()
def test_compressor_ratio2_falls_back_when_dual_gemv_unavailable_or_sm103(monkeypatch, reason):
    from b12x.gemm import bf16_gemv
    from b12x.preparation import PreparationSession

    device = torch.device("cuda:0")
    if reason == "missing_flag":
        monkeypatch.setattr(bf16_gemv, "DUAL_TC_SUPPORTS_FP32_OUT_A", False, raising=False)
    else:
        monkeypatch.setattr(sm103_projection, "is_sm103", lambda dev: True)

    tokens = 4
    cfg = ds41_config()
    pool = ContinuationPool.allocate(cfg, 4, 1, device)
    metadata = Metadata.allocate(tokens, 1, 1, device, samples=tokens)
    metadata.query_start_loc.copy_(torch.tensor([0, tokens], dtype=torch.int32, device=device))
    metadata.starts.fill_(128)
    metadata.lengths.fill_(tokens)
    metadata.state_rows.fill_(1)
    metadata.live_counts.copy_(torch.tensor([tokens, 1], dtype=torch.int32, device=device))
    slots = torch.arange(tokens, dtype=torch.int64, device=device)
    source = torch.randn((tokens, 5120), dtype=torch.bfloat16, device=device) * 0.125
    weights = {
        "values": torch.randn((512, 5120), dtype=torch.bfloat16, device=device) * 0.125,
        "gates": torch.randn((512, 5120), dtype=torch.bfloat16, device=device) * 0.125,
        "norm": torch.randn((512,), dtype=torch.float32, device=device),
    }

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        comp = PreparedCompressor(
            2, weights, source, metadata, pool, slots,
            session=session, name=f"comp.fallback.{reason}", deferred=True,
        ).functional(session=session)

    assert comp._dual_proj is None
    assert comp.project_values is not None
    assert comp.project_gates is not None


@cuda_only
@pytest.mark.parametrize("batch", [1, 4, 8])
@torch.no_grad()
def test_dfly2_prepared_mtp_norms_cuda_parity(batch):
    from b12x.preparation import PreparationSession

    device = torch.device("cuda:0")
    torch.manual_seed(1400 + batch)
    hidden = 5120
    eps = 1e-6
    slot0 = torch.randn((batch, hidden), dtype=torch.bfloat16, device=device)
    last_hidden = torch.randn((batch, hidden), dtype=torch.bfloat16, device=device)
    enorm_w = torch.randn((hidden,), dtype=torch.bfloat16, device=device)
    hnorm_w = torch.randn((hidden,), dtype=torch.bfloat16, device=device)

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        mtp_enorm = PreparedRMSNorm(
            torch.zeros_like(slot0), enorm_w, torch.zeros_like(slot0),
            eps=eps, session=session, name="dfly2.mtp_enorm",
        ).functional()
        mtp_hnorm = PreparedRMSNorm(
            torch.zeros_like(last_hidden), hnorm_w, torch.zeros_like(last_hidden),
            eps=eps, session=session, name="dfly2.mtp_hnorm",
        ).functional()

    en_got = mtp_enorm(slot0)
    hn_got = mtp_hnorm(last_hidden)
    torch.cuda.synchronize()
    en_ref = torch.empty_like(slot0)
    hn_ref = torch.empty_like(last_hidden)
    normalize(slot0, enorm_w, en_ref, eps)
    normalize(last_hidden, hnorm_w, hn_ref, eps)
    _assert_within_one_bf16_ulp(en_got, en_ref)
    _assert_within_one_bf16_ulp(hn_got, hn_ref)
