# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and SM121 CUDA parity tests for Muse-Glimmer norm/MLP fusions, compact sparse verify, DFlash-2 draft quantization/conv wiring, and VisionScratch aliasing."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.muse_glimmer import dflash as glimmer_dflash
from hyperflare_recipes.recipes.muse_glimmer.vision import VisionScratch
from ignition.preparation.scratch import GraphBufferPool


def _byte_interval(t: torch.Tensor) -> tuple[int, int]:
    start = t.data_ptr()
    return start, start + t.numel() * t.element_size()


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    s0, e0 = _byte_interval(a)
    s1, e1 = _byte_interval(b)
    return s0 < e1 and s1 < e0


def test_vision_scratch_pool_aliases_attention_and_mlp_cpu():
    pool = GraphBufferPool(torch.device("cpu"), chunk_bytes=2 << 20)
    cursor = pool.cursor()
    scratch = VisionScratch.allocate(1024, torch.device("cpu"), buffers=cursor)
    # Attention intermediates and MLP intermediate must share aliased memory while
    # staying disjoint from live residual/output tensors.
    assert any(
        _overlaps(scratch.intermediate, attn_buf)
        for attn_buf in (scratch.qkv, scratch.query, scratch.key, scratch.value, scratch.attended)
    )
    for live in (scratch.patches, scratch.hidden, scratch.projected, scratch.output):
        assert not _overlaps(scratch.intermediate, live)
        assert not _overlaps(scratch.qkv, live)


def test_dflash_forwards_convolution_runtime_and_tp2_conv_partition_cpu(monkeypatch):
    seen: list[object] = []

    def fake_init(self, *args, **kwargs):
        seen.append(kwargs.get("convolution_runtime"))

    monkeypatch.setattr(glimmer_dflash.DFlash2Preparation, "__init__", fake_init)
    sentinel_rt = object()
    w = SimpleNamespace(
        embedding=None,
        head=torch.empty((4, 4), dtype=torch.bfloat16),
        config=SimpleNamespace(vocabulary=202048),
    )
    glimmer_dflash.SpeculativePreparation(
        w, None, None, None, None, embedding_runtime=sentinel_rt
    )
    assert seen == [sentinel_rt]

    # Verify TP1 vs TP2 conv channel partitioning matches 2 * taps * hidden // group_size = 1664.
    channels = 2 * 2 * 6656 // 16
    assert channels == 1664
    assert TensorParallelShard(0, 1).partition(channels, alignment=4) == (0, 1664)
    assert TensorParallelShard(0, 2).partition(channels, alignment=4) == (0, 832)
    assert TensorParallelShard(1, 2).partition(channels, alignment=4) == (832, 1664)


def test_vocabulary_topk_compact_validation_cpu():
    from hyperflare_recipes.components.vocabulary_topk import PreparedVocabularyTopKDistributions

    req = SimpleNamespace(
        vocab_size=64,
        capacity=4,
        generation=torch.zeros(4, dtype=torch.int64),
        status=torch.zeros(4, dtype=torch.int32),
        histogram=torch.zeros((4, 64), dtype=torch.int32),
        parameters=torch.zeros((4, 6), dtype=torch.float32),
        top_k=torch.full((4,), 16, dtype=torch.int32),
        grammar_mask=torch.zeros((4, 2), dtype=torch.int32),
        grammar_enabled=torch.zeros(4, dtype=torch.int32),
    )
    logits = torch.zeros((4, 64), dtype=torch.bfloat16)
    slots = torch.arange(2, dtype=torch.int32)
    gens = torch.zeros(2, dtype=torch.int64)
    live = torch.tensor([2], dtype=torch.int32)
    cands = torch.zeros((2, 4), dtype=torch.int64)
    sample_idx = torch.zeros(8, dtype=torch.int64)

    with pytest.raises(ValueError, match="explicit batch and width"):
        PreparedVocabularyTopKDistributions(
            logits, req, slots, gens, live, cands,
            start=0, runtime=None, session=None, coordinator=None, name="t",
            sample_indices=sample_idx,
        )

    with pytest.raises(ValueError, match="sample_indices"):
        PreparedVocabularyTopKDistributions(
            logits, req, slots, gens, live, cands,
            start=0, runtime=None, session=None, coordinator=None, name="t",
            sample_indices=torch.zeros(6, dtype=torch.int64), batch=2, width=4,
        )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
def test_prepared_decoder_layer_sandwich_and_indexed_norm_cuda():
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.rms_norm import PreparedIndexedRMSNorm
    from hyperflare_recipes.recipes.muse_glimmer.decoder import PreparedDecoderLayer
    from hyperflare_recipes.recipes.muse_glimmer.model import norm as canonical_norm

    device = torch.device("cuda:0")
    tokens, hidden, samples = 32, 256, 8
    eps, post_eps = 1e-6, 1e-6
    gen = torch.Generator(device=device).manual_seed(0)

    def rand_w():
        return (torch.randn((hidden,), dtype=torch.bfloat16, device=device, generator=gen) * 0.1).contiguous()

    w0 = SimpleNamespace(
        input_norm=rand_w(),
        post_attention_norm=rand_w(),
        pre_feedforward_norm=rand_w(),
        post_feedforward_norm=rand_w(),
    )
    w1 = SimpleNamespace(
        input_norm=rand_w(),
        post_attention_norm=rand_w(),
        pre_feedforward_norm=rand_w(),
        post_feedforward_norm=rand_w(),
    )
    final_w = rand_w()

    # Deterministic linear stand-ins for attention & MLP to isolate 4-norm sandwich + residual fusion.
    attn_proj = (torch.randn((hidden, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.05).contiguous()
    mlp_proj = (torch.randn((hidden, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.05).contiguous()

    class _LinearAttn:
        def __call__(self, x):
            return x @ attn_proj, None

    class _LinearMLP:
        def __call__(self, x):
            return x @ mlp_proj

    scratch = SimpleNamespace(
        embedding=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
        normalized=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
        attention=SimpleNamespace(output=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)),
        mlp_output=torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device),
        hidden=torch.zeros((samples, hidden), dtype=torch.bfloat16, device=device),
    )
    sample_indices = torch.tensor([0, 3, 7, 11, 15, 20, 25, 31], dtype=torch.int64, device=device)

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        layer0 = PreparedDecoderLayer(
            w0, scratch, _LinearAttn(), _LinearMLP(),
            rms_norm_eps=eps, post_norm_eps=post_eps,
            next_input_norm_weight=w1.input_norm, has_pre_normalized_input=False,
            session=session, name="test.l0",
        )
        layer1 = PreparedDecoderLayer(
            w1, scratch, _LinearAttn(), _LinearMLP(),
            rms_norm_eps=eps, post_norm_eps=post_eps,
            next_input_norm_weight=None, has_pre_normalized_input=True,
            session=session, name="test.l1",
        )
        final_norm = PreparedIndexedRMSNorm(
            scratch.embedding, sample_indices, final_w, scratch.hidden,
            eps=eps, session=session, name="test.norm", zero_centered=False,
        ).functional()

        x = (torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.5).contiguous()

        @torch.compile(fullgraph=True)
        def run_fused(inp, idx):
            h = inp.clone()
            h, pending = layer0(h, None)
            h, pending = layer1(h, pending)
            assert pending is None
            return final_norm(h, idx)

        got = run_fused(x, sample_indices)
        # Also verify CUDA-graph capture and replay through the frozen session.
        graph_in = x.clone()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            graph_out = run_fused(graph_in, sample_indices)
        graph_out.fill_(float('nan'))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(graph_out, got)

    # Canonical Transformers reference
    def ref_layer(h, w):
        res = h
        h = canonical_norm("centered", w.input_norm, eps=eps)(h)
        h = h @ attn_proj
        h = res + canonical_norm("centered", w.post_attention_norm, eps=post_eps)(h)
        res = h
        h = canonical_norm("centered", w.pre_feedforward_norm, eps=eps)(h)
        h = h @ mlp_proj
        return res + canonical_norm("centered", w.post_feedforward_norm, eps=post_eps)(h)

    ref_h = ref_layer(ref_layer(x.clone(), w0), w1)
    ref_out = canonical_norm("rms", final_w, eps=eps)(ref_h[sample_indices])
    assert torch.allclose(got.float(), ref_out.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
def test_vocabulary_topk_compact_matches_dense_bit_exact_cuda():
    from hyperflare_recipes.components.vocabulary_topk import PreparedVocabularyTopKDistributions
    from ignition.components.sampling import DeviceRequestState, RUNNING

    device = torch.device("cuda:0")
    b, w, packed_t, vocab, top_k = 4, 8, 12, 2048, 16
    req = DeviceRequestState.allocate(capacity=8, vocab_size=vocab, device=device)
    req.status[:b] = RUNNING
    req.generation[:b] = 1
    req.parameters[:b, 0] = 0.8   # temperature
    req.parameters[:b, 1] = 0.95  # top_p
    req.parameters[:b, 2] = 0.0   # min_p
    req.parameters[:b, 3] = 1.0   # repetition
    req.top_k[:b] = top_k

    gen = torch.Generator(device=device).manual_seed(7)
    compact_logits = torch.randn((packed_t, vocab), dtype=torch.bfloat16, device=device, generator=gen) * 3.0
    token_limits = torch.tensor([5, 0, 4, 3], dtype=torch.int32, device=device)
    # Build packed sample_indices mapping each active (row, pos) to its unique slot in [0, packed_t).
    sample_indices = torch.zeros((b, w), dtype=torch.int64, device=device)
    cursor = 0
    for r in range(b):
        for p in range(int(token_limits[r].item())):
            sample_indices[r, p] = cursor
            cursor += 1
    assert cursor == packed_t
    dense_logits = compact_logits[sample_indices.reshape(-1)].view(b, w, vocab).contiguous()

    slots = torch.arange(b, dtype=torch.int32, device=device)
    gens = torch.ones(b, dtype=torch.int64, device=device)
    live = torch.tensor([b], dtype=torch.int32, device=device)
    cands = torch.randint(0, vocab, (b, w), dtype=torch.int64, device=device, generator=gen)

    dense_op = PreparedVocabularyTopKDistributions(
        dense_logits, req, slots, gens, live, cands,
        start=0, runtime=None, session=None, coordinator=None, name="dense",
        max_top_k=top_k, token_limits=token_limits, grammar_delivery=False,
    )
    dense_op.prepare()
    dense_op.functional()

    compact_op = PreparedVocabularyTopKDistributions(
        compact_logits, req, slots, gens, live, cands,
        start=0, runtime=None, session=None, coordinator=None, name="compact",
        max_top_k=top_k, token_limits=token_limits,
        sample_indices=sample_indices.reshape(-1), batch=b, width=w,
        grammar_delivery=False,
    )
    compact_op.prepare()
    compact_op.functional()

    ids_d, probs_d, valid_d = dense_op.run(dense_logits, cands, token_limits=token_limits)
    ids_c, probs_c, valid_c = compact_op.run(
        compact_logits, cands, token_limits=token_limits, sample_indices=sample_indices.reshape(-1)
    )
    assert torch.equal(valid_c, valid_d)
    assert torch.equal(ids_c, ids_d)
    assert torch.equal(probs_c, probs_d)


def test_muse_glimmer_target_decoder_advertises_compact_logits_cpu():
    from functools import partial
    from hyperflare_recipes.components.parallel_draft import _supports_compact_logits
    from hyperflare_recipes.recipes.muse_glimmer.dflash import _target_decoder

    assert _supports_compact_logits(_target_decoder) is True
    assert _supports_compact_logits(partial(_target_decoder, embedding_runtime=None)) is True


def test_vocabulary_topk_compact_geometry_and_run_validation_cpu():
    from hyperflare_recipes.components.vocabulary_topk import PreparedVocabularyTopKDistributions

    req = SimpleNamespace(
        vocab_size=64,
        capacity=4,
        generation=torch.zeros(4, dtype=torch.int64),
        status=torch.zeros(4, dtype=torch.int32),
        histogram=torch.zeros((4, 64), dtype=torch.int32),
        parameters=torch.zeros((4, 6), dtype=torch.float32),
        top_k=torch.full((4,), 16, dtype=torch.int32),
        grammar_mask=torch.zeros((4, 2), dtype=torch.int32),
        grammar_enabled=torch.zeros(4, dtype=torch.int32),
    )
    logits = torch.zeros((4, 64), dtype=torch.bfloat16)
    slots = torch.arange(2, dtype=torch.int32)
    gens = torch.zeros(2, dtype=torch.int64)
    live = torch.tensor([2], dtype=torch.int32)
    cands = torch.zeros((2, 4), dtype=torch.int64)
    sample_idx = torch.zeros(8, dtype=torch.int64)

    # _geometry(batch, width) must validate types/positivity before computing batch * width.
    with pytest.raises(ValueError):
        PreparedVocabularyTopKDistributions(
            logits, req, slots, gens, live, cands,
            start=0, runtime=None, session=None, coordinator=None, name="bad_geom",
            sample_indices=sample_idx, batch="bad", width=4,
        )
    with pytest.raises(ValueError):
        PreparedVocabularyTopKDistributions(
            logits, req, slots, gens, live, cands,
            start=0, runtime=None, session=None, coordinator=None, name="zero_geom",
            sample_indices=sample_idx, batch=0, width=4,
        )

    # Validate run() checks sample_indices shape/dtype and logits local_vocab width.
    op = PreparedVocabularyTopKDistributions(
        logits, req, slots, gens, live, cands,
        start=0, runtime=None, session=None, coordinator=None, name="ok",
        sample_indices=sample_idx, batch=2, width=4, grammar_delivery=False,
    )
    op.operations = (object(), object())
    op._functional = True
    with pytest.raises(ValueError, match="matching prepared capacity"):
        op.run(torch.zeros((4, 32), dtype=torch.bfloat16), cands, sample_indices=sample_idx)
    with pytest.raises(ValueError, match="sample_indices"):
        op.run(logits, cands, sample_indices=torch.zeros(6, dtype=torch.int64))
    with pytest.raises(ValueError, match="sample_indices"):
        op.run(logits, cands, sample_indices=torch.zeros(8, dtype=torch.int32))


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
def test_vocabulary_topk_compact_oob_fails_closed_and_logprobs_contract_cuda():
    from hyperflare_recipes.components.vocabulary_logprobs import PreparedVocabularyParallelLogprobs
    from hyperflare_recipes.components.vocabulary_topk import PreparedVocabularyTopKDistributions
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from ignition.components.completion import CompletionOutputs

    device = torch.device("cuda:0")
    b, w, packed_t, vocab, top_k = 2, 4, 5, 2048, 16
    req = DeviceRequestState.allocate(capacity=4, vocab_size=vocab, device=device)
    req.status[:b] = RUNNING
    req.generation[:b] = 1
    req.parameters[:b, 0] = 1.0
    req.parameters[:b, 1] = 0.95
    req.parameters[:b, 2] = 0.0
    req.parameters[:b, 3] = 1.0
    req.top_k[:b] = top_k

    gen = torch.Generator(device=device).manual_seed(11)
    compact_logits = torch.randn((packed_t, vocab), dtype=torch.bfloat16, device=device, generator=gen) * 2.0
    token_limits = torch.tensor([4, 4], dtype=torch.int32, device=device)
    # Row 0: lanes 0,1 valid; lane 2 negative OOB (-1); lane 3 upper OOB (packed_t).
    # Row 1: lanes 0,1,2 valid; lane 3 OOB (packed_t + 7).
    sample_indices = torch.tensor(
        [[0, 1, -1, packed_t], [2, 3, 4, packed_t + 7]],
        dtype=torch.int64,
        device=device,
    )
    slots = torch.arange(b, dtype=torch.int32, device=device)
    gens = torch.ones(b, dtype=torch.int64, device=device)
    live = torch.tensor([b], dtype=torch.int32, device=device)
    cands = torch.randint(0, vocab, (b, w), dtype=torch.int64, device=device, generator=gen)

    op = PreparedVocabularyTopKDistributions(
        compact_logits, req, slots, gens, live, cands,
        start=0, runtime=None, session=None, coordinator=None, name="compact_oob",
        max_top_k=top_k, token_limits=token_limits,
        sample_indices=sample_indices.reshape(-1), batch=b, width=w,
        grammar_delivery=False,
    )
    op.prepare()
    op.functional()
    _, _, valid = op.run(
        compact_logits, cands, token_limits=token_limits, sample_indices=sample_indices.reshape(-1)
    )
    expected_valid = torch.tensor(
        [[True, True, False, False], [True, True, True, False]],
        dtype=torch.bool,
        device=device,
    )
    assert torch.equal(valid, expected_valid)

    # Also verify PreparedVocabularyParallelLogprobs prepared with compact_kw accepts
    # compact [T, local_V] logits + sample_indices without contract errors.
    completion = CompletionOutputs.allocate((2, 4, 32), device=device)
    completion.requested[:b] = 1
    for r, emitted in enumerate((2, 3)):
        completion.records[0, r, 0] = 1
        completion.records[0, r, 8] = emitted
        completion.records[0, r, 16:16 + emitted] = torch.arange(emitted, device=device)
    frame = torch.zeros((1,), dtype=torch.int32, device=device)
    logprobs = PreparedVocabularyParallelLogprobs(
        compact_logits, completion, slots, gens, live, frame,
        vocabulary=vocab, offset=0, runtime=None, session=None,
        coordinator=None, name="compact_lp",
        sample_indices=sample_indices.reshape(-1), batch=b, width=w,
    )
    assert logprobs.has_indices is True
    logprobs.prepare()
    logprobs.functional(session=None)
    # Must execute cleanly with sample_indices (previously raised ValueError when compact_kw was omitted).
    logprobs.run(compact_logits, sample_indices=sample_indices.reshape(-1))


def test_muse_glimmer_qk_norm_rope_eligibility_and_offline_compile_cpu():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from hyperflare_recipes.recipes.muse_glimmer.qk_norm_rope import (
        _muse_glimmer_qk_norm_rope_qkv_kernel,
        _muse_glimmer_qk_norm_rope_scatter_kernel,
        _muse_glimmer_qk_norm_rope_window_scatter_kernel,
        can_muse_glimmer_qk_norm_rope,
    )

    class _FakeCudaTensor:
        def __init__(self, shape, *, stride=None, dtype=torch.bfloat16, is_cuda=True):
            self.shape = shape
            self.ndim = len(shape)
            self._stride = stride if stride is not None else (shape[1], 1)
            self.dtype = dtype
            self.is_cuda = is_cuda

        def stride(self, dim):
            return self._stride[dim]

    good = _FakeCudaTensor((16, (16 + 2 + 16) * 128))
    assert can_muse_glimmer_qk_norm_rope(good, num_q_heads=16, num_kv_heads=1, head_dim=128, rotary_dim=128)
    assert can_muse_glimmer_qk_norm_rope(good, num_q_heads=16, num_kv_heads=1, head_dim=128, rotary_dim=0)
    # Reject CPU, non-BF16, partial RoPE, non-power-of-two head_dim, narrow width, and non-unit inner stride.
    assert not can_muse_glimmer_qk_norm_rope(
        torch.empty((16, (16 + 2 + 16) * 128), dtype=torch.bfloat16),
        num_q_heads=16, num_kv_heads=1, head_dim=128, rotary_dim=128,
    )
    assert not can_muse_glimmer_qk_norm_rope(
        _FakeCudaTensor((16, (16 + 2 + 16) * 128), dtype=torch.float32),
        num_q_heads=16, num_kv_heads=1, head_dim=128, rotary_dim=128,
    )
    assert not can_muse_glimmer_qk_norm_rope(good, num_q_heads=16, num_kv_heads=1, head_dim=128, rotary_dim=64)
    assert not can_muse_glimmer_qk_norm_rope(good, num_q_heads=16, num_kv_heads=1, head_dim=96, rotary_dim=96)
    assert not can_muse_glimmer_qk_norm_rope(
        _FakeCudaTensor((16, (16 + 1) * 128)),
        num_q_heads=16, num_kv_heads=1, head_dim=128, rotary_dim=128,
    )
    assert not can_muse_glimmer_qk_norm_rope(
        _FakeCudaTensor((16, (16 + 2 + 16) * 128), stride=(1, 16)),
        num_q_heads=16, num_kv_heads=1, head_dim=128, rotary_dim=128,
    )

    if os.environ.get("TRITON_INTERPRET") == "1":
        return

    target = GPUTarget("cuda", 120, 32)
    qkv_sig = {
        "projected_ptr": "*bf16", "proj_stride": "i32",
        "positions_ptr": "*i64", "inv_freq_ptr": "*fp32",
        "q_out_ptr": "*bf16", "q_out_stride": "i32",
        "k_out_ptr": "*bf16", "k_out_stride": "i32",
        "v_out_ptr": "*bf16", "v_out_stride": "i32",
        "num_tokens": "i32",
    }
    for block_t, warps, apply_rope, qf in ((1, 2, True, 1.0), (16, 4, False, 1.25)):
        compiled = triton.compiler.compile(
            ASTSource(
                fn=_muse_glimmer_qk_norm_rope_qkv_kernel,
                signature=qkv_sig,
                constexprs={
                    "EPS": 1e-6, "QUERY_FACTOR": qf, "NUM_Q_HEADS": 16, "NUM_KV_HEADS": 1,
                    "HEAD_DIM": 128, "APPLY_ROPE": apply_rope, "BLOCK_T": block_t,
                },
            ),
            target=target,
            options={"num_warps": warps, "enable_fp_fusion": False},
        )
        assert len(compiled.asm["ptx"]) > 0

    for apply_rope, kv_fp8, has_scale, block_t, warps in (
        (False, True, True, 1, 2),
        (False, True, True, 4, 4),
        (False, True, True, 16, 4),
        (True, True, True, 16, 4),
        (False, False, False, 1, 2),
    ):
        kv_ty = "*fp8e4nv" if kv_fp8 else "*bf16"
        scatter_sig = {
            "projected_ptr": "*bf16", "proj_stride": "i32",
            "positions_ptr": "*i64", "inv_freq_ptr": "*fp32" if apply_rope else "*bf16",
            "q_out_ptr": "*bf16", "q_out_stride": "i32",
            "k_cache_ptr": kv_ty, "k_cache_s0": "i64", "k_cache_s1": "i64", "k_cache_s2": "i64",
            "v_cache_ptr": kv_ty, "v_cache_s0": "i64", "v_cache_s1": "i64", "v_cache_s2": "i64",
            "k_scale_ptr": "*fp32" if has_scale else "*bf16",
            "v_scale_ptr": "*fp32" if has_scale else "*bf16",
            "token_page_table_ptr": "*i32",
            "table_stride": "i32", "table_cols": "i32",
            "num_pages": "i64", "num_tokens": "i32",
        }
        compiled = triton.compiler.compile(
            ASTSource(
                fn=_muse_glimmer_qk_norm_rope_scatter_kernel,
                signature=scatter_sig,
                constexprs={
                    "EPS": 1e-6, "QUERY_FACTOR": 1.0, "NUM_Q_HEADS": 16, "NUM_KV_HEADS": 1,
                    "HEAD_DIM": 128, "APPLY_ROPE": apply_rope, "PAGE_TOKENS": 128,
                    "KV_IS_FP8": kv_fp8, "HAS_K_SCALE": has_scale, "HAS_V_SCALE": has_scale,
                    "BLOCK_T": block_t,
                },
            ),
            target=target,
            options={"num_warps": warps, "enable_fp_fusion": False},
        )
        assert len(compiled.asm["ptx"]) > 0

    for kv_fp8, has_scale, block_t, warps in (
        (True, True, 1, 2),
        (True, True, 4, 4),
        (True, True, 16, 4),
        (False, False, 1, 2),
    ):
        kv_ty = "*fp8e4nv" if kv_fp8 else "*bf16"
        win_sig = {
            "projected_ptr": "*bf16", "proj_stride": "i32",
            "positions_ptr": "*i64", "inv_freq_ptr": "*fp32",
            "q_out_ptr": "*bf16", "q_out_stride": "i32",
            "backing_ptr": kv_ty, "backing_stride": "i64",
            "k_elem_offset": "i64", "v_elem_offset": "i64", "num_backing_rows": "i64",
            "k_scale_ptr": "*fp32" if has_scale else "*bf16",
            "v_scale_ptr": "*fp32" if has_scale else "*bf16",
            "requests_ptr": "*i64", "state_rows_ptr": "*i64",
            "num_state_rows": "i64", "num_tokens": "i32",
        }
        compiled = triton.compiler.compile(
            ASTSource(
                fn=_muse_glimmer_qk_norm_rope_window_scatter_kernel,
                signature=win_sig,
                constexprs={
                    "EPS": 1e-6, "QUERY_FACTOR": 1.0, "NUM_Q_HEADS": 16, "NUM_KV_HEADS": 1,
                    "HEAD_DIM": 128, "APPLY_ROPE": True, "WINDOW": 2048,
                    "KV_IS_FP8": kv_fp8, "HAS_K_SCALE": has_scale, "HAS_V_SCALE": has_scale,
                    "BLOCK_T": block_t,
                },
            ),
            target=target,
            options={"num_warps": warps, "enable_fp_fusion": False},
        )
        assert len(compiled.asm["ptx"]) > 0


def test_prepared_attention_routes_fused_qk_norm_rope_cpu(monkeypatch):
    from hyperflare_recipes.recipes.muse_glimmer import attention as glimmer_attn
    from hyperflare_recipes.recipes.muse_glimmer import qk_norm_rope as qkn_mod
    from hyperflare_recipes.recipes.muse_glimmer.config import AttentionGeometry

    calls: list[tuple[str, dict]] = []

    def fake_scatter(projected, **kwargs):
        calls.append(("scatter", kwargs))
        return torch.zeros((projected.shape[0], kwargs["num_q_heads"], kwargs["head_dim"]), dtype=projected.dtype)

    def fake_window_scatter(projected, **kwargs):
        calls.append(("window_scatter", kwargs))
        return torch.zeros((projected.shape[0], kwargs["num_q_heads"], kwargs["head_dim"]), dtype=projected.dtype)

    def fake_qkv(projected, **kwargs):
        calls.append(("qkv", kwargs))
        t, hq, hkv, d = projected.shape[0], kwargs["num_q_heads"], kwargs["num_kv_heads"], kwargs["head_dim"]
        return (
            torch.zeros((t, hq, d), dtype=projected.dtype),
            torch.ones((t, hkv, d), dtype=projected.dtype),
            torch.full((t, hkv, d), 2.0, dtype=projected.dtype),
        )

    monkeypatch.setattr(glimmer_attn, "muse_glimmer_qk_norm_rope_kv_scatter", fake_scatter)
    monkeypatch.setattr(glimmer_attn, "muse_glimmer_qk_norm_rope_window_scatter", fake_window_scatter)
    monkeypatch.setattr(glimmer_attn, "muse_glimmer_qk_norm_rope_qkv", fake_qkv)
    monkeypatch.setattr(glimmer_attn, "stage_windows", lambda *args, **kwargs: None)

    t, hq, hkv, d = 4, 2, 1, 16
    projected = torch.randn((t, (2 * hq + 2 * hkv) * d), dtype=torch.bfloat16)
    gate_expected = projected[:, (hq + 2 * hkv) * d :]
    meta = SimpleNamespace(
        positions=torch.arange(t, dtype=torch.int64),
        lengths=torch.tensor([t], dtype=torch.int64),
        starts=torch.tensor([0], dtype=torch.int64),
        requests=torch.zeros((t,), dtype=torch.int64),
        state_rows=torch.tensor([1], dtype=torch.int64),
        token_page_table=torch.zeros((t, 2), dtype=torch.int32),
        page_table=torch.zeros((1, 2), dtype=torch.int32),
        query_start_loc=torch.tensor([0, t], dtype=torch.int32),
    )

    for mode, window, rotary_dim, expected_kind in (
        ("verify", -1, 0, "scatter"),
        ("decode", 2048, d, "window_scatter"),
        ("verify", 2048, d, "qkv"),
    ):
        calls.clear()
        attn = glimmer_attn.PreparedAttention.__new__(glimmer_attn.PreparedAttention)
        torch.nn.Module.__init__(attn)
        attn.geometry = AttentionGeometry(
            heads=hq, kv_heads=hkv, key_dim=d, value_dim=d,
            rotary_dim=rotary_dim, theta=500000.0 if rotary_dim else 0.0, window=window,
        )
        attn.mode = mode
        attn.heads = hq
        attn.kv_heads = hkv
        attn.rms_norm_eps = 1e-6
        attn.query_factor = 1.0
        attn.inverse = torch.ones((d // 2,), dtype=torch.float32) if rotary_dim else torch.empty(0, dtype=torch.float32)
        attn.k_scale = torch.tensor([0.25], dtype=torch.float32)
        attn.v_scale = torch.tensor([0.5], dtype=torch.float32)
        attn.scatter_key_cache = torch.zeros((2, 128, hkv, d), dtype=torch.float8_e4m3fn)
        attn.scatter_value_cache = torch.zeros((2, 128, hkv, d), dtype=torch.float8_e4m3fn)
        attn.scatter_backing = torch.zeros((2, 4096 * d), dtype=torch.float8_e4m3fn)
        attn.scatter_k_offset = 0
        attn.scatter_v_offset = 2048 * d
        attn.key_cache = torch.zeros((2, 2048, hkv, d), dtype=torch.float8_e4m3fn)
        attn.value_cache = torch.zeros((2, 2048, hkv, d), dtype=torch.float8_e4m3fn)
        attn.kv_dtype = torch.float8_e4m3fn
        attn.staged_shape = (1, 128, hkv, d)
        attn.staged_pages = torch.zeros((1, 1), dtype=torch.int32)
        attn.window_row_stride = 16
        attn.window_columns = torch.arange(16, dtype=torch.int32)
        attn._use_fused_qk_norm_rope = True
        attn._active_metadata = meta
        attn._active_records = []
        attn.projection = lambda x: projected
        attn.attention = lambda q, **kw: torch.ones_like(q)

        out = attn._forward_gated(torch.zeros((t, 32), dtype=torch.bfloat16))
        assert len(calls) == 1 and calls[0][0] == expected_kind
        assert torch.allclose(out.float(), torch.sigmoid(gate_expected.float()), atol=1e-2)
        if expected_kind == "qkv":
            assert len(attn._active_records) == 1
        elif expected_kind == "window_scatter":
            assert calls[0][1]["backing"] is attn.scatter_backing
            assert calls[0][1]["k_elem_offset"] == 0
            assert calls[0][1]["v_elem_offset"] == 2048 * d
            assert calls[0][1]["window"] == window
        else:
            assert calls[0][1]["k_cache"] is attn.scatter_key_cache
            assert calls[0][1]["v_cache"] is attn.scatter_value_cache

    # Input validation checks on contiguity, integer dtypes, empty state_rows, and offset bounds.
    class _FakeCuda:
        def __init__(self, t_obj):
            self._t = t_obj
            self.is_cuda = True
            self.device = torch.device("cuda:0")

        def __getattr__(self, item):
            return getattr(self._t, item)

    monkeypatch.setattr(qkn_mod, "can_muse_glimmer_qk_norm_rope", lambda *a, **kw: True)
    proj_c = _FakeCuda(projected)
    pos_ok = _FakeCuda(torch.arange(t, dtype=torch.int64))
    pos_noncontig = _FakeCuda(torch.arange(t * 2, dtype=torch.int64)[::2])
    pos_float = _FakeCuda(torch.arange(t, dtype=torch.float32))
    inv_noncontig = _FakeCuda(torch.ones((d,), dtype=torch.float32)[::2])
    backing_ok = _FakeCuda(torch.zeros((2, 2 * 16 * d), dtype=torch.float8_e4m3fn))
    req_ok = _FakeCuda(torch.zeros((t,), dtype=torch.int64))
    srow_empty = _FakeCuda(torch.empty((0,), dtype=torch.int64))
    srow_ok = _FakeCuda(torch.tensor([0, 1], dtype=torch.int64))

    with pytest.raises(ValueError, match="contiguous 1D int32/int64 positions"):
        qkn_mod.muse_glimmer_qk_norm_rope_qkv(
            proj_c, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, eps=1e-6, positions=pos_noncontig, inv_freq=_FakeCuda(torch.ones((d // 2,), dtype=torch.float32)),
        )
    with pytest.raises(ValueError, match="contiguous 1D int32/int64 positions"):
        qkn_mod.muse_glimmer_qk_norm_rope_qkv(
            proj_c, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, eps=1e-6, positions=pos_float, inv_freq=_FakeCuda(torch.ones((d // 2,), dtype=torch.float32)),
        )
    with pytest.raises(ValueError, match="contiguous FP32"):
        qkn_mod.muse_glimmer_qk_norm_rope_qkv(
            proj_c, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, eps=1e-6, positions=pos_ok, inv_freq=inv_noncontig,
        )
    with pytest.raises(ValueError, match="non-empty state_rows"):
        qkn_mod.muse_glimmer_qk_norm_rope_window_scatter(
            proj_c, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, eps=1e-6,
            positions=pos_ok, inv_freq=None, backing=backing_ok,
            k_elem_offset=0, v_elem_offset=16 * d, requests=req_ok, state_rows=srow_empty, window=16,
        )
    with pytest.raises(ValueError, match="exceed backing row width"):
        qkn_mod.muse_glimmer_qk_norm_rope_window_scatter(
            proj_c, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, eps=1e-6,
            positions=pos_ok, inv_freq=None, backing=backing_ok,
            k_elem_offset=0, v_elem_offset=17 * d, requests=req_ok, state_rows=srow_ok, window=16,
        )
    with pytest.raises(ValueError, match="disjoint"):
        qkn_mod.muse_glimmer_qk_norm_rope_window_scatter(
            proj_c, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, eps=1e-6,
            positions=pos_ok, inv_freq=None, backing=backing_ok,
            k_elem_offset=0, v_elem_offset=8 * d, requests=req_ok, state_rows=srow_ok, window=16,
        )


def _eager_muse_glimmer_qk_norm_rope(projected, *, heads, kv_heads, head_dim, eps, query_factor, positions, inv_freq):
    from hyperflare_recipes.recipes.muse_glimmer.model import norm

    t = projected.shape[0]
    q, k, v, _ = projected.split((heads * head_dim, kv_heads * head_dim, kv_heads * head_dim, heads * head_dim), -1)
    qk_norm = norm("rms", dimension=head_dim, eps=eps, with_scale=False)
    q = qk_norm(q.view(t, heads, head_dim)) * query_factor
    k = qk_norm(k.view(t, kv_heads, head_dim))
    v = v.view(t, kv_heads, head_dim).contiguous()
    if inv_freq is not None and inv_freq.numel() > 0:
        freqs = positions.clamp_min(0).float()[:, None] * inv_freq[None]
        angles = torch.cat((freqs, freqs), -1)
        cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
        def _rot(val):
            left, right = val.chunk(2, -1)
            return val * cos[:, None] + torch.cat((-right, left), -1) * sin[:, None]
        q, k = _rot(q), _rot(k)
    return q.contiguous(), k.contiguous(), v


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
@torch.no_grad()
def test_muse_glimmer_qk_norm_rope_qkv_and_scatter_parity_cuda():
    from hyperflare_recipes.recipes.muse_glimmer.qk_norm_rope import (
        muse_glimmer_qk_norm_rope_kv_scatter,
        muse_glimmer_qk_norm_rope_qkv,
        muse_glimmer_qk_norm_rope_window_scatter,
    )

    device = torch.device("cuda:0")
    heads, kv_heads, head_dim, eps = 16, 1, 128, 1e-6
    inv_freq = (1.0 / (500000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))).contiguous()
    gen = torch.Generator(device=device).manual_seed(42)

    # 1. QKV extraction parity across small decode/verify and large prefill token counts + RoPE/NoPE + query_factor.
    for tokens, apply_rope, qf in ((1, True, 1.0), (16, True, 1.0), (64, True, 1.25), (300, False, 1.0)):
        projected = (torch.randn((tokens, (2 * heads + 2 * kv_heads) * head_dim), dtype=torch.bfloat16, device=device, generator=gen) * 2.5).contiguous()
        positions = torch.randint(-2, 4096, (tokens,), dtype=torch.int64, device=device, generator=gen)
        use_inv = inv_freq if apply_rope else None
        q_ref, k_ref, v_ref = _eager_muse_glimmer_qk_norm_rope(
            projected, heads=heads, kv_heads=kv_heads, head_dim=head_dim,
            eps=eps, query_factor=qf, positions=positions, inv_freq=use_inv,
        )
        q_got, k_got, v_got = muse_glimmer_qk_norm_rope_qkv(
            projected, num_q_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
            eps=eps, query_factor=qf, positions=positions, inv_freq=use_inv,
        )
        torch.testing.assert_close(q_got.float(), q_ref.float(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(k_got.float(), k_ref.float(), rtol=2e-2, atol=2e-2)
        assert torch.equal(v_got, v_ref)

    # 2. Global NoPE (SLOT_MODE=0) and SWA decode RoPE (SLOT_MODE=1) KV scatter parity (FP8 scaled, FP8 unscaled, BF16)
    #    including inactive positions (< 0) and unmapped pages (-1) leaving sentinel cache slots untouched.
    tokens = 16
    projected = (torch.randn((tokens, (2 * heads + 2 * kv_heads) * head_dim), dtype=torch.bfloat16, device=device, generator=gen) * 3.0).contiguous()
    positions = torch.tensor([0, 1, 127, 128, 255, 2047, 2048, 2049, -1, -1, 5, 130, 260, 2100, -1, 7], dtype=torch.int64, device=device)
    token_page_table = torch.tensor(
        [[1, 2, 3, 4]] * 12 + [[1, -1, 3, 4]] * 4,
        dtype=torch.int32,
        device=device,
    )
    k_scale = torch.tensor([0.05], dtype=torch.float32, device=device)
    v_scale = torch.tensor([0.08], dtype=torch.float32, device=device)
    sat_scale = torch.tensor([1e-3], dtype=torch.float32, device=device)

    for kv_dtype, scales in (
        (torch.float8_e4m3fn, (k_scale, v_scale)),
        (torch.float8_e4m3fn, (sat_scale, sat_scale)),
        (torch.float8_e4m3fn, (None, None)),
        (torch.bfloat16, (None, None)),
    ):
        # Global NoPE scatter (window=-1).
        kc = torch.full((6, 128, kv_heads, head_dim), 1.5, dtype=torch.bfloat16, device=device).to(kv_dtype)
        vc = torch.full((6, 128, kv_heads, head_dim), -1.5, dtype=torch.bfloat16, device=device).to(kv_dtype)
        kc_ref, vc_ref = kc.clone(), vc.clone()
        q_ref, k_ref, v_ref = _eager_muse_glimmer_qk_norm_rope(
            projected, heads=heads, kv_heads=kv_heads, head_dim=head_dim,
            eps=eps, query_factor=1.0, positions=positions, inv_freq=None,
        )
        q_got = muse_glimmer_qk_norm_rope_kv_scatter(
            projected, num_q_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
            eps=eps, query_factor=1.0, positions=positions, inv_freq=None,
            k_cache=kc, v_cache=vc, k_scale=scales[0], v_scale=scales[1],
            token_page_table=token_page_table,
        )
        torch.testing.assert_close(q_got.float(), q_ref.float(), rtol=2e-2, atol=2e-2)
        for i in range(tokens):
            p = int(positions[i].item())
            if p < 0:
                continue
            col = min(p // 128, token_page_table.shape[1] - 1)
            page = int(token_page_table[i, col].item())
            if page < 0:
                continue
            off = p % 128
            kv_k = k_ref[i].float()
            kv_v = v_ref[i].float()
            if kv_dtype == torch.float8_e4m3fn:
                if scales[0] is not None:
                    kv_k = kv_k / scales[0].float()
                    kv_v = kv_v / scales[1].float()
                kc_ref[page, off] = kv_k.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                vc_ref[page, off] = kv_v.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            else:
                kc_ref[page, off] = k_ref[i]
                vc_ref[page, off] = v_ref[i]
        torch.testing.assert_close(kc.float(), kc_ref.float(), rtol=2e-2, atol=2e-2)
        if kv_dtype == torch.float8_e4m3fn:
            assert torch.equal(vc.view(torch.uint8), vc_ref.view(torch.uint8))
        else:
            assert torch.equal(vc, vc_ref)

        # Single-backing SWA decode RoPE scatter (window=2048, including negative and OOB request guards).
        win_elems = 2048 * kv_heads * head_dim
        backing = torch.full((3, 2 * win_elems), 1.25, dtype=torch.bfloat16, device=device).to(kv_dtype)
        backing_ref = backing.clone()
        swa_pos = torch.tensor([0, 1, 2047, 2048, 5, 6, -1, -1, 10, 11, 2050, 2051, 20, 21, 30, 31], dtype=torch.int64, device=device)
        swa_req = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, -1, 99, 0, 1], dtype=torch.int64, device=device)
        swa_srows = torch.tensor([1, 2], dtype=torch.int64, device=device)
        q_ref_w, k_ref_w, v_ref_w = _eager_muse_glimmer_qk_norm_rope(
            projected, heads=heads, kv_heads=kv_heads, head_dim=head_dim,
            eps=eps, query_factor=1.0, positions=swa_pos, inv_freq=inv_freq,
        )
        q_got_w = muse_glimmer_qk_norm_rope_window_scatter(
            projected, num_q_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
            eps=eps, query_factor=1.0, positions=swa_pos, inv_freq=inv_freq,
            backing=backing, k_elem_offset=0, v_elem_offset=win_elems,
            k_scale=scales[0], v_scale=scales[1],
            requests=swa_req, state_rows=swa_srows, window=2048,
        )
        torch.testing.assert_close(q_got_w.float(), q_ref_w.float(), rtol=2e-2, atol=2e-2)
        for i in range(tokens):
            p = int(swa_pos[i].item())
            r = int(swa_req[i].item())
            if p < 0 or r < 0 or r >= swa_srows.numel():
                continue
            srow = int(swa_srows[r].item())
            off = (p % 2048) * kv_heads * head_dim
            kv_k = k_ref_w[i].float().reshape(-1)
            kv_v = v_ref_w[i].float().reshape(-1)
            if kv_dtype == torch.float8_e4m3fn:
                if scales[0] is not None:
                    kv_k = kv_k / scales[0].float()
                    kv_v = kv_v / scales[1].float()
                backing_ref[srow, off : off + kv_heads * head_dim] = kv_k.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                backing_ref[srow, win_elems + off : win_elems + off + kv_heads * head_dim] = kv_v.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            else:
                backing_ref[srow, off : off + kv_heads * head_dim] = k_ref_w[i].reshape(-1)
                backing_ref[srow, win_elems + off : win_elems + off + kv_heads * head_dim] = v_ref_w[i].reshape(-1)
        # Row 0 must remain completely untouched (proving negative/OOB requests do not clobber row 0).
        if kv_dtype == torch.float8_e4m3fn:
            assert torch.equal(backing[0].view(torch.uint8), backing_ref[0].view(torch.uint8))
            assert torch.equal(backing[:, win_elems:].view(torch.uint8), backing_ref[:, win_elems:].view(torch.uint8))
        else:
            assert torch.equal(backing[0], backing_ref[0])
            assert torch.equal(backing[:, win_elems:], backing_ref[:, win_elems:])
        torch.testing.assert_close(backing[:, :win_elems].float(), backing_ref[:, :win_elems].float(), rtol=2e-2, atol=2e-2)

    # 3. Verify torch.compile(fullgraph=True) + torch.cuda.CUDAGraph() capture & replay for both kernels.
    @torch.compile(fullgraph=True)
    def compiled_both(proj, pos, tpt, kc_in, vc_in, ks, vs):
        q1, k1, v1 = muse_glimmer_qk_norm_rope_qkv(
            proj, num_q_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
            eps=eps, query_factor=1.0, positions=pos, inv_freq=inv_freq,
        )
        q2 = muse_glimmer_qk_norm_rope_kv_scatter(
            proj, num_q_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
            eps=eps, query_factor=1.0, positions=pos, inv_freq=None,
            k_cache=kc_in, v_cache=vc_in, k_scale=ks, v_scale=vs,
            token_page_table=tpt,
        )
        return q1, k1, v1, q2

    kc_g = torch.empty((6, 128, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device)
    vc_g = torch.empty((6, 128, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device)
    kc_g.view(torch.uint8).fill_(0x7F)
    vc_g.view(torch.uint8).fill_(0x7F)
    q1_e, k1_e, v1_e, q2_e = compiled_both(projected, positions, token_page_table, kc_g, vc_g, k_scale, v_scale)
    kc_e = kc_g.clone()
    vc_e = vc_g.clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q1_g, k1_g, v1_g, q2_g = compiled_both(projected, positions, token_page_table, kc_g, vc_g, k_scale, v_scale)
    q1_g.fill_(float("nan"))
    k1_g.fill_(float("nan"))
    v1_g.fill_(float("nan"))
    q2_g.fill_(float("nan"))
    kc_g.view(torch.uint8).fill_(0x7F)
    vc_g.view(torch.uint8).fill_(0x7F)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(q1_g, q1_e)
    assert torch.equal(k1_g, k1_e)
    assert torch.equal(v1_g, v1_e)
    assert torch.equal(q2_g, q2_e)
    assert torch.equal(kc_g.view(torch.uint8), kc_e.view(torch.uint8))
    assert torch.equal(vc_g.view(torch.uint8), vc_e.view(torch.uint8))
    active_mask = torch.zeros((6, 128), dtype=torch.bool, device=device)
    for i in range(tokens):
        p = int(positions[i].item())
        if p < 0:
            continue
        col = min(p // 128, token_page_table.shape[1] - 1)
        page = int(token_page_table[i, col].item())
        if page >= 0:
            active_mask[page, p % 128] = True
    assert bool((kc_g.view(torch.uint8)[~active_mask] == 0x7F).all())
    assert bool((vc_g.view(torch.uint8)[~active_mask] == 0x7F).all())
    assert torch.isfinite(kc_g[active_mask].float()).all()
    assert torch.isfinite(vc_g[active_mask].float()).all()


class _SwaWindowScatterAotForward(torch.nn.Module):
    def __init__(
        self,
        *,
        projected: torch.Tensor,
        inv_freq: torch.Tensor,
        positions: torch.Tensor,
        requests: torch.Tensor,
        state_rows: torch.Tensor,
        backing: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        k_scale: torch.Tensor | None,
        v_scale: torch.Tensor | None,
        q_buf: torch.Tensor,
        probe_k: torch.Tensor,
        probe_v: torch.Tensor,
        heads: int,
        kv_heads: int,
        head_dim: int,
        eps: float,
        window: int,
        k_off: int,
        v_off: int,
        row_stride: int,
    ):
        super().__init__()
        self.projected = projected
        self.inv_freq = inv_freq
        self.positions = positions
        self.requests = requests
        self.state_rows = state_rows
        self.backing = backing
        self.k_pages = k_pages
        self.v_pages = v_pages
        self.k_scale = k_scale
        self.v_scale = v_scale
        self.q_buf = q_buf
        self.probe_k = probe_k
        self.probe_v = probe_v
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.eps = eps
        self.window = window
        self.k_off = k_off
        self.v_off = v_off
        self.row_stride = row_stride

    def forward(self):
        from hyperflare_recipes.recipes.muse_glimmer.qk_norm_rope import (
            muse_glimmer_qk_norm_rope_window_scatter,
        )

        q_out = muse_glimmer_qk_norm_rope_window_scatter(
            self.projected,
            num_q_heads=self.heads,
            num_kv_heads=self.kv_heads,
            head_dim=self.head_dim,
            eps=self.eps,
            query_factor=1.0,
            positions=self.positions,
            inv_freq=self.inv_freq,
            backing=self.backing,
            k_elem_offset=self.k_off,
            v_elem_offset=self.v_off,
            k_scale=self.k_scale,
            v_scale=self.v_scale,
            requests=self.requests,
            state_rows=self.state_rows,
            window=self.window,
        )
        self.q_buf.copy_(q_out)
        self.probe_k[0].copy_(self.k_pages[1 * self.row_stride + 0, 0])
        self.probe_k[1].copy_(self.k_pages[3 * self.row_stride + 1, 1])
        self.probe_v[0].copy_(self.v_pages[1 * self.row_stride + 0, 0])
        self.probe_v[1].copy_(self.v_pages[3 * self.row_stride + 1, 1])


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "bf16"])
@torch.no_grad()
def test_muse_glimmer_swa_decode_continuation_pool_compiled_and_aot_cuda(tmp_path, kv_cache_dtype: str):
    """Real ContinuationPool SWA decode scatters into reserved_backing with zero backing clones under compile_forward and aot_forward."""
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.compilation import compile_forward
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_recipes.recipes.muse_glimmer.pool import ContinuationPool
    from hyperflare_recipes.recipes.muse_glimmer.qk_norm_rope import muse_glimmer_qk_norm_rope_window_scatter
    from tests.components._triton_test_support import assert_cuda_graph_zero_alloc_replay

    device = torch.device("cuda:0")
    heads, kv_heads, head_dim, window, eps = 16, 1, 128, 2048, 1e-6
    cfg = ModelConfig(
        text={
            "hidden_size": 2048,
            "intermediate_size": 4096,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "num_hidden_layers": 3,
            "vocab_size": 256,
            "sliding_window": window,
            "layer_types": ["sliding_attention", "sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 500000.0, 0.0],
        },
        quantization={},
    )
    shard = TensorParallelShard(0, 1)
    pool = ContinuationPool.allocate(
        cfg,
        shard,
        slots=4,
        pages=4,
        device=device,
        kv_dtype=kv_cache_dtype,
        dflash=False,
    )
    assert pool.reserved_backing.shape[0] == 4
    layer = 1
    backing = pool.reserved_backing.view(pool.kv_dtype)
    k_region = pool.layout.region(f"layer{layer}.key")
    v_region = pool.layout.region(f"layer{layer}.value")
    k_off = k_region.offset // pool.kv_dtype.itemsize
    v_off = v_region.offset // pool.kv_dtype.itemsize
    k_pages = pool.window_pages(layer, "key")
    v_pages = pool.window_pages(layer, "value")
    row_stride = pool.window_page_stride(layer)

    tokens = 6
    gen = torch.Generator(device=device).manual_seed(77)
    projected = (torch.randn((tokens, (2 * heads + 2 * kv_heads) * head_dim), dtype=torch.bfloat16, device=device, generator=gen) * 2.5).contiguous()
    inv_freq = (1.0 / (500000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))).contiguous()
    positions = torch.tensor([0, 129, 2047, 2048, -1, 17], dtype=torch.int64, device=device)
    requests = torch.tensor([0, 1, 0, 1, 0, -1], dtype=torch.int64, device=device)
    state_rows = torch.tensor([1, 3], dtype=torch.int64, device=device)
    k_scale = torch.tensor([0.05], dtype=torch.float32, device=device) if kv_cache_dtype == "fp8" else None
    v_scale = torch.tensor([0.08], dtype=torch.float32, device=device) if kv_cache_dtype == "fp8" else None

    # Eager reference.
    pool.reserved_backing.fill_(0xA5)
    q_ref = muse_glimmer_qk_norm_rope_window_scatter(
        projected, num_q_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
        eps=eps, query_factor=1.0, positions=positions, inv_freq=inv_freq,
        backing=backing, k_elem_offset=k_off, v_elem_offset=v_off,
        k_scale=k_scale, v_scale=v_scale, requests=requests, state_rows=state_rows, window=window,
    )
    ref_backing = pool.reserved_backing.clone()

    # Compiled fullgraph + compile_forward reading back via read-only pool.window_pages must not clone backing.
    probe_k = torch.empty((2, kv_heads, head_dim), dtype=pool.kv_dtype, device=device)
    probe_v = torch.empty((2, kv_heads, head_dim), dtype=pool.kv_dtype, device=device)
    q_buf = torch.empty_like(q_ref)

    def step():
        q_out = muse_glimmer_qk_norm_rope_window_scatter(
            projected, num_q_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
            eps=eps, query_factor=1.0, positions=positions, inv_freq=inv_freq,
            backing=backing, k_elem_offset=k_off, v_elem_offset=v_off,
            k_scale=k_scale, v_scale=v_scale, requests=requests, state_rows=state_rows, window=window,
        )
        q_buf.copy_(q_out)
        # Read scattered slots back through the read-only window_pages views (as PreparedPagedAttention does).
        probe_k[0].copy_(k_pages[1 * row_stride + 0, 0])
        probe_k[1].copy_(k_pages[3 * row_stride + 1, 1])
        probe_v[0].copy_(v_pages[1 * row_stride + 0, 0])
        probe_v[1].copy_(v_pages[3 * row_stride + 1, 1])

    compiled = compile_forward(step)
    pool.reserved_backing.fill_(0xA5)
    q_buf.fill_(float("nan"))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    base_mem = torch.cuda.memory_allocated(device)
    compiled()
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated(device) - base_mem
    assert peak_delta < pool.reserved_backing.nbytes // 2, (
        f"unexpected backing clone during SWA decode scatter: peak_delta={peak_delta}, backing={pool.reserved_backing.nbytes}"
    )
    assert torch.equal(q_buf, q_ref)
    assert torch.equal(pool.reserved_backing, ref_backing)

    # Confirm all bytes outside layer 1 K/V regions on active rows [1, 3] retained 0xA5 sentinels.
    layer1_mask = torch.zeros_like(pool.reserved_backing, dtype=torch.bool)
    for row_idx in (1, 3):
        layer1_mask[row_idx, k_region.offset : k_region.offset + k_region.nbytes] = True
        layer1_mask[row_idx, v_region.offset : v_region.offset + v_region.nbytes] = True
    assert bool((pool.reserved_backing[~layer1_mask] == 0xA5).all())
    # Confirm read-only window_pages views observed the scattered values (not stale 0xA5).
    slot_bytes = kv_heads * head_dim * pool.kv_dtype.itemsize
    assert torch.equal(
        probe_k[0].contiguous().view(torch.uint8).reshape(-1),
        ref_backing[1, k_region.offset : k_region.offset + slot_bytes].reshape(-1),
    )
    assert torch.equal(
        probe_v[0].contiguous().view(torch.uint8).reshape(-1),
        ref_backing[1, v_region.offset : v_region.offset + slot_bytes].reshape(-1),
    )

    assert_cuda_graph_zero_alloc_replay(
        compiled,
        outputs=(pool.reserved_backing, q_buf, probe_k, probe_v),
        reset=lambda: (pool.reserved_backing.fill_(0xA5), q_buf.fill_(float("nan"))),
        check_determinism=True,
    )

    # Real ignition aot_forward save/load/rebind onto a second ContinuationPool with zero backing clones.
    aot_mod = _SwaWindowScatterAotForward(
        projected=projected, inv_freq=inv_freq, positions=positions, requests=requests, state_rows=state_rows,
        backing=backing, k_pages=k_pages, v_pages=v_pages, k_scale=k_scale, v_scale=v_scale,
        q_buf=q_buf, probe_k=probe_k, probe_v=probe_v,
        heads=heads, kv_heads=kv_heads, head_dim=head_dim, eps=eps, window=window,
        k_off=k_off, v_off=v_off, row_stride=row_stride,
    )
    artifact = aot_forward(aot_mod, options={"compile_threads": 1})
    saved = tmp_path / f"swa_window_scatter_{kv_cache_dtype}.bin"
    artifact.save_compiled_function(str(saved))
    with saved.open("rb") as source:
        restored = torch.compiler.load_compiled_function(source)

    pool2 = ContinuationPool.allocate(cfg, shard, slots=4, pages=4, device=device, kv_dtype=kv_cache_dtype, dflash=False)
    q_buf2 = torch.empty_like(q_ref)
    probe_k2 = torch.empty_like(probe_k)
    probe_v2 = torch.empty_like(probe_v)
    rebound_mod = _SwaWindowScatterAotForward(
        projected=projected, inv_freq=inv_freq, positions=positions, requests=requests, state_rows=state_rows,
        backing=pool2.reserved_backing.view(pool2.kv_dtype),
        k_pages=pool2.window_pages(layer, "key"), v_pages=pool2.window_pages(layer, "value"),
        k_scale=k_scale, v_scale=v_scale, q_buf=q_buf2, probe_k=probe_k2, probe_v=probe_v2,
        heads=heads, kv_heads=kv_heads, head_dim=head_dim, eps=eps, window=window,
        k_off=k_off, v_off=v_off, row_stride=row_stride,
    )
    assert restored.guard_check(rebound_mod)
    pool2.reserved_backing.fill_(0xA5)
    q_buf2.fill_(float("nan"))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    base_mem2 = torch.cuda.memory_allocated(device)
    restored(rebound_mod)
    torch.cuda.synchronize()
    peak_delta2 = torch.cuda.max_memory_allocated(device) - base_mem2
    assert peak_delta2 < pool2.reserved_backing.nbytes // 2, (
        f"unexpected backing clone during aot_forward SWA scatter: peak_delta={peak_delta2}, backing={pool2.reserved_backing.nbytes}"
    )
    assert torch.equal(q_buf2, q_ref)
    assert torch.equal(pool2.reserved_backing, ref_backing)
    assert torch.equal(probe_k2, probe_k)
    assert torch.equal(probe_v2, probe_v)

def _bf16_draft_config_dict() -> dict:
    return {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": 6656,
        "intermediate_size": 19968,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "vocab_size": 202048,
        "max_position_embeddings": 1048576,
        "hidden_act": "silu",
        "attention_bias": False,
        "tie_word_embeddings": False,
        "is_causal": False,
        "num_target_layers": 52,
        "dtype": "bfloat16",
        "sliding_window": 2048,
        "use_sliding_window": True,
        "layer_types": ["sliding_attention"] * 5,
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 201818,
            "target_layer_ids": [1, 13, 25, 37, 49],
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
        },
    }


def test_bf16_draft_config_and_metadata_validation_cpu():
    from hyperflare_recipes.recipes.muse_glimmer.draft_config import DraftConfig
    from hyperflare_recipes.recipes.muse_glimmer.draft_weights import _draft_linear_shapes, validate_metadata

    target = SimpleNamespace(hidden=6656, vocabulary=202048, layers=52)
    bf16_raw = _bf16_draft_config_dict()
    bf16_cfg = DraftConfig.from_dict(bf16_raw, target)
    assert bf16_cfg.is_nvfp4 is False

    nvfp4_raw = dict(bf16_raw, quantization_config={"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4", "group_size": 16})
    nvfp4_cfg = DraftConfig.from_dict(nvfp4_raw, target)
    assert nvfp4_cfg.is_nvfp4 is True

    bad_raw = dict(bf16_raw, quantization_config={"quant_method": "modelopt", "quant_algo": "MXFP8", "group_size": 32})
    with pytest.raises(ValueError, match="unquantized BF16 or ModelOpt W4A16_NVFP4"):
        DraftConfig.from_dict(bad_raw, target)

    # Build exact 81-tensor BF16 assistant manifest and verify validate_metadata accepts it.
    tensors = {
        "hidden_norm.weight": SimpleNamespace(shape=(6656,), dtype="BF16"),
        "norm.weight": SimpleNamespace(shape=(6656,), dtype="BF16"),
        "candidate_selector.hidden_projection.weight": SimpleNamespace(shape=(256, 6656), dtype="BF16"),
        "candidate_selector.predecessor_codebook": SimpleNamespace(shape=(202048, 256), dtype="BF16"),
        "candidate_selector.successor_codebook": SimpleNamespace(shape=(202048, 256), dtype="BF16"),
    }
    for prefix, shape in _draft_linear_shapes(bf16_cfg).items():
        tensors[f"{prefix}.weight"] = SimpleNamespace(shape=shape, dtype="BF16")
    for layer in range(5):
        p = f"layers.{layer}."
        for name, shape in (
            ("self_attn.q_norm.weight", (128,)),
            ("self_attn.k_norm.weight", (128,)),
            ("input_layernorm.weight", (6656,)),
            ("post_attention_layernorm.weight", (6656,)),
        ):
            tensors[p + name] = SimpleNamespace(shape=shape, dtype="BF16")
        for conv_name in ("attention_conv", "mlp_conv"):
            tensors[p + conv_name + ".base_kernel"] = SimpleNamespace(shape=(2, 2, 6656), dtype="BF16")
            tensors[p + conv_name + ".kernel_projection.weight"] = SimpleNamespace(shape=(1664, 6656), dtype="BF16")
    assert len(tensors) == 81
    validate_metadata(SimpleNamespace(tensors=tensors), bf16_cfg)

    # Mismatched dtype or missing tensor must fail closed.
    bad_dtype = dict(tensors, **{"fc.weight": SimpleNamespace(shape=(6656, 33280), dtype="U8")})
    with pytest.raises(ValueError, match="DFlash-2 BF16 requires BF16"):
        validate_metadata(SimpleNamespace(tensors=bad_dtype), bf16_cfg)
    missing_one = {k: v for k, v in tensors.items() if k != "fc.weight"}
    with pytest.raises(ValueError, match="tensor names disagree"):
        validate_metadata(SimpleNamespace(tensors=missing_one), bf16_cfg)


def test_grouped_conv_a16_activation_and_replicated_dflash_wiring_cpu(monkeypatch):
    from b12x.gemm.blockscaled import MXFP8LinearWeight, NVFP4LinearWeight
    from hyperflare_recipes.components import dflash2 as dflash2_mod
    from hyperflare_recipes.components import grouped_convolution as gc_mod
    from hyperflare_recipes.components.linear import projection_activation_mode
    from hyperflare_recipes.components.weights import GroupedLinearWeights
    from hyperflare_recipes.recipes.muse_glimmer.draft_config import DraftConfig

    seen_proj: list[dict] = []

    def fake_prepare_projection(source, weight, output, **kwargs):
        seen_proj.append(dict(weight=weight, **kwargs))
        return SimpleNamespace(functional=lambda **kw: None)

    monkeypatch.setattr(gc_mod, "prepare_projection", fake_prepare_projection)

    source = torch.zeros((16, 128), dtype=torch.bfloat16)
    base = torch.zeros((2, 2, 128), dtype=torch.bfloat16)
    uncal_nvfp4 = NVFP4LinearWeight.__new__(NVFP4LinearWeight)
    object.__setattr__(uncal_nvfp4, "activation_global_scale", None)
    cal_nvfp4 = NVFP4LinearWeight.__new__(NVFP4LinearWeight)
    object.__setattr__(cal_nvfp4, "activation_global_scale", torch.ones(1))
    mxfp8_w = MXFP8LinearWeight.__new__(MXFP8LinearWeight)
    grouped_uncal = GroupedLinearWeights((cal_nvfp4, uncal_nvfp4), (16, 16))
    grouped_cal = GroupedLinearWeights((cal_nvfp4, mxfp8_w), (16, 16))

    assert projection_activation_mode(uncal_nvfp4) == "a16"
    assert projection_activation_mode(cal_nvfp4) == "auto"
    assert projection_activation_mode(mxfp8_w) == "auto"
    assert projection_activation_mode(grouped_uncal) == "a16"
    assert projection_activation_mode(grouped_cal) == "auto"
    assert projection_activation_mode(torch.empty((4, 4), dtype=torch.bfloat16)) == "auto"

    for w, expected_mode in ((uncal_nvfp4, "a16"), (cal_nvfp4, "auto"), (mxfp8_w, "auto")):
        seen_proj.clear()
        gc_mod.PreparedGroupedConvolution(
            source,
            {"base": base, "projection": w},
            block_size=16,
            group_size=16,
            session=None,
            name="conv_test",
            buffers={},
            workspace="ws-sentinel",
        )
        assert len(seen_proj) == 1
        assert seen_proj[0]["activation_mode"] == expected_mode
        assert seen_proj[0]["workspace"] == "ws-sentinel"

    # Verify SpeculativePreparation drives convolution_runtime explicitly from replicated_convolutions.
    seen_conv_rt: list[object] = []

    def fake_dflash_init(self, *args, **kwargs):
        seen_conv_rt.append(kwargs.get("convolution_runtime"))

    monkeypatch.setattr(glimmer_dflash.DFlash2Preparation, "__init__", fake_dflash_init)
    target = SimpleNamespace(hidden=6656, vocabulary=202048, layers=52)
    draft_cfg = DraftConfig.from_dict(_bf16_draft_config_dict(), target)
    sentinel_rt = object()
    w = SimpleNamespace(
        embedding=None,
        head=torch.empty((4, 4), dtype=torch.bfloat16),
        draft=SimpleNamespace(layers=()),
        config=SimpleNamespace(vocabulary=202048, draft=draft_cfg),
    )
    for replicated, expected_rt in ((False, sentinel_rt), (True, None)):
        seen_conv_rt.clear()
        glimmer_dflash.SpeculativePreparation(
            w,
            None,
            None,
            None,
            None,
            embedding_runtime=sentinel_rt,
            replicated_convolutions=replicated,
        )
        assert seen_conv_rt == [expected_rt]

    # Verify PreparedDraft forwards workspace into PreparedGroupedConvolution.
    conv_workspaces: list[object] = []

    class _FakeConv:
        def __init__(self, *args, **kwargs):
            conv_workspaces.append(kwargs.get("workspace"))

        def functional(self, **kwargs):
            return self

    class _FakeOp:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(dflash2_mod, "PreparedGroupedConvolution", _FakeConv)
    monkeypatch.setattr(dflash2_mod, "PreparedShardedEmbedding", _FakeOp)
    monkeypatch.setattr(dflash2_mod, "PreparedMLP", _FakeOp)
    monkeypatch.setattr(dflash2_mod, "PreparedAllReduce", _FakeOp)
    monkeypatch.setattr(dflash2_mod, "PreparedVocabularyProjection", _FakeOp)
    monkeypatch.setattr(dflash2_mod, "PreparedChunkedAllGather", _FakeOp)
    monkeypatch.setattr(dflash2_mod, "PreparedCandidateSelector", _FakeOp)
    monkeypatch.setattr(dflash2_mod, "_norm", lambda weight, eps: weight)
    monkeypatch.setattr(dflash2_mod, "conv_geometry", lambda cfg: (2, 16))
    monkeypatch.setattr(dflash2_mod, "_inverse", lambda attn, device: torch.zeros((4,), dtype=torch.float32))
    ws_sentinel = object()
    fake_layer = SimpleNamespace(
        attention_conv={"base": base, "projection": uncal_nvfp4},
        mlp_conv={"base": base, "projection": uncal_nvfp4},
        input_norm=torch.ones(128, dtype=torch.bfloat16),
        post_attention_norm=torch.ones(128, dtype=torch.bfloat16),
        mlp=SimpleNamespace(gate_up=uncal_nvfp4, down=uncal_nvfp4),
    )
    fake_weights = SimpleNamespace(
        config=SimpleNamespace(
            draft=SimpleNamespace(
                attention=SimpleNamespace(),
                text={"rms_norm_eps": 1e-5, "dflash_config": {"selector_top_k": 16}},
            )
        ),
        shard=TensorParallelShard(0, 1),
        draft=SimpleNamespace(
            layers=(fake_layer,),
            norm=torch.ones(128, dtype=torch.bfloat16),
            selector={
                "projection": torch.zeros((16, 128), dtype=torch.bfloat16),
                "predecessor": torch.zeros((32, 16), dtype=torch.bfloat16),
                "successor": torch.zeros((32, 16), dtype=torch.bfloat16),
            },
        ),
    )
    fake_templates = SimpleNamespace(
        local_embedding=torch.zeros((16, 128), dtype=torch.bfloat16),
        embedding=torch.zeros((16, 128), dtype=torch.bfloat16),
        normalized=torch.zeros((16, 128), dtype=torch.bfloat16),
        hidden=torch.zeros((16, 128), dtype=torch.bfloat16),
        convolution={"before": torch.zeros((16, 128), dtype=torch.bfloat16)},
        mlp=SimpleNamespace(
            gate_up=torch.zeros((16, 256), dtype=torch.bfloat16),
            intermediate=torch.zeros((16, 128), dtype=torch.bfloat16),
            output=torch.zeros((16, 128), dtype=torch.bfloat16),
        ),
        output=torch.zeros((16, 128), dtype=torch.bfloat16),
        local_logits=torch.zeros((16, 32), dtype=torch.bfloat16),
        gathered_logits=torch.zeros((16, 32), dtype=torch.bfloat16),
        logits=torch.zeros((16, 32), dtype=torch.float32),
        shortlist=torch.zeros((16, 16), dtype=torch.int32),
    )
    fake_scratch = SimpleNamespace(
        tokens=16,
        block_size=16,
        vocabulary_size=32,
        local_vocabulary_size=32,
        hidden_size=128,
    )
    fake_metadata = SimpleNamespace(
        starts=torch.zeros((1,), dtype=torch.int32),
        token_ids=torch.zeros((16,), dtype=torch.int32),
        live_counts=torch.zeros((2,), dtype=torch.int32),
    )
    dflash2_mod.PreparedDraft(
        fake_weights,
        fake_scratch,
        fake_metadata,
        None,
        runtime=None,
        vocabulary_runtime=None,
        embedding_runtime=None,
        coordinator=None,
        session=None,
        name="draft_ws",
        workspace=ws_sentinel,
        embedding=torch.zeros((32, 128), dtype=torch.bfloat16),
        head=torch.zeros((32, 128), dtype=torch.bfloat16),
        output_multiplier=1.0,
        final_logit_softcapping=None,
        templates=fake_templates,
        attention_factory=lambda *a, **kw: _FakeOp(),
    )
    assert conv_workspaces == [ws_sentinel, ws_sentinel]


@pytest.mark.parametrize("is_nvfp4", [False, True])
@pytest.mark.parametrize("draft_body_quantization", [None, "nvfp4"])
def test_load_draft_checkpoint_precision_and_opt_in_nvfp4_cpu(
    monkeypatch,
    is_nvfp4: bool,
    draft_body_quantization: str | None,
):
    from hyperflare_recipes.components.weights import GroupedLinearWeights
    from hyperflare_recipes.recipes.muse_glimmer import draft_weights as dw

    # Use a compact 1-layer geometry that preserves exact Muse-Glimmer alignment invariants (TP2).
    compact_text = {
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 128,
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 1,
            "target_layer_ids": [0, 1],
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 16,
            "selector_top_k": 16,
        },
    }
    cfg = SimpleNamespace(
        text=compact_text,
        layers=1,
        target_layers=(0, 1),
        is_nvfp4=is_nvfp4,
        validate_shard=lambda shard: None,
    )

    quantized_shapes: list[tuple[int, int]] = []

    def fake_nvfp4(weight_bf16, *, rows_per_chunk=1024):
        assert weight_bf16.dtype == torch.bfloat16 and weight_bf16.is_contiguous()
        quantized_shapes.append(tuple(weight_bf16.shape))
        return SimpleNamespace(
            kind="nvfp4",
            out_features=weight_bf16.shape[0],
            in_features=weight_bf16.shape[1],
            activation_global_scale=None,
        )

    temp_calls: list[tuple[str, bool]] = []

    class _FakeLoader:
        def __init__(self, manifest, device, *, progress=None, progress_label=None):
            self.quantization = {}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_linear(self, prefix, *, rows=None, columns=None):
            shape_map = {
                "fc": (256, 512),
                "layers.0.self_attn.o_proj": (256, 256),
                "layers.0.mlp.down_proj": (256, 256),
            }
            out_f, in_f = shape_map[prefix]
            if rows is not None:
                out_f = rows[1] - rows[0]
            if columns is not None:
                in_f = columns[1] - columns[0]
            return SimpleNamespace(kind="ckpt_nvfp4", out_features=out_f, in_features=in_f)

        def load_linear_group(self, prefixes, *, row_ranges):
            out_f = sum(hi - lo for lo, hi in row_ranges)
            return SimpleNamespace(kind="ckpt_nvfp4_group", out_features=out_f, in_features=256)

        def load_tensor(self, name, *, dtype=None, extent=None, temporary=False):
            temp_calls.append((name, temporary))
            shape_map = {
                "fc.weight": (256, 512),
                "layers.0.self_attn.q_proj.weight": (256, 256),
                "layers.0.self_attn.k_proj.weight": (128, 256),
                "layers.0.self_attn.v_proj.weight": (128, 256),
                "layers.0.self_attn.o_proj.weight": (256, 256),
                "layers.0.mlp.gate_proj.weight": (256, 256),
                "layers.0.mlp.up_proj.weight": (256, 256),
                "layers.0.mlp.down_proj.weight": (256, 256),
                "layers.0.attention_conv.base_kernel": (2, 2, 256),
                "layers.0.attention_conv.kernel_projection.weight": (64, 256),
                "layers.0.mlp_conv.base_kernel": (2, 2, 256),
                "layers.0.mlp_conv.kernel_projection.weight": (64, 256),
            }
            full = torch.zeros(shape_map[name], dtype=torch.bfloat16)
            return full[extent] if extent is not None else full

        def load_tensors(self, names, *, extents=None, temporary=False):
            return tuple(torch.zeros((16,), dtype=torch.bfloat16) for _ in names)

    monkeypatch.setattr(dw, "inspect_indexed_checkpoint", lambda snap: SimpleNamespace(tensors={}))
    monkeypatch.setattr(dw, "validate_metadata", lambda manifest, config: None)
    monkeypatch.setattr(dw, "DirectWeightLoader", _FakeLoader)
    monkeypatch.setattr(dw, "nvfp4_draft_projection", fake_nvfp4)
    monkeypatch.setattr(dw, "persistent_cat", lambda parts: torch.cat(list(parts), dim=0))

    loaded = dw.load_draft(
        "dummy",
        cfg,
        "cpu",
        TensorParallelShard(1, 2),
        draft_body_quantization=draft_body_quantization,
    )
    if draft_body_quantization is None:
        # Checkpoint precision preserved: conv projections stay TP2-sharded BF16 (32 rows), zero online NVFP4.
        assert isinstance(loaded.layers[0].attention_conv["projection"], torch.Tensor)
        assert loaded.layers[0].attention_conv["projection"].shape == (32, 256)
        assert isinstance(loaded.layers[0].mlp_conv["projection"], torch.Tensor)
        assert loaded.layers[0].mlp_conv["projection"].shape == (32, 256)
        assert quantized_shapes == []
        if is_nvfp4:
            assert loaded.projection.kind == "ckpt_nvfp4"
            assert isinstance(loaded.context_kv, GroupedLinearWeights)
        else:
            assert isinstance(loaded.projection, torch.Tensor) and loaded.projection.shape == (128, 512)
            assert isinstance(loaded.layers[0].qkv, torch.Tensor) and loaded.layers[0].qkv.shape == (256, 256)
            assert isinstance(loaded.context_kv, torch.Tensor) and loaded.context_kv.shape == (128, 256)
            assert isinstance(loaded.layers[0].output, torch.Tensor) and loaded.layers[0].output.shape == (256, 128)
            assert isinstance(loaded.layers[0].mlp.gate_up, torch.Tensor) and loaded.layers[0].mlp.gate_up.shape == (256, 256)
            assert isinstance(loaded.layers[0].mlp.down, torch.Tensor) and loaded.layers[0].mlp.down.shape == (256, 128)
    else:
        # Opt-in NVFP4: both conv projections are replicated full 64 rows and quantized via temporary=True.
        assert loaded.layers[0].attention_conv["projection"].kind == "nvfp4"
        assert loaded.layers[0].attention_conv["projection"].out_features == 64
        assert loaded.layers[0].mlp_conv["projection"].kind == "nvfp4"
        assert loaded.layers[0].mlp_conv["projection"].out_features == 64
        assert isinstance(loaded.context_kv, GroupedLinearWeights)
        if is_nvfp4:
            assert loaded.projection.kind == "ckpt_nvfp4"
            assert quantized_shapes == [(64, 256), (64, 256)]
        else:
            assert loaded.projection.kind == "nvfp4" and loaded.projection.out_features == 128
            assert loaded.layers[0].qkv.out_features == 256
            assert loaded.context_kv.widths == (128,)
            assert loaded.layers[0].output.out_features == 256 and loaded.layers[0].output.in_features == 128
            assert loaded.layers[0].mlp.gate_up.out_features == 256
            assert loaded.layers[0].mlp.down.out_features == 256 and loaded.layers[0].mlp.down.in_features == 128
            for name, is_temp in temp_calls:
                assert is_temp is (not name.endswith(".base_kernel"))

    with pytest.raises(ValueError, match="draft_body_quantization"):
        dw.load_draft("dummy", cfg, "cpu", TensorParallelShard(0, 1), draft_body_quantization="mxfp8")


def test_draft_body_quantization_parameters_weights_bytes_and_manifest_cpu(tmp_path):
    from dataclasses import replace
    import json

    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, ParameterScope
    from hyperflare_recipes.recipes.muse_glimmer.recipe import (
        MuseGlimmerCheckpoint,
        RECIPE,
        _BF16_CONV_BYTES,
        _BF16_DRAFT_DENSE_DELTA,
        _REPLICATED_NVFP4_CONV_BYTES,
        inspect_replacement,
    )
    from tests.recipes.test_muse_glimmer_mixed_precision import _base_config

    base_cp = RECIPE.checkpoints[0]
    base_params = RECIPE.parameters
    assert base_params.draft_quantization.draft_body_quantization is None

    nvfp4_params = replace(
        base_params,
        draft_quantization=replace(base_params.draft_quantization, draft_body_quantization="nvfp4"),
    )
    ctx_default = ParameterContext(recipe=RECIPE, checkpoint=base_cp, world_size=2, root=base_params)
    ctx_nvfp4 = ParameterContext(recipe=RECIPE, checkpoint=base_cp, world_size=2, root=nvfp4_params)
    base_params.validate(ctx_default)
    nvfp4_params.validate(ctx_nvfp4)

    default_manifest = dict((k, (scope, val)) for k, scope, val in base_params.manifest_parameters(ctx_default))
    nvfp4_manifest = dict((k, (scope, val)) for k, scope, val in nvfp4_params.manifest_parameters(ctx_nvfp4))
    assert "speculation.draft_body_quantization" not in default_manifest
    assert nvfp4_manifest["speculation.draft_body_quantization"] == (ParameterScope.DRAFT_WEIGHT, "nvfp4")
    assert nvfp4_params.draft_quantization.reproduction_args(ctx_nvfp4) == ["--draft-body-quantization", "nvfp4"]
    assert ["--draft-body-quantization", "nvfp4"] == [
        arg for arg in nvfp4_params.reproduction_args(ctx_nvfp4) if arg in ("--draft-body-quantization", "nvfp4")
    ]

    # Reject --draft-body-quantization without speculation.
    no_spec = replace(nvfp4_params, speculation=None)
    ctx_no_spec = ParameterContext(recipe=RECIPE, checkpoint=base_cp, world_size=2, root=no_spec)
    with pytest.raises(UsageError, match="draft body quantization requires"):
        no_spec.validate(ctx_no_spec)

    # Verify adjust_weights_bytes on pinned W4A16_NVFP4 assistant (TP1 and TP2).
    for world in (1, 2):
        expected_delta = _REPLICATED_NVFP4_CONV_BYTES - _BF16_CONV_BYTES // world
        assert RECIPE.weights_bytes(base_cp, world, nvfp4_params) == (
            RECIPE.weights_bytes(base_cp, world, base_params) + expected_delta
        )

    # Verify inspect_replacement detects embedded BF16 assistant and adjust_weights_bytes subtracts dense + conv deltas.
    snap = tmp_path / "bf16_assist_snap"
    (snap / "assistant").mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps(_base_config(mixed_qad=False, lm_head_mode="w4a16", kv_algo=None)))
    (snap / "assistant" / "config.json").write_text(json.dumps(_bf16_draft_config_dict()))
    bf16_cp = inspect_replacement(snap, base_cp)
    assert isinstance(bf16_cp, MuseGlimmerCheckpoint)
    assert bf16_cp.bf16_draft is True
    assert bf16_cp.draft_bytes == base_cp.draft_bytes + _BF16_DRAFT_DENSE_DELTA
    assert bf16_cp.device_bytes == base_cp.device_bytes + _BF16_DRAFT_DENSE_DELTA
    for world in (1, 2):
        expected_delta = (_REPLICATED_NVFP4_CONV_BYTES - _BF16_CONV_BYTES // world) - (
            _BF16_DRAFT_DENSE_DELTA // world
        )
        assert RECIPE.weights_bytes(bf16_cp, world, nvfp4_params) == (
            RECIPE.weights_bytes(bf16_cp, world, base_params) + expected_delta
        )
        assert RECIPE.weights_bytes(bf16_cp, world, nvfp4_params) == RECIPE.weights_bytes(
            base_cp, world, nvfp4_params
        )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
@torch.no_grad()
def test_nvfp4_grouped_conv_projection_parity_and_cudagraph_cuda():
    from b12x.gemm.blockscaled import NVFP4LinearWeight
    from hyperflare_recipes.components.grouped_convolution import PreparedGroupedConvolution
    from hyperflare_recipes.components.vocabulary import nvfp4_draft_projection
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    tokens, hidden, block_size, group_size = 16, 256, 16, 16
    channels = 2 * 2 * (hidden // group_size)  # 64
    gen = torch.Generator(device=device).manual_seed(31)
    source = (torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.5).contiguous()
    base = (torch.randn((2, 2, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
    proj_bf16 = (torch.randn((channels, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
    proj_nvfp4 = nvfp4_draft_projection(proj_bf16)
    assert isinstance(proj_nvfp4, NVFP4LinearWeight)
    assert proj_nvfp4.activation_global_scale is None

    with RecordedPreparationSession(
        device=device,
        checkpoint="test-muse-glimmer-nvfp4-conv",
        workload_schema="muse_glimmer",
        numerical_policy="default",
        autotune_effort="off",
        compile_workers=1,
        native_dense_activations=True,
    ) as session:
        arena = ScratchArena(device, overlap=False)
        session.register_scratch(arena)
        ref_conv = PreparedGroupedConvolution(
            source,
            {"base": base, "projection": proj_bf16},
            block_size=block_size,
            group_size=group_size,
            session=session,
            name="conv_ref",
            buffers={},
            workspace=arena,
        ).functional(session=session)
        nv4_conv = PreparedGroupedConvolution(
            source,
            {"base": base, "projection": proj_nvfp4},
            block_size=block_size,
            group_size=group_size,
            session=session,
            name="conv_nv4",
            buffers={},
            workspace=arena,
        ).functional(session=session)
        session.tune()
        ref_before, ref_coeff = ref_conv.prepare(source)
        nv4_before, nv4_coeff = nv4_conv.prepare(source)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        try:
            with session.capture(), torch.cuda.graph(graph):
                g_before, g_coeff = nv4_conv.prepare(source)
            session.freeze()
            g_before.fill_(float("nan"))
            g_coeff.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
        finally:
            graph.reset()

    assert torch.isfinite(g_before).all() and torch.isfinite(g_coeff).all()
    assert torch.equal(g_before, nv4_before)
    cos_coeff = torch.nn.functional.cosine_similarity(g_coeff.float().flatten(), ref_coeff.float().flatten(), dim=0).item()
    cos_out = torch.nn.functional.cosine_similarity(g_before.float().flatten(), ref_before.float().flatten(), dim=0).item()
    assert cos_coeff > 0.99, f"expected NVFP4 conv coeff cosine > 0.99, got {cos_coeff:.4f}"
    assert cos_out > 0.99, f"expected NVFP4 conv output cosine > 0.99, got {cos_out:.4f}"


def test_muse_glimmer_mlp_activation_mode_policy_cpu(monkeypatch):
    """Low-token decode selects auto (A16-admitting) MLP mode; high batches and prefill use quantized."""
    from hyperflare_recipes.recipes.muse_glimmer.decoder import _mlp_activation_mode, mlp_activation_ladder

    # SM120 (GB202): auto through M=64 (including non-power-of-two M=48), quantized above 64.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (12, 0))
    cuda_dev = torch.device("cuda", 0)
    assert mlp_activation_ladder(cuda_dev) == "sm120"
    for m in (1, 2, 4, 8, 16, 32, 48, 64):
        assert _mlp_activation_mode(m, cuda_dev) == "auto"
    for m in (65, 128, 256, 2048):
        assert _mlp_activation_mode(m, cuda_dev) == "quantized"

    # SM121 (GB10): auto through M=32, quantized at M >= 33 (including M=48 and M=64).
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (12, 1))
    assert mlp_activation_ladder(cuda_dev) == "sm121"
    for m in (1, 2, 4, 8, 16, 32):
        assert _mlp_activation_mode(m, cuda_dev) == "auto"
    for m in (33, 48, 64, 128, 256, 2048):
        assert _mlp_activation_mode(m, cuda_dev) == "quantized"

    # Non-CUDA fallback uses the SM120 threshold without querying CUDA device capability.
    cpu_dev = torch.device("cpu")
    assert mlp_activation_ladder(cpu_dev) == "sm120"
    assert _mlp_activation_mode(64, cpu_dev) == "auto"
    assert _mlp_activation_mode(65, cpu_dev) == "quantized"

    # Verify PreparedFeedForward passes the resolved activation_mode to PreparedMLP
    # and that session.native_dense_activations=True restores quantized mode at low M.
    from types import SimpleNamespace
    from hyperflare_recipes.components import dense_epilogues
    from hyperflare_recipes.recipes.muse_glimmer import decoder as glimmer_decoder

    seen_modes: list[str] = []

    class _StubMLP:
        def __init__(self, *args, activation_mode, **kwargs):
            seen_modes.append(activation_mode)

        def functional(self, *, session):
            return self

    monkeypatch.setattr(glimmer_decoder, "PreparedMLP", _StubMLP)
    fake_weights = SimpleNamespace(mlp_gate_up=object(), mlp_down=object())
    for tokens, expected in ((8, "auto"), (64, "auto"), (256, "quantized")):
        fake_scratch = SimpleNamespace(
            normalized=torch.empty((tokens, 64), dtype=torch.bfloat16),
            mlp_gate_up=object(),
            mlp_act=object(),
            mlp_partial=object(),
        )
        ffn = glimmer_decoder.PreparedFeedForward(
            fake_weights, fake_scratch, runtime=None, coordinator=None, session=None, name="ffn", workspace=None
        )
        assert ffn.activation_mode == expected
    assert seen_modes == ["auto", "auto", "quantized"]
    # Confirm native_dense_activations=True overrides "auto" back to quantized execution at M=8.
    native_sess = SimpleNamespace(native_dense_activations=True)
    assert dense_epilogues.uses_quantized_dense_activation(8, activation_mode="auto", session=native_sess) is True
    assert dense_epilogues.uses_quantized_dense_activation(8, activation_mode="auto", session=SimpleNamespace(native_dense_activations=False)) is False


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize("tokens", [1, 8, 48, 64])
def test_muse_glimmer_mlp_auto_decode_parity_cuda(tokens: int):
    """Verify policy-selected PreparedMLP matches quantized W4A4 and replays cleanly in a CUDA graph."""
    from b12x.gemm import blockscaled
    from hyperflare_recipes.components.mlp import PreparedMLP
    from hyperflare_recipes.components.weights import MLPWeights
    from hyperflare_recipes.recipes.muse_glimmer.decoder import _mlp_activation_mode
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", 0)
    mode = _mlp_activation_mode(tokens, device)
    hidden, inter = 512, 512
    gen = torch.Generator(device=device).manual_seed(17 + tokens)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.25

    def _rand_nvfp4(out_f: int, in_f: int):
        w = torch.randint(0, 256, (out_f, in_f // 2), dtype=torch.uint8, device=device, generator=gen)
        s = torch.ones((out_f, in_f // 16), dtype=torch.float8_e4m3fn, device=device)
        gs = torch.tensor([0.5], dtype=torch.float32, device=device)
        ags = torch.tensor([1.0], dtype=torch.float32, device=device)
        return blockscaled.pack_weight(w, s, recipe="nvfp4", global_scale=gs, activation_global_scale=ags)

    weights = MLPWeights(_rand_nvfp4(2 * inter, hidden), _rand_nvfp4(hidden, inter))
    gu_q = torch.empty((tokens, 2 * inter), dtype=torch.bfloat16, device=device)
    act_q = torch.empty((tokens, inter), dtype=torch.bfloat16, device=device)
    out_q = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    gu_a = torch.empty_like(gu_q)
    act_a = torch.empty_like(act_q)
    out_a = torch.empty_like(out_q)

    with RecordedPreparationSession(
        device=device,
        checkpoint=f"mlp-auto-parity-{tokens}",
        workload_schema="test",
        numerical_policy="default",
        autotune_effort="off",
        compile_workers=1,
    ) as session:
        arena = ScratchArena(device, overlap=False)
        session.register_scratch(arena)
        mlp_q = PreparedMLP(
            x, weights, gu_q, act_q, out_q,
            session=session, name=f"mlp_q_{tokens}", workspace=arena, activation_mode="quantized",
        ).functional(session=session)
        mlp_a = PreparedMLP(
            x, weights, gu_a, act_a, out_a,
            session=session, name=f"mlp_a_{tokens}", workspace=arena, activation_mode=mode,
        ).functional(session=session)
        assert mlp_a.up_projection.activation_mode == mode
        if mode == "auto":
            assert mlp_a.fused_act_down is None and mlp_a.fused_swiglu_down is None
        else:
            assert mlp_a.fused_act_down is not None
        session.tune()
        ref = mlp_q(x).clone()
        eager = mlp_a(x).clone()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        try:
            with session.capture(), torch.cuda.graph(graph):
                captured = mlp_a(x)
            session.freeze()
            captured.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
        finally:
            graph.reset()

    assert torch.isfinite(captured).all()
    assert torch.equal(captured, eager)
    cos = torch.nn.functional.cosine_similarity(captured.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.97, f"expected {mode} vs quantized MLP cosine > 0.97 at M={tokens}, got {cos:.4f}"
