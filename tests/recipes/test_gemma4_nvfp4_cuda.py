# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 CUDA parity and graph-replay tests for Gemma 4 NVFP4 (nvfp4_4o6k) KV attention."""

from __future__ import annotations

from dataclasses import replace
import gc
import math
import os

import pytest
import torch

from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.paged_state import NVFP4_BLOCK_SIZE, NVFP4_PAGE_TOKENS
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.gemma4.attention import PreparedAttention, cache_bindings
from hyperflare_recipes.recipes.gemma4.config import DraftConfig, ModelConfig
from hyperflare_recipes.recipes.gemma4.pool import ContinuationPool
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession
from tests.recipes.test_gemma4 import _dense_31b_raw, _e4b_raw, _moe_26b_raw
from tests.recipes.test_gemma4_nvfp4 import _assistant_31b_raw

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned SM120/SM121 GPU",
)

_FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _require_sm120_sm121():
    cap = torch.cuda.get_device_capability(0)
    if cap not in ((12, 0), (12, 1)):
        pytest.skip(f"Gemma 4 NVFP4 KV kernels require SM120/SM121, got SM{cap[0]}{cap[1]}")


def _dequantize_nvfp4_4o6k(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    lut = _FP4_LUT.to(packed.device)
    lo = lut[(packed & 0x0F).long()]
    hi = lut[((packed >> 4) & 0x0F).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    sc = scales.view(torch.float8_e4m3fn).float()
    return (vals.reshape(*packed.shape[:-1], -1, NVFP4_BLOCK_SIZE) * sc.unsqueeze(-1)).reshape(vals.shape)


def _unit_scale_sdpa_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    start: int,
) -> torch.Tensor:
    """Causal global GQA SDPA reference with Gemma 4 unit attention scale (softmax_scale=1.0)."""
    q_len, hq, _ = q.shape
    kv_len, hkv, _ = k.shape
    repeat = hq // hkv
    kf = k.float().repeat_interleave(repeat, dim=1)
    vf = v.float().repeat_interleave(repeat, dim=1)
    scores = torch.einsum("qhd,khd->qhk", q.float(), kf)
    q_pos = torch.arange(start, start + q_len, device=q.device)[:, None]
    k_pos = torch.arange(kv_len, device=q.device)[None, :]
    scores = scores.masked_fill((q_pos - k_pos)[:, None, :] < 0, float("-inf"))
    probs = scores.softmax(dim=-1)
    return torch.einsum("qhk,khd->qhd", probs, vf)


def _functional_scratch_bytes(*attns) -> int:
    total = 0
    for attn in attns:
        for shape, dtype in getattr(attn, "scratch_layout", ()):
            total += math.prod(shape) * torch.empty((), dtype=dtype).element_size()
    return total


def _make_pool_poison_graph(graph_pool, nbytes: int, device: torch.device) -> torch.cuda.CUDAGraph:
    """Capture a helper graph on the shared graph pool that fills nbytes of pooled scratch with 0xFF."""
    assert nbytes > 0
    poison_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(poison_graph, pool=graph_pool):
        buf = torch.empty(nbytes, dtype=torch.uint8, device=device)
        buf.fill_(0xFF)
    return poison_graph


def _poison_disposable(workspace: ScratchArena, *buffers: torch.Tensor, pool_poison: torch.cuda.CUDAGraph | None = None) -> int:
    """Poison preparation scratch, shared graph-pool scratch, and caller output/uncommitted buffers."""
    poisoned = 0
    if pool_poison is not None:
        pool_poison.replay()
    if workspace.tensor.numel() > 0:
        workspace.tensor.fill_(0xFF)
        poisoned += workspace.tensor.nbytes
    for buf in buffers:
        if buf.numel() > 0:
            buf.view(torch.uint8).fill_(0xFF)
            poisoned += buf.nbytes
    assert poisoned > 0
    return poisoned


def _resolve_case(raw_fn, layer_kind: str, shard: TensorParallelShard):
    raw = raw_fn()
    target_cfg = replace(ModelConfig.from_dict(raw), kv_cache_dtype="nvfp4")
    if layer_kind == "global":
        layer = target_cfg.full_donor_layer
        reader_cfg = target_cfg
        donor_layer = target_cfg.full_donor_layer
    else:
        reader_cfg = DraftConfig.from_dict(_assistant_31b_raw(), target_cfg)
        layer = next(i for i in range(reader_cfg.num_layers) if not reader_cfg.is_sliding(i))
        donor_layer = target_cfg.full_donor_layer
    heads = reader_cfg.local_heads(shard)
    kv_heads = reader_cfg.local_kv_heads(layer, shard)
    dim = reader_cfg.layer_head_dim(layer)
    return target_cfg, reader_cfg, layer, donor_layer, heads, kv_heads, dim


@pytest.mark.parametrize("raw_fn,layer_kind,mode,width", [
    (_e4b_raw, "global", "prefill", 1),
    (_e4b_raw, "global", "decode", 1),
    (_moe_26b_raw, "global", "verify", 4),
    (_dense_31b_raw, "draft_global", "decode", 1),
])
def test_gemma4_nvfp4_attention_parity_and_cuda_graph_replay(raw_fn, layer_kind, mode, width):
    _require_sm120_sm121()
    device = torch.device("cuda", 0)
    torch.manual_seed(42)

    shard = TensorParallelShard(0, 1)
    target_cfg, reader_cfg, layer, donor_layer, heads, kv_heads, dim = _resolve_case(
        raw_fn, layer_kind, shard
    )

    pool = ContinuationPool.for_model(target_cfg, slots=2, pages=6, device=device, shard=shard)
    k_cache, k_scales, v_cache, v_scales = pool.attention(donor_layer, target_cfg, shard=shard)
    if layer_kind == "draft_global":
        dk, dks, dv, dvs = pool.attention(layer, reader_cfg, shard=shard)
        assert dk.data_ptr() == k_cache.data_ptr() and dks.data_ptr() == k_scales.data_ptr()
        assert dv.data_ptr() == v_cache.data_ptr() and dvs.data_ptr() == v_scales.data_ptr()

    batch = 2
    prefix_len = NVFP4_PAGE_TOKENS
    q_len = 64 if mode == "prefill" else width
    total_tokens = batch * q_len

    prefix_k = torch.randn((batch * prefix_len, kv_heads, dim), dtype=torch.bfloat16, device=device) * 0.25
    prefix_v = prefix_k.clone() if target_cfg.attention_k_eq_v else torch.randn_like(prefix_k) * 0.25
    prefix_slots = torch.cat((
        torch.arange(0, prefix_len, dtype=torch.int64, device=device),
        torch.arange(2 * NVFP4_PAGE_TOKENS, 2 * NVFP4_PAGE_TOKENS + prefix_len, dtype=torch.int64, device=device),
    ))

    q_buf = torch.randn((total_tokens, heads, dim), dtype=torch.bfloat16, device=device) * 0.1
    k_in = torch.randn((total_tokens, kv_heads, dim), dtype=torch.bfloat16, device=device) * 0.25
    v_in = k_in.clone() if target_cfg.attention_k_eq_v else torch.randn_like(k_in) * 0.25
    slots_buf = torch.cat((
        torch.arange(1 * NVFP4_PAGE_TOKENS, 1 * NVFP4_PAGE_TOKENS + q_len, dtype=torch.int64, device=device),
        torch.arange(3 * NVFP4_PAGE_TOKENS, 3 * NVFP4_PAGE_TOKENS + q_len, dtype=torch.int64, device=device),
    ))
    pages_buf = torch.tensor([[0, 1, 0], [2, 3, 0]], dtype=torch.int32, device=device)
    lengths_buf = torch.tensor([prefix_len + q_len, prefix_len + q_len], dtype=torch.int32, device=device)
    cu_buf = torch.tensor([0, q_len, 2 * q_len], dtype=torch.int32, device=device)
    out_ex = torch.empty_like(q_buf)

    with RecordedPreparationSession(
        device=device,
        checkpoint=f"gemma4-nvfp4-{layer_kind}-{mode}-{width}",
        workload_schema="gemma4",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        workspace = ScratchArena(device)
        session.register_scratch(workspace)
        prefix_writer = PreparedPagedKVWriter(
            prefix_k, prefix_v, k_cache, v_cache, prefix_slots,
            k_scales=k_scales, v_scales=v_scales,
            session=session, name="prefix_write", caller_owned_placeholders=True,
        )
        writer = PreparedPagedKVWriter(
            k_in, v_in, k_cache, v_cache, slots_buf,
            k_scales=k_scales, v_scales=v_scales,
            session=session, name="live_write", caller_owned_placeholders=True,
        ).functional()
        attn = PreparedPagedAttention(
            q_buf, k_cache, v_cache, pages_buf, lengths_buf, cu_buf, out_ex,
            mode=mode, width=width, window=-1,
            k_scales=k_scales, v_scales=v_scales, nvfp4_softmax_scale=1.0,
            session=session, workspace=workspace, name="attn",
            caller_owned_placeholders=True, tuning_page_count=6,
        ).functional(session=session, page_table=None, cache_seqlens=None, cu_seqlens_q=None)
        session.tune()

        prefix_writer()
        torch.cuda.synchronize()
        init_k, init_ks = k_cache.clone(), k_scales.clone()
        init_v, init_vs = v_cache.clone(), v_scales.clone()

        def step():
            writer(k_in, v_in, slots_buf)
            return attn(q_buf, page_table=pages_buf, cache_seqlens=lengths_buf, cu_seqlens_q=cu_buf)

        compiled = compile_forward(step)
        compiled()
        session.freeze()

        graph_pool = torch.cuda.graph_pool_handle()
        scratch_bytes = max(_functional_scratch_bytes(attn), 4096)
        poison_graph = _make_pool_poison_graph(graph_pool, scratch_bytes, device)
        graph = torch.cuda.CUDAGraph()
        try:
            with session.capture(), torch.cuda.graph(graph, pool=graph_pool):
                actual = compiled()

            # Reset live pages, poison shared graph-pool scratch + output/unused KV pages, and replay with fresh inputs.
            k_cache.copy_(init_k)
            k_scales.copy_(init_ks)
            v_cache.copy_(init_v)
            v_scales.copy_(init_vs)
            _poison_disposable(
                workspace,
                actual,
                k_cache[4:],
                k_scales[4:],
                v_cache[4:],
                v_scales[4:],
                k_cache[1, q_len:],
                k_scales[1, q_len:],
                v_cache[1, q_len:],
                v_scales[1, q_len:],
                k_cache[3, q_len:],
                k_scales[3, q_len:],
                v_cache[3, q_len:],
                v_scales[3, q_len:],
                pool_poison=poison_graph,
            )
            q_buf.copy_(torch.randn_like(q_buf) * 0.1)
            k_in.copy_(torch.randn_like(k_in) * 0.25)
            v_in.copy_(k_in if target_cfg.attention_k_eq_v else torch.randn_like(v_in) * 0.25)
            gc.collect()
            torch.cuda.synchronize()
            allocs = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs
            observed = actual.clone()

            # Inactive replay (slots = -1, zero lengths) with distinct sentinel K/V must leave all 4 KV planes untouched.
            saved_k, saved_ks = k_cache.clone(), k_scales.clone()
            saved_v, saved_vs = v_cache.clone(), v_scales.clone()
            k_orig, v_orig = k_in.clone(), v_in.clone()
            slots_orig, lengths_orig, cu_orig = slots_buf.clone(), lengths_buf.clone(), cu_buf.clone()
            k_in.fill_(3.0)
            v_in.fill_(-3.0)
            slots_buf.fill_(-1)
            lengths_buf.zero_()
            cu_buf.zero_()
            _poison_disposable(workspace, actual, pool_poison=poison_graph)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(k_cache, saved_k) and torch.equal(k_scales, saved_ks)
            assert torch.equal(v_cache, saved_v) and torch.equal(v_scales, saved_vs)

            # Bitwise determinism across repeated replays with poisoned shared graph-pool scratch + output/unused KV.
            k_in.copy_(k_orig)
            v_in.copy_(v_orig)
            slots_buf.copy_(slots_orig)
            lengths_buf.copy_(lengths_orig)
            cu_buf.copy_(cu_orig)
            k_cache.copy_(init_k)
            k_scales.copy_(init_ks)
            v_cache.copy_(init_v)
            v_scales.copy_(init_vs)
            _poison_disposable(workspace, actual, k_cache[4:], v_cache[4:], pool_poison=poison_graph)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(actual, observed)
        finally:
            graph.reset()
            poison_graph.reset()

    k_deq = _dequantize_nvfp4_4o6k(k_cache, k_scales)
    v_deq = _dequantize_nvfp4_4o6k(v_cache, v_scales)
    for req, (p0, p1) in enumerate(((0, 1), (2, 3))):
        k_seq = torch.cat((k_deq[p0], k_deq[p1, :q_len]), dim=0)
        v_seq = torch.cat((v_deq[p0], v_deq[p1, :q_len]), dim=0)
        q_req = q_buf[req * q_len : (req + 1) * q_len]
        ref = _unit_scale_sdpa_reference(q_req, k_seq, v_seq, start=prefix_len)
        obs = observed[req * q_len : (req + 1) * q_len].float()
        cos = torch.nn.functional.cosine_similarity(obs.flatten(), ref.flatten(), dim=0).item()
        rel_err = ((obs - ref).norm() / ref.norm().clamp_min(1e-6)).item()
        # Tight parity against exact dequantized NVFP4 K/V (matching test_paged_nvfp4_cuda.py).
        if mode == "prefill":
            assert cos > 0.999, f"{layer_kind}/{mode} req {req} cos={cos:.6f}"
            assert rel_err < 0.04, f"{layer_kind}/{mode} req {req} rel_err={rel_err:.4f}"
        else:
            assert cos > 0.9998, f"{layer_kind}/{mode} req {req} cos={cos:.6f}"
            assert rel_err < 0.005, f"{layer_kind}/{mode} req {req} rel_err={rel_err:.4f}"

    gc.collect()
    torch.cuda.empty_cache()


def test_gemma4_nvfp4_chunked_prefill_4096_and_alternating_decode_graphs():
    """Chunked prefill across 4,096 tokens followed by alternating decode graph replays with scratch poisoning."""
    _require_sm120_sm121()
    device = torch.device("cuda", 0)
    torch.manual_seed(123)

    shard = TensorParallelShard(0, 1)
    target_cfg, _, _, donor_layer, heads, kv_heads, dim = _resolve_case(_e4b_raw, "global", shard)

    chunk = 1024
    num_chunks = 4
    total_prefill = chunk * num_chunks
    total_pages = (total_prefill // NVFP4_PAGE_TOKENS) + 2  # 34 pages (4,352 tokens)

    pool = ContinuationPool.for_model(target_cfg, slots=2, pages=total_pages, device=device, shard=shard)
    k_cache, k_scales, v_cache, v_scales = pool.attention(donor_layer, target_cfg, shard=shard)

    q_pre = torch.randn((chunk, heads, dim), dtype=torch.bfloat16, device=device) * 0.08
    k_pre = torch.randn((chunk, kv_heads, dim), dtype=torch.bfloat16, device=device) * 0.25
    v_pre = k_pre.clone()
    slots_pre = torch.arange(chunk, dtype=torch.int64, device=device)
    pages_buf = torch.arange(total_pages, dtype=torch.int32, device=device).unsqueeze(0)
    lengths_buf = torch.tensor([chunk], dtype=torch.int32, device=device)
    cu_pre = torch.tensor([0, chunk], dtype=torch.int32, device=device)

    q_dec = torch.randn((1, heads, dim), dtype=torch.bfloat16, device=device) * 0.08
    k_dec = torch.randn((1, kv_heads, dim), dtype=torch.bfloat16, device=device) * 0.25
    v_dec = k_dec.clone()
    slots_dec = torch.tensor([total_prefill], dtype=torch.int64, device=device)
    cu_dec = torch.tensor([0, 1], dtype=torch.int32, device=device)

    with RecordedPreparationSession(
        device=device,
        checkpoint="gemma4-nvfp4-chunked-4096-alt",
        workload_schema="gemma4",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        workspace = ScratchArena(device)
        session.register_scratch(workspace)
        pre_writer = PreparedPagedKVWriter(
            k_pre, v_pre, k_cache, v_cache, slots_pre,
            k_scales=k_scales, v_scales=v_scales,
            session=session, name="pre_write", caller_owned_placeholders=True,
        ).functional()
        pre_attn = PreparedPagedAttention(
            q_pre, k_cache, v_cache, pages_buf, lengths_buf, cu_pre, torch.empty_like(q_pre),
            mode="prefill", width=1, window=-1,
            k_scales=k_scales, v_scales=v_scales, nvfp4_softmax_scale=1.0,
            session=session, workspace=workspace, name="pre_attn",
            caller_owned_placeholders=True, tuning_page_count=total_pages,
        ).functional(session=session, page_table=None, cache_seqlens=None, cu_seqlens_q=None)

        dec_writer = PreparedPagedKVWriter(
            k_dec, v_dec, k_cache, v_cache, slots_dec,
            k_scales=k_scales, v_scales=v_scales,
            session=session, name="dec_write", caller_owned_placeholders=True,
        ).functional()
        dec_attn = PreparedPagedAttention(
            q_dec, k_cache, v_cache, pages_buf, lengths_buf, cu_dec, torch.empty_like(q_dec),
            mode="decode", width=1, window=-1,
            k_scales=k_scales, v_scales=v_scales, nvfp4_softmax_scale=1.0,
            session=session, workspace=workspace, name="dec_attn",
            caller_owned_placeholders=True, tuning_page_count=total_pages,
        ).functional(session=session, page_table=None, cache_seqlens=None, cu_seqlens_q=None)
        session.tune()

        compiled_pre = compile_forward(
            lambda: (pre_writer(k_pre, v_pre, slots_pre), pre_attn(q_pre, page_table=pages_buf, cache_seqlens=lengths_buf, cu_seqlens_q=cu_pre))[1]
        )
        compiled_dec = compile_forward(
            lambda: (dec_writer(k_dec, v_dec, slots_dec), dec_attn(q_dec, page_table=pages_buf, cache_seqlens=lengths_buf, cu_seqlens_q=cu_dec))[1]
        )
        compiled_pre()
        lengths_buf.fill_(total_prefill + 1)
        compiled_dec()
        session.freeze()

        # Share one CUDA graph memory pool so prefill, decode, and poison graphs reuse temporary scratch storage.
        graph_pool = torch.cuda.graph_pool_handle()
        scratch_bytes = max(_functional_scratch_bytes(pre_attn, dec_attn), 4096)
        poison_graph = _make_pool_poison_graph(graph_pool, scratch_bytes, device)
        g_pre = torch.cuda.CUDAGraph()
        g_dec = torch.cuda.CUDAGraph()
        try:
            lengths_buf.fill_(chunk)
            with session.capture(), torch.cuda.graph(g_pre, pool=graph_pool):
                out_pre = compiled_pre()
            lengths_buf.fill_(total_prefill + 1)
            with session.capture(), torch.cuda.graph(g_dec, pool=graph_pool):
                out_dec = compiled_dec()

            # Stream four 1,024-token chunks -> 4,096 tokens, poisoning shared graph-pool scratch + output/unused KV.
            pool.clear_for_preparation()
            last_q_chunk = None
            for step_idx in range(num_chunks):
                start = step_idx * chunk
                q_chunk = torch.randn_like(q_pre) * 0.08
                k_chunk = torch.randn_like(k_pre) * 0.25
                q_pre.copy_(q_chunk)
                k_pre.copy_(k_chunk)
                v_pre.copy_(k_chunk)
                slots_pre.copy_(torch.arange(start, start + chunk, dtype=torch.int64, device=device))
                lengths_buf.fill_(start + chunk)
                _poison_disposable(
                    workspace, out_pre, k_cache[33:], k_scales[33:], v_cache[33:], v_scales[33:],
                    pool_poison=poison_graph,
                )
                g_pre.replay()
                torch.cuda.synchronize()
                if step_idx == num_chunks - 1:
                    last_q_chunk = q_chunk.clone()
                    last_pre_obs = out_pre.clone()

            # Alternate to decode graph at token 4,096 (total KV length 4,097) with zero allocations.
            q_dec.copy_(torch.randn_like(q_dec) * 0.08)
            q_dec_saved = q_dec.clone()
            k_dec.copy_(torch.randn_like(k_dec) * 0.25)
            v_dec.copy_(k_dec)
            slots_dec.fill_(total_prefill)
            lengths_buf.fill_(total_prefill + 1)
            _poison_disposable(
                workspace, out_dec, k_cache[32, 1:], v_cache[32, 1:], k_cache[33:], v_cache[33:],
                pool_poison=poison_graph,
            )
            gc.collect()
            torch.cuda.synchronize()
            allocs = torch.cuda.memory_stats()["allocation.all.allocated"]
            g_dec.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs
            dec_obs = out_dec.clone()

            # Inactive decode replay (slots=-1, lengths=0, cu=0) with distinct sentinel K/V leaves all 4 KV planes untouched.
            saved_k, saved_ks = k_cache.clone(), k_scales.clone()
            saved_v, saved_vs = v_cache.clone(), v_scales.clone()
            cu_dec_orig = cu_dec.clone()
            k_dec.fill_(3.0)
            v_dec.fill_(-3.0)
            slots_dec.fill_(-1)
            lengths_buf.zero_()
            cu_dec.zero_()
            _poison_disposable(workspace, out_dec, pool_poison=poison_graph)
            g_dec.replay()
            torch.cuda.synchronize()
            assert torch.equal(k_cache, saved_k) and torch.equal(k_scales, saved_ks)
            assert torch.equal(v_cache, saved_v) and torch.equal(v_scales, saved_vs)
            cu_dec.copy_(cu_dec_orig)

            # True alternation: return to prefill on a fresh 1,024-token prompt, then decode at 1,025 tokens.
            k_deq_4097 = _dequantize_nvfp4_4o6k(k_cache, k_scales).reshape(-1, kv_heads, dim).clone()
            v_deq_4097 = _dequantize_nvfp4_4o6k(v_cache, v_scales).reshape(-1, kv_heads, dim).clone()

            pool.clear_for_preparation()
            q_alt = torch.randn_like(q_pre) * 0.08
            k_alt = torch.randn_like(k_pre) * 0.25
            q_pre.copy_(q_alt)
            k_pre.copy_(k_alt)
            v_pre.copy_(k_alt)
            slots_pre.copy_(torch.arange(0, chunk, dtype=torch.int64, device=device))
            lengths_buf.fill_(chunk)
            _poison_disposable(workspace, out_pre, out_dec, k_cache[33:], v_cache[33:], pool_poison=poison_graph)
            g_pre.replay()
            torch.cuda.synchronize()
            pre_alt_obs = out_pre.clone()

            q_dec_alt = torch.randn_like(q_dec) * 0.08
            k_dec_alt = torch.randn_like(k_dec) * 0.25
            q_dec.copy_(q_dec_alt)
            k_dec.copy_(k_dec_alt)
            v_dec.copy_(k_dec_alt)
            slots_dec.fill_(chunk)
            lengths_buf.fill_(chunk + 1)
            _poison_disposable(workspace, out_dec, pool_poison=poison_graph)
            g_dec.replay()
            torch.cuda.synchronize()
            dec_alt_obs = out_dec.clone()
            k_deq_alt = _dequantize_nvfp4_4o6k(k_cache, k_scales).reshape(-1, kv_heads, dim).clone()
            v_deq_alt = _dequantize_nvfp4_4o6k(v_cache, v_scales).reshape(-1, kv_heads, dim).clone()
        finally:
            g_pre.reset()
            g_dec.reset()
            poison_graph.reset()

    # Verify final 1,024-token prefill chunk (positions 3072..4095) and 4,097-token decode against SDPA reference.
    ref_pre = _unit_scale_sdpa_reference(last_q_chunk, k_deq_4097[:total_prefill], v_deq_4097[:total_prefill], start=total_prefill - chunk)
    cos_pre = torch.nn.functional.cosine_similarity(last_pre_obs.float().flatten(), ref_pre.flatten(), dim=0).item()
    rel_pre = ((last_pre_obs.float() - ref_pre).norm() / ref_pre.norm().clamp_min(1e-6)).item()
    assert cos_pre > 0.999, f"4096-token chunked prefill cos={cos_pre:.6f}"
    assert rel_pre < 0.04, f"4096-token chunked prefill rel_err={rel_pre:.4f}"

    ref_dec = _unit_scale_sdpa_reference(q_dec_saved, k_deq_4097[: total_prefill + 1], v_deq_4097[: total_prefill + 1], start=total_prefill)
    cos_dec = torch.nn.functional.cosine_similarity(dec_obs.float().flatten(), ref_dec.flatten(), dim=0).item()
    rel_dec = ((dec_obs.float() - ref_dec).norm() / ref_dec.norm().clamp_min(1e-6)).item()
    assert cos_dec > 0.9998, f"4097-token decode cos={cos_dec:.6f}"
    assert rel_dec < 0.005, f"4097-token decode rel_err={rel_dec:.4f}"

    ref_pre_alt = _unit_scale_sdpa_reference(q_alt, k_deq_alt[:chunk], v_deq_alt[:chunk], start=0)
    cos_pre_alt = torch.nn.functional.cosine_similarity(pre_alt_obs.float().flatten(), ref_pre_alt.flatten(), dim=0).item()
    rel_pre_alt = ((pre_alt_obs.float() - ref_pre_alt).norm() / ref_pre_alt.norm().clamp_min(1e-6)).item()
    assert cos_pre_alt > 0.999, f"alternated 1024-token prefill cos={cos_pre_alt:.6f}"
    assert rel_pre_alt < 0.04, f"alternated 1024-token prefill rel_err={rel_pre_alt:.4f}"

    ref_dec_alt = _unit_scale_sdpa_reference(q_dec_alt, k_deq_alt[: chunk + 1], v_deq_alt[: chunk + 1], start=chunk)
    cos_alt = torch.nn.functional.cosine_similarity(dec_alt_obs.float().flatten(), ref_dec_alt.flatten(), dim=0).item()
    rel_alt = ((dec_alt_obs.float() - ref_dec_alt).norm() / ref_dec_alt.norm().clamp_min(1e-6)).item()
    assert cos_alt > 0.9998, f"alternated 1025-token decode cos={cos_alt:.6f}"
    assert rel_alt < 0.005, f"alternated 1025-token decode rel_err={rel_alt:.4f}"

    gc.collect()
    torch.cuda.empty_cache()


def test_gemma4_prepared_attention_nvfp4_matches_bf16_reference():
    """Recipe-level PreparedAttention CUDA-graph parity comparing kv_cache_dtype=nvfp4 against bf16."""
    _require_sm120_sm121()
    device = torch.device("cuda", 0)
    torch.manual_seed(7)

    shard = TensorParallelShard(0, 1)
    base_cfg = ModelConfig.from_dict(_e4b_raw())
    nvfp4_cfg = replace(base_cfg, kv_cache_dtype="nvfp4")
    bf16_cfg = replace(base_cfg, kv_cache_dtype="bf16")
    layer = base_cfg.full_donor_layer
    heads = base_cfg.local_heads(shard)
    kv_heads = base_cfg.local_kv_heads(layer, shard)
    dim = base_cfg.layer_head_dim(layer)
    hidden = base_cfg.hidden

    # Identical dense BF16 attention weights shared by both PreparedAttention variants.
    weights = {
        "q_proj": (torch.randn((heads * dim, hidden), dtype=torch.bfloat16, device=device) * (1.0 / math.sqrt(hidden))).contiguous(),
        "k_proj": (torch.randn((kv_heads * dim, hidden), dtype=torch.bfloat16, device=device) * (1.0 / math.sqrt(hidden))).contiguous(),
        "o_proj": (torch.randn((hidden, heads * dim), dtype=torch.bfloat16, device=device) * (1.0 / math.sqrt(heads * dim))).contiguous(),
        "q_norm": torch.full((dim,), 0.1, dtype=torch.bfloat16, device=device),
        "k_norm": torch.full((dim,), 0.25, dtype=torch.bfloat16, device=device),
    }

    q_len = 64
    source_in = torch.randn((q_len, hidden), dtype=torch.bfloat16, device=device) * 0.25
    angles = torch.linspace(0.0, 1.0, q_len * dim, device=device, dtype=torch.float32).reshape(q_len, dim)
    cos = angles.cos().to(torch.bfloat16)
    sin = angles.sin().to(torch.bfloat16)

    def run_variant(cfg, kv_dtype_arg, tag):
        pool = ContinuationPool.for_model(cfg, slots=2, pages=4, device=device, shard=shard, kv_dtype=kv_dtype_arg)
        meta = Metadata.allocate(q_len, 1, 4, device)
        meta.token_ids.zero_()
        meta.positions.copy_(torch.arange(q_len, dtype=torch.int64, device=device))
        meta.starts.zero_()
        meta.lengths.fill_(q_len)
        meta.requests.zero_()
        meta.live_counts.fill_(q_len)
        meta.query_start_loc.copy_(torch.tensor([0, q_len], dtype=torch.int32, device=device))
        meta.page_table.copy_(torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device))
        bindings = cache_bindings(meta)
        unit_scale = torch.ones((1,), dtype=torch.float32, device=device)
        k_descale = torch.tensor([math.sqrt(dim)], dtype=torch.float32, device=device)

        with RecordedPreparationSession(
            device=device,
            checkpoint=f"gemma4-prepared-attn-{tag}",
            workload_schema="gemma4",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            workspace = ScratchArena(device)
            session.register_scratch(workspace)
            examples = {}
            attn = PreparedAttention(
                layer, weights, cfg, source_in, meta, pool,
                shard=shard, mode="prefill", session=session, name=f"layer{layer}",
                workspace=workspace, examples=examples, cache_metadata=bindings,
                unit_scale=unit_scale, k_descale=k_descale,
            )
            session.tune()
            compiled = compile_forward(lambda: attn(source_in, cos, sin, metadata=meta, cache_metadata=bindings))
            compiled()
            session.freeze()
            graph = torch.cuda.CUDAGraph()
            try:
                with session.capture(), torch.cuda.graph(graph):
                    out = compiled()
                pool.clear_for_preparation()
                _poison_disposable(workspace, out)
                gc.collect()
                torch.cuda.synchronize()
                allocs = torch.cuda.memory_stats()["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs
                return out.clone()
            finally:
                graph.reset()

    out_nvfp4 = run_variant(nvfp4_cfg, "nvfp4", "nvfp4").float()
    out_fp8 = run_variant(base_cfg, "fp8", "fp8").float()
    out_bf16 = run_variant(bf16_cfg, "bf16", "bf16").float()
    for label, ref in (("bf16", out_bf16), ("fp8", out_fp8)):
        cos_sim = torch.nn.functional.cosine_similarity(out_nvfp4.flatten(), ref.flatten(), dim=0).item()
        rel_err = ((out_nvfp4 - ref).norm() / ref.norm().clamp_min(1e-6)).item()
        # Block-16 4-bit E2M1 KV quantization vs unquantized BF16/FP8 KV (~20 dB SNR).
        assert cos_sim > 0.99, f"PreparedAttention NVFP4 vs {label} cos={cos_sim:.6f}"
        assert rel_err < 0.12, f"PreparedAttention NVFP4 vs {label} rel_err={rel_err:.4f}"

    gc.collect()
    torch.cuda.empty_cache()
