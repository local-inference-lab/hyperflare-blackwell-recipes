# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 CUDA parity and graph-replay tests for Gemma 4 NVFP4 (nvfp4_4o6k) KV attention."""

from __future__ import annotations

from dataclasses import replace
import gc
import os

import pytest
import torch

from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.paged_state import NVFP4_BLOCK_SIZE, NVFP4_PAGE_TOKENS
from hyperflare_recipes.components.parallel import TensorParallelShard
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
    window: int,
) -> torch.Tensor:
    """Causal GQA SDPA reference with Gemma 4 unit attention scale (softmax_scale=1.0)."""
    q_len, hq, _ = q.shape
    kv_len, hkv, _ = k.shape
    repeat = hq // hkv
    kf = k.float().repeat_interleave(repeat, dim=1)
    vf = v.float().repeat_interleave(repeat, dim=1)
    scores = torch.einsum("qhd,khd->qhk", q.float(), kf)
    q_pos = torch.arange(start, start + q_len, device=q.device)[:, None]
    k_pos = torch.arange(kv_len, device=q.device)[None, :]
    dist = q_pos - k_pos
    mask = dist < 0
    if window >= 0:
        mask = mask | (dist > window)
    scores = scores.masked_fill(mask[:, None, :], float("-inf"))
    probs = scores.softmax(dim=-1)
    return torch.einsum("qhk,khd->qhd", probs, vf)


def _resolve_case(raw_fn, layer_kind: str, shard: TensorParallelShard):
    raw = raw_fn()
    target_cfg = replace(ModelConfig.from_dict(raw), kv_cache_dtype="nvfp4")
    if layer_kind == "global":
        layer = target_cfg.full_donor_layer
        reader_cfg = target_cfg
        window = -1
        donor_layer = target_cfg.full_donor_layer
    else:
        reader_cfg = DraftConfig.from_dict(_assistant_31b_raw(), target_cfg)
        layer = next(i for i in range(reader_cfg.num_layers) if not reader_cfg.is_sliding(i))
        window = -1
        donor_layer = target_cfg.full_donor_layer
    heads = reader_cfg.local_heads(shard)
    kv_heads = reader_cfg.local_kv_heads(layer, shard)
    dim = reader_cfg.layer_head_dim(layer)
    return target_cfg, reader_cfg, layer, donor_layer, window, heads, kv_heads, dim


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
    target_cfg, reader_cfg, layer, donor_layer, window, heads, kv_heads, dim = _resolve_case(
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
            mode=mode, width=width, window=window,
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

        graph = torch.cuda.CUDAGraph()
        try:
            with session.capture(), torch.cuda.graph(graph):
                actual = compiled()

            # Reset live pages and replay with fresh inputs under zero allocations.
            k_cache.copy_(init_k)
            k_scales.copy_(init_ks)
            v_cache.copy_(init_v)
            v_scales.copy_(init_vs)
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
        finally:
            graph.reset()

    k_deq = _dequantize_nvfp4_4o6k(k_cache, k_scales)
    v_deq = _dequantize_nvfp4_4o6k(v_cache, v_scales)
    for req, (p0, p1) in enumerate(((0, 1), (2, 3))):
        k_seq = torch.cat((k_deq[p0], k_deq[p1, :q_len]), dim=0)
        v_seq = torch.cat((v_deq[p0], v_deq[p1, :q_len]), dim=0)
        q_req = q_buf[req * q_len : (req + 1) * q_len]
        ref = _unit_scale_sdpa_reference(q_req, k_seq, v_seq, start=prefix_len, window=window)
        obs = observed[req * q_len : (req + 1) * q_len].float()
        cos = torch.nn.functional.cosine_similarity(obs.flatten(), ref.flatten(), dim=0).item()
        rel_err = ((obs - ref).norm() / ref.norm().clamp_min(1e-6)).item()
        if mode == "prefill":
            assert cos > 0.998, f"{layer_kind}/{mode} req {req} cos={cos:.6f}"
            assert rel_err < 0.05, f"{layer_kind}/{mode} req {req} rel_err={rel_err:.4f}"
        else:
            assert cos > 0.999, f"{layer_kind}/{mode} req {req} cos={cos:.6f}"
            assert rel_err < 0.02, f"{layer_kind}/{mode} req {req} rel_err={rel_err:.4f}"

    gc.collect()
    torch.cuda.empty_cache()
