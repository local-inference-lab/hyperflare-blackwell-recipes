# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Layer-2 CUDA and SM103 numerical parity tests for GLM-5 / GLM-5.3 Parallax."""

from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest
import torch
import triton

from hyperflare_recipes.components import moe_sm103, three_tier_moe
from hyperflare_recipes.components.fp8_indexer import (
    norm_rope_and_write_fp8_index_keys,
    rope_index_queries,
)
from hyperflare_recipes.components.glm_nsa_mla_sm103 import (
    GLM_NSA_HEADS,
    GLM_NSA_NOPE_DIM,
    GLM_NSA_PAGE_TOKENS,
    GLM_NSA_RECORD_BYTES,
    GLM_NSA_ROPE_DIM,
    Sm103GlmNsaPrefillSparseMLA,
    Sm103GlmNsaSparseMLA,
    apply_interleaved_rope_qk,
    apply_interleaved_rope_reference,
    compute_glm_dsa_inv_freq,
    dequantize_glm_nsa_records_cpu,
    write_glm_nsa_mla_cache,
)
from hyperflare_recipes.components.kuiper_megamoe import glm53_megamoe as mega_mod
from hyperflare_recipes.components.sm103_dflash2 import (
    Sm103DraftAttention,
    _sm103_dflash2_gqa_combine_kernel,
    _sm103_dflash2_gqa_splitk_kernel,
    dflash2_gqa_reference,
    sm103_dflash2_gqa,
)
from hyperflare_recipes.components.sm103_expert_mover import QUEUE_HEADER_BYTES
from hyperflare_recipes.components.sm103_mover_kernel import prepare as prepare_mover_kernel
from ignition.preparation.triton import prepare_triton

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an explicitly assigned CUDA GPU",
)

_MOVER_WORKER_RUNNING_OFF = 80
_MOVER_PREDICT_RING_OFF = 4544


def _require_sm103() -> torch.device:
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.fail("assign a CUDA device explicitly")
    if torch.cuda.get_device_capability(0) != (10, 3):
        pytest.skip("SM103 Parallax kernel test requires a GB300/B300 (SM103)")
    return torch.device("cuda", 0)


def _require_cuda() -> torch.device:
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.fail("assign a CUDA device explicitly")
    return torch.device("cuda", 0)


@torch.no_grad()
def test_glm53_route_mega_padding_invariance_and_pdl_cuda(tmp_path: Path):
    """Verify padded rows emit zero tiles/predict-ring -1 under PDL with zero race on active rows."""
    device = _require_sm103()
    rt = mega_mod.Glm53MegaRuntime(
        device=device,
        max_tokens=8,
        build_dir=tmp_path / "kuiper-megamoe",
    )

    torch.manual_seed(103)
    x_active = torch.randn((2, mega_mod.GLM53_HIDDEN), dtype=torch.bfloat16, device=device)
    x_padded = torch.cat(
        (x_active, torch.randn((2, mega_mod.GLM53_HIDDEN), dtype=torch.bfloat16, device=device) * 5.0),
        dim=0,
    ).contiguous()
    router_w = torch.randn((mega_mod.GLM53_EXPERTS, mega_mod.GLM53_HIDDEN), dtype=torch.bfloat16, device=device)
    bias = torch.randn((mega_mod.GLM53_EXPERTS,), dtype=torch.float32, device=device)
    a1_gscale = torch.tensor([1.0], dtype=torch.float32, device=device)
    global_to_r0 = torch.arange(mega_mod.GLM53_EXPERTS, dtype=torch.int32, device=device)
    live_slot_map = torch.where(
        global_to_r0 < 134,
        global_to_r0,
        torch.full_like(global_to_r0, -1),
    )
    layer_epoch = torch.zeros((2,), dtype=torch.int32, device=device)

    # Reference run: 2 active tokens with no padding.
    rt.launch_route(
        x=x_active,
        router_w=router_w,
        correction_bias=bias,
        a1_gscale=a1_gscale,
        layer=0,
        route_scale=2.5,
        flags=mega_mod.ROUTE_F_MEGA | mega_mod.ROUTE_F_DYNAMIC_MOVER,
        global_to_r0_map=global_to_r0,
        live_slot_map=live_slot_map,
        layer_epoch=layer_epoch,
        padding=None,
        pdl=True,
    )
    torch.cuda.synchronize(device)
    ref_tiles = rt.num_tiles.clone()
    ref_counts = rt.task_counts.clone()
    ref_src2dst = rt.src2dst[: 2 * mega_mod.GLM53_TOPK].clone()
    ref_gammas = rt.slot_gammas[: 2 * mega_mod.GLM53_TOPK].clone()

    # Padded run: 2 active + 2 padded rows with padding cast immediately preceding PDL launch
    # on the same stream (reproduces the PDL hazard guarded by pdl_wait() before reading a.padding).
    queue_hdr = torch.zeros((QUEUE_HEADER_BYTES,), dtype=torch.uint8, device=device)
    # Mark worker_running = 1 so route kernel populates predict_ring entry 0 for inspection.
    queue_hdr[_MOVER_WORKER_RUNNING_OFF : _MOVER_WORKER_RUNNING_OFF + 4].copy_(
        torch.tensor(list(struct.pack("<I", 1)), dtype=torch.uint8, device=device)
    )
    layer_epoch.zero_()
    valid_mask = torch.tensor([True, True, False, False], dtype=torch.bool, device=device)
    for _ in range(8):
        padding = (~valid_mask).to(torch.uint8).contiguous()
        rt.launch_route(
            x=x_padded,
            router_w=router_w,
            correction_bias=bias,
            a1_gscale=a1_gscale,
            layer=0,
            route_scale=2.5,
            flags=mega_mod.ROUTE_F_MEGA | mega_mod.ROUTE_F_DYNAMIC_MOVER,
            global_to_r0_map=global_to_r0,
            live_slot_map=live_slot_map,
            layer_epoch=layer_epoch,
            mover_queue_hdr=queue_hdr,
            padding=padding,
            pdl=True,
        )
        torch.cuda.synchronize(device)
        torch.testing.assert_close(rt.num_tiles, ref_tiles, rtol=0, atol=0)
        torch.testing.assert_close(rt.task_counts, ref_counts, rtol=0, atol=0)
        torch.testing.assert_close(rt.src2dst[: 2 * mega_mod.GLM53_TOPK], ref_src2dst, rtol=0, atol=0)
        torch.testing.assert_close(rt.slot_gammas[: 2 * mega_mod.GLM53_TOPK], ref_gammas, rtol=0, atol=0)
        assert (rt.src2dst[2 * mega_mod.GLM53_TOPK : 4 * mega_mod.GLM53_TOPK] == -1).all()

    # Check predict_ring entry 0: rows 0..1 carry valid r0 indices, padded rows 2..3 carry -1.
    entry0_bytes = bytes(queue_hdr[_MOVER_PREDICT_RING_OFF : _MOVER_PREDICT_RING_OFF + 16 + 4 * 8 * 2].cpu().tolist())
    routes = struct.unpack_from("<32h", entry0_bytes, 16)
    assert all(r >= 0 for r in routes[:16])
    assert all(r == -1 for r in routes[16:32])

    # All-padded batch emits zero tiles.
    all_pad = torch.ones((4,), dtype=torch.uint8, device=device)
    rt.launch_route(
        x=x_padded,
        router_w=router_w,
        correction_bias=bias,
        a1_gscale=a1_gscale,
        layer=0,
        route_scale=2.5,
        flags=mega_mod.ROUTE_F_MEGA | mega_mod.ROUTE_F_DYNAMIC_MOVER,
        global_to_r0_map=global_to_r0,
        live_slot_map=live_slot_map,
        layer_epoch=layer_epoch,
        padding=all_pad,
        pdl=True,
    )
    torch.cuda.synchronize(device)
    assert int(rt.num_tiles.sum().item()) == 0


@torch.no_grad()
def test_sm103_mover_selective_stage_direct_fallback_cuda(tmp_path: Path):
    """Verify selective staging falls back to direct mapped-host copy when worker_running == 0."""
    device = _require_sm103()
    ext = prepare_mover_kernel(tmp_path / "sm103-mover")

    num_host = 6
    max_staged = 4
    row_bytes = (256, 64, 128, 32)
    torch.manual_seed(17)
    host_planes = [
        torch.randint(0, 255, (num_host, rb), dtype=torch.uint8, device=device) for rb in row_bytes
    ]
    dst_planes = [
        torch.zeros((max_staged, rb), dtype=torch.uint8, device=device) for rb in row_bytes
    ]
    queue_hdr = torch.zeros((QUEUE_HEADER_BYTES,), dtype=torch.uint8, device=device)
    cold_src_experts = torch.tensor([5, 1, 3, -1], dtype=torch.int32, device=device)
    cold_active_count = torch.tensor([3], dtype=torch.int32, device=device)
    req_seq_out = torch.tensor([99], dtype=torch.int32, device=device)

    ext.launch_selective_stage_request(
        queue_hdr,
        0,
        dst_planes[0],
        dst_planes[1],
        dst_planes[2],
        dst_planes[3],
        cold_src_experts,
        cold_active_count,
        req_seq_out,
        max_staged,
        None,
        -1,
        host_planes[0],
        host_planes[1],
        host_planes[2],
        host_planes[3],
    )
    ext.launch_wait_stage_complete(queue_hdr, req_seq_out)
    torch.cuda.synchronize(device)

    assert int(req_seq_out.item()) == 0
    for hp, dp in zip(host_planes, dst_planes, strict=True):
        torch.testing.assert_close(dp[0], hp[5], rtol=0, atol=0)
        torch.testing.assert_close(dp[1], hp[1], rtol=0, atol=0)
        torch.testing.assert_close(dp[2], hp[3], rtol=0, atol=0)
        assert (dp[3] == 0).all()


@torch.no_grad()
def test_glm_nsa_mla_cache_and_rope_parity_cuda():
    """Verify CUDA interleaved RoPE and 656-byte GLM_NSA cache writer against CPU references."""
    device = _require_cuda()
    torch.manual_seed(42)
    rows, heads = 7, 16
    inv_freq = compute_glm_dsa_inv_freq(device=device)
    q_rope = torch.randn((rows, heads, 64), dtype=torch.bfloat16, device=device)
    k_rope = torch.randn((rows, 64), dtype=torch.bfloat16, device=device)
    positions = torch.tensor([0, 1, 63, 64, 1024, -1, 4095], dtype=torch.int32, device=device)

    q_cuda, k_cuda = apply_interleaved_rope_qk(q_rope, k_rope, positions, inv_freq)
    q_ref = apply_interleaved_rope_reference(q_rope.cpu(), positions.cpu(), inv_freq.cpu())
    k_ref = apply_interleaved_rope_reference(k_rope.cpu(), positions.cpu(), inv_freq.cpu())
    torch.testing.assert_close(q_cuda.cpu(), q_ref, rtol=0, atol=0)
    torch.testing.assert_close(k_cuda.cpu(), k_ref, rtol=0, atol=0)
    assert (q_cuda[5] == 0).all() and (k_cuda[5] == 0).all()

    latent = torch.randn((rows, 512), dtype=torch.bfloat16, device=device)
    slots = torch.tensor([3, 0, 11, 7, 2, -1, 9], dtype=torch.int64, device=device)
    cache_cuda = torch.full((16, GLM_NSA_RECORD_BYTES), 0xA5, dtype=torch.uint8, device=device)
    cache_cpu = cache_cuda.cpu().clone()

    write_glm_nsa_mla_cache(latent, k_cuda, slots, cache_cuda)
    write_glm_nsa_mla_cache(latent.cpu(), k_ref, slots.cpu(), cache_cpu)
    torch.cuda.synchronize(device)

    torch.testing.assert_close(cache_cuda.cpu(), cache_cpu, rtol=0, atol=0)
    deq_latent, deq_krope = dequantize_glm_nsa_records_cpu(cache_cuda.cpu())
    for row_idx, slot in enumerate(slots.tolist()):
        if slot < 0:
            continue
        torch.testing.assert_close(deq_krope[slot], k_ref[row_idx], rtol=0, atol=0)
        rel_err = (deq_latent[slot].float() - latent[row_idx].cpu().float()).norm() / (
            latent[row_idx].cpu().float().norm().clamp_min(1e-6)
        )
        assert float(rel_err.item()) < 0.04


@torch.no_grad()
def test_sm103_dflash2_gqa_parity_and_preallocated_cuda():
    """Verify CUDA sm103_dflash2_gqa parity and zero hot-path allocations with pre-warmed ops."""
    device = _require_cuda()
    torch.manual_seed(99)
    batch, block_size, window = 2, 8, 64
    num_heads, kv_heads, head_dim, split_k = 32, 8, 128, 4
    tokens = batch * block_size
    gqa_group = num_heads // kv_heads
    q_count = block_size * gqa_group

    query = torch.randn((tokens, num_heads, head_dim), dtype=torch.bfloat16, device=device)
    key = torch.randn((tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    value = torch.randn((tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    hist_k = torch.randn((batch, window, kv_heads, head_dim), dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
    hist_v = torch.randn((batch, window, kv_heads, head_dim), dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
    starts = torch.tensor([80, 12], dtype=torch.int32, device=device)  # row 0 wraps circular window
    state_rows = torch.tensor([0, 1], dtype=torch.int32, device=device)
    lengths = torch.tensor([6, 0], dtype=torch.int32, device=device)
    q_start = torch.tensor([0, 6], dtype=torch.int32, device=device)

    part_out = torch.empty((batch, kv_heads, split_k, q_count, head_dim), dtype=torch.float32, device=device)
    part_lse = torch.empty((batch, kv_heads, split_k, q_count), dtype=torch.float32, device=device)
    out = torch.empty_like(query)

    import math
    import triton

    block_q_pad = triton.next_power_of_2(max(16, q_count))
    softmax_scale_log2 = (1.0 / math.sqrt(head_dim)) * 1.4426950408889634
    splitk_op = prepare_triton(
        _sm103_dflash2_gqa_splitk_kernel,
        (
            query, key, value, hist_k, hist_v, starts, state_rows, lengths, q_start,
            part_out, part_lse,
            query.stride(0), query.stride(1), key.stride(0), key.stride(1),
            value.stride(0), value.stride(1),
            hist_k.stride(0), hist_k.stride(1), hist_k.stride(2),
            hist_v.stride(0), hist_v.stride(1), hist_v.stride(2),
            part_out.stride(0), part_out.stride(1), part_out.stride(2), part_out.stride(3),
            part_lse.stride(0), part_lse.stride(1), part_lse.stride(2),
            softmax_scale_log2,
        ),
        (batch, kv_heads, split_k),
        GQA_GROUP=gqa_group, BLOCK_SIZE=block_size, BLOCK_Q_PAD=block_q_pad,
        BLOCK_N=64, BLOCK_P=16, WINDOW=window, HEAD_DIM=head_dim, SPLIT_K=split_k,
        num_warps=4,
    )
    combine_op = prepare_triton(
        _sm103_dflash2_gqa_combine_kernel,
        (
            part_out, part_lse, lengths, q_start, out,
            part_out.stride(0), part_out.stride(1), part_out.stride(2), part_out.stride(3),
            part_lse.stride(0), part_lse.stride(1), part_lse.stride(2),
            out.stride(0), out.stride(1),
        ),
        (batch, kv_heads, block_size),
        GQA_GROUP=gqa_group, BLOCK_SIZE=block_size, HEAD_DIM=head_dim, SPLIT_K=split_k, num_warps=4,
    )

    # Warmup once, then verify zero GPU allocations on steady-state replay.
    sm103_dflash2_gqa(
        query, key, value, hist_k, hist_v, starts, state_rows, lengths, q_start,
        block_size=block_size, split_k=split_k,
        part_out=part_out, part_lse=part_lse, out=out,
        splitk_op=splitk_op, combine_op=combine_op,
    )
    torch.cuda.synchronize(device)
    alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
    actual = sm103_dflash2_gqa(
        query, key, value, hist_k, hist_v, starts, state_rows, lengths, q_start,
        block_size=block_size, split_k=split_k,
        part_out=part_out, part_lse=part_lse, out=out,
        splitk_op=splitk_op, combine_op=combine_op,
    )
    torch.cuda.synchronize(device)
    assert actual is out
    assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before

    ref = dflash2_gqa_reference(
        query.cpu(), key.cpu(), value.cpu(), hist_k.cpu(), hist_v.cpu(),
        starts.cpu(), state_rows.cpu(), lengths.cpu(), q_start.cpu(),
        block_size=block_size,
    )
    diff = actual.cpu().float() - ref.float()
    rel_l2 = float((diff.norm() / ref.float().norm().clamp_min(1e-6)).item())
    assert rel_l2 < 5e-3
    assert (actual[6:] == 0).all()

    # Functional capture path (part_out=None, part_lse=None, out=None) with pre-warmed ops also
    # achieves zero allocations during CUDA graph replay and matches reference identically.
    captured_out = torch.empty_like(query)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        res = sm103_dflash2_gqa(
            query, key, value, hist_k, hist_v, starts, state_rows, lengths, q_start,
            block_size=block_size, split_k=split_k,
            splitk_op=splitk_op, combine_op=combine_op,
        )
        captured_out.copy_(res)
    torch.cuda.synchronize(device)
    replay_alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
    captured_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == replay_alloc_before
    torch.testing.assert_close(captured_out, actual, rtol=0, atol=0)
    graph.reset()


@torch.no_grad()
def test_fp8_indexer_norm_rope_and_query_rope_parity_cuda():
    """Verify Blocker #4: race-free in-register key RoPE and non-aliasing query RoPE parity on CUDA."""
    device = _require_cuda()
    torch.manual_seed(404)
    rows = 16
    inv_freq = compute_glm_dsa_inv_freq(device=device)
    positions = torch.tensor([0, 1, 7, 31, 63, 64, 127, -1, 512, 1024, 2048, -1, 4095, 8192, 16384, 32767],
                             dtype=torch.int32, device=device)
    q = torch.randn((rows, 32, 128), dtype=torch.bfloat16, device=device)
    raw_k = torch.randn((rows, 128), dtype=torch.bfloat16, device=device)
    w = torch.randn((128,), dtype=torch.bfloat16, device=device)
    b = torch.randn((128,), dtype=torch.bfloat16, device=device)
    slots = torch.tensor([0, 1, 2, 3, 4, 5, 6, -1, 64, 65, 66, -1, 67, 68, 69, 70], dtype=torch.int64, device=device)

    with pytest.raises(ValueError, match="in-place aliasing"):
        rope_index_queries(q, positions, inv_freq, out=q)
    with pytest.raises(ValueError, match="in-place aliasing"):
        norm_rope_and_write_fp8_index_keys(
            raw_k, w, b, 1e-6, positions, inv_freq, slots,
            torch.zeros((2, 64 * 132), dtype=torch.uint8, device=device), out=raw_k,
        )

    q_ref = rope_index_queries(q.cpu(), positions.cpu(), inv_freq.cpu())
    cache_ref = torch.zeros((2, 64 * 132), dtype=torch.uint8)
    k_ref = norm_rope_and_write_fp8_index_keys(
        raw_k.cpu(), w.cpu(), b.cpu(), 1e-6, positions.cpu(), inv_freq.cpu(), slots.cpu(), cache_ref
    )

    first_q = None
    first_k = None
    first_cache = None
    for _ in range(8):
        q_cuda = rope_index_queries(q, positions, inv_freq)
        cache_cuda = torch.zeros((2, 64 * 132), dtype=torch.uint8, device=device)
        k_out = torch.empty_like(raw_k)
        norm_rope_and_write_fp8_index_keys(
            raw_k, w, b, 1e-6, positions, inv_freq, slots, cache_cuda, out=k_out
        )
        cache_no_out = torch.zeros((2, 64 * 132), dtype=torch.uint8, device=device)
        ret_none = norm_rope_and_write_fp8_index_keys(
            raw_k, w, b, 1e-6, positions, inv_freq, slots, cache_no_out
        )
        torch.cuda.synchronize(device)
        assert ret_none is None
        # Repeated launches must be bit-exact (proving zero WAR data race) and WRITE_OUT=False must match True.
        torch.testing.assert_close(cache_cuda.cpu(), cache_no_out.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(q_cuda[:, :, 64:].cpu(), q[:, :, 64:].cpu(), rtol=0, atol=0)
        assert (q_cuda[7, :, :64] == 0).all() and (q_cuda[11, :, :64] == 0).all()
        assert (k_out[7, :64] == 0).all() and (k_out[11, :64] == 0).all()
        if first_q is None:
            first_q, first_k, first_cache = q_cuda.cpu().clone(), k_out.cpu().clone(), cache_cuda.cpu().clone()
        else:
            torch.testing.assert_close(q_cuda.cpu(), first_q, rtol=0, atol=0)
            torch.testing.assert_close(k_out.cpu(), first_k, rtol=0, atol=0)
            torch.testing.assert_close(cache_cuda.cpu(), first_cache, rtol=0, atol=0)
        torch.testing.assert_close(q_cuda.cpu().float(), q_ref.float(), rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(k_out.cpu().float(), k_ref.float(), rtol=1e-2, atol=1e-2)
        # Verify FP8-dequantized cache entries agree with CPU reference (tolerating 1-ULP rsqrt/cos rounding).
        deq_cuda = cache_cuda.cpu()[:, : 64 * 128].view(2, 64, 128).view(torch.float8_e4m3fn).float() * (
            cache_cuda.cpu()[:, 64 * 128 :].view(torch.float32).view(2, 64, 1)
        )
        deq_ref = cache_ref[:, : 64 * 128].view(2, 64, 128).view(torch.float8_e4m3fn).float() * (
            cache_ref[:, 64 * 128 :].view(torch.float32).view(2, 64, 1)
        )
        torch.testing.assert_close(deq_cuda, deq_ref, rtol=2e-2, atol=2e-2)


@torch.no_grad()
def test_moe_sm103_transient_nvfp4_prepare_cuda(monkeypatch):
    """Carry-over CUDA parity test for moe_sm103.py persistent=False transient allocation."""
    device = _require_sm103()
    persistent_calls = {"empty": 0, "zeros": 0}
    orig_empty = moe_sm103.persistent_empty
    orig_zeros = moe_sm103.persistent_zeros

    def spy_empty(*args, **kwargs):
        persistent_calls["empty"] += 1
        return orig_empty(*args, **kwargs)

    def spy_zeros(*args, **kwargs):
        persistent_calls["zeros"] += 1
        return orig_zeros(*args, **kwargs)

    monkeypatch.setattr(moe_sm103, "persistent_empty", spy_empty)
    monkeypatch.setattr(moe_sm103, "persistent_zeros", spy_zeros)

    torch.manual_seed(129)
    experts, hidden, inter = 4, 256, 256
    w13_base = torch.randint(0, 255, (experts, 2 * inter, hidden // 2), dtype=torch.uint8, device=device)
    s13_base = torch.randint(1, 120, (experts, 2 * inter, hidden // 16), dtype=torch.uint8, device=device)
    w2_base = torch.randint(0, 255, (experts, hidden, inter // 2), dtype=torch.uint8, device=device)
    s2_base = torch.randint(1, 120, (experts, hidden, inter // 16), dtype=torch.uint8, device=device)
    vecs = (
        torch.full((experts,), 1.5, dtype=torch.float32),
        torch.full((experts,), 0.75, dtype=torch.float32),
        torch.full((experts,), 0.5, dtype=torch.float32),
        torch.full((experts,), 1.25, dtype=torch.float32),
    )

    trt_transient = moe_sm103.prepare_trtllm_nvfp4_experts(
        w13_base.clone(), s13_base.clone(), w2_base.clone(), s2_base.clone(),
        vecs, swiglu_limit=7.0, persistent=False,
    )
    assert persistent_calls == {"empty": 0, "zeros": 0}

    trt_persistent = moe_sm103.prepare_trtllm_nvfp4_experts(
        w13_base.clone(), s13_base.clone(), w2_base.clone(), s2_base.clone(),
        vecs, swiglu_limit=7.0, persistent=True,
    )
    assert persistent_calls["empty"] > 0 and persistent_calls["zeros"] == 1
    for field in (
        "w13", "w13_scale", "w2", "w2_scale", "input_global_scale",
        "output1_scale", "output1_gate_scale", "output2_scale",
        "gate_alpha", "gate_beta", "clamp_limit",
    ):
        a = getattr(trt_transient, field)
        b = getattr(trt_persistent, field)
        torch.testing.assert_close(
            a.view(torch.uint8) if a.dtype == torch.float8_e4m3fn else a,
            b.view(torch.uint8) if b.dtype == torch.float8_e4m3fn else b,
            rtol=0,
            atol=0,
        )

    persistent_calls["empty"] = 0
    persistent_calls["zeros"] = 0
    cute_transient = moe_sm103.prepare_cute_w4a16_experts(
        w13_base.clone(), s13_base.clone(), w2_base.clone(), s2_base.clone(),
        vecs[0], vecs[1], persistent=False,
    )
    assert persistent_calls == {"empty": 0, "zeros": 0}

    cute_persistent = moe_sm103.prepare_cute_w4a16_experts(
        w13_base.clone(), s13_base.clone(), w2_base.clone(), s2_base.clone(),
        vecs[0], vecs[1], persistent=True,
    )
    assert persistent_calls["empty"] > 0
    for field in ("w13", "w13_scale", "w13_alpha", "w2", "w2_scale", "w2_alpha"):
        torch.testing.assert_close(getattr(cute_transient, field), getattr(cute_persistent, field), rtol=0, atol=0)


def _glm_nsa_sparse_mla_reference_cpu(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    cache_u8: torch.Tensor,
    selected: torch.Tensor,
    lengths: torch.Tensor,
    *,
    softmax_scale: float,
) -> torch.Tensor:
    """Pure FP32 CPU reference for 656-byte GLM_NSA sparse MLA over dequantized records."""
    deq_latent, deq_krope = dequantize_glm_nsa_records_cpu(cache_u8.cpu())
    rows, heads, _ = q_nope.shape
    out = torch.zeros((rows, heads, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16)
    for r in range(rows):
        count = int(lengths[r].item())
        if count <= 0:
            continue
        slots = selected[r, :count].cpu().long()
        valid = slots >= 0
        slots = slots[valid]
        if slots.numel() == 0:
            continue
        k_n = deq_latent[slots].float()  # [K, 512]
        k_r = deq_krope[slots].float()   # [K, 64]
        scores = (q_nope[r].cpu().float() @ k_n.t() + q_rope[r].cpu().float() @ k_r.t()) * softmax_scale
        probs = torch.softmax(scores, dim=-1)
        out[r] = (probs @ k_n).to(torch.bfloat16)
    return out


def _map_logical_to_phys_cpu(sel: torch.Tensor, page_table: torch.Tensor) -> torch.Tensor:
    sel_cpu = sel.cpu().long()
    pt_cpu = page_table.cpu().long()
    safe_log = sel_cpu.clamp_min(0)
    page_col = safe_log // GLM_NSA_PAGE_TOKENS
    in_table = (sel_cpu >= 0) & (page_col < pt_cpu.shape[1])
    safe_col = page_col.clamp(0, pt_cpu.shape[1] - 1)
    phys_page = pt_cpu.gather(1, safe_col)
    valid = in_table & (phys_page >= 0)
    return torch.where(valid, phys_page * GLM_NSA_PAGE_TOKENS + (safe_log % GLM_NSA_PAGE_TOKENS), -1).to(torch.int32)


@torch.no_grad()
def test_glm_nsa_sparse_mla_decode_and_prefill_parity_cuda():
    """Layer-2 SM103 parity for Sm103GlmNsaSparseMLA (Triton + Cake decode, physical & fused paged) and prefill."""
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = _require_sm103()
    torch.manual_seed(656)
    num_pages = 3
    total_slots = num_pages * GLM_NSA_PAGE_TOKENS
    scale = 0.0625

    cache = torch.zeros((num_pages, GLM_NSA_PAGE_TOKENS, GLM_NSA_RECORD_BYTES), dtype=torch.uint8, device=device)
    latents = torch.randn((total_slots, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device) * 0.5
    k_rope = torch.randn((total_slots, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16, device=device) * 0.5
    slots_all = torch.arange(total_slots, dtype=torch.int64, device=device)
    write_glm_nsa_mla_cache(latents, k_rope, slots_all, cache)

    # 1a) Decode Triton split-K (physical slots, page_table=None).
    dec_rows, width = 4, 32
    q_nope_d = torch.randn((dec_rows, GLM_NSA_HEADS, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device) * 0.25
    q_rope_d = torch.randn((dec_rows, GLM_NSA_HEADS, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16, device=device) * 0.25
    sel_d = torch.randint(0, total_slots, (dec_rows, width), dtype=torch.int32, device=device)
    lens_d = torch.tensor([32, 17, 1, 0], dtype=torch.int32, device=device)
    out_d_ex = torch.empty((dec_rows, GLM_NSA_HEADS, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device)

    # 1b) Decode Triton split-K with fused page_table lookup (non-identity pages, -1 page entry, -1 and OOB logical idx).
    pt_d = torch.tensor([[2, 0, 1], [1, -1, 0], [0, 2, -1], [2, 1, 0]], dtype=torch.int32, device=device)
    sel_d_log = torch.randint(0, total_slots, (dec_rows, width), dtype=torch.int32, device=device)
    sel_d_log[0, 3] = -1
    sel_d_log[1, 5] = total_slots + 17  # OOB logical position must mask to -1
    out_dp_ex = torch.empty_like(out_d_ex)

    # 1c) Decode Cake path (rows=8 > TRITON_ROWS) with fused page_table lookup in _gather_glm_nsa_records.
    cake_rows = 8
    q_nope_c = torch.randn((cake_rows, GLM_NSA_HEADS, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device) * 0.25
    q_rope_c = torch.randn((cake_rows, GLM_NSA_HEADS, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16, device=device) * 0.25
    pt_c = torch.tensor(
        [[2, 0, 1], [1, 2, -1], [0, -1, 2], [2, 1, 0], [1, 0, 2], [0, 1, 2], [2, -1, 1], [0, 1, 2]],
        dtype=torch.int32,
        device=device,
    )
    sel_c_log = torch.randint(0, total_slots, (cake_rows, width), dtype=torch.int32, device=device)
    sel_c_log[0, 4] = -1
    sel_c_log[2, 7] = total_slots + 9  # OOB logical position must mask to -1
    lens_c = torch.tensor([32, 24, 16, 12, 8, 4, 1, 0], dtype=torch.int32, device=device)
    out_c_ex = torch.empty((cake_rows, GLM_NSA_HEADS, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device)

    session = RecordedPreparationSession(
        compile_workers=1,
        autotune_effort="off",
        tuning_replica=None,
        native_dense_activations=False,
        lock_gpu_clocks=False,
        device=device,
        checkpoint="test-glm-nsa-mla",
        workload_schema="test",
        numerical_policy="default",
        coordinator=None,
    )
    with session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        dec_op = Sm103GlmNsaSparseMLA(
            q_nope_d,
            q_rope_d,
            cache,
            sel_d,
            lens_d,
            lens_d,
            out_d_ex,
            softmax_scale=scale,
            session=session,
            name="test.dec_mla",
            workspace=arena,
        ).functional(session=session)
        dec_paged_op = Sm103GlmNsaSparseMLA(
            q_nope_d,
            q_rope_d,
            cache,
            sel_d_log,
            lens_d,
            lens_d,
            out_dp_ex,
            softmax_scale=scale,
            page_table=pt_d,
            session=session,
            name="test.dec_paged_mla",
            workspace=arena,
        ).functional(session=session)
        dec_cake_op = Sm103GlmNsaSparseMLA(
            q_nope_c,
            q_rope_c,
            cache,
            sel_c_log,
            lens_c,
            lens_c,
            out_c_ex,
            softmax_scale=scale,
            page_table=pt_c,
            session=session,
            name="test.dec_cake_mla",
            workspace=arena,
        ).functional(session=session)

        # 2) Prefill path (Sm103GlmNsaPrefillSparseMLA Cake backend, functional mode).
        pref_rows = 8
        q_nope_p = torch.randn((pref_rows, GLM_NSA_HEADS, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device) * 0.25
        q_rope_p = torch.randn((pref_rows, GLM_NSA_HEADS, GLM_NSA_ROPE_DIM), dtype=torch.bfloat16, device=device) * 0.25
        table = torch.tensor([2, 0], dtype=torch.int32, device=device)  # non-identity page order
        end = torch.tensor([2 * GLM_NSA_PAGE_TOKENS], dtype=torch.int64, device=device)
        sel_p = torch.randint(0, 2 * GLM_NSA_PAGE_TOKENS, (pref_rows, width), dtype=torch.int32, device=device)
        lens_p = torch.tensor([32, 24, 16, 8, 4, 2, 1, 0], dtype=torch.int32, device=device)
        out_p_ex = torch.empty((pref_rows, GLM_NSA_HEADS, GLM_NSA_NOPE_DIM), dtype=torch.bfloat16, device=device)
        pref_op = Sm103GlmNsaPrefillSparseMLA(
            q_nope_p,
            q_rope_p,
            cache,
            sel_p,
            lens_p,
            table,
            end,
            out_p_ex,
            softmax_scale=scale,
            session=session,
            name="test.pref_mla",
            workspace=arena,
        ).functional(session=session)
        session.tune(show_progress=False)
        session.freeze()

        actual_d = dec_op(q_nope_d, q_rope_d, sel_d, lens_d, lens_d)
        actual_dp = dec_paged_op(q_nope_d, q_rope_d, sel_d_log, lens_d, lens_d, page_table=pt_d)
        actual_c = dec_cake_op(q_nope_c, q_rope_c, sel_c_log, lens_c, lens_c, page_table=pt_c)
        actual_p = pref_op(q_nope_p, q_rope_p, sel_p, lens_p, table, end)
        torch.cuda.synchronize(device)

    ref_d = _glm_nsa_sparse_mla_reference_cpu(q_nope_d, q_rope_d, cache, sel_d, lens_d, softmax_scale=scale)
    diff_d = actual_d.cpu().float() - ref_d.float()
    rel_d = float((diff_d.norm() / ref_d.float().norm().clamp_min(1e-6)).item())
    assert rel_d < 3e-2
    assert (actual_d[3] == 0).all()

    ref_dp = _glm_nsa_sparse_mla_reference_cpu(
        q_nope_d, q_rope_d, cache, _map_logical_to_phys_cpu(sel_d_log, pt_d), lens_d, softmax_scale=scale
    )
    diff_dp = actual_dp.cpu().float() - ref_dp.float()
    rel_dp = float((diff_dp.norm() / ref_dp.float().norm().clamp_min(1e-6)).item())
    assert rel_dp < 3e-2
    assert (actual_dp[3] == 0).all()

    ref_c = _glm_nsa_sparse_mla_reference_cpu(
        q_nope_c, q_rope_c, cache, _map_logical_to_phys_cpu(sel_c_log, pt_c), lens_c, softmax_scale=scale
    )
    diff_c = actual_c.cpu().float() - ref_c.float()
    rel_c = float((diff_c.norm() / ref_c.float().norm().clamp_min(1e-6)).item())
    assert rel_c < 3e-2
    assert (actual_c[7] == 0).all()

    # Map logical prefill positions through `table` into physical slots for CPU reference.
    phys_sel_p = table.cpu()[(sel_p.cpu().long() // GLM_NSA_PAGE_TOKENS)] * GLM_NSA_PAGE_TOKENS + (
        sel_p.cpu().long() % GLM_NSA_PAGE_TOKENS
    )
    ref_p = _glm_nsa_sparse_mla_reference_cpu(
        q_nope_p, q_rope_p, cache, phys_sel_p.to(torch.int32), lens_p, softmax_scale=scale
    )
    diff_p = actual_p.cpu().float() - ref_p.float()
    rel_p = float((diff_p.norm() / ref_p.float().norm().clamp_min(1e-6)).item())
    assert rel_p < 3e-2
    assert (actual_p[7] == 0).all()


@torch.no_grad()
def test_sm103_draft_attention_functional_graph_replay_cuda():
    """Verify Sm103DraftAttention functional CUDA graph capture replays with zero allocations."""
    from types import SimpleNamespace

    from hyperflare_recipes.components.dflash2 import DraftScratch, _draft_templates
    from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry
    from hyperflare_recipes.components.paged_state import PagedStateStorage
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from ignition.components.state import StateLayout
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = _require_sm103()
    torch.manual_seed(202)
    batch, block, window = 2, 8, 64
    tokens = batch * block
    hidden, heads, kv_heads, head_dim = 512, 32, 8, 128

    attn_cfg = DraftAttentionGeometry(
        heads=heads,
        kv_heads=kv_heads,
        key_dim=head_dim,
        value_dim=head_dim,
        rotary_dim=head_dim,
        theta=10000.0,
        window=window,
    )
    cfg = SimpleNamespace(
        attention=attn_cfg,
        block_size=block,
        text={
            "hidden_size": hidden,
            "intermediate_size": hidden * 2,
            "vocab_size": 1024,
            "rms_norm_eps": 1e-6,
            "dflash_config": {"conv_kernel_size": 4, "conv_group_size": 16},
        },
        target_layers=(0,),
    )
    shard = TensorParallelShard(0, 1)
    qkv_out = heads * head_dim + 2 * kv_heads * head_dim
    weights = SimpleNamespace(
        qkv=torch.randn((qkv_out, hidden), dtype=torch.bfloat16, device=device) * 0.02,
        output=torch.randn((hidden, heads * head_dim), dtype=torch.bfloat16, device=device) * 0.02,
        query_norm=torch.ones((head_dim,), dtype=torch.bfloat16, device=device),
        key_norm=torch.ones((head_dim,), dtype=torch.bfloat16, device=device),
    )

    layout = StateLayout.from_specs((
        ("draft0.key", (window, kv_heads, head_dim), torch.float8_e4m3fn),
        ("draft0.value", (window, kv_heads, head_dim), torch.float8_e4m3fn),
    ))
    pool = PagedStateStorage.allocate(layout, (), batch + 1, 1, device)
    pool.region("draft0.key").copy_(
        torch.randn((batch + 1, window, kv_heads, head_dim), dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
    )
    pool.region("draft0.value").copy_(
        torch.randn((batch + 1, window, kv_heads, head_dim), dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
    )

    scratch = DraftScratch.allocate(cfg, shard, tokens, device=device, block_size=block)
    templates = _draft_templates(cfg, shard, scratch, device)
    metadata = SimpleNamespace(
        starts=torch.tensor([72, 8], dtype=torch.int32, device=device),
        state_rows=torch.tensor([0, 1], dtype=torch.int32, device=device),
        lengths=torch.tensor([6, 4], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, 8], dtype=torch.int32, device=device),
        positions=torch.arange(tokens, dtype=torch.int32, device=device),
    )
    source = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)

    session = RecordedPreparationSession(
        compile_workers=1,
        autotune_effort="off",
        tuning_replica=None,
        native_dense_activations=False,
        lock_gpu_clocks=False,
        device=device,
        checkpoint="test-sm103-dflash2-attn",
        workload_schema="test",
        numerical_policy="default",
        coordinator=None,
    )
    with session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        attn = Sm103DraftAttention(
            0,
            weights,
            source,
            cfg,
            shard,
            templates,
            metadata,
            pool,
            runtime=None,
            coordinator=None,
            session=session,
            name="test.draft0",
            workspace=arena,
        ).functional()
        session.tune(show_progress=False)

        eager = attn(source, metadata)
        torch.cuda.synchronize(device)
        assert eager.shape == (tokens, hidden) and torch.isfinite(eager).all()

        captured = torch.empty_like(eager)
        graph = torch.cuda.CUDAGraph()
        try:
            with session.capture(), torch.cuda.graph(graph):
                captured.copy_(attn(source, metadata))
            torch.cuda.synchronize(device)
            session.freeze()

            alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            captured.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before
            torch.testing.assert_close(captured, eager, rtol=0, atol=0)
        finally:
            graph.reset()


@torch.no_grad()
def test_speculative_round_predict_ring_layer_idx_alignment_cuda(tmp_path: Path):
    """Verify Blocker #1 on SM103 hardware: PreparedThreeTierMoE -> MegaMoE writes mover_layer_idx to predict_ring."""
    from hyperflare_recipes.components.three_tier_moe import (
        GraceTier3Experts,
        KuiperDynamicTier,
        PreparedThreeTierMoE,
    )
    from hyperflare_recipes.components.weights import MLPWeights
    from hyperflare_recipes.recipes.glm5.weights import ThreeTierMoEWeights
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = _require_sm103()
    rt = mega_mod.Glm53MegaRuntime(
        device=device,
        max_tokens=8,
        build_dir=tmp_path / "kuiper-megamoe",
    )

    # Mirror a target layer under PreparedSpeculativeRound (w=3): layer_idx=20, mover_layer_idx=17,
    # intentionally passing a distinct moe_step_idx=19 to prove Mode 1 binds dyn.mover_layer_idx.
    expected_mover_layer = 17
    torch.manual_seed(303)
    x = torch.randn((3, mega_mod.GLM53_HIDDEN), dtype=torch.bfloat16, device=device)
    router_w = torch.randn((mega_mod.GLM53_EXPERTS, mega_mod.GLM53_HIDDEN), dtype=torch.bfloat16, device=device)
    bias = torch.randn((mega_mod.GLM53_EXPERTS,), dtype=torch.float32, device=device)
    a1_gscale = torch.tensor([1.0], dtype=torch.float32, device=device)
    global_to_r0 = torch.arange(mega_mod.GLM53_EXPERTS, dtype=torch.int32, device=device)
    live_slot_map = torch.where(
        global_to_r0 < 134,
        global_to_r0,
        torch.full_like(global_to_r0, -1),
    )
    layer_epoch = torch.zeros((2,), dtype=torch.int32, device=device)
    queue_hdr = torch.zeros((QUEUE_HEADER_BYTES,), dtype=torch.uint8, device=device)
    queue_hdr[_MOVER_WORKER_RUNNING_OFF : _MOVER_WORKER_RUNNING_OFF + 4].copy_(
        torch.tensor(list(struct.pack("<I", 1)), dtype=torch.uint8, device=device)
    )

    # Minimal 1-slot TRT-LLM tensors so MegaWeightsView builds real TMA descriptors for the binding check.
    h, inter = mega_mod.GLM53_HIDDEN, mega_mod.GLM53_INTER
    one_sc = torch.ones((1,), dtype=torch.float32, device=device)
    trt_stub = moe_sm103.TrtllmNvfp4Experts(
        w13=torch.zeros((1, 2 * inter, h // 2), dtype=torch.uint8, device=device),
        w13_scale=torch.zeros((1, 2 * inter, h // 16), dtype=torch.float8_e4m3fn, device=device),
        w2=torch.zeros((1, h, inter // 2), dtype=torch.uint8, device=device),
        w2_scale=torch.zeros((1, h, inter // 16), dtype=torch.float8_e4m3fn, device=device),
        input_global_scale=a1_gscale,
        output1_scale=one_sc,
        output1_gate_scale=one_sc,
        output2_scale=one_sc,
        gate_alpha=one_sc,
        gate_beta=None,
        clamp_limit=one_sc,
    )
    dyn = KuiperDynamicTier(
        global_to_r0_map=global_to_r0,
        live_slot_map=live_slot_map,
        slot_owner=torch.arange(135, dtype=torch.int32, device=device),
        layer_epoch=layer_epoch,
        host_scalars=torch.zeros((mega_mod.GLM53_EXPERTS, 3), dtype=torch.float32, device=device),
        host_planes=(torch.zeros((1,), dtype=torch.uint8, device=device),) * 4,
        plane_row_bytes=(1, 1, 1, 1),
        num_r0_experts=mega_mod.GLM53_EXPERTS,
        num_hbm_slots=135,
        num_host_experts=mega_mod.GLM53_EXPERTS,
        max_cold=122,
        mover_layer_idx=expected_mover_layer,
        queue_header=queue_hdr,
    )
    shared_w = MLPWeights(
        gate_up=torch.zeros((2 * inter, h), dtype=torch.bfloat16, device=device),
        down=torch.zeros((h, inter), dtype=torch.bfloat16, device=device),
    )
    moe_w = ThreeTierMoEWeights(
        router=router_w,
        correction_bias=bias,
        shared=shared_w,
        tier1_hbm=trt_stub,
        tier3_grace=GraceTier3Experts(
            cute=None,
            trtllm=trt_stub,
            grace_preformatted_trtllm=True,
        ),
        tier_maps=(global_to_r0, global_to_r0),
        shared_intermediate_size=inter,
        placement=None,
        dynamic_tier=dyn,
    )
    session = RecordedPreparationSession(
        compile_workers=1,
        autotune_effort="off",
        tuning_replica=None,
        native_dense_activations=False,
        lock_gpu_clocks=False,
        device=device,
        checkpoint="test-mega-layer-idx",
        workload_schema="test",
        numerical_policy="default",
        coordinator=None,
    )
    with session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        prepared_moe = PreparedThreeTierMoE(
            layer_idx=20,
            moe_step_idx=expected_mover_layer + 2,
            source=x,
            weights=moe_w,
            mega_runtime=rt,
            session=session,
            name="test.spec_w3_layer20",
            workspace=arena,
        )
        session.tune(show_progress=False)

    assert prepared_moe.mega_layer is not None
    assert prepared_moe.mega_layer.moe_step_idx == expected_mover_layer

    rt.launch_route(
        x=x,
        router_w=router_w,
        correction_bias=bias,
        a1_gscale=a1_gscale,
        layer=prepared_moe.mega_layer.moe_step_idx,
        route_scale=2.5,
        flags=mega_mod.ROUTE_F_MEGA | mega_mod.ROUTE_F_DYNAMIC_MOVER,
        global_to_r0_map=global_to_r0,
        live_slot_map=live_slot_map,
        layer_epoch=layer_epoch,
        mover_queue_hdr=queue_hdr,
        pdl=True,
    )
    torch.cuda.synchronize(device)

    entry0_hdr = bytes(queue_hdr[_MOVER_PREDICT_RING_OFF : _MOVER_PREDICT_RING_OFF + 16].cpu().tolist())
    recorded_layer = struct.unpack_from("<I", entry0_hdr, 4)[0]
    assert recorded_layer == expected_mover_layer


@torch.no_grad()
def test_glm53_route_and_mega_moe_end_to_end_and_mover_swap_cuda(tmp_path: Path):
    """Layer-2 SM103 test for launch_route + launch_mega & flare::glm53_nvfp4_megamoe across HBM/Grace + mover swaps."""
    device = _require_sm103()
    h, inter, num_experts, top_k = (
        mega_mod.GLM53_HIDDEN,
        mega_mod.GLM53_INTER,
        mega_mod.GLM53_EXPERTS,
        mega_mod.GLM53_TOPK,
    )
    rt = mega_mod.Glm53MegaRuntime(
        device=device,
        max_tokens=16,
        build_dir=tmp_path / "kuiper-megamoe",
    )

    _e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=device,
    )

    def _dequant_nvfp4_f32(
        packed: torch.Tensor,
        scales_e4m3: torch.Tensor,
        gscale: float | torch.Tensor,
    ) -> torch.Tensor:
        rows, half_cols = packed.shape
        cols = half_cols * 2
        lo = packed & 0x0F
        hi = (packed >> 4) & 0x0F
        vals = torch.stack((_e2m1_lut[lo.long()], _e2m1_lut[hi.long()]), dim=-1).reshape(rows, cols // 16, 16)
        gs = torch.as_tensor(gscale, dtype=torch.float32, device=packed.device).reshape(())
        return (vals * (scales_e4m3.to(torch.float32)[:, :, None] * gs)).reshape(rows, cols)

    torch.manual_seed(5301)
    num_active = 8
    w13_list, s13_list, w2_list, s2_list, g13_list, g2_list = [], [], [], [], [], []
    up_ref_list, gate_ref_list, down_ref_list = [], [], []
    up_f32_list, gate_f32_list, down_f32_list = [], [], []
    for _ in range(num_active):
        up_bf16 = torch.randn((inter, h), dtype=torch.bfloat16, device=device) * 0.03
        gate_bf16 = torch.randn((inter, h), dtype=torch.bfloat16, device=device) * 0.03
        down_bf16 = torch.randn((h, inter), dtype=torch.bfloat16, device=device) * 0.03
        w13_i, s13_i, w2_i, s2_i, g13_i, g2_i = three_tier_moe.quantize_bf16_expert_2d(
            up_bf16, gate_bf16, down_bf16
        )
        w13_list.append(w13_i)
        s13_list.append(s13_i)
        w2_list.append(w2_i)
        s2_list.append(s2_i)
        g13_list.append(g13_i)
        g2_list.append(g2_i)

        w13_deq = three_tier_moe.dequantize_nvfp4_matrix_cpu(w13_i, s13_i, g13_i).float()
        w2_deq = three_tier_moe.dequantize_nvfp4_matrix_cpu(w2_i, s2_i, g2_i).float()
        up_ref_list.append(w13_deq[:inter])
        gate_ref_list.append(w13_deq[inter:])
        down_ref_list.append(w2_deq)

        w13_f32 = _dequant_nvfp4_f32(w13_i, s13_i, g13_i)
        w2_f32 = _dequant_nvfp4_f32(w2_i, s2_i, g2_i)
        up_f32_list.append(w13_f32[:inter])
        gate_f32_list.append(w13_f32[inter:])
        down_f32_list.append(w2_f32)

    w13_all = torch.stack(w13_list, dim=0).contiguous()
    s13_all = torch.stack(s13_list, dim=0).contiguous()
    w2_all = torch.stack(w2_list, dim=0).contiguous()
    s2_all = torch.stack(s2_list, dim=0).contiguous()
    g13_all = torch.tensor(g13_list, dtype=torch.float32, device=device)
    g2_all = torch.tensor(g2_list, dtype=torch.float32, device=device)
    a1_val = 1.25
    a1_gscale = torch.tensor([a1_val], dtype=torch.float32, device=device)
    a2_all = torch.linspace(0.8, 1.8, num_active, dtype=torch.float32, device=device)

    # 8 host experts (r0=0..7) and 5 HBM slots (slots 0..3 active for r0=0..3, slot 4 spare).
    host_trtllm = moe_sm103.prepare_trtllm_nvfp4_experts(
        w13_all.clone(),
        s13_all.clone().view(torch.uint8),
        w2_all.clone(),
        s2_all.clone().view(torch.uint8),
        (g13_all, g2_all, torch.full((num_active,), a1_val, dtype=torch.float32, device=device), a2_all),
        persistent=False,
    )
    hbm_trtllm = moe_sm103.prepare_trtllm_nvfp4_experts(
        torch.cat((w13_all[:4], torch.zeros_like(w13_all[:1])), dim=0).contiguous(),
        torch.cat((s13_all[:4].view(torch.uint8), torch.zeros_like(s13_all[:1].view(torch.uint8))), dim=0).contiguous(),
        torch.cat((w2_all[:4], torch.zeros_like(w2_all[:1])), dim=0).contiguous(),
        torch.cat((s2_all[:4].view(torch.uint8), torch.zeros_like(s2_all[:1].view(torch.uint8))), dim=0).contiguous(),
        (
            torch.cat((g13_all[:4], torch.ones((1,), dtype=torch.float32, device=device)), dim=0),
            torch.cat((g2_all[:4], torch.ones((1,), dtype=torch.float32, device=device)), dim=0),
            torch.full((5,), a1_val, dtype=torch.float32, device=device),
            torch.cat((a2_all[:4], torch.ones((1,), dtype=torch.float32, device=device)), dim=0),
        ),
        persistent=False,
    )

    weights_view = mega_mod.MegaWeightsView(
        rt,
        w13=hbm_trtllm.w13,
        s13=hbm_trtllm.w13_scale,
        w2=hbm_trtllm.w2,
        s2=hbm_trtllm.w2_scale,
        output1_scale=hbm_trtllm.output1_scale,
        output1_gate_scale=hbm_trtllm.output1_gate_scale,
        output2_scale=hbm_trtllm.output2_scale,
        host=(
            host_trtllm.w13,
            host_trtllm.w13_scale,
            host_trtllm.w2,
            host_trtllm.w2_scale,
            host_trtllm.output1_scale,
            host_trtllm.output1_gate_scale,
            host_trtllm.output2_scale,
        ),
    )

    # Bias router so every token selects all 8 active experts (4 HBM + 4 Grace).
    router_w = torch.randn((num_experts, h), dtype=torch.bfloat16, device=device) * 0.02
    bias = torch.full((num_experts,), -100.0, dtype=torch.float32, device=device)
    bias[:num_active] = torch.linspace(10.0, 10.7, num_active, dtype=torch.float32, device=device)
    global_to_r0 = torch.full((num_experts,), -1, dtype=torch.int32, device=device)
    global_to_r0[:num_active] = torch.arange(num_active, dtype=torch.int32, device=device)
    live_slot_map = torch.tensor([0, 1, 2, 3, -1, -1, -1, -1], dtype=torch.int32, device=device)
    layer_epoch = torch.zeros((1,), dtype=torch.int32, device=device)
    error_flag = torch.zeros((1,), dtype=torch.int32, device=device)

    x4 = torch.randn((4, h), dtype=torch.bfloat16, device=device) * 0.5
    shared4 = torch.randn((4, h), dtype=torch.bfloat16, device=device) * 0.2
    x16 = torch.randn((16, h), dtype=torch.bfloat16, device=device) * 0.5
    shared16 = torch.randn((16, h), dtype=torch.bfloat16, device=device) * 0.2

    def _ref_moe(x_in: torch.Tensor, shared_in: torch.Tensor, o2_mult: torch.Tensor) -> torch.Tensor:
        ids_cpu, w_cpu = mega_mod.reference_glm53_router_cpu(
            x_in.cpu(), router_w.cpu(), bias.cpu(), route_scale=2.5, top_k=top_k
        )
        ids_d = ids_cpu.to(device)
        w_d = w_cpu.to(device)
        x_f = x_in.float()
        acc = torch.zeros_like(x_f)
        for e_idx in range(num_active):
            u = x_f @ up_ref_list[e_idx].T
            g = x_f @ gate_ref_list[e_idx].T
            down = (torch.nn.functional.silu(g) * u) @ down_ref_list[e_idx].T
            down = down * float(o2_mult[e_idx].item())
            match_w = torch.where(ids_d == e_idx, w_d, torch.zeros_like(w_d)).sum(dim=-1, keepdim=True)
            acc = acc + match_w * down
        return (acc + shared_in.float()).to(torch.bfloat16)

    _e2m1_pos = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32, device=device)

    def _quant_dequant_fp32_nvfp4(x_f32: torch.Tensor, gscale: torch.Tensor) -> torch.Tensor:
        """Exact FP32 ModelOpt NVFP4 round-trip matching sm100_glm53_nvfp4_mega.cuh GEMM-1 epilogue."""
        rows, cols = x_f32.shape
        x_scaled = (x_f32 * gscale).reshape(rows, cols // 16, 16)
        bmax = x_scaled.abs().amax(dim=-1, keepdim=True)
        sb = (bmax * (1.0 / 6.0)).clamp(max=448.0).to(torch.float8_e4m3fn).to(torch.float32)
        inv = torch.where(sb > 0.0, 1.0 / sb, torch.zeros_like(sb))
        q_in = x_scaled * inv
        mag = q_in.abs()
        code = torch.zeros_like(mag, dtype=torch.long)
        for thr, idx, strict in (
            (0.25, 1, True),
            (0.75, 2, False),
            (1.25, 3, True),
            (1.75, 4, False),
            (2.50, 5, True),
            (3.50, 6, False),
            (5.00, 7, True),
        ):
            code = torch.where(mag > thr if strict else mag >= thr, torch.full_like(code, idx), code)
        return (q_in.sign() * _e2m1_pos[code] * (sb / gscale)).reshape(rows, cols)

    def _ref_moe_w4a4(x_in: torch.Tensor, shared_in: torch.Tensor, o2_mult: torch.Tensor) -> torch.Tensor:
        from flashinfer import fp4_quantize

        ids_cpu, w_cpu = mega_mod.reference_glm53_router_cpu(
            x_in.cpu(), router_w.cpu(), bias.cpu(), route_scale=2.5, top_k=top_k
        )
        ids_d = ids_cpu.to(device)
        w_d = w_cpu.to(device)
        rows = x_in.shape[0]
        x_q, x_sf = fp4_quantize(
            x_in.contiguous(),
            a1_gscale,
            sf_vec_size=16,
            sf_use_ue8m0=False,
            is_sf_swizzled_layout=False,
            nvfp4_4over6=None,
        )
        x_sf_2d = (
            x_sf.view(torch.uint8)
            .reshape(-1)[: rows * (h // 16)]
            .view(torch.float8_e4m3fn)
            .reshape(rows, h // 16)
        )
        x_f = _dequant_nvfp4_f32(x_q, x_sf_2d, a1_gscale.reciprocal())

        acc = torch.zeros((rows, h), dtype=torch.float32, device=device)
        for e_idx in range(num_active):
            u = x_f @ up_f32_list[e_idx].T
            g = x_f @ gate_f32_list[e_idx].T
            act = torch.nn.functional.silu(g) * u
            act_f = _quant_dequant_fp32_nvfp4(act, a2_all[e_idx])
            down = ((act_f @ down_f32_list[e_idx].T) * float(o2_mult[e_idx].item())).to(torch.bfloat16).float()
            match_w = torch.where(ids_d == e_idx, w_d, torch.zeros_like(w_d)).sum(dim=-1, keepdim=True)
            acc = acc + match_w * down
        return (acc + shared_in.float()).to(torch.bfloat16)

    def _rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
        return float(((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-6)).item())

    ones_mult = torch.ones((num_active,), dtype=torch.float32, device=device)
    ref4 = _ref_moe(x4, shared4, ones_mult)
    ref16 = _ref_moe(x16, shared16, ones_mult)
    ref4_w4a4 = _ref_moe_w4a4(x4, shared4, ones_mult)
    ref16_w4a4 = _ref_moe_w4a4(x16, shared16, ones_mult)

    # 1. Direct launch_route + launch_mega across both HBM and Grace tiles.
    y_direct = torch.empty_like(x4)
    rt.launch_route(
        x=x4,
        router_w=router_w,
        correction_bias=bias,
        a1_gscale=a1_gscale,
        layer=0,
        route_scale=2.5,
        flags=mega_mod.ROUTE_F_MEGA | mega_mod.ROUTE_F_DYNAMIC_MOVER,
        global_to_r0_map=global_to_r0,
        live_slot_map=live_slot_map,
        layer_epoch=layer_epoch,
        error_flag=error_flag,
        num_r0_experts=num_active,
        pdl=True,
    )
    rt.launch_mega(
        weights_view,
        y_direct,
        tokens=4,
        shared_out=shared4,
        error_flag=error_flag,
        layer_epoch=layer_epoch,
        lane=4,
        pdl=True,
    )
    torch.cuda.synchronize(device)
    assert int(error_flag.item()) == 0
    assert rt.num_tiles.tolist() == [4, 4]
    assert int(layer_epoch.item()) == 2
    # Exact W4A4 hardware contract parity (< 1%); keep W4A32 as a coarse end-to-end bound
    # above the irreducible Gaussian W4A4 SwiGLU floor (sqrt(0.132^2 + 0.089^2) ~= 0.159).
    assert _rel_err(y_direct, ref4_w4a4) < 0.01
    assert _rel_err(y_direct, ref4) < 0.20

    # 2. Repeated back-to-back launches via flare::glm53_nvfp4_megamoe without intervening host syncs
    #    (exercises OFF_DONE_CTAS reset and PDL serialization across alternating batch sizes).
    mega_layer = mega_mod.PreparedKuiperMegaLayer(
        runtime=rt,
        weights=weights_view,
        layer_idx=3,
        moe_step_idx=0,
        route_scale=2.5,
        lane_clusters=4,
        steal=False,
        num_r0_experts=num_active,
        max_predict_rows=16,
    )
    mega_moe = mega_mod.PreparedKuiperMegaMoE(mega_layer, use_dynamic_mover=True)
    y_loop_4 = None
    y_loop_16 = None
    for step in range(16):
        if step % 2 == 0:
            y_loop_4 = mega_moe.forward(
                x4,
                router_w,
                bias,
                a1_gscale,
                global_to_r0_map=global_to_r0,
                live_slot_map=live_slot_map,
                shared_out=shared4,
                error_flag=error_flag,
                layer_epoch=layer_epoch,
            )
        else:
            y_loop_16 = mega_moe.forward(
                x16,
                router_w,
                bias,
                a1_gscale,
                global_to_r0_map=global_to_r0,
                live_slot_map=live_slot_map,
                shared_out=shared16,
                error_flag=error_flag,
                layer_epoch=layer_epoch,
            )
    torch.cuda.synchronize(device)
    assert int(error_flag.item()) == 0
    assert int(layer_epoch.item()) == 2 + 2 * 16
    assert y_loop_4 is not None and y_loop_16 is not None
    torch.testing.assert_close(y_loop_4, y_direct, rtol=0, atol=0)
    assert _rel_err(y_loop_16, ref16_w4a4) < 0.01
    assert _rel_err(y_loop_16, ref16) < 0.20

    # 3. Simulated persistent mover slot + scale swap in place on an already-warm HBM slot (slot 0)
    #    plus promotion into spare slot 4, verifying L2-coherent scale reads without descriptor rebuild.
    for dst_slot, src_r0 in ((0, 5), (4, 4)):
        hbm_trtllm.w13[dst_slot].copy_(host_trtllm.w13[src_r0])
        hbm_trtllm.w13_scale[dst_slot].copy_(host_trtllm.w13_scale[src_r0])
        hbm_trtllm.w2[dst_slot].copy_(host_trtllm.w2[src_r0])
        hbm_trtllm.w2_scale[dst_slot].copy_(host_trtllm.w2_scale[src_r0])
        hbm_trtllm.output1_scale[dst_slot].copy_(host_trtllm.output1_scale[src_r0])
        hbm_trtllm.output1_gate_scale[dst_slot].copy_(host_trtllm.output1_gate_scale[src_r0])
        hbm_trtllm.output2_scale[dst_slot].copy_(host_trtllm.output2_scale[src_r0])
    live_slot_map[0] = -1  # evict expert 0 to Grace
    live_slot_map[5] = 0   # promote expert 5 into warm HBM slot 0
    live_slot_map[4] = 4   # promote expert 4 into spare HBM slot 4

    y_swapped = mega_moe.forward(
        x4,
        router_w,
        bias,
        a1_gscale,
        global_to_r0_map=global_to_r0,
        live_slot_map=live_slot_map,
        shared_out=shared4,
        error_flag=error_flag,
        layer_epoch=layer_epoch,
    )
    torch.cuda.synchronize(device)
    assert int(error_flag.item()) == 0
    assert rt.num_tiles.tolist() == [5, 3]
    assert int(layer_epoch.item()) % 2 == 0
    torch.testing.assert_close(y_swapped, y_direct, rtol=0, atol=0)
    assert _rel_err(y_swapped, ref4_w4a4) < 0.01
    assert _rel_err(y_swapped, ref4) < 0.20

    # Mutate warm HBM slot 0's output2_scale in place by 3x and verify L2-coherent updated output.
    hbm_trtllm.output2_scale[0].mul_(3.0)
    scaled_mult = ones_mult.clone()
    scaled_mult[5] = 3.0
    ref4_scaled = _ref_moe(x4, shared4, scaled_mult)
    ref4_scaled_w4a4 = _ref_moe_w4a4(x4, shared4, scaled_mult)
    y_rescaled = mega_moe.forward(
        x4,
        router_w,
        bias,
        a1_gscale,
        global_to_r0_map=global_to_r0,
        live_slot_map=live_slot_map,
        shared_out=shared4,
        error_flag=error_flag,
        layer_epoch=layer_epoch,
    )
    torch.cuda.synchronize(device)
    assert int(error_flag.item()) == 0
    assert int(layer_epoch.item()) % 2 == 0
    assert _rel_err(y_rescaled, ref4_scaled_w4a4) < 0.01
    assert _rel_err(y_rescaled, ref4_scaled) < 0.20
    rel_shift = _rel_err(y_rescaled, y_swapped)
    assert rel_shift > 0.15


@torch.no_grad()
def test_parallax_prefill_triton_kernels_parity_cuda():
    """Layer-2 SM103 numerical parity test for all five _parallax_* Triton prefill routing/compaction kernels."""
    device = _require_sm103()
    torch.manual_seed(5302)

    num_global = 256
    num_r0 = 250
    num_host = 154
    hbm_sentinel = 135
    block = 256
    block_e = triton.next_power_of_2(max(32, num_host))

    # Build a realistic sparse host-row mapping:
    # - 6 global experts unmapped (-1)
    # - r0 in [0, 32): movable experts in HBM (except r0=31 tests hbm_slot == hbm_sentinel boundary)
    # - r0 in [32, 154): cold Grace experts (live_slot == -1)
    # - r0 in [154, 250): pinned HBM-only experts (r0 >= num_host, with r0=249 having live_slot=-1 to guard OOB)
    perm = torch.randperm(num_global, dtype=torch.int32, device=device)
    global_to_r0 = torch.full((num_global,), -1, dtype=torch.int32, device=device)
    global_to_r0[perm[:num_r0].long()] = torch.arange(num_r0, dtype=torch.int32, device=device)

    live_slot = torch.full((num_r0,), -1, dtype=torch.int32, device=device)
    live_slot[:31] = torch.arange(31, dtype=torch.int32, device=device)
    live_slot[31] = hbm_sentinel  # >= HBM_SENTINEL must be masked out of HBM
    live_slot[num_host : num_r0 - 1] = torch.arange(31, 31 + (num_r0 - 1 - num_host), dtype=torch.int32, device=device)
    # live_slot[num_r0 - 1] remains -1 with r0 >= num_host (must not write cold_flags or remap cold).

    host_scalars = torch.randn((num_host, 4), dtype=torch.float32, device=device)

    g2r0_cpu = global_to_r0.cpu().tolist()
    live_cpu = live_slot.cpu().tolist()
    scalars_cpu = host_scalars.cpu()

    def _run_and_verify(
        *,
        use_pre_attn: bool,
        max_staged: int,
        pred_ids: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
    ) -> None:
        cold_flags = torch.zeros((num_host,), dtype=torch.int32, device=device)
        r0_to_slot = torch.full((num_host,), -1 if use_pre_attn else 7, dtype=torch.int32, device=device)
        pred_src = torch.full((max_staged,), -99, dtype=torch.int32, device=device)
        delta_src = torch.full((max_staged,), -99, dtype=torch.int32, device=device)
        all_src = torch.full((max_staged,), -99, dtype=torch.int32, device=device)
        pred_count = torch.tensor([0 if use_pre_attn else 99], dtype=torch.int32, device=device)
        delta_count = torch.zeros((1,), dtype=torch.int32, device=device)
        total_count = torch.zeros((1,), dtype=torch.int32, device=device)
        dst_o1 = torch.full((max_staged,), -7.0, dtype=torch.float32, device=device)
        dst_o1g = torch.full((max_staged,), -7.0, dtype=torch.float32, device=device)
        dst_o2 = torch.full((max_staged,), -7.0, dtype=torch.float32, device=device)
        dst_ga = torch.full((max_staged,), -7.0, dtype=torch.float32, device=device)
        t1_ids = torch.empty_like(ids)
        t1_w = torch.empty_like(weights)
        t3_ids = torch.empty_like(ids)
        t3_w = torch.empty_like(weights)

        # Pure-PyTorch reference state.
        ref_r0_to_slot = [-1] * num_host
        ref_pred_src: list[int] = []
        ref_all_src: list[int] = []
        ref_pred_cnt = 0

        if use_pre_attn:
            pred_total = int(pred_ids.numel())
            three_tier_moe._parallax_mark_pred_cold_kernel[(triton.cdiv(pred_total, block),)](
                pred_ids,
                global_to_r0,
                live_slot,
                cold_flags,
                TOTAL=pred_total,
                NUM_GLOBAL=num_global,
                NUM_R0=num_r0,
                NUM_HOST=num_host,
                BLOCK=block,
                num_warps=4,
            )
            three_tier_moe._parallax_compact_pred_list_kernel[(1,)](
                cold_flags,
                pred_src,
                all_src,
                r0_to_slot,
                pred_count,
                NUM_HOST=num_host,
                MAX_STAGED=max_staged,
                BLOCK_E=block_e,
                num_warps=4,
            )

            ref_pred_flags = [0] * num_host
            for g in pred_ids.reshape(-1).cpu().tolist():
                if 0 <= g < num_global:
                    r0 = g2r0_cpu[g]
                    if 0 <= r0 < num_r0 and live_cpu[r0] < 0 and r0 < num_host:
                        ref_pred_flags[r0] = 1
            pred_cold = [e for e, f in enumerate(ref_pred_flags) if f != 0]
            ref_pred_cnt = min(len(pred_cold), max_staged)
            for slot, e in enumerate(pred_cold[:ref_pred_cnt]):
                ref_r0_to_slot[e] = slot
                ref_pred_src.append(e)
                ref_all_src.append(e)

            torch.cuda.synchronize(device)
            assert cold_flags.cpu().tolist() == ref_pred_flags
            assert int(pred_count.item()) == ref_pred_cnt
            assert pred_src[:ref_pred_cnt].cpu().tolist() == ref_pred_src
            assert all_src[:ref_pred_cnt].cpu().tolist() == ref_all_src
            assert r0_to_slot.cpu().tolist() == ref_r0_to_slot

        cold_flags.zero_()
        total = int(ids.numel())
        three_tier_moe._parallax_mark_and_split_hbm_kernel[(triton.cdiv(total, block),)](
            ids,
            weights,
            global_to_r0,
            live_slot,
            cold_flags,
            t1_ids,
            t1_w,
            TOTAL=total,
            NUM_GLOBAL=num_global,
            NUM_R0=num_r0,
            NUM_HOST=num_host,
            HBM_SENTINEL=hbm_sentinel,
            BLOCK=block,
            num_warps=4,
        )
        three_tier_moe._parallax_compact_delta_and_scalars_kernel[(1,)](
            cold_flags,
            r0_to_slot,
            pred_count,
            delta_src,
            all_src,
            delta_count,
            total_count,
            host_scalars,
            dst_o1,
            dst_o1g,
            dst_o2,
            dst_ga,
            NUM_HOST=num_host,
            MAX_STAGED=max_staged,
            BLOCK_E=block_e,
            USE_PRE_ATTN=use_pre_attn,
            num_warps=4,
        )
        three_tier_moe._parallax_remap_cold_routes_kernel[(triton.cdiv(total, block),)](
            ids,
            weights,
            global_to_r0,
            live_slot,
            r0_to_slot,
            t3_ids,
            t3_w,
            TOTAL=total,
            NUM_GLOBAL=num_global,
            NUM_R0=num_r0,
            NUM_HOST=num_host,
            COLD_SENTINEL=max_staged,
            BLOCK=block,
            num_warps=4,
        )
        torch.cuda.synchronize(device)

        # Reference HBM split, delta compaction, scalar gather, and cold route remap.
        ids_flat = ids.reshape(-1).cpu().tolist()
        w_flat = weights.reshape(-1).cpu().tolist()
        ref_t1_ids: list[int] = []
        ref_t1_w: list[float] = []
        ref_cold_flags = [0] * num_host
        for g, w in zip(ids_flat, w_flat, strict=True):
            r0 = g2r0_cpu[g] if 0 <= g < num_global else -1
            hbm = live_cpu[r0] if 0 <= r0 < num_r0 else -1
            in_hbm = 0 <= r0 < num_r0 and 0 <= hbm < hbm_sentinel
            in_cold = 0 <= r0 < num_r0 and hbm < 0 and r0 < num_host
            ref_t1_ids.append(hbm if in_hbm else hbm_sentinel)
            ref_t1_w.append(w if in_hbm else 0.0)
            if in_cold:
                ref_cold_flags[r0] = 1

        base_off = ref_pred_cnt if use_pre_attn else 0
        delta_cands = [e for e in range(num_host) if ref_cold_flags[e] != 0 and ref_r0_to_slot[e] < 0]
        rem = max(max_staged - base_off, 0)
        ref_delta_cnt = min(len(delta_cands), rem)
        ref_total_cnt = base_off + ref_delta_cnt
        ref_delta_src = delta_cands[:ref_delta_cnt]
        for d_idx, e in enumerate(ref_delta_src):
            slot = base_off + d_idx
            ref_r0_to_slot[e] = slot
            ref_all_src.append(e)

        ref_o1 = torch.tensor([float(scalars_cpu[e, 0]) for e in ref_all_src], dtype=torch.float32)
        ref_o1g = torch.tensor([float(scalars_cpu[e, 1]) for e in ref_all_src], dtype=torch.float32)
        ref_o2 = torch.tensor([float(scalars_cpu[e, 2]) for e in ref_all_src], dtype=torch.float32)
        ref_ga = torch.tensor([float(scalars_cpu[e, 3]) for e in ref_all_src], dtype=torch.float32)

        ref_t3_ids: list[int] = []
        ref_t3_w: list[float] = []
        for g, w in zip(ids_flat, w_flat, strict=True):
            r0 = g2r0_cpu[g] if 0 <= g < num_global else -1
            hbm = live_cpu[r0] if 0 <= r0 < num_r0 else -1
            in_cold = 0 <= r0 < num_r0 and hbm < 0 and r0 < num_host
            c_slot = ref_r0_to_slot[r0] if in_cold else -1
            cold_ok = in_cold and 0 <= c_slot < max_staged
            ref_t3_ids.append(c_slot if cold_ok else max_staged)
            ref_t3_w.append(w if cold_ok else 0.0)

        assert cold_flags.cpu().tolist() == ref_cold_flags
        assert t1_ids.reshape(-1).cpu().tolist() == ref_t1_ids
        torch.testing.assert_close(t1_w.reshape(-1).cpu(), torch.tensor(ref_t1_w, dtype=torch.float32), rtol=0, atol=0)
        assert int(delta_count.item()) == ref_delta_cnt
        assert int(total_count.item()) == ref_total_cnt
        assert delta_src[:ref_delta_cnt].cpu().tolist() == ref_delta_src
        assert all_src[:ref_total_cnt].cpu().tolist() == ref_all_src
        assert r0_to_slot.cpu().tolist() == ref_r0_to_slot
        torch.testing.assert_close(dst_o1[:ref_total_cnt].cpu(), ref_o1, rtol=0, atol=0)
        torch.testing.assert_close(dst_o1g[:ref_total_cnt].cpu(), ref_o1g, rtol=0, atol=0)
        torch.testing.assert_close(dst_o2[:ref_total_cnt].cpu(), ref_o2, rtol=0, atol=0)
        torch.testing.assert_close(dst_ga[:ref_total_cnt].cpu(), ref_ga, rtol=0, atol=0)
        if ref_total_cnt < max_staged:
            assert (dst_o1[ref_total_cnt:].cpu() == -7.0).all()
        assert t3_ids.reshape(-1).cpu().tolist() == ref_t3_ids
        torch.testing.assert_close(t3_w.reshape(-1).cpu(), torch.tensor(ref_t3_w, dtype=torch.float32), rtol=0, atol=0)

    # Helper mapping r0 indices back to their global expert IDs.
    r0_to_g = perm[:num_r0]
    unmapped_g = int(perm[num_r0].item())

    # Build deterministic mixed routes: HBM movable, HBM sentinel boundary, pinned HBM, pinned -1 guard,
    # unmapped global, out-of-range/masked (-1, num_global), predicted cold, and delta cold experts.
    pred_r0 = torch.tensor([0, 5, 31, 33, 40, 40, 55, 70, 160, 249], dtype=torch.long, device=device)
    pred_ids = torch.cat((r0_to_g[pred_r0], torch.tensor([-1, num_global, unmapped_g], dtype=torch.int32, device=device)))

    # 64 tokens x 8 top-k = 512 routes spanning multiple 256-thread blocks.
    ids = torch.randint(-2, num_global + 2, (64, 8), dtype=torch.int32, device=device)
    # Inject explicit boundary and known predicted/delta cold routes in row 0..3.
    ids[0] = torch.tensor(
        [
            int(r0_to_g[0].item()),
            int(r0_to_g[31].item()),
            int(r0_to_g[33].item()),
            int(r0_to_g[40].item()),
            int(r0_to_g[160].item()),
            int(r0_to_g[249].item()),
            unmapped_g,
            -1,
        ],
        dtype=torch.int32,
        device=device,
    )
    ids[1] = torch.tensor(
        [
            int(r0_to_g[34].item()),
            int(r0_to_g[45].item()),
            int(r0_to_g[80].item()),
            int(r0_to_g[95].item()),
            int(r0_to_g[120].item()),
            int(r0_to_g[153].item()),
            num_global,
            int(r0_to_g[55].item()),
        ],
        dtype=torch.int32,
        device=device,
    )
    weights = torch.rand((64, 8), dtype=torch.float32, device=device) + 0.05

    # Case 1: use_pre_attn=True without truncation (all cold experts fit).
    _run_and_verify(use_pre_attn=True, max_staged=128, pred_ids=pred_ids, ids=ids, weights=weights)

    # Case 2: use_pre_attn=False (ignores stale r0_to_slot/pred_count and stages all hit cold experts from slot 0).
    _run_and_verify(use_pre_attn=False, max_staged=128, pred_ids=pred_ids, ids=ids, weights=weights)

    # Case 3: max_staged_rows truncation with partial delta room (4 predicted + 2 delta fit out of >6).
    _run_and_verify(use_pre_attn=True, max_staged=6, pred_ids=pred_ids, ids=ids, weights=weights)

    # Case 4: max_staged_rows truncation already saturated by pre-attention predictions (0 delta room).
    _run_and_verify(use_pre_attn=True, max_staged=3, pred_ids=pred_ids, ids=ids, weights=weights)
