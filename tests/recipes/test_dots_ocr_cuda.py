# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA parity, CUDA-graph, and reduced-grid clamp tests for Dots.OCR kernels."""

from __future__ import annotations

import math
import os

import cuda.bindings.driver as cuda_drv
import pytest
import torch
import torch.nn.functional as F

from b12x._lib.utils.device import track_capture_min_compute_sms
from b12x.preparation import get_active_sm_count
from b12x.quantization import mxfp8
from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch
from hyperflare_recipes.recipes.dots_ocr import cute_decode_megakernel as mg
from hyperflare_recipes.recipes.dots_ocr.cute_kernels import (
    VISION_FP8_QK_SCALE,
    VISION_FP8_V_SCALE,
    cute_llm_qkv_bias_rope_kv_write,
    cute_post_trunk_rmsnorm_layernorm,
    cute_vision_patch_and_rope2d,
    cute_vision_qkv_rope_split,
    cute_vision_qkv_rope_split_fp8,
    cute_vision_sm120_fp8_attn,
    precompile_all as precompile_cute_kernels,
)
from hyperflare_recipes.recipes.dots_ocr.decoder import build_rope_tables
from hyperflare_recipes.recipes.dots_ocr.weights import StackedMXFP8LLMWeights
from ignition.runtime_patches import static_triton as _static_triton

RUN_CUDA = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"


def _sm120_ready() -> bool:
    return RUN_CUDA and torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 12


pytestmark = pytest.mark.skipif(
    not _sm120_ready(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 on an SM120+ CUDA GPU",
)


def _dequant_mxfp8_rows(values_e4m3: torch.Tensor, scale_rows: torch.Tensor) -> torch.Tensor:
    """Dequantize block-32 UE8M0 MXFP8 [M, K] into FP32 matching SM120 blockscaled matmul."""
    m, k = values_e4m3.shape
    exp = scale_rows.view(torch.uint8).to(torch.int32) - 127
    scales = torch.pow(2.0, exp.float())  # [M, K // 32]
    vals = values_e4m3.float().view(m, k // 32, 32)
    return (vals * scales.unsqueeze(-1)).reshape(m, k)


def _build_synthetic_28l_weights(device: torch.device, *, seed: int = 1234):
    """Build compact deterministic 28-layer MXFP8 stacked weights and dequantized FP32 refs."""
    gen = torch.Generator(device=device).manual_seed(seed)
    nl = mg.NUM_LAYERS
    h, qkv_out, inter = mg.HIDDEN, mg.QKV_OUT, mg.INTER

    def alloc_stacked(m: int, k: int):
        v_sh, sr_sh, sm_sh = mxfp8.dense_rows_storage_shapes(m, k)
        return (
            torch.empty((nl, *v_sh), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((nl, *sr_sh), dtype=torch.uint8, device=device),
            torch.empty((nl, *sm_sh), dtype=torch.uint8, device=device),
        )

    norm1_all = (0.8 + 0.4 * torch.rand((nl, h), generator=gen, device=device)).to(torch.bfloat16)
    norm2_all = (0.8 + 0.4 * torch.rand((nl, h), generator=gen, device=device)).to(torch.bfloat16)
    b_qkv_all = (0.05 * torch.randn((nl, qkv_out), generator=gen, device=device)).to(torch.bfloat16)

    w_qkv_all, sr_qkv_all, sm_qkv_all = alloc_stacked(qkv_out, h)
    w_o_all, sr_o_all, sm_o_all = alloc_stacked(h, h)
    w_gu_all, sr_gu_all, sm_gu_all = alloc_stacked(2 * inter, h)
    w_down_all, sr_down_all, sm_down_all = alloc_stacked(h, inter)

    # Quantize 4 distinct prototype layers and tile across 28 layers to keep fixture setup fast
    # while still varying every weight across layers.
    n_proto = 4
    proto_deq = []
    for p in range(n_proto):
        scale = 1.0 / math.sqrt(h)
        qkv_bf16 = (scale * 0.5 * torch.randn((qkv_out, h), generator=gen, device=device)).to(torch.bfloat16)
        o_bf16 = (scale * 0.5 * torch.randn((h, h), generator=gen, device=device)).to(torch.bfloat16)
        gu_bf16 = (scale * 0.5 * torch.randn((2 * inter, h), generator=gen, device=device)).to(torch.bfloat16)
        down_bf16 = ((1.0 / math.sqrt(inter)) * 0.5 * torch.randn((h, inter), generator=gen, device=device)).to(torch.bfloat16)

        q_qkv = quantize_mxfp8_rows_torch(qkv_bf16, retain_scale_rows=True)
        q_o = quantize_mxfp8_rows_torch(o_bf16, retain_scale_rows=True)
        q_gu = quantize_mxfp8_rows_torch(gu_bf16, retain_scale_rows=True)
        q_down = quantize_mxfp8_rows_torch(down_bf16, retain_scale_rows=True)

        q_qkv_sm = mxfp8.dense_scale_storage(q_qkv.scale_mma)
        q_o_sm = mxfp8.dense_scale_storage(q_o.scale_mma)
        q_gu_sm = mxfp8.dense_scale_storage(q_gu.scale_mma)
        q_down_sm = mxfp8.dense_scale_storage(q_down.scale_mma)

        proto_deq.append(
            (
                _dequant_mxfp8_rows(q_qkv.values, q_qkv.scale_rows),
                _dequant_mxfp8_rows(q_o.values, q_o.scale_rows),
                _dequant_mxfp8_rows(q_gu.values, q_gu.scale_rows),
                _dequant_mxfp8_rows(q_down.values, q_down.scale_rows),
            )
        )
        for layer in range(p, nl, n_proto):
            w_qkv_all[layer].copy_(q_qkv.values)
            sr_qkv_all[layer].copy_(q_qkv.scale_rows)
            sm_qkv_all[layer].copy_(q_qkv_sm)
            w_o_all[layer].copy_(q_o.values)
            sr_o_all[layer].copy_(q_o.scale_rows)
            sm_o_all[layer].copy_(q_o_sm)
            w_gu_all[layer].copy_(q_gu.values)
            sr_gu_all[layer].copy_(q_gu.scale_rows)
            sm_gu_all[layer].copy_(q_gu_sm)
            w_down_all[layer].copy_(q_down.values)
            sr_down_all[layer].copy_(q_down.scale_rows)
            sm_down_all[layer].copy_(q_down_sm)

    stacked = StackedMXFP8LLMWeights(
        norm1_all=norm1_all,
        norm2_all=norm2_all,
        w_qkv_all=w_qkv_all.view(torch.uint8),
        s_qkv_all=sm_qkv_all,
        b_qkv_all=b_qkv_all,
        w_o_all=w_o_all.view(torch.uint8),
        s_o_all=sm_o_all,
        w_gu_all=w_gu_all.view(torch.uint8),
        s_gu_all=sm_gu_all,
        w_down_all=w_down_all.view(torch.uint8),
        s_down_all=sm_down_all,
    )
    return stacked, proto_deq


@torch.no_grad()
def _reference_28l_decode(
    residual_init: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    stacked: StackedMXFP8LLMWeights,
    proto_deq: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    k_caches_init: list[torch.Tensor],
    v_caches_init: list[torch.Tensor],
):
    """Independent PyTorch reference for all 28 dense MXFP8 decoder layers."""
    kv_fp8 = k_caches_init[0].dtype == torch.float8_e4m3fn
    k_caches = [t.clone() for t in k_caches_init]
    v_caches = [t.clone() for t in v_caches_init]
    res = residual_init.clone()
    batch = res.shape[0]
    n_proto = len(proto_deq)

    for layer in range(mg.NUM_LAYERS):
        w_qkv, w_o, w_gu, w_down = proto_deq[layer % n_proto]
        # RMSNorm 1
        rf = res.float()
        inv_rms = torch.rsqrt((rf * rf).mean(dim=-1, keepdim=True) + mg.RMS_EPS)
        x_norm = (rf * inv_rms * stacked.norm1_all[layer].float()).to(torch.bfloat16)

        # QKV + bias + RoPE + KV write
        qkv_raw = (x_norm.float() @ w_qkv.t()).to(torch.bfloat16).float() + stacked.b_qkv_all[layer].float()
        qkv_bf16 = qkv_raw.to(torch.bfloat16).float()
        q = qkv_bf16[:, : mg.Q_HEADS * mg.HEAD_DIM].view(batch, mg.Q_HEADS, mg.HEAD_DIM)
        k = qkv_bf16[:, mg.Q_HEADS * mg.HEAD_DIM : (mg.Q_HEADS + mg.KV_HEADS) * mg.HEAD_DIM].view(
            batch, mg.KV_HEADS, mg.HEAD_DIM
        )
        v = qkv_bf16[:, (mg.Q_HEADS + mg.KV_HEADS) * mg.HEAD_DIM :].view(batch, mg.KV_HEADS, mg.HEAD_DIM)

        pos = positions.clamp(0, cos_table.shape[0] - 1)
        cos = cos_table[pos].unsqueeze(1)  # [B, 1, 64]
        sin = sin_table[pos].unsqueeze(1)
        q_rot = torch.cat([q[..., :64] * cos - q[..., 64:] * sin, q[..., 64:] * cos + q[..., :64] * sin], dim=-1).to(
            torch.bfloat16
        )
        k_rot = torch.cat([k[..., :64] * cos - k[..., 64:] * sin, k[..., 64:] * cos + k[..., :64] * sin], dim=-1)

        k_flat = k_caches[layer].view(-1, mg.KV_HEADS, mg.HEAD_DIM)
        v_flat = v_caches[layer].view(-1, mg.KV_HEADS, mg.HEAD_DIM)
        for b in range(batch):
            sl = int(slots[b].item())
            if sl >= 0:
                if kv_fp8:
                    k_flat[sl] = k_rot[b].clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    v_flat[sl] = v[b].clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                else:
                    k_flat[sl] = k_rot[b].to(torch.bfloat16)
                    v_flat[sl] = v[b].to(torch.bfloat16)

        # Paged GQA attention
        attn_out = torch.zeros((batch, mg.Q_HEADS, mg.HEAD_DIM), dtype=torch.bfloat16, device=res.device)
        for b in range(batch):
            seq_len = int(lengths[b].item())
            if seq_len <= 0:
                continue
            t_idx = torch.arange(seq_len, device=res.device, dtype=torch.long)
            phys_pg = page_table[b, t_idx // mg.PAGE_TOKENS].long()
            phys_slots = phys_pg * mg.PAGE_TOKENS + (t_idx % mg.PAGE_TOKENS)
            kb = k_flat[phys_slots].to(torch.bfloat16).float()  # [S, KV_H, D]
            vb = v_flat[phys_slots].to(torch.bfloat16).float()
            kb_rep = kb.repeat_interleave(mg.Q_HEADS // mg.KV_HEADS, dim=1)  # [S, Q_H, D]
            vb_rep = vb.repeat_interleave(mg.Q_HEADS // mg.KV_HEADS, dim=1)
            scores = torch.einsum("hd,shd->hs", q_rot[b].float() * mg.ATTN_SCALE, kb_rep)
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.einsum("hs,shd->hd", probs, vb_rep)
            attn_out[b] = ctx.to(torch.bfloat16)

        # O_proj + residual
        o_out = (attn_out.reshape(batch, mg.HIDDEN).float() @ w_o.t()).to(torch.bfloat16)
        res = (res.float() + o_out.float()).to(torch.bfloat16)

        # RMSNorm 2 + Gate/Up + SwiGLU + Down_proj + residual
        rf2 = res.float()
        inv_rms2 = torch.rsqrt((rf2 * rf2).mean(dim=-1, keepdim=True) + mg.RMS_EPS)
        x_norm2 = (rf2 * inv_rms2 * stacked.norm2_all[layer].float()).to(torch.bfloat16)
        gu = x_norm2.float() @ w_gu.t()
        gate, up = gu[:, : mg.INTER], gu[:, mg.INTER :]
        act = (F.silu(gate) * up).to(torch.bfloat16)
        down_out = (act.float() @ w_down.t()).to(torch.bfloat16)
        res = (res.float() + down_out.float()).to(torch.bfloat16)

    return res, k_caches, v_caches


@pytest.mark.parametrize("kv_fp8", [False, True], ids=["bf16_kv", "fp8_kv"])
@pytest.mark.parametrize("seq_len", [13, 197], ids=["single_split", "multi_page_split_kv"])
def test_decode_megakernel_compiles_once_and_matches_across_clamped_grids(monkeypatch, kv_fp8, seq_len):
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    max_pos = 1024
    num_pages = 4

    stacked, proto_deq = _build_synthetic_28l_weights(device, seed=42 + int(kv_fp8) + seq_len)
    cos_table, sin_table = build_rope_tables(max_pos, mg.HEAD_DIM, 1_000_000.0, device)

    gen = torch.Generator(device=device).manual_seed(9001 + seq_len)
    residual_init = (0.35 * torch.randn((1, mg.HIDDEN), generator=gen, device=device)).to(torch.bfloat16)
    positions = torch.tensor([seq_len - 1], dtype=torch.int64, device=device)
    # Non-trivial physical page mapping [2, 0, 3, 1] to verify page table indirection.
    page_table = torch.tensor([[2, 0, 3, 1, 0, 0, 0, 0]], dtype=torch.int32, device=device)
    phys_page = int(page_table[0, (seq_len - 1) // mg.PAGE_TOKENS].item())
    slots = torch.tensor([phys_page * mg.PAGE_TOKENS + ((seq_len - 1) % mg.PAGE_TOKENS)], dtype=torch.int64, device=device)
    lengths = torch.tensor([seq_len], dtype=torch.int32, device=device)

    kv_dtype = torch.float8_e4m3fn if kv_fp8 else torch.bfloat16
    k_caches_init = [
        (0.25 * torch.randn((num_pages, mg.PAGE_TOKENS, mg.KV_HEADS, mg.HEAD_DIM), generator=gen, device=device)).to(kv_dtype)
        for _ in range(mg.NUM_LAYERS)
    ]
    v_caches_init = [
        (0.25 * torch.randn((num_pages, mg.PAGE_TOKENS, mg.KV_HEADS, mg.HEAD_DIM), generator=gen, device=device)).to(kv_dtype)
        for _ in range(mg.NUM_LAYERS)
    ]

    ref_res, ref_ks, ref_vs = _reference_28l_decode(
        residual_init,
        positions,
        slots,
        page_table,
        lengths,
        cos_table,
        sin_table,
        stacked,
        proto_deq,
        k_caches_init,
        v_caches_init,
    )

    # Clear process-local cache and count b12x_compile invocations to guarantee single compilation.
    mg._CACHE.clear()
    compile_calls = 0
    orig_compile = mg.b12x_compile

    def counting_compile(*args, **kwargs):
        nonlocal compile_calls
        compile_calls += 1
        return orig_compile(*args, **kwargs)

    monkeypatch.setattr(mg, "b12x_compile", counting_compile)

    active_sms = get_active_sm_count(device)
    compiled_mg, full_ctas = mg.get_compiled_megakernel(device, 1, kv_fp8, max_pos, page_table.stride(0))
    assert full_ctas == mg.optimal_num_ctas(device, 1, compiled=compiled_mg)
    assert full_ctas == active_sms * 2, f"expected verified 2 CTAs/SM on SM120, got {full_ctas} for {active_sms} SMs"
    half_ctas = max(mg.MEGAKERNEL_MIN_CTAS, active_sms)
    test_grids = []
    for g in (full_ctas, half_ctas, 32, mg.MEGAKERNEL_MIN_CTAS):
        g_clamped = max(mg.MEGAKERNEL_MIN_CTAS, min(full_ctas, int(g)))
        if g_clamped not in test_grids:
            test_grids.append(g_clamped)
    assert mg.MEGAKERNEL_MIN_CTAS in test_grids and full_ctas in test_grids

    # Reuse ONE scratch tensor across all grid sizes (without re-zeroing) to verify the 3-slot
    # barrier ring handoff works cleanly when runtime gridDim.x changes between launches.
    scratch = torch.zeros(mg.megakernel_scratch_layout(1)["total_bytes"], dtype=torch.uint8, device=device)

    grid_outputs: dict[int, tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]] = {}
    for gdim in test_grids:
        res = residual_init.clone()
        ks = [t.clone() for t in k_caches_init]
        vs = [t.clone() for t in v_caches_init]
        mg.cute_decode_megakernel_28l(
            res,
            positions,
            slots,
            page_table,
            lengths,
            cos_table,
            sin_table,
            stacked,
            scratch,
            ks,
            vs,
            num_ctas=gdim,
        )
        torch.cuda.synchronize(device)
        assert torch.isfinite(res).all(), f"non-finite output at grid={gdim}"
        grid_outputs[gdim] = (res, ks, vs)

    assert compile_calls == 1, f"expected 1 compilation across {test_grids}, got {compile_calls}"

    # Verify numerical parity vs PyTorch reference AND across all clamped grids.
    full_res, full_ks, full_vs = grid_outputs[full_ctas]
    slot_i = int(slots[0].item())
    for gdim, (res, ks, vs) in grid_outputs.items():
        ref_cos = F.cosine_similarity(res.float().flatten(), ref_res.float().flatten(), dim=0).item()
        ref_max = (res.float() - ref_res.float()).abs().max().item()
        assert ref_cos > 0.999, f"grid={gdim} cosine vs ref too low: {ref_cos} (max_diff={ref_max})"
        assert ref_max < 0.15, f"grid={gdim} max diff vs ref too large: {ref_max}"

        # Compare reduced grid against full-grid output (only 2-way/3-way FP32 atomic reduction order can differ).
        grid_cos = F.cosine_similarity(res.float().flatten(), full_res.float().flatten(), dim=0).item()
        grid_max = (res.float() - full_res.float()).abs().max().item()
        assert grid_cos > 0.9999, f"grid={gdim} drifted from full grid {full_ctas}: cos={grid_cos}, max={grid_max}"
        assert grid_max <= 0.05, f"grid={gdim} max diff vs full grid {full_ctas}: {grid_max}"

        # Written KV slot must stay finite and match full-grid write closely across all 28 layers.
        for li in range(mg.NUM_LAYERS):
            k_slot = ks[li].view(-1, mg.KV_HEADS, mg.HEAD_DIM)[slot_i].to(torch.float32)
            v_slot = vs[li].view(-1, mg.KV_HEADS, mg.HEAD_DIM)[slot_i].to(torch.float32)
            fk_slot = full_ks[li].view(-1, mg.KV_HEADS, mg.HEAD_DIM)[slot_i].to(torch.float32)
            fv_slot = full_vs[li].view(-1, mg.KV_HEADS, mg.HEAD_DIM)[slot_i].to(torch.float32)
            assert torch.allclose(k_slot, fk_slot, atol=0.05, rtol=0.05), f"layer {li} K slot mismatch at grid={gdim}"
            assert torch.allclose(v_slot, fv_slot, atol=0.05, rtol=0.05), f"layer {li} V slot mismatch at grid={gdim}"


def test_decode_megakernel_cuda_graph_preserves_cooperative_attribute_and_clamp_policy():
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    max_pos = 512
    num_pages = 2
    seq_len = 77

    stacked, _ = _build_synthetic_28l_weights(device, seed=777)
    cos_table, sin_table = build_rope_tables(max_pos, mg.HEAD_DIM, 1_000_000.0, device)
    gen = torch.Generator(device=device).manual_seed(778)
    residual_init = (0.3 * torch.randn((1, mg.HIDDEN), generator=gen, device=device)).to(torch.bfloat16)
    positions = torch.tensor([seq_len - 1], dtype=torch.int64, device=device)
    page_table = torch.tensor([[1, 0, 0, 0]], dtype=torch.int32, device=device)
    slots = torch.tensor([mg.PAGE_TOKENS + (seq_len - 1)], dtype=torch.int64, device=device)
    lengths = torch.tensor([seq_len], dtype=torch.int32, device=device)
    k_caches_init = [
        (0.2 * torch.randn((num_pages, mg.PAGE_TOKENS, mg.KV_HEADS, mg.HEAD_DIM), generator=gen, device=device)).to(
            torch.bfloat16
        )
        for _ in range(mg.NUM_LAYERS)
    ]
    v_caches_init = [
        (0.2 * torch.randn((num_pages, mg.PAGE_TOKENS, mg.KV_HEADS, mg.HEAD_DIM), generator=gen, device=device)).to(
            torch.bfloat16
        )
        for _ in range(mg.NUM_LAYERS)
    ]

    # Eager reference run.
    scratch_ref = torch.zeros(mg.megakernel_scratch_layout(1)["total_bytes"], dtype=torch.uint8, device=device)
    res_ref = residual_init.clone()
    ks_ref = [t.clone() for t in k_caches_init]
    vs_ref = [t.clone() for t in v_caches_init]
    mg.cute_decode_megakernel_28l(
        res_ref, positions, slots, page_table, lengths, cos_table, sin_table, stacked, scratch_ref, ks_ref, vs_ref
    )
    torch.cuda.synchronize(device)

    # Captured CUDA Graph with min_compute_sms + cooperative_grid_policy trackers active.
    scratch_g = torch.zeros(mg.megakernel_scratch_layout(1)["total_bytes"], dtype=torch.uint8, device=device)
    res_g = residual_init.clone()
    ks_g = [t.clone() for t in k_caches_init]
    vs_g = [t.clone() for t in v_caches_init]

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with (
        track_capture_min_compute_sms() as sm_tracker,
        _static_triton.track_capture_cooperative_policies() as policy_tracker,
    ):
        with torch.cuda.graph(graph):
            mg.cute_decode_megakernel_28l(
                res_g, positions, slots, page_table, lengths, cos_table, sin_table, stacked, scratch_g, ks_g, vs_g
            )
    torch.cuda.synchronize(device)

    assert sm_tracker["min_compute_sms"] == mg.MEGAKERNEL_MIN_COMPUTE_SMS == 2

    raw_graph = cuda_drv.CUgraph(int(graph.raw_cuda_graph()))
    err, _, count = cuda_drv.cuGraphGetNodes(raw_graph)
    assert err == cuda_drv.CUresult.CUDA_SUCCESS and count > 0
    err, nodes, _ = cuda_drv.cuGraphGetNodes(raw_graph, count)
    assert err == cuda_drv.CUresult.CUDA_SUCCESS
    coop_funcs: list[int] = []
    for node in nodes:
        err_t, ntype = cuda_drv.cuGraphNodeGetType(node)
        if err_t == cuda_drv.CUresult.CUDA_SUCCESS and ntype == cuda_drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            err_a, attr = cuda_drv.cuGraphKernelNodeGetAttribute(
                node, cuda_drv.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_COOPERATIVE
            )
            if err_a == cuda_drv.CUresult.CUDA_SUCCESS and int(attr.cooperative) == 1:
                err_p, params = cuda_drv.cuGraphKernelNodeGetParams(node)
                assert err_p == cuda_drv.CUresult.CUDA_SUCCESS
                coop_funcs.append(int(params.func))

    assert len(coop_funcs) == 1, f"expected 1 cooperative megakernel node, got {len(coop_funcs)}"
    assert policy_tracker.get(coop_funcs[0]) == "clamp_largest_axis"

    # Replay graph twice to verify barrier phase advances cleanly across graph replays.
    for _ in range(2):
        res_g.copy_(residual_init)
        for li in range(mg.NUM_LAYERS):
            ks_g[li].copy_(k_caches_init[li])
            vs_g[li].copy_(v_caches_init[li])
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.allclose(res_g.float(), res_ref.float(), atol=0.05, rtol=0.05)


def test_decode_megakernel_torch_compile_fullgraph_no_breaks():
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    max_pos = 512
    num_pages = 2
    seq_len = 45

    stacked, _ = _build_synthetic_28l_weights(device, seed=888)
    cos_table, sin_table = build_rope_tables(max_pos, mg.HEAD_DIM, 1_000_000.0, device)
    gen = torch.Generator(device=device).manual_seed(889)
    residual_init = (0.3 * torch.randn((1, mg.HIDDEN), generator=gen, device=device)).to(torch.bfloat16)
    positions = torch.tensor([seq_len - 1], dtype=torch.int64, device=device)
    page_table = torch.tensor([[0, 1, 0, 0]], dtype=torch.int32, device=device)
    slots = torch.tensor([seq_len - 1], dtype=torch.int64, device=device)
    lengths = torch.tensor([seq_len], dtype=torch.int32, device=device)
    k_caches_init = [
        (0.2 * torch.randn((num_pages, mg.PAGE_TOKENS, mg.KV_HEADS, mg.HEAD_DIM), generator=gen, device=device)).to(
            torch.bfloat16
        )
        for _ in range(mg.NUM_LAYERS)
    ]
    v_caches_init = [
        (0.2 * torch.randn((num_pages, mg.PAGE_TOKENS, mg.KV_HEADS, mg.HEAD_DIM), generator=gen, device=device)).to(
            torch.bfloat16
        )
        for _ in range(mg.NUM_LAYERS)
    ]

    scratch_ref = torch.zeros(mg.megakernel_scratch_layout(1)["total_bytes"], dtype=torch.uint8, device=device)
    res_ref = residual_init.clone()
    ks_ref = [t.clone() for t in k_caches_init]
    vs_ref = [t.clone() for t in v_caches_init]
    mg.cute_decode_megakernel_28l(
        res_ref, positions, slots, page_table, lengths, cos_table, sin_table, stacked, scratch_ref, ks_ref, vs_ref
    )
    torch.cuda.synchronize(device)

    scratch_c = torch.zeros(mg.megakernel_scratch_layout(1)["total_bytes"], dtype=torch.uint8, device=device)
    res_c = residual_init.clone()
    ks_c = [t.clone() for t in k_caches_init]
    vs_c = [t.clone() for t in v_caches_init]

    @torch.compile(fullgraph=True)
    def compiled_step(res_in):
        mg.cute_decode_megakernel_28l(
            res_in, positions, slots, page_table, lengths, cos_table, sin_table, stacked, scratch_c, ks_c, vs_c
        )
        return res_in

    out_c = compiled_step(res_c)
    torch.cuda.synchronize(device)
    assert torch.allclose(out_c.float(), res_ref.float(), atol=0.05, rtol=0.05)

    # Also verify CUDA Graph capture of the fullgraph-compiled step preserves cooperative metadata.
    res_c.copy_(residual_init)
    for li in range(mg.NUM_LAYERS):
        ks_c[li].copy_(k_caches_init[li])
        vs_c[li].copy_(v_caches_init[li])
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with (
        track_capture_min_compute_sms() as sm_tracker,
        _static_triton.track_capture_cooperative_policies() as policy_tracker,
    ):
        with torch.cuda.graph(graph):
            compiled_step(res_c)
    torch.cuda.synchronize(device)
    assert sm_tracker["min_compute_sms"] == mg.MEGAKERNEL_MIN_COMPUTE_SMS == 2
    assert "clamp_largest_axis" in policy_tracker.values()
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.isfinite(res_c).all()


def test_dots_ocr_auxiliary_cute_kernels_parity():
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    gen = torch.Generator(device=device).manual_seed(31415)

    # 1. cute_vision_patch_and_rope2d
    p = 64
    pixels = torch.randn((p, 1176), generator=gen, device=device, dtype=torch.float32)
    positions = torch.randint(0, 32, (p, 2), generator=gen, device=device, dtype=torch.int64)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0))
    out_588 = torch.empty((p, 588), dtype=torch.bfloat16, device=device)
    cos = torch.empty((p, 64), dtype=torch.float32, device=device)
    sin = torch.empty((p, 64), dtype=torch.float32, device=device)
    cute_vision_patch_and_rope2d(pixels, positions, inv_freq, out_588, cos, sin)
    ref_588 = pixels.view(p, 3, 2, 196)[:, :, 0, :].reshape(p, 588).to(torch.bfloat16)
    ref_angles = torch.cat([positions[:, 0:1].float() * inv_freq, positions[:, 1:2].float() * inv_freq], dim=-1)
    assert torch.equal(out_588, ref_588)
    assert torch.allclose(cos, ref_angles.cos(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(sin, ref_angles.sin(), atol=1e-5, rtol=1e-5)

    # 2. cute_vision_qkv_rope_split + FP8 variant
    qkv = torch.randn((p, 4608), generator=gen, device=device, dtype=torch.bfloat16)
    q_o = torch.empty((p, 12, 128), dtype=torch.bfloat16, device=device)
    k_o = torch.empty((p, 12, 128), dtype=torch.bfloat16, device=device)
    v_o = torch.empty((p, 12, 128), dtype=torch.bfloat16, device=device)
    cute_vision_qkv_rope_split(qkv, cos, sin, q_o, k_o, v_o)
    qkv_3 = qkv.view(p, 3, 12, 128).float()
    c_b, s_b = cos.unsqueeze(1), sin.unsqueeze(1)
    ref_q = torch.cat([qkv_3[:, 0, :, :64] * c_b - qkv_3[:, 0, :, 64:] * s_b, qkv_3[:, 0, :, 64:] * c_b + qkv_3[:, 0, :, :64] * s_b], dim=-1).to(torch.bfloat16)
    ref_k = torch.cat([qkv_3[:, 1, :, :64] * c_b - qkv_3[:, 1, :, 64:] * s_b, qkv_3[:, 1, :, 64:] * c_b + qkv_3[:, 1, :, :64] * s_b], dim=-1).to(torch.bfloat16)
    ref_v = qkv.view(p, 3, 12, 128)[:, 2]
    assert torch.allclose(q_o.float(), ref_q.float(), atol=2e-2, rtol=1e-2)
    assert torch.allclose(k_o.float(), ref_k.float(), atol=2e-2, rtol=1e-2)
    assert torch.equal(v_o, ref_v)

    q_fp8 = torch.empty((p, 12, 128), dtype=torch.float8_e4m3fn, device=device)
    k_fp8 = torch.empty((p, 12, 128), dtype=torch.float8_e4m3fn, device=device)
    v_fp8 = torch.empty((p, 12, 128), dtype=torch.float8_e4m3fn, device=device)
    cute_vision_qkv_rope_split_fp8(qkv, cos, sin, q_fp8, k_fp8, v_fp8)
    assert torch.allclose(q_fp8.float() / VISION_FP8_QK_SCALE, ref_q.float(), atol=0.35, rtol=0.1)
    assert torch.allclose(v_fp8.float() / VISION_FP8_V_SCALE, ref_v.float(), atol=0.35, rtol=0.1)

    # 3. cute_post_trunk_rmsnorm_layernorm
    res = torch.randn((p, 1536), generator=gen, device=device, dtype=torch.bfloat16)
    mlp_out = torch.randn((p, 1536), generator=gen, device=device, dtype=torch.bfloat16)
    rms_w = torch.randn((1536,), generator=gen, device=device, dtype=torch.bfloat16)
    ln_w = torch.randn((1536,), generator=gen, device=device, dtype=torch.bfloat16)
    ln_b = torch.randn((1536,), generator=gen, device=device, dtype=torch.bfloat16)
    ln_out = torch.empty((p, 1536), dtype=torch.bfloat16, device=device)
    cute_post_trunk_rmsnorm_layernorm(res, mlp_out, rms_w, ln_w, ln_b, ln_out)
    h_add = (res + mlp_out).float()
    y_rms = (h_add * torch.rsqrt((h_add * h_add).mean(dim=-1, keepdim=True) + 1e-5) * rms_w.float()).to(torch.bfloat16).float()
    mean = y_rms.mean(dim=-1, keepdim=True)
    var = ((y_rms - mean) ** 2).mean(dim=-1, keepdim=True)
    ref_ln = ((y_rms - mean) * torch.rsqrt(var + 1e-6) * ln_w.float() + ln_b.float()).to(torch.bfloat16)
    assert torch.allclose(ln_out.float(), ref_ln.float(), atol=3e-2, rtol=2e-2)

    # 4. cute_llm_qkv_bias_rope_kv_write (verifying inactive slot=-1 performs zero mutation)
    cos_t, sin_t = build_rope_tables(128, 128, 1_000_000.0, device)
    llm_qkv = torch.randn((4, 2048), generator=gen, device=device, dtype=torch.bfloat16)
    bias = torch.randn((2048,), generator=gen, device=device, dtype=torch.bfloat16)
    pos_1d = torch.tensor([5, 17, 0, 31], dtype=torch.int64, device=device)
    slots_1d = torch.tensor([3, -1, 7, 11], dtype=torch.int64, device=device)
    q_llm = torch.empty((4, 12, 128), dtype=torch.bfloat16, device=device)
    k_cache = torch.full((1, 128, 2, 128), 7.0, dtype=torch.bfloat16, device=device)
    v_cache = torch.full((1, 128, 2, 128), -3.0, dtype=torch.bfloat16, device=device)
    cute_llm_qkv_bias_rope_kv_write(llm_qkv, bias, pos_1d, slots_1d, cos_t, sin_t, q_llm, k_cache, v_cache)
    # Untouched slots (everything except 3, 7, 11) must preserve sentinel values.
    untouched = [i for i in range(128) if i not in (3, 7, 11)]
    assert (k_cache[0, untouched] == 7.0).all()
    assert (v_cache[0, untouched] == -3.0).all()

    # 5. PreparedRMSNorm(..., encoded=...) (b12x FusedRmsNormMxfp8Kernel, M=135 -> padded_rows=256)
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.rms_norm import PreparedRMSNorm

    m_rows = 135
    res_m = torch.randn((m_rows, 1536), generator=gen, device=device, dtype=torch.bfloat16)
    upd_m = torch.randn((m_rows, 1536), generator=gen, device=device, dtype=torch.bfloat16)
    w_m = torch.randn((1536,), generator=gen, device=device, dtype=torch.bfloat16)
    v_sh, sr_sh, sm_sh = mxfp8.dense_rows_storage_shapes(m_rows, 1536)
    q_act = torch.empty(v_sh, dtype=torch.float8_e4m3fn, device=device)
    sr_act = torch.empty(sr_sh, dtype=torch.uint8, device=device)
    sm_act = torch.empty(sm_sh, dtype=torch.uint8, device=device)
    enc_rows = mxfp8.dense_rows_from_bases(q_act, sr_act, sm_act)
    res_copy = res_m.clone()
    with RecordedPreparationSession(
        device=device,
        checkpoint="dots-ocr-test",
        workload_schema="test",
        numerical_policy="mxfp8",
        autotune_effort="off",
        compile_workers=2,
    ) as norm_session:
        fused_norm = PreparedRMSNorm(
            res_copy, w_m, None, residual=upd_m, eps=1e-6, session=norm_session,
            name="dots.test_res_norm_mxfp8", encoded=enc_rows,
        )
        norm_session.tune(show_progress=False)
        res_copy.copy_(res_m)
        fused_norm(res_copy, upd_m)
    ref_added = (res_m + upd_m).to(torch.bfloat16)
    assert torch.equal(res_copy, ref_added)
    ref_norm_f32 = (
        ref_added.float()
        * torch.rsqrt((ref_added.float() ** 2).mean(dim=-1, keepdim=True) + 1e-6)
        * w_m.float()
    )
    scales = torch.exp2(sr_act.view(m_rows, -1).to(torch.float32) - 127.0).repeat_interleave(32, dim=-1)
    deq = q_act.float() * scales
    cos = torch.nn.functional.cosine_similarity(deq.flatten(), ref_norm_f32.flatten(), dim=0).item()
    assert cos >= 0.997, f"cosine similarity too low: {cos}"
    assert (sm_act != 0).any()


def test_vision_sm120_fp8_attn_prewarm_and_parity():
    from flashinfer.cute_dsl.attention.fmha.sm120 import compile_sm120_fmha_fp8_ragged_kernel

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("SM120/SM121 FP8 ragged FMHA requires compute capability 12.0 or 12.1")

    # 1. Verify precompile_all(..., include_fp8_vit=True) warms the exact cached kernel used at serve time.
    compile_sm120_fmha_fp8_ragged_kernel.cache_clear()
    precompile_cute_kernels(device, max_pos=512, include_mxfp8=True, include_fp8_vit=True)
    after_prewarm = compile_sm120_fmha_fp8_ragged_kernel.cache_info()
    assert after_prewarm.misses == 1

    gen = torch.Generator(device=device).manual_seed(2026)
    cap = 256
    qkv = (0.3 * torch.randn((cap, 4608), generator=gen, device=device)).to(torch.bfloat16)
    positions = torch.randint(0, 32, (cap, 2), generator=gen, device=device, dtype=torch.int64)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0))
    angles = torch.cat([positions[:, 0:1].float() * inv_freq, positions[:, 1:2].float() * inv_freq], dim=-1)
    cos = angles.cos().contiguous()
    sin = angles.sin().contiguous()

    q_fp8 = torch.empty((cap, 12, 128), dtype=torch.float8_e4m3fn, device=device)
    k_fp8 = torch.empty((cap, 12, 128), dtype=torch.float8_e4m3fn, device=device)
    v_fp8 = torch.empty((cap, 12, 128), dtype=torch.float8_e4m3fn, device=device)
    cute_vision_qkv_rope_split_fp8(qkv, cos, sin, q_fp8, k_fp8, v_fp8)

    # 2. Check full-capacity (count == cap) and padded (count < cap) parity vs FP32 SDPA reference.
    for count in (cap, 137):
        cu = torch.tensor([0, count], dtype=torch.int32, device=device)
        out = torch.zeros((cap, 12, 128), dtype=torch.bfloat16, device=device)
        cute_vision_sm120_fp8_attn(q_fp8, k_fp8, v_fp8, cu, out, cap)
        torch.cuda.synchronize(device)

        q_ref = (q_fp8[:count].float() / VISION_FP8_QK_SCALE).transpose(0, 1).unsqueeze(0)
        k_ref = (k_fp8[:count].float() / VISION_FP8_QK_SCALE).transpose(0, 1).unsqueeze(0)
        v_ref = (v_fp8[:count].float() / VISION_FP8_V_SCALE).transpose(0, 1).unsqueeze(0)
        ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref, is_causal=False)[0].transpose(0, 1)

        cos_sim = F.cosine_similarity(out[:count].float().flatten(), ref.flatten(), dim=0).item()
        max_diff = (out[:count].float() - ref).abs().max().item()
        assert torch.isfinite(out).all()
        assert cos_sim > 0.999, f"count={count}: cosine={cos_sim}, max_diff={max_diff}"
        assert max_diff < 0.08, f"count={count}: max_diff={max_diff}"
        if count < cap:
            assert (out[count:] == 0).all(), "padded rows beyond count must remain zero"

    # 3. Check invalid/empty upload case (cu == [0, 0] with nonzero capacity) leaves out zero & finite.
    cu_empty = torch.tensor([0, 0], dtype=torch.int32, device=device)
    out_empty = torch.zeros((cap, 12, 128), dtype=torch.bfloat16, device=device)
    cute_vision_sm120_fp8_attn(q_fp8, k_fp8, v_fp8, cu_empty, out_empty, cap)
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_empty).all()
    assert (out_empty == 0).all()

    # 4. Zero lazy recompilations occurred during the three ragged attention launches.
    after_runs = compile_sm120_fmha_fp8_ragged_kernel.cache_info()
    assert after_runs.misses == after_prewarm.misses == 1
    assert after_runs.hits >= after_prewarm.hits + 3


def test_vision_sm120_fp8_attn_cuda_graph_replay():
    """Verify multi-sequence Dots.OCR FP8 ViT attention CUDA Graph replay on SM120/SM121."""
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("SM120/SM121 FP8 ragged FMHA requires compute capability 12.0 or 12.1")

    precompile_cute_kernels(device, max_pos=512, include_mxfp8=True, include_fp8_vit=True)
    seq_lens = (128, 192, 192)
    cap = sum(seq_lens)
    cu = torch.tensor([0, 128, 320, 512], dtype=torch.int32, device=device)

    def make_inputs(seed: int):
        gen = torch.Generator(device=device).manual_seed(seed)
        qkv = (0.3 * torch.randn((cap, 4608), generator=gen, device=device)).to(torch.bfloat16)
        positions = torch.randint(0, 32, (cap, 2), generator=gen, device=device, dtype=torch.int64)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0))
        angles = torch.cat([positions[:, 0:1].float() * inv_freq, positions[:, 1:2].float() * inv_freq], dim=-1)
        return qkv, angles.cos().contiguous(), angles.sin().contiguous()

    qkv, cos, sin = make_inputs(2101)
    q_fp8 = torch.empty((cap, 12, 128), dtype=torch.float8_e4m3fn, device=device)
    k_fp8 = torch.empty((cap, 12, 128), dtype=torch.float8_e4m3fn, device=device)
    v_fp8 = torch.empty((cap, 12, 128), dtype=torch.float8_e4m3fn, device=device)
    out = torch.full((cap, 12, 128), float("nan"), dtype=torch.bfloat16, device=device)

    def run():
        cute_vision_qkv_rope_split_fp8(qkv, cos, sin, q_fp8, k_fp8, v_fp8)
        cute_vision_sm120_fp8_attn(q_fp8, k_fp8, v_fp8, cu, out, max(seq_lens))

    run()
    torch.cuda.synchronize(device)
    assert torch.isfinite(out).all()

    out.fill_(float("nan"))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    torch.cuda.synchronize(device)

    qkv2, cos2, sin2 = make_inputs(2102)
    qkv.copy_(qkv2)
    cos.copy_(cos2)
    sin.copy_(sin2)
    out.fill_(float("nan"))
    torch.cuda.synchronize(device)

    alloc_before = torch.cuda.memory_stats(device).get("allocation.all.allocated", 0)
    mem_before = torch.cuda.memory_allocated(device)
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.cuda.memory_stats(device).get("allocation.all.allocated", 0) == alloc_before
    assert torch.cuda.memory_allocated(device) == mem_before
    assert torch.isfinite(out).all()

    offset = 0
    for seq_len in seq_lens:
        end = offset + seq_len
        q_ref = (q_fp8[offset:end].float() / VISION_FP8_QK_SCALE).transpose(0, 1).unsqueeze(0)
        k_ref = (k_fp8[offset:end].float() / VISION_FP8_QK_SCALE).transpose(0, 1).unsqueeze(0)
        v_ref = (v_fp8[offset:end].float() / VISION_FP8_V_SCALE).transpose(0, 1).unsqueeze(0)
        ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref, is_causal=False)[0].transpose(0, 1)
        cos_sim = F.cosine_similarity(out[offset:end].float().flatten(), ref.flatten(), dim=0).item()
        max_diff = (out[offset:end].float() - ref).abs().max().item()
        assert cos_sim > 0.999, f"slice [{offset}:{end}]: cosine={cos_sim}, max_diff={max_diff}"
        assert max_diff < 0.08, f"slice [{offset}:{end}]: max_diff={max_diff}"
        offset = end
