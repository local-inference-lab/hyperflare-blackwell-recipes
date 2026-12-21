# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA parity, reduced-grid cooperative clamp, and graph-capture tests for PaddleOCR-VL."""

from __future__ import annotations

import inspect
import math
import os
from types import SimpleNamespace

import cuda.bindings.driver as cuda_drv
import pytest
import torch
import torch.nn.functional as F

from b12x.quantization import mxfp8
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import DeviceRequestState
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

from hyperflare_recipes.components import paged_attention, paged_tma
from hyperflare_recipes.recipes.paddleocr_vl import config
from hyperflare_recipes.recipes.paddleocr_vl import cute_decode_megakernel as mg
from hyperflare_recipes.recipes.paddleocr_vl.cute_kernels import (
    cute_paddle_llm_qkv_mrope_kv_write,
    cute_paddle_residual_rmsnorm_1024_mxfp8,
    cute_paddle_vision_gpu_bicubic_patchify,
    cute_paddle_vision_qkv_rope_split_72_fp8_pad128,
)
from hyperflare_recipes.recipes.paddleocr_vl.decoder import build_inv_freq
from hyperflare_recipes.recipes.paddleocr_vl.vision import (
    PreparedVisionGeneration,
    VisionInputs,
    _op_vision_fmha_fp8_128,
)
from hyperflare_recipes.recipes.paddleocr_vl.weights import StackedLLMWeights

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned CUDA GPU",
)


def _require_sm120(device: torch.device) -> None:
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("PaddleOCR-VL SM120 CuTe-DSL tests require SM120 or SM121")


def _make_stacked_weights(device: torch.device, *, seed: int = 1234):
    gen = torch.Generator(device=device).manual_seed(seed)
    nl = config.NUM_LAYERS
    norm1_all = (0.9 + 0.2 * torch.rand((nl, config.HIDDEN), device=device, dtype=torch.bfloat16, generator=gen))
    norm2_all = (0.9 + 0.2 * torch.rand((nl, config.HIDDEN), device=device, dtype=torch.bfloat16, generator=gen))
    scale = 0.02
    wqkv_bf16 = (torch.randn((nl, config.QKV_OUT, config.HIDDEN), device=device, generator=gen) * scale).to(
        torch.bfloat16
    )
    wo_bf16 = (torch.randn((nl, config.HIDDEN, config.Q_OUT), device=device, generator=gen) * scale).to(
        torch.bfloat16
    )
    wgu_bf16 = (torch.randn((nl, 2 * config.INTER, config.HIDDEN), device=device, generator=gen) * scale).to(
        torch.bfloat16
    )
    wdown_bf16 = (torch.randn((nl, config.HIDDEN, config.INTER), device=device, generator=gen) * scale).to(
        torch.bfloat16
    )
    stacked = StackedLLMWeights(
        norm1_all=norm1_all,
        norm2_all=norm2_all,
        w_qkv_all=wqkv_bf16,
        w_o_all=wo_bf16,
        w_gu_all=wgu_bf16,
        w_down_all=wdown_bf16,
    )
    return stacked, (norm1_all, norm2_all, wqkv_bf16, wo_bf16, wgu_bf16, wdown_bf16)


def _reference_18l_decode(
    residual: torch.Tensor,
    rope_pos: torch.Tensor,
    slots: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    live_counts: torch.Tensor,
    inv_freq: torch.Tensor,
    ref_weights,
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
):
    """Independent PyTorch reference matching PaddleOCR-VL 18-layer BF16 Ernie4_5 GQA decode."""
    norm1_all, norm2_all, wqkv_all, wo_all, wgu_all, wd_all = ref_weights
    x = residual.clone()
    live_seqs = int(live_counts[1].item())
    kv_fp8 = k_caches[0].dtype == torch.float8_e4m3fn

    def rmsnorm(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        inv = torch.rsqrt(tf.pow(2).mean(dim=-1, keepdim=True) + mg.RMS_EPS)
        return ((tf * inv).to(torch.bfloat16).float() * w.float()).to(torch.bfloat16)

    for layer in range(config.NUM_LAYERS):
        xn = rmsnorm(x, norm1_all[layer])
        qkv = F.linear(xn, wqkv_all[layer])
        q = qkv[:, : config.Q_OUT].view(-1, config.Q_HEADS, config.HEAD_DIM)
        k = qkv[:, config.Q_OUT : config.Q_OUT + config.KV_OUT].view(-1, config.KV_HEADS, config.HEAD_DIM)
        v = qkv[:, config.Q_OUT + config.KV_OUT :].view(-1, config.KV_HEADS, config.HEAD_DIM)

        pos_cols = rope_pos.clamp_min(0)[:, None].expand(-1, 64)
        ang = pos_cols.float() * inv_freq[None, :]
        cos = torch.cos(ang).to(torch.bfloat16).float()
        sin = torch.sin(ang).to(torch.bfloat16).float()

        def apply_rope(t: torch.Tensor) -> torch.Tensor:
            t_lo = t[..., :64].float()
            t_hi = t[..., 64:].float()
            c = cos[:, None, :]
            s = sin[:, None, :]
            out_lo = (t_lo * c).to(torch.bfloat16).float() - (t_hi * s).to(torch.bfloat16).float()
            out_hi = (t_hi * c).to(torch.bfloat16).float() + (t_lo * s).to(torch.bfloat16).float()
            return torch.cat([out_lo.to(torch.bfloat16), out_hi.to(torch.bfloat16)], dim=-1)

        q_rot = apply_rope(q)
        k_rot = apply_rope(k)

        kc_flat = k_caches[layer].view(-1, config.KV_HEADS, config.HEAD_DIM)
        vc_flat = v_caches[layer].view(-1, config.KV_HEADS, config.HEAD_DIM)
        for tok in range(x.shape[0]):
            sl = int(slots[tok].item())
            if sl >= 0:
                kc_flat[sl] = k_rot[tok].to(torch.float8_e4m3fn) if kv_fp8 else k_rot[tok]
                vc_flat[sl] = v[tok].to(torch.float8_e4m3fn) if kv_fp8 else v[tok]

        attn_out = torch.zeros_like(q_rot)
        for seq in range(live_seqs):
            qs = int(query_start_loc[seq].item())
            qe = int(query_start_loc[seq + 1].item())
            seq_len = int(lengths[seq].item())
            q_len = qe - qs
            for tok in range(qs, qe):
                tok_kv_len = max(0, seq_len - q_len + (tok - qs) + 1)
                if tok_kv_len == 0:
                    continue
                pos_idx = torch.arange(tok_kv_len, device=x.device)
                pg = page_table[seq, pos_idx // config.PAGE_TOKENS].long()
                sl = pg * config.PAGE_TOKENS + (pos_idx % config.PAGE_TOKENS)
                kk = kc_flat[sl].float()  # [T, KVH, D]
                vv = vc_flat[sl].float()  # [T, KVH, D]
                for kh in range(config.KV_HEADS):
                    qh = q_rot[tok, kh * 8 : (kh + 1) * 8].float()  # [8, D]
                    scores = (qh @ kk[:, kh, :].T) / math.sqrt(config.HEAD_DIM)
                    probs = scores.softmax(dim=-1)
                    attn_out[tok, kh * 8 : (kh + 1) * 8] = (probs @ vv[:, kh, :]).to(torch.bfloat16)

        o_proj = F.linear(attn_out.flatten(1), wo_all[layer])
        x = (x.float() + o_proj.float()).to(torch.bfloat16)
        xn2 = rmsnorm(x, norm2_all[layer])
        gu = F.linear(xn2, wgu_all[layer])
        g, u = gu[:, : config.INTER], gu[:, config.INTER :]
        act = (F.silu(g.float()).to(torch.bfloat16).float() * u.float()).to(torch.bfloat16)
        down = F.linear(act, wd_all[layer])
        x = (x.float() + down.float()).to(torch.bfloat16)
    return x


@pytest.mark.parametrize("kv_fp8", [False, True], ids=["bf16kv", "fp8kv"])
@pytest.mark.parametrize("batch_size", [1, 2, 4], ids=["b1", "b2", "b4"])
def test_megakernel_single_compile_reduced_grid_parity(kv_fp8: bool, batch_size: int):
    """Compile once and verify numerical parity across full, half, 32-CTA, 2-CTA, and 1-CTA grids."""
    device = torch.device("cuda", 0)
    _require_sm120(device)
    torch.cuda.set_device(device)

    num_seqs = batch_size
    num_pages = 16
    pt_stride = 4
    inv_freq = build_inv_freq(500000.0, device)
    stacked, ref_weights = _make_stacked_weights(device, seed=100 + batch_size)

    gen = torch.Generator(device=device).manual_seed(2026 + batch_size)
    kv_dtype = torch.float8_e4m3fn if kv_fp8 else torch.bfloat16
    base_k = [
        (torch.randn((num_pages, config.PAGE_TOKENS, config.KV_HEADS, config.HEAD_DIM), device=device, generator=gen) * 0.25).to(kv_dtype)
        for _ in range(config.NUM_LAYERS)
    ]
    base_v = [
        (torch.randn((num_pages, config.PAGE_TOKENS, config.KV_HEADS, config.HEAD_DIM), device=device, generator=gen) * 0.25).to(kv_dtype)
        for _ in range(config.NUM_LAYERS)
    ]
    base_res = (torch.randn((batch_size, config.HIDDEN), device=device, generator=gen) * 0.5).to(torch.bfloat16)

    # Mix active and inactive rows when batch_size == 4 to exercise padded-slot handling too.
    live_seqs = 3 if batch_size == 4 else batch_size
    seq_lens = [195, 77, 130, 0][:batch_size]
    lengths = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    qsl = torch.tensor([min(i, live_seqs) for i in range(batch_size + 1)], dtype=torch.int32, device=device)
    live_counts = torch.tensor([live_seqs, live_seqs], dtype=torch.int32, device=device)
    page_table = torch.zeros((num_seqs, pt_stride), dtype=torch.int32, device=device)
    for s in range(live_seqs):
        for p in range(pt_stride):
            page_table[s, p] = (s * pt_stride + p) % num_pages
    rope_pos = torch.tensor([max(0, seq_len - 1) for seq_len in seq_lens], dtype=torch.int64, device=device)
    slots_list = []
    for s in range(batch_size):
        if s < live_seqs:
            pos = seq_lens[s] - 1
            pg = int(page_table[s, pos // config.PAGE_TOKENS].item())
            slots_list.append(pg * config.PAGE_TOKENS + (pos % config.PAGE_TOKENS))
        else:
            slots_list.append(-1)
    slots = torch.tensor(slots_list, dtype=torch.int64, device=device)

    ref_k = [t.clone() for t in base_k]
    ref_v = [t.clone() for t in base_v]
    ref_out = _reference_18l_decode(
        base_res, rope_pos, slots, page_table, lengths, qsl, live_counts, inv_freq, ref_weights, ref_k, ref_v
    )

    full_ctas = mg.optimal_num_ctas(device, batch_size)
    scratch_bytes = mg.megakernel_scratch_layout(batch_size, full_ctas)["total_bytes"]
    # Compile ONCE and verify zero additional compilations across all grid sizes.
    compiled = mg.get_compiled_megakernel(device, batch_size, num_seqs, kv_fp8, pt_stride)
    cache_size_after_first = len(mg._CACHE)
    resolved_full = mg.resolve_launch_grid_x(compiled, device, batch_size)
    test_grids = sorted({resolved_full, max(2, resolved_full // 2), min(32, resolved_full), 2, 1}, reverse=True)

    # Dedicated persistent barrier + disposable scratch poisoned with 0xFF (NaN) before each launch.
    barrier = torch.zeros(mg.MEGAKERNEL_BARRIER_BYTES, dtype=torch.uint8, device=device)
    disposable_scratch = torch.empty(scratch_bytes, dtype=torch.uint8, device=device)
    full_out = None
    full_k = None
    full_v = None

    for gx in test_grids:
        disposable_scratch.fill_(0xFF)
        res = base_res.clone()
        kc = [t.clone() for t in base_k]
        vc = [t.clone() for t in base_v]
        mg.cute_decode_megakernel_18l(
            res, rope_pos, slots, page_table, lengths, qsl, live_counts, inv_freq,
            stacked, disposable_scratch, barrier, kc, vc, grid_x=gx,
        )
        torch.cuda.synchronize(device)
        assert len(mg._CACHE) == cache_size_after_first, f"unexpected recompilation for grid_x={gx}"

        max_ref_err = (res[:live_seqs].float() - ref_out[:live_seqs].float()).abs().max().item()
        assert torch.isfinite(res).all()
        assert max_ref_err < 0.12, f"grid_x={gx} max_ref_err={max_ref_err}"

        if full_out is None:
            full_out = res.clone()
            full_k = [t.clone() for t in kc]
            full_v = [t.clone() for t in vc]
        else:
            max_grid_err = (res.float() - full_out.float()).abs().max().item()
            assert max_grid_err <= 3.5e-2, f"grid_x={gx} vs full={resolved_full} max_grid_err={max_grid_err}"
            for li in range(config.NUM_LAYERS):
                assert (kc[li].float() - full_k[li].float()).abs().max().item() <= 3.5e-2
                assert (vc[li].float() - full_v[li].float()).abs().max().item() <= 3.5e-2


def test_megakernel_shared_scratch_cross_batch_transitions_and_sentinel_poison():
    """Verify alternating b=4 -> b=2 -> b=1 -> b=4 -> b=1 on one shared scratch buffer never aliases or corrupts."""
    device = torch.device("cuda", 0)
    _require_sm120(device)
    torch.cuda.set_device(device)

    num_pages = 16
    pt_stride = 4
    inv_freq = build_inv_freq(500000.0, device)
    stacked, ref_weights = _make_stacked_weights(device, seed=404)
    gen = torch.Generator(device=device).manual_seed(505)
    base_k = [
        (torch.randn((num_pages, config.PAGE_TOKENS, config.KV_HEADS, config.HEAD_DIM), device=device, generator=gen) * 0.25).to(torch.bfloat16)
        for _ in range(config.NUM_LAYERS)
    ]
    base_v = [
        (torch.randn((num_pages, config.PAGE_TOKENS, config.KV_HEADS, config.HEAD_DIM), device=device, generator=gen) * 0.25).to(torch.bfloat16)
        for _ in range(config.NUM_LAYERS)
    ]

    max_bytes = max(
        mg.megakernel_scratch_layout(b, mg.optimal_num_ctas(device, b))["total_bytes"]
        for b in range(1, mg.MEGAKERNEL_MAX_BATCH + 1)
    )
    # One shared disposable scratch and one persistent barrier reused across all batch sizes without clearing.
    shared_scratch = torch.full((max_bytes,), 0xA5, dtype=torch.uint8, device=device)
    persistent_barrier = torch.zeros(mg.MEGAKERNEL_BARRIER_BYTES, dtype=torch.uint8, device=device)

    for step_idx, (batch_size, poison_byte) in enumerate([(4, None), (2, None), (1, None), (4, 0x5A), (1, 0xFF), (2, None)]):
        if poison_byte is not None:
            shared_scratch.fill_(poison_byte)
        step_gen = torch.Generator(device=device).manual_seed(9000 + step_idx)
        res = (torch.randn((batch_size, config.HIDDEN), device=device, generator=step_gen) * 0.5).to(torch.bfloat16)
        seq_lens = [190, 95, 140, 64][:batch_size]
        lengths = torch.tensor(seq_lens, dtype=torch.int32, device=device)
        qsl = torch.arange(batch_size + 1, dtype=torch.int32, device=device)
        live_counts = torch.tensor([batch_size, batch_size], dtype=torch.int32, device=device)
        page_table = torch.zeros((batch_size, pt_stride), dtype=torch.int32, device=device)
        for s in range(batch_size):
            for p in range(pt_stride):
                page_table[s, p] = (s * pt_stride + p) % num_pages
        rope_pos = torch.tensor([sl - 1 for sl in seq_lens], dtype=torch.int64, device=device)
        slots = torch.tensor(
            [int(page_table[s, (seq_lens[s] - 1) // config.PAGE_TOKENS].item()) * config.PAGE_TOKENS + ((seq_lens[s] - 1) % config.PAGE_TOKENS) for s in range(batch_size)],
            dtype=torch.int64,
            device=device,
        )

        ref_k = [t.clone() for t in base_k]
        ref_v = [t.clone() for t in base_v]
        ref_out = _reference_18l_decode(
            res, rope_pos, slots, page_table, lengths, qsl, live_counts, inv_freq, ref_weights, ref_k, ref_v
        )

        kc = [t.clone() for t in base_k]
        vc = [t.clone() for t in base_v]
        mg.cute_decode_megakernel_18l(
            res, rope_pos, slots, page_table, lengths, qsl, live_counts, inv_freq,
            stacked, shared_scratch, persistent_barrier, kc, vc,
        )
        torch.cuda.synchronize(device)
        assert torch.isfinite(res).all(), f"step={step_idx} b={batch_size} produced non-finite output"
        max_err = (res.float() - ref_out.float()).abs().max().item()
        assert max_err < 0.12, f"step={step_idx} b={batch_size} poison={poison_byte} max_err={max_err}"


def test_megakernel_cuda_graph_capture_cooperative_policy():
    """Verify CUDA graph capture emits CU_LAUNCH_ATTRIBUTE_COOPERATIVE=1, clamp_largest_axis, and min_compute_sms=1."""
    device = torch.device("cuda", 0)
    _require_sm120(device)
    torch.cuda.set_device(device)

    from b12x._lib.utils.device import track_capture_min_compute_sms
    from ignition.runtime_patches.static_triton import track_capture_cooperative_policies

    batch_size = 4
    num_pages = 16
    inv_freq = build_inv_freq(500000.0, device)
    stacked, ref_weights = _make_stacked_weights(device, seed=777)

    gen = torch.Generator(device=device).manual_seed(888)
    base_k = [
        (torch.randn((num_pages, config.PAGE_TOKENS, config.KV_HEADS, config.HEAD_DIM), device=device, generator=gen) * 0.2).to(torch.bfloat16)
        for _ in range(config.NUM_LAYERS)
    ]
    base_v = [
        (torch.randn((num_pages, config.PAGE_TOKENS, config.KV_HEADS, config.HEAD_DIM), device=device, generator=gen) * 0.2).to(torch.bfloat16)
        for _ in range(config.NUM_LAYERS)
    ]
    base_res = (torch.randn((batch_size, config.HIDDEN), device=device, generator=gen) * 0.4).to(torch.bfloat16)
    seq_lens = [132, 65, 97, 41]
    rope_pos = torch.tensor([sl - 1 for sl in seq_lens], dtype=torch.int64, device=device)
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).view(batch_size, 4)
    lengths = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    qsl = torch.arange(batch_size + 1, dtype=torch.int32, device=device)
    live_counts = torch.tensor([batch_size, batch_size], dtype=torch.int32, device=device)
    slots = torch.tensor(
        [int(page_table[s, (seq_lens[s] - 1) // config.PAGE_TOKENS].item()) * config.PAGE_TOKENS + ((seq_lens[s] - 1) % config.PAGE_TOKENS) for s in range(batch_size)],
        dtype=torch.int64,
        device=device,
    )

    full_ctas = mg.optimal_num_ctas(device, batch_size)
    scratch = torch.zeros(mg.megakernel_scratch_layout(batch_size, full_ctas)["total_bytes"], dtype=torch.uint8, device=device)
    barrier = torch.zeros(mg.MEGAKERNEL_BARRIER_BYTES, dtype=torch.uint8, device=device)

    ref_k = [t.clone() for t in base_k]
    ref_v = [t.clone() for t in base_v]
    ref_out = _reference_18l_decode(
        base_res, rope_pos, slots, page_table, lengths, qsl, live_counts, inv_freq, ref_weights, ref_k, ref_v,
    )

    res = base_res.clone()
    kc = [t.clone() for t in base_k]
    vc = [t.clone() for t in base_v]
    mg.cute_decode_megakernel_18l(
        res, rope_pos, slots, page_table, lengths, qsl, live_counts, inv_freq, stacked, scratch, barrier, kc, vc
    )
    torch.cuda.synchronize(device)
    assert (res.float() - ref_out.float()).abs().max().item() < 0.12

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with track_capture_min_compute_sms() as sm_tr, track_capture_cooperative_policies() as pol_tr:
        with torch.cuda.graph(graph):
            mg.cute_decode_megakernel_18l(
                res, rope_pos, slots, page_table, lengths, qsl, live_counts, inv_freq,
                stacked, scratch, barrier, kc, vc,
            )
    torch.cuda.synchronize(device)
    assert sm_tr["min_compute_sms"] == 1

    raw_graph = cuda_drv.CUgraph(int(graph.raw_cuda_graph()))
    err, _, count = cuda_drv.cuGraphGetNodes(raw_graph)
    assert err == cuda_drv.CUresult.CUDA_SUCCESS and count > 0
    err, nodes, _ = cuda_drv.cuGraphGetNodes(raw_graph, count)
    assert err == cuda_drv.CUresult.CUDA_SUCCESS
    coop_funcs: list[int] = []
    for node in nodes:
        err_t, ntype = cuda_drv.cuGraphNodeGetType(node)
        if err_t == cuda_drv.CUresult.CUDA_SUCCESS and ntype == cuda_drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            err_p, params = cuda_drv.cuGraphKernelNodeGetParams(node)
            assert err_p == cuda_drv.CUresult.CUDA_SUCCESS
            err_a, attr = cuda_drv.cuGraphKernelNodeGetAttribute(
                node, cuda_drv.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_COOPERATIVE
            )
            if err_a == cuda_drv.CUresult.CUDA_SUCCESS and int(attr.cooperative) == 1:
                coop_funcs.append(int(params.func))
    assert len(coop_funcs) == 1, f"expected 1 cooperative megakernel node, got {len(coop_funcs)}"
    assert pol_tr.get(coop_funcs[0]) == "clamp_largest_axis", (
        f"expected clamp_largest_axis on {coop_funcs[0]:#x}, got {pol_tr!r}"
    )
    graph.reset()

    # Also verify reduced-grid (2 CTAs) parity with poisoned scratch on the same compiled specialization.
    scratch.fill_(0xFF)
    res_low = base_res.clone()
    kc_low = [t.clone() for t in base_k]
    vc_low = [t.clone() for t in base_v]
    mg.cute_decode_megakernel_18l(
        res_low, rope_pos, slots, page_table, lengths, qsl, live_counts, inv_freq,
        stacked, scratch, barrier, kc_low, vc_low, grid_x=2,
    )
    torch.cuda.synchronize(device)
    assert (res_low.float() - ref_out.float()).abs().max().item() < 0.12


@pytest.mark.parametrize(
    ("dim", "batch_rows", "gated"),
    [(128, 1, False), (128, 4, False), (256, 1, False), (256, 1, True)],
    ids=["d128_b1", "d128_b4_packed", "d256_b1", "d256_b1_gated"],
)
def test_paged_tma_dim128_256_and_packed_prefill_parity(dim: int, batch_rows: int, gated: bool):
    """Verify paged_tma supports dim in (128, 256), packed multi-sequence pages, and PDL execution."""
    device = torch.device("cuda", 0)
    _require_sm120(device)
    torch.cuda.set_device(device)
    from flashinfer.cute_dsl.attention.fmha.sm120 import compile_sm120_fmha_fp8_paged_kernel

    per_seq = 128
    rows = batch_rows * per_seq
    heads, kv_heads, page = (16, 2, 128) if dim == 128 else (4, 1, 128)
    pages = batch_rows * 2
    gen = torch.Generator(device=device).manual_seed(900 + dim + batch_rows + int(gated))
    query = (torch.randn((rows, heads, dim), device=device, dtype=torch.bfloat16, generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    key = (torch.randn((pages, page, kv_heads, dim), device=device, dtype=torch.bfloat16, generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    value = (torch.randn((pages, page, kv_heads, dim), device=device, dtype=torch.bfloat16, generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    gate = torch.randn((rows, heads, dim), device=device, dtype=torch.bfloat16, generator=gen) * 2 if gated else None
    table = torch.arange(pages, device=device, dtype=torch.int32).view(batch_rows, 2)
    lengths = torch.full((batch_rows,), per_seq, device=device, dtype=torch.int32)
    cu = torch.arange(0, rows + 1, per_seq, device=device, dtype=torch.int32)
    out = torch.empty((rows, heads, dim), device=device, dtype=torch.bfloat16)

    assert paged_tma.supports(query, key, value, table, cu, out) is True
    balanced = table.shape[0] == 1
    q_desc = paged_tma.Query(rows, heads, kv_heads, dim, page, gated, True, balanced)
    kernel = compile_sm120_fmha_fp8_paged_kernel(
        in_dtype=torch.float8_e4m3fn,
        out_dtype=torch.bfloat16,
        num_qo_heads=q_desc.heads,
        num_kv_heads=q_desc.kv_heads,
        head_dim=q_desc.dim,
        is_causal=True,
        kv_tile=128,
        q_tile=128,
        num_tokens_per_page=q_desc.page,
        device=device,
        balanced_scheduler=q_desc.balanced,
        kv_layout="NHD",
        with_output_gate=q_desc.gated,
    )
    state = paged_tma.State(q_desc, kernel)
    scratch = torch.empty(4 * lengths.numel(), dtype=torch.uint8, device=device)
    out.fill_(float("nan"))
    state.run(query, key, value, table, lengths, cu, out, scratch, output_gate=gate)
    torch.cuda.synchronize(device)

    scale = dim ** -0.5
    group = heads // kv_heads
    for seq in range(batch_rows):
        p0 = int(table[seq, 0].item())
        k_seq = key[p0].float()
        v_seq = value[p0].float()
        q_seq = query[seq * per_seq : (seq + 1) * per_seq].float()
        for tok in (0, 63, 127):
            for kh in range(kv_heads):
                qh = q_seq[tok, kh * group : (kh + 1) * group]
                scores = (qh @ k_seq[: tok + 1, kh, :].T) * scale
                expected = scores.softmax(-1) @ v_seq[: tok + 1, kh, :]
                if gate is not None:
                    expected = expected * gate[seq * per_seq + tok, kh * group : (kh + 1) * group].float().sigmoid()
                torch.testing.assert_close(
                    out[seq * per_seq + tok, kh * group : (kh + 1) * group].float(),
                    expected,
                    atol=0.03,
                    rtol=0.06,
                )


def test_prepared_paged_attention_packed_fp8_inactive_rows_and_bf16_guard():
    """Verify PreparedPagedAttention selects PreparedTma for packed FP8 dim=128 with zero-length rows and rejects BF16 multi-row."""
    device = torch.device("cuda", 0)
    _require_sm120(device)
    torch.cuda.set_device(device)

    rows, batch_rows, heads, kv_heads, dim, page = 256, 4, 16, 2, 128, 128
    pages = 8
    gen = torch.Generator(device=device).manual_seed(1414)
    query = (torch.randn((rows, heads, dim), device=device, dtype=torch.bfloat16, generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    key = (torch.randn((pages, page, kv_heads, dim), device=device, dtype=torch.bfloat16, generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    value = (torch.randn((pages, page, kv_heads, dim), device=device, dtype=torch.bfloat16, generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    table = torch.arange(pages, device=device, dtype=torch.int32).view(batch_rows, 2)
    # Heterogeneous packed lengths including inactive zero-length rows (q_len == 0).
    seq_lens = [64, 0, 96, 0]
    lengths = torch.tensor(seq_lens, device=device, dtype=torch.int32)
    cu = torch.tensor([0, 64, 64, 160, 160], device=device, dtype=torch.int32)
    out = torch.full((rows, heads, dim), float("nan"), device=device, dtype=torch.bfloat16)

    with RecordedPreparationSession(
        device=device,
        autotune_effort="off",
        checkpoint="test",
        workload_schema="paddleocr-vl-test",
        numerical_policy="default",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        attn = paged_attention.PreparedPagedAttention(
            query, key, value, table, lengths, cu, out,
            mode="prefill", width=1, session=session, workspace=arena, name="packed_fp8_d128",
        )
        assert isinstance(attn.tma, paged_tma.PreparedTma)
        session.tune(show_progress=False)
        arena.release_preparation()
        attn()
        torch.cuda.synchronize(device)

    assert torch.isfinite(out[:160]).all()
    scale = dim ** -0.5
    group = heads // kv_heads
    for seq, q_len in enumerate(seq_lens):
        if q_len == 0:
            continue
        start = int(cu[seq].item())
        p0 = int(table[seq, 0].item())
        k_seq = key[p0].float()
        v_seq = value[p0].float()
        q_seq = query[start : start + q_len].float()
        for tok in (0, q_len // 2, q_len - 1):
            for kh in range(kv_heads):
                qh = q_seq[tok, kh * group : (kh + 1) * group]
                scores = (qh @ k_seq[: tok + 1, kh, :].T) * scale
                expected = scores.softmax(-1) @ v_seq[: tok + 1, kh, :]
                torch.testing.assert_close(
                    out[start + tok, kh * group : (kh + 1) * group].float(),
                    expected,
                    atol=0.03,
                    rtol=0.06,
                )

    # Guard: multi-row BF16-query callers (qwen38_dense packed/mixed) must NOT be routed to TMA.
    for guard_dim in (128, 256):
        q_bf16 = torch.empty((rows, heads, guard_dim), device=device, dtype=torch.bfloat16)
        k_fp8 = torch.empty((pages, page, kv_heads, guard_dim), device=device, dtype=torch.float8_e4m3fn)
        v_fp8 = torch.empty((pages, page, kv_heads, guard_dim), device=device, dtype=torch.float8_e4m3fn)
        out_g = torch.empty((rows, heads, guard_dim), device=device, dtype=torch.bfloat16)
        assert paged_tma.supports(q_bf16, k_fp8, v_fp8, table, cu, out_g) is False
        # Single-row BF16-query remains supported (preserving qwen38_dense single-request TMA).
        assert paged_tma.supports(q_bf16, k_fp8, v_fp8, table[:1], cu[:2], out_g) is True


def test_cute_llm_qkv_mrope_and_rmsnorm_mxfp8_parity():
    """Verify 3D MRoPE KV scatter (including inactive slot=-1) and fused RMSNorm->MXFP8 quant."""
    device = torch.device("cuda", 0)
    _require_sm120(device)
    torch.cuda.set_device(device)

    tokens = 16
    gen = torch.Generator(device=device).manual_seed(321)
    qkv = (torch.randn((tokens, config.QKV_OUT), device=device, dtype=torch.bfloat16, generator=gen) * 0.5)
    rope_pos = torch.randint(0, 64, (tokens, 3), device=device, dtype=torch.int64, generator=gen)
    inv_freq = build_inv_freq(500000.0, device)
    slots = torch.tensor([i if i < 12 else -1 for i in range(tokens)], device=device, dtype=torch.int64)
    q_out = torch.empty((tokens, config.Q_HEADS, config.HEAD_DIM), device=device, dtype=torch.bfloat16)
    k_cache = torch.full((2, config.PAGE_TOKENS, config.KV_HEADS, config.HEAD_DIM), 7.0, device=device, dtype=torch.bfloat16)
    v_cache = torch.full((2, config.PAGE_TOKENS, config.KV_HEADS, config.HEAD_DIM), -3.0, device=device, dtype=torch.bfloat16)

    cute_paddle_llm_qkv_mrope_kv_write(qkv, rope_pos, inv_freq, slots, q_out, k_cache, v_cache)
    torch.cuda.synchronize(device)

    # Inactive slots beyond 11 must remain untouched.
    assert torch.all(k_cache[0, 12:] == 7.0)
    assert torch.all(v_cache[0, 12:] == -3.0)
    v_ref = qkv[:12, config.Q_OUT + config.KV_OUT :].view(12, config.KV_HEADS, config.HEAD_DIM)
    assert torch.equal(v_cache[0, :12], v_ref)

    # Verify fused residual + RMSNorm(1024) + MXFP8 quantization.
    res = torch.randn((tokens, config.HIDDEN), device=device, dtype=torch.bfloat16, generator=gen)
    upd = torch.randn((tokens, config.HIDDEN), device=device, dtype=torch.bfloat16, generator=gen)
    w = torch.ones((config.HIDDEN,), device=device, dtype=torch.bfloat16)
    v_sh, sr_sh, sm_sh = mxfp8.dense_rows_storage_shapes(tokens, config.HIDDEN)
    q_a = torch.empty(v_sh, dtype=torch.float8_e4m3fn, device=device)
    sr_a = torch.empty(sr_sh, dtype=torch.uint8, device=device)
    sm_a = torch.empty(sm_sh, dtype=torch.uint8, device=device)
    res_copy = res.clone()
    cute_paddle_residual_rmsnorm_1024_mxfp8(res_copy, upd, w, q_a, sr_a, sm_a, eps=1e-5)
    torch.cuda.synchronize(device)
    expected_res = (res.float() + upd.float()).to(torch.bfloat16)
    torch.testing.assert_close(res_copy, expected_res, atol=1e-3, rtol=1e-3)
    scales_f32 = (2.0 ** (sr_a.to(torch.int32) - 127).float()).repeat_interleave(32, dim=-1)
    deq = (q_a.float() * scales_f32).squeeze(0)
    ref_norm = expected_res.float() * torch.rsqrt(expected_res.float().pow(2).mean(-1, keepdim=True) + 1e-5)
    torch.testing.assert_close(deq, ref_norm, atol=0.25, rtol=0.15)


def test_vision_fp8_active_slice_fmha_parity():
    """Verify companion FlashInfer valid_head_dim=72 SM120 FP8 ragged FMHA path when installed."""
    device = torch.device("cuda", 0)
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("SM120 FP8 ragged vision FMHA requires SM120")
    from flashinfer.cute_dsl.attention.fmha.sm120 import compile_sm120_fmha_fp8_ragged_kernel

    if "valid_head_dim" not in inspect.signature(compile_sm120_fmha_fp8_ragged_kernel).parameters:
        pytest.skip("companion local-inference-lab/flashinfer valid_head_dim support not installed")
    torch.cuda.set_device(device)

    total_p = 256
    cu = torch.tensor([0, 96, 256], dtype=torch.int32, device=device)
    gen = torch.Generator(device=device).manual_seed(555)
    qkv = (torch.randn((total_p, 3 * config.VISION_HIDDEN), device=device, dtype=torch.bfloat16, generator=gen) * 0.4)
    qkv_bias = (torch.randn((3 * config.VISION_HIDDEN,), device=device, dtype=torch.bfloat16, generator=gen) * 0.1)
    ang = torch.randn((total_p, config.VISION_HEAD_DIM // 2), device=device, dtype=torch.float32, generator=gen)
    cos, sin = torch.cos(ang), torch.sin(ang)

    q_fp8 = torch.empty((total_p, config.VISION_HEADS, config.VISION_HEAD_DIM_PAD), dtype=torch.float8_e4m3fn, device=device)
    k_fp8 = torch.empty_like(q_fp8)
    v_fp8 = torch.empty_like(q_fp8)
    cute_paddle_vision_qkv_rope_split_72_fp8_pad128(qkv, cos, sin, q_fp8, k_fp8, v_fp8, qkv_bias=qkv_bias)
    out = torch.empty((total_p, config.VISION_HEADS, config.VISION_HEAD_DIM), dtype=torch.bfloat16, device=device)
    _op_vision_fmha_fp8_128(q_fp8, k_fp8, v_fp8, out, cu, 256)
    torch.cuda.synchronize(device)

    scale = config.VISION_HEAD_DIM ** -0.5
    for s_idx in range(2):
        lo, hi = int(cu[s_idx].item()), int(cu[s_idx + 1].item())
        q_s = q_fp8[lo:hi, :, : config.VISION_HEAD_DIM].float().transpose(0, 1)  # [H, L, 72]
        k_s = k_fp8[lo:hi, :, : config.VISION_HEAD_DIM].float().transpose(0, 1)
        v_s = v_fp8[lo:hi, :, : config.VISION_HEAD_DIM].float().transpose(0, 1)
        scores = torch.matmul(q_s, k_s.transpose(-2, -1)) * scale
        expected = torch.matmul(scores.softmax(-1), v_s).transpose(0, 1)
        torch.testing.assert_close(out[lo:hi].float(), expected, atol=0.05, rtol=0.08)


class _StubBatchedVisionEncoder:
    """Minimal GPU-backed PreparedVision stand-in exercising real GPU bicubic patchify and publication."""

    def __init__(self, inputs: VisionInputs, capacity: int, max_batch: int, output_fn):
        device = inputs.vision_num_images.device
        self.inputs = inputs
        self.capacity = capacity
        self.max_batch = max_batch
        self.img_meta = torch.zeros((max_batch, 10), dtype=torch.int32, device=device)
        self.cu = torch.zeros(max_batch + 1, dtype=torch.int32, device=device)
        self.num_images = torch.zeros(1, dtype=torch.int32, device=device)
        self.num_patches = torch.zeros(1, dtype=torch.int32, device=device)
        self.num_features = torch.zeros(1, dtype=torch.int32, device=device)
        self._patches = torch.zeros((capacity, 3 * config.VISION_PATCH_SIZE * config.VISION_PATCH_SIZE), dtype=torch.bfloat16, device=device)
        self._patch_rc_hw = torch.zeros((capacity, 4), dtype=torch.int32, device=device)
        self._cos = torch.zeros((capacity, config.VISION_HEAD_DIM // 2), dtype=torch.float32, device=device)
        self._sin = torch.zeros((capacity, config.VISION_HEAD_DIM // 2), dtype=torch.float32, device=device)
        self._inv_freq = torch.ones(config.VISION_HEAD_DIM // 4, dtype=torch.float32, device=device)
        self._output_fn = output_fn

    def __call__(self, raw_rgb: torch.Tensor) -> torch.Tensor:
        cute_paddle_vision_gpu_bicubic_patchify(
            raw_rgb,
            self.img_meta,
            self.cu,
            self.num_images,
            self.num_patches,
            self._inv_freq,
            self._patches,
            self._cos,
            self._sin,
            self._patch_rc_hw,
        )
        return self._output_fn(self)


def _make_batched_vision_harness(device: torch.device, output_fn, *, capacity: int = 128, max_batch: int = 4, slots: int = 8):
    inputs = VisionInputs.allocate(device, max_batch=max_batch, raw_rgb_bytes=64 * 64 * 3 * max_batch)
    inputs.vision_raw_rgb.fill_(128)
    requests = DeviceRequestState.allocate(device, vocab_size=config.VOCABULARY, capacity=slots)
    state = SimpleNamespace(
        requests=requests,
        arena=torch.full((slots, config.FEATURES_PER_REQUEST, config.HIDDEN), -9.0, dtype=torch.bfloat16, device=device),
        generation=torch.zeros(slots, dtype=torch.int64, device=device),
        count=torch.zeros(slots, dtype=torch.int32, device=device),
    )
    completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.tensor([1], dtype=torch.int64, device=device)
    encoder = _StubBatchedVisionEncoder(inputs, capacity, max_batch, output_fn)
    runner = PreparedVisionGeneration(encoder, state, completion, frame, sequence)
    return inputs, requests, state, completion, encoder, runner


@pytest.mark.parametrize(
    ("grid_h", "grid_w", "n_patches_val", "cu_vals"),
    [
        # cu[n_imgs] < n_patches[0] (16 < 32)
        (4, 4, 32, [0, 16, 32, 32, 32]),
        # cu[n_imgs] > n_patches[0] (32 > 16)
        (8, 4, 16, [0, 32, 16, 16, 16]),
    ],
    ids=["cu_n_imgs_lt_n_patches", "cu_n_imgs_gt_n_patches"],
)
def test_vision_generation_rejects_mismatched_inactive_cu_seqlens(
    grid_h: int, grid_w: int, n_patches_val: int, cu_vals: list[int]
):
    """Verify cu[n_imgs] != n_patches[0] fails batch validation closed without GPU crash or arena writes."""
    device = torch.device("cuda", 0)
    _require_sm120(device)
    torch.cuda.set_device(device)

    out_tensor = torch.ones((32, config.HIDDEN), dtype=torch.bfloat16, device=device)
    inputs, requests, state, _completion, encoder, runner = _make_batched_vision_harness(
        device, lambda _enc: out_tensor, capacity=128, max_batch=4, slots=4
    )
    requests.generation[0] = 10
    requests.status[0] = 1

    inputs.vision_num_images.fill_(1)
    inputs.vision_num_patches.fill_(n_patches_val)
    inputs.vision_num_features.fill_(n_patches_val // 4)
    inputs.vision_cu_seqlens.copy_(torch.tensor(cu_vals, dtype=torch.int32, device=device))
    inputs.vision_req_gens.copy_(torch.tensor([10, 0, 0, 0], dtype=torch.int64, device=device))
    inputs.vision_img_meta.zero_()
    # [rgb_off, src_h, src_w, grid_h, grid_w, patch_off, feat_off, image_slot, dst_off, req_slot]
    inputs.vision_img_meta[0].copy_(
        torch.tensor([0, 28, 28, grid_h, grid_w, 0, 0, 0, 0, 0], dtype=torch.int32, device=device)
    )

    _, errors = runner()
    torch.cuda.synchronize(device)
    assert torch.equal(errors, torch.ones(4, dtype=torch.int32, device=device))
    assert int(encoder.num_images.item()) == 0
    assert int(encoder.num_patches.item()) == 0
    assert int(encoder.num_features.item()) == 0
    assert torch.all(state.arena == -9.0)
    assert int(state.generation[0].item()) == 0
    assert int(state.count[0].item()) == 0
    assert int(requests.status[0].item()) == 3
    assert int(requests.error_code[0].item()) == 129


def test_vision_generation_isolates_sibling_cancellation_and_nan_failures():
    """Verify cancelled siblings and single-image NaN outputs never corrupt or fail healthy siblings."""
    device = torch.device("cuda", 0)
    _require_sm120(device)
    torch.cuda.set_device(device)

    # Part 1: 4-image batch where row 1 has a stale generation (evicted/recycled slot) and row 3 has status != 1.
    out_ok = torch.zeros((32, config.HIDDEN), dtype=torch.bfloat16, device=device)
    out_ok[0:4].fill_(1.25)
    out_ok[4:8].fill_(99.0)
    out_ok[8:12].fill_(2.5)
    out_ok[12:16].fill_(88.0)

    inputs, requests, state, _completion, _encoder, runner = _make_batched_vision_harness(
        device, lambda _enc: out_ok, capacity=128, max_batch=4, slots=6
    )
    # Slot 0: live healthy; Slot 1: recycled to newer gen 21; Slot 2: live healthy; Slot 3: already cancelled (status=2).
    requests.generation[:4].copy_(torch.tensor([10, 21, 30, 40], dtype=torch.int64, device=device))
    requests.status[:4].copy_(torch.tensor([1, 1, 1, 2], dtype=torch.int32, device=device))
    state.generation[1] = 21
    state.count[1] = 7

    inputs.vision_num_images.fill_(4)
    inputs.vision_num_patches.fill_(64)
    inputs.vision_num_features.fill_(16)
    inputs.vision_cu_seqlens.copy_(torch.tensor([0, 16, 32, 48, 64], dtype=torch.int32, device=device))
    inputs.vision_req_gens.copy_(torch.tensor([10, 20, 30, 40], dtype=torch.int64, device=device))
    for k in range(4):
        inputs.vision_img_meta[k].copy_(
            torch.tensor([k * 28 * 28 * 3, 28, 28, 4, 4, k * 16, k * 4, k, 0, k], dtype=torch.int32, device=device)
        )

    _, errors = runner()
    torch.cuda.synchronize(device)
    assert errors.tolist() == [0, 2, 0, 2]
    # Healthy rows 0 and 2 completed and wrote exact features.
    assert torch.all(state.arena[0, :4] == 1.25)
    assert torch.all(state.arena[2, :4] == 2.5)
    assert (int(state.generation[0].item()), int(state.count[0].item())) == (10, 4)
    assert (int(state.generation[2].item()), int(state.count[2].item())) == (30, 4)
    assert (int(requests.status[0].item()), int(requests.error_code[0].item())) == (1, 0)
    assert (int(requests.status[2].item()), int(requests.error_code[2].item())) == (1, 0)
    # Stale-generation row 1 and already-cancelled row 3 left arena and newer request state intact.
    assert torch.all(state.arena[1] == -9.0)
    assert torch.all(state.arena[3] == -9.0)
    assert (int(state.generation[1].item()), int(state.count[1].item())) == (21, 7)
    assert (int(requests.status[1].item()), int(requests.error_code[1].item())) == (1, 0)
    assert (int(state.generation[3].item()), int(state.count[3].item())) == (0, 0)
    assert (int(requests.status[3].item()), int(requests.error_code[3].item())) == (2, 0)

    # Part 2: 3-image batch where row 1 produces a NaN feature; only row 1 fails with status=3, error_code=192.
    out_nan = torch.zeros((32, config.HIDDEN), dtype=torch.bfloat16, device=device)
    out_nan[0:4].fill_(1.5)
    out_nan[4:8].fill_(2.0)
    out_nan[5, 17] = float("nan")
    out_nan[8:12].fill_(3.0)

    inputs2, requests2, state2, _completion2, _encoder2, runner2 = _make_batched_vision_harness(
        device, lambda _enc: out_nan, capacity=128, max_batch=4, slots=6
    )
    requests2.generation[:3].copy_(torch.tensor([10, 20, 30], dtype=torch.int64, device=device))
    requests2.status[:3].copy_(torch.tensor([1, 1, 1], dtype=torch.int32, device=device))

    inputs2.vision_num_images.fill_(3)
    inputs2.vision_num_patches.fill_(48)
    inputs2.vision_num_features.fill_(12)
    inputs2.vision_cu_seqlens.copy_(torch.tensor([0, 16, 32, 48, 48], dtype=torch.int32, device=device))
    inputs2.vision_req_gens.copy_(torch.tensor([10, 20, 30, 0], dtype=torch.int64, device=device))
    inputs2.vision_img_meta.zero_()
    for k in range(3):
        inputs2.vision_img_meta[k].copy_(
            torch.tensor([k * 28 * 28 * 3, 28, 28, 4, 4, k * 16, k * 4, k, 0, k], dtype=torch.int32, device=device)
        )

    _, errors2 = runner2()
    torch.cuda.synchronize(device)
    assert errors2[:3].tolist() == [0, 64, 0]
    # Failing row 1 is marked failed without advancing FeatureEpoch / FeatureCount.
    assert (int(requests2.status[1].item()), int(requests2.error_code[1].item())) == (3, 192)
    assert (int(state2.generation[1].item()), int(state2.count[1].item())) == (0, 0)
    # Healthy siblings 0 and 2 still publish valid features and stay live.
    assert torch.all(state2.arena[0, :4] == 1.5)
    assert torch.all(state2.arena[2, :4] == 3.0)
    assert (int(state2.generation[0].item()), int(state2.count[0].item())) == (10, 4)
    assert (int(state2.generation[2].item()), int(state2.count[2].item())) == (30, 4)
    assert (int(requests2.status[0].item()), int(requests2.error_code[0].item())) == (1, 0)
    assert (int(requests2.status[2].item()), int(requests2.error_code[2].item())) == (1, 0)
