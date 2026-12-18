# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 (GB300) numerical and CUDA-graph verification for NemoChonk kernel components.

Covers both NemoChonk Nano (dim=3072, 24 GDP heads, 16 MQA heads, 4 indexer heads,
512E x 768x4096 latent MoE, score-space router bias, unbounded GDP decay) and
NemoChonk Flash (dim=5632, 40 GDP heads, 32 MQA heads, 8 indexer heads,
512E x 1536x7168 latent MoE, logit-space router bias, -20.0 GDP decay lower bound).
"""

from __future__ import annotations

import math

import pytest
import torch

from hyperflare_recipes.components.gdp_sm103 import (
    PreparedFusedGdpDecode,
    PreparedGatedRmsNorm,
    PreparedGdpDecodePrep,
    PreparedGdpPrefillPrep,
    Sm103GdpDecodeMtp,
    Sm103GdpPrefill,
)
from hyperflare_recipes.components.sm103_mxfp4_csf import (
    PreparedSm103Mxfp4CsfExpand,
    allocate_shared_mma_scale_scratch,
    encode_mxfp4_csf_plane,
)
from hyperflare_recipes.components.sm103_mxfp4_moe import (
    PreparedLatentMoEPrologue,
    PreparedRowMajorMxfp8Quantize,
    PreparedSigmoidBiasRouter,
    Sm103Mxfp4ClampedRelu2Experts,
    pack_mxfp4_scales_to_mma,
)
from hyperflare_recipes.components.sparse_mqa_sm103 import (
    FP8_MQA_ROW_BYTES,
    INDEX_RECORD_BYTES,
    PreparedFp8MqaKvWrite,
    PreparedFp8SparseMqa,
    Sm103NemochonkIndexer,
    _indexer_k_quant_write_planar_kernel,
)
from hyperflare_recipes.components.wide_residual import (
    PreparedClampedReLU2,
    PreparedWideResidualStep,
    swizzled_mxfp8_scale_shape,
)


def _require_sm103() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    cc = torch.cuda.get_device_capability(0)
    if cc != (10, 3):
        pytest.skip(f"SM103 (GB300) required, got CC {cc}")
    return torch.device("cuda:0")


def _dequant_mxfp4(w_u8: torch.Tensor, sf_u8: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(
        [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ],
        dtype=torch.float32,
        device=w_u8.device,
    )
    lo = (w_u8 & 0x0F).long()
    hi = ((w_u8 >> 4) & 0x0F).long()
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(w_u8.shape[0], -1)
    scales = torch.where(sf_u8 == 0, torch.zeros_like(sf_u8, dtype=torch.float32), torch.pow(2.0, sf_u8.float() - 127.0))
    return (vals.reshape(w_u8.shape[0], -1, 32) * scales.unsqueeze(-1)).reshape(w_u8.shape[0], -1)


def _dequant_mxfp8(q_fp8: torch.Tensor, sf_u8: torch.Tensor) -> torch.Tensor:
    scales = torch.where(sf_u8 == 0, torch.zeros_like(sf_u8, dtype=torch.float32), torch.pow(2.0, sf_u8.float() - 127.0))
    return (q_fp8.float().reshape(q_fp8.shape[0], -1, 32) * scales.unsqueeze(-1)).reshape_as(q_fp8).float()


def _ref_gdp_seq(q, k, v, s0, a_log, a, dt_bias, b, lower_bound=None):
    t_steps, heads, k_dim = q.shape
    num_householder = k.shape[1]
    scale = 1.0 / math.sqrt(k_dim)
    state = s0.float().clone()
    outs = []
    for t in range(t_steps):
        x = a[t].float() + dt_bias.float()
        sp = torch.where(x <= 20.0, torch.log1p(torch.exp(x)), x)
        g = -torch.exp(a_log.float()) * sp
        if lower_bound is not None:
            g = torch.clamp(g, min=lower_bound)
        state = state * torch.exp(g)[:, None, None]
        for u in range(num_householder):
            ku = k[t, u].float()
            ku = ku * torch.rsqrt((ku * ku).sum(dim=-1, keepdim=True) + 1e-6)
            vu = v[t, u].float()
            beta = torch.sigmoid(b[t, u].float())
            pred = (state * ku[:, None, :]).sum(dim=-1)
            state = state + (beta[:, None] * (vu - pred))[:, :, None] * ku[:, None, :]
        qt = q[t].float()
        qt = qt * torch.rsqrt((qt * qt).sum(dim=-1, keepdim=True) + 1e-6)
        outs.append(scale * (state * qt[:, None, :]).sum(dim=-1))
    return torch.stack(outs, dim=0).to(torch.bfloat16), state


@pytest.mark.parametrize("hidden,inter", [(3072, 12288), (5632, 22528)])
@pytest.mark.parametrize("rows", [1, 8, 129])
def test_wide_residual_and_clamped_relu2_cuda_graph(hidden: int, inter: int, rows: int) -> None:
    import flashinfer

    device = _require_sm103()
    torch.manual_seed(0)

    streams = torch.randn(rows, 3 * hidden, dtype=torch.bfloat16, device=device)
    new_streams = torch.empty_like(streams)
    update = torch.randn(rows, hidden, dtype=torch.bfloat16, device=device)
    extra = torch.randn(rows, hidden, dtype=torch.bfloat16, device=device)
    w_logit = torch.randn(3, dtype=torch.bfloat16, device=device)
    ret_logit = torch.randn(3, dtype=torch.bfloat16, device=device)
    r_logit1 = torch.randn(3, dtype=torch.bfloat16, device=device)
    r_logit2 = torch.randn(3, dtype=torch.bfloat16, device=device)
    norm_w1 = torch.randn(hidden, dtype=torch.bfloat16, device=device)
    norm_w2 = torch.randn(hidden, dtype=torch.bfloat16, device=device)
    out1 = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
    out2 = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
    q1 = torch.empty(rows, hidden, dtype=torch.float8_e4m3fn, device=device)
    scale1 = torch.empty(swizzled_mxfp8_scale_shape(rows, hidden), dtype=torch.uint8, device=device)

    step = PreparedWideResidualStep(
        streams,
        num_streams=3,
        hidden_size=hidden,
        max_forget=0.1,
        new_streams=new_streams,
        update=update,
        extra_update=extra,
        write_logit=w_logit,
        retention_logit=ret_logit,
        read_logit1=r_logit1,
        weight1=norm_w1,
        out1=out1,
        q1=q1,
        scale1=scale1,
        read_logit2=r_logit2,
        weight2=norm_w2,
        out2=out2,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    new_streams.zero_()
    out1.zero_()
    out2.zero_()
    graph.replay()
    torch.cuda.synchronize()

    s_ref = streams.view(rows, 3, hidden).float()
    upd = update.float() + extra.float()
    ws = torch.sigmoid(w_logit.float()) * 2.0
    ret = 1.0 - 0.1 * torch.sigmoid(-ret_logit.float())
    s_new_ref = (s_ref * ret[None, :, None] + upd[:, None, :] * ws[None, :, None]).to(torch.bfloat16)
    r1 = torch.sigmoid(r_logit1.float()).to(torch.bfloat16).float()
    r2 = torch.sigmoid(r_logit2.float()).to(torch.bfloat16).float()
    m1 = (s_new_ref.float() * r1[None, :, None]).sum(dim=1).to(torch.bfloat16).float()
    m2 = (s_new_ref.float() * r2[None, :, None]).sum(dim=1).to(torch.bfloat16).float()
    o1_ref = (m1 * torch.rsqrt(m1.square().mean(dim=-1, keepdim=True) + 1e-5) * norm_w1.float()).to(torch.bfloat16)
    o2_ref = (m2 * torch.rsqrt(m2.square().mean(dim=-1, keepdim=True) + 1e-5) * norm_w2.float()).to(torch.bfloat16)
    q1_ref, sc1_ref = flashinfer.mxfp8_quantize(out1, is_sf_swizzled_layout=True)

    assert torch.allclose(new_streams.view(rows, 3, hidden), s_new_ref, atol=1e-2, rtol=1e-2)
    assert torch.allclose(out1, o1_ref, atol=2e-2, rtol=1e-2)
    assert torch.allclose(out2, o2_ref, atol=2e-2, rtol=1e-2)
    assert torch.equal(scale1.view(-1), sc1_ref.view(-1))
    assert (q1.float() - q1_ref.float()).abs().max().item() <= 1e-6

    x = torch.randn(rows, inter, dtype=torch.bfloat16, device=device) * 8.0
    y = torch.empty_like(x)
    q_act = torch.empty(rows, inter, dtype=torch.float8_e4m3fn, device=device)
    sc_act = torch.empty(swizzled_mxfp8_scale_shape(rows, inter), dtype=torch.uint8, device=device)
    act_bf16 = PreparedClampedReLU2(x, clamp_scale=16.0, out=y)
    act_mxfp8 = PreparedClampedReLU2(x, clamp_scale=16.0, q_out=q_act, scale_out=sc_act)
    act_bf16()
    act_mxfp8()
    y_ref = torch.relu(16.0 * torch.tanh(x.float() / 16.0)).square().to(torch.bfloat16)
    q_ref, sc_ref = flashinfer.mxfp8_quantize(y, is_sf_swizzled_layout=True)
    assert torch.allclose(y, y_ref, atol=2e-2, rtol=1e-2)
    assert torch.equal(sc_act.view(-1), sc_ref.view(-1))
    assert (q_act.float() - q_ref.float()).abs().max().item() <= 1e-6


@pytest.mark.parametrize("bias_space", ["score", "logit"])
@pytest.mark.parametrize("rows", [4, 512])
def test_sigmoid_bias_router_and_padding(bias_space: str, rows: int) -> None:
    device = _require_sm103()
    torch.manual_seed(1)

    logits = torch.randn(rows, 512, dtype=torch.float32, device=device)
    bias = torch.randn(512, dtype=torch.float32, device=device) * 0.25
    is_pad = torch.zeros(rows, dtype=torch.bool, device=device)
    is_pad[-1] = True
    ids = torch.empty(rows, 10, dtype=torch.int32, device=device)
    wts = torch.empty(rows, 10, dtype=torch.float32, device=device)

    router = PreparedSigmoidBiasRouter(
        logits, bias, ids, wts, top_k=10, routed_scale=3.16, bias_space=bias_space, is_padding=is_pad
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        router()
    ids.zero_()
    wts.zero_()
    graph.replay()
    torch.cuda.synchronize()

    keys = (logits + bias) if bias_space == "logit" else (torch.sigmoid(logits) + bias)
    _, ref_ids = torch.topk(keys, 10, dim=-1)
    ref_w = torch.sigmoid(torch.gather(logits, 1, ref_ids))
    ref_w = ref_w / ref_w.sum(dim=-1, keepdim=True) * 3.16
    assert torch.equal(ids[:-1], ref_ids[:-1].int())
    assert torch.allclose(wts[:-1], ref_w[:-1], atol=1e-5, rtol=1e-5)
    assert (ids[-1] == -1).all() and (wts[-1] == 0.0).all()


@pytest.mark.parametrize("hidden,inter", [(768, 4096), (1536, 7168)])
def test_sm103_mxfp4_clamped_relu2_experts_cuda_graph(hidden: int, inter: int) -> None:
    device = _require_sm103()
    torch.manual_seed(2)

    num_experts, top_k, rows = 512, 10, 4
    w1_u8 = torch.randint(0, 256, (num_experts, inter, hidden // 2), dtype=torch.uint8, device=device)
    w1_sf = torch.randint(120, 128, (num_experts, inter, hidden // 32), dtype=torch.uint8, device=device)
    w2_u8 = torch.randint(0, 256, (num_experts, hidden, inter // 2), dtype=torch.uint8, device=device)
    w2_sf = torch.randint(120, 128, (num_experts, hidden, inter // 32), dtype=torch.uint8, device=device)

    experts = Sm103Mxfp4ClampedRelu2Experts(
        w1_u8, w1_sf, w2_u8, w2_sf,
        num_experts=num_experts, top_k=top_k, max_num_tokens=rows,
        clamp_scale=16.0, use_fused_finalize=False,
    )
    x = torch.randn(rows, hidden, dtype=torch.bfloat16, device=device) * 0.25
    x_q = torch.empty(rows, hidden, dtype=torch.float8_e4m3fn, device=device)
    x_sf = torch.empty(rows, hidden // 32, dtype=torch.uint8, device=device)
    quant = PreparedRowMajorMxfp8Quantize(x, x_q, x_sf)
    quant()
    ids = torch.randint(0, num_experts, (rows, top_k), dtype=torch.int32, device=device)
    wts = torch.rand(rows, top_k, dtype=torch.float32, device=device)
    wts = wts / wts.sum(dim=-1, keepdim=True) * 3.16

    out_eager = experts.run_mxfp8(x_q, x_sf, ids, wts).clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        quant()
        out_graph = experts.run_mxfp8(x_q, x_sf, ids, wts)
    out_graph.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_eager, out_graph)

    x_dq = _dequant_mxfp8(x_q, x_sf)
    ref = torch.zeros(rows, hidden, dtype=torch.float32, device=device)
    for t in range(rows):
        for k_idx in range(top_k):
            e = int(ids[t, k_idx].item())
            w = float(wts[t, k_idx].item())
            h = torch.relu(16.0 * torch.tanh((x_dq[t] @ _dequant_mxfp4(w1_u8[e], w1_sf[e]).T) / 16.0)).square()
            ref[t] += w * (h @ _dequant_mxfp4(w2_u8[e], w2_sf[e]).T)
    cos = torch.nn.functional.cosine_similarity(out_graph.float().flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.995


@pytest.mark.parametrize("heads,lower_bound", [(24, None), (40, -20.0)])
def test_sm103_gdp_prefill_and_decode_mtp_cuda_graph(heads: int, lower_bound: float | None) -> None:
    device = _require_sm103()
    torch.manual_seed(3)
    k_dim, v_dim, num_u = 128, 64, 3

    # Prefill (varlen 2 sequences)
    total_t = 64
    q = torch.randn(total_t, heads, k_dim, dtype=torch.bfloat16, device=device)
    k = torch.randn(total_t, num_u, heads, k_dim, dtype=torch.bfloat16, device=device)
    v = torch.randn(total_t, num_u, heads, v_dim, dtype=torch.bfloat16, device=device)
    a = torch.randn(total_t, heads, dtype=torch.bfloat16, device=device) * 4.0 + 3.0
    b = torch.randn(total_t, num_u, heads, dtype=torch.float32, device=device)
    a_log = torch.randn(heads, dtype=torch.float32, device=device)
    dt_bias = torch.randn(heads, dtype=torch.float32, device=device)
    cu = torch.tensor([0, 37, 64], dtype=torch.int32, device=device)
    state_init = torch.randn(4, heads, v_dim, k_dim, dtype=torch.float32, device=device) * 0.1
    state_pool = state_init.clone()
    state_idx = torch.tensor([1, 3], dtype=torch.int32, device=device)
    out = torch.empty(total_t, heads, v_dim, dtype=torch.bfloat16, device=device)

    prefill = Sm103GdpPrefill(
        q, k, v, a, b, a_log, dt_bias, state_pool, state_idx, cu, out, lower_bound=lower_bound
    )
    state_pool.copy_(state_init)
    gp = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gp):
        prefill()
    state_pool.copy_(state_init)
    out.zero_()
    gp.replay()
    torch.cuda.synchronize()

    o0, s0 = _ref_gdp_seq(q[:37], k[:37], v[:37], state_init[1], a_log, a[:37], dt_bias, b[:37], lower_bound)
    o1, s1 = _ref_gdp_seq(q[37:], k[37:], v[37:], state_init[3], a_log, a[37:], dt_bias, b[37:], lower_bound)
    o_ref = torch.cat([o0, o1], dim=0)
    assert torch.nn.functional.cosine_similarity(out.float().flatten(), o_ref.float().flatten(), dim=0).item() > 0.999
    assert torch.nn.functional.cosine_similarity(state_pool[1].flatten(), s0.flatten(), dim=0).item() > 0.999
    assert torch.nn.functional.cosine_similarity(state_pool[3].flatten(), s1.flatten(), dim=0).item() > 0.999

    # Decode / MTP (4 requests, row 3 inactive, T=4 tokens)
    batch, t_mtp = 4, 4
    qd = torch.randn(batch, t_mtp, heads, k_dim, dtype=torch.bfloat16, device=device)
    kd = torch.randn(batch, t_mtp, num_u, heads, k_dim, dtype=torch.bfloat16, device=device)
    vd = torch.randn(batch, t_mtp, num_u, heads, v_dim, dtype=torch.bfloat16, device=device)
    ad = torch.randn(batch, t_mtp, heads, dtype=torch.bfloat16, device=device) * 4.0 + 3.0
    bd = torch.randn(batch, t_mtp, num_u, heads, dtype=torch.bfloat16, device=device)
    pool_init = torch.randn(8, heads, v_dim, k_dim, dtype=torch.float32, device=device) * 0.1
    pool_d = pool_init.clone()
    init_idx = torch.tensor([0, 2, 5, -1], dtype=torch.int32, device=device)
    out_idx = torch.tensor([1, 3, 6, -1], dtype=torch.int32, device=device)
    out_d = torch.empty(batch, t_mtp, heads, v_dim, dtype=torch.bfloat16, device=device)

    dec = Sm103GdpDecodeMtp(
        qd, kd, vd, pool_d, init_idx, a_log, ad, dt_bias, bd, out_d,
        lower_bound=lower_bound, output_state_indices=out_idx,
    )
    pool_d.copy_(pool_init)
    dec()
    pool_d.copy_(pool_init)
    gd = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gd):
        dec()
    pool_d.copy_(pool_init)
    out_d.zero_()
    gd.replay()
    torch.cuda.synchronize()

    for bi in range(3):
        ro, rs = _ref_gdp_seq(qd[bi], kd[bi], vd[bi], pool_init[init_idx[bi]], a_log, ad[bi], dt_bias, bd[bi], lower_bound)
        assert torch.nn.functional.cosine_similarity(out_d[bi].float().flatten(), ro.float().flatten(), dim=0).item() > 0.999
        assert torch.nn.functional.cosine_similarity(pool_d[out_idx[bi]].flatten(), rs.flatten(), dim=0).item() > 0.999
    assert torch.equal(pool_d[7], pool_init[7])


@pytest.mark.parametrize("q_heads,idx_heads", [(16, 4), (32, 8)])
def test_sm103_fp8_sparse_mqa_and_indexer_cuda_graph(q_heads: int, idx_heads: int) -> None:
    device = _require_sm103()
    torch.manual_seed(4)

    page_size, num_pages, total_tokens = 64, 80, 4096
    kv_cache = torch.zeros((num_pages, page_size, FP8_MQA_ROW_BYTES), dtype=torch.uint8, device=device)
    k_in = torch.randn(total_tokens + 1, 256, dtype=torch.bfloat16, device=device)
    v_in = torch.randn(total_tokens + 1, 256, dtype=torch.bfloat16, device=device)
    slots = torch.cat([
        torch.arange(total_tokens, dtype=torch.int32, device=device),
        torch.tensor([-1], dtype=torch.int32, device=device),
    ])
    PreparedFp8MqaKvWrite(k_in, v_in, kv_cache, slots)()

    rows_u8 = kv_cache.view(-1, FP8_MQA_ROW_BYTES)[:total_tokens]
    k_fp8 = rows_u8[:, :256].view(torch.float8_e4m3fn).float()
    v_fp8 = rows_u8[:, 256:512].view(torch.float8_e4m3fn).float()
    sc = rows_u8[:, 512:528].contiguous().view(torch.float32)
    k_dq = torch.cat([k_fp8[:, :128] * sc[:, 0:1], k_fp8[:, 128:] * sc[:, 1:2]], dim=-1)
    v_dq = torch.cat([v_fp8[:, :128] * sc[:, 2:3], v_fp8[:, 128:] * sc[:, 3:4]], dim=-1)

    block_table = torch.arange(num_pages, dtype=torch.int32, device=device).view(1, num_pages).repeat(4, 1)
    for rows in (1, 4, 160):
        q = torch.randn(rows, q_heads, 256, dtype=torch.bfloat16, device=device)
        sel = torch.randint(0, total_tokens, (rows, 2048), dtype=torch.int32, device=device)
        sel[:, -32:] = -1
        reqs = torch.zeros(rows, dtype=torch.int32, device=device)
        if rows == 4:
            reqs[3] = -1
        pos = torch.full((rows,), total_tokens - 1, dtype=torch.int32, device=device)
        pos[0] = 2000
        out = torch.empty_like(q)
        attn = PreparedFp8SparseMqa(q, kv_cache, sel, block_table, reqs, pos, out)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            attn()
        out.zero_()
        g.replay()
        torch.cuda.synchronize()

        min_cos = 0.9999 if rows <= 128 else 0.995
        for r in range(min(rows, 2)):
            idx = sel[r]
            valid_idx = idx[(idx >= 0) & (idx <= pos[r])].long()
            probs = torch.softmax((q[r].float() @ k_dq[valid_idx].T) / math.sqrt(256), dim=-1)
            ref = (probs @ v_dq[valid_idx]).to(torch.bfloat16)
            assert torch.nn.functional.cosine_similarity(out[r].float().flatten(), ref.float().flatten(), dim=0).item() > min_cos
        if rows == 4:
            assert (out[3] == 0).all()

    for next_n in (1, 4):
        batch = 2
        max_seq_len = 4096
        kv_fused = torch.zeros((num_pages, page_size * INDEX_RECORD_BYTES), dtype=torch.uint8, device=device)
        k_hist = torch.randn(3000, 128, dtype=torch.bfloat16, device=device)
        _indexer_k_quant_write_planar_kernel[(3000,)](
            k_hist, k_hist.stride(0), kv_fused, kv_fused.stride(0),
            torch.arange(3000, dtype=torch.int32, device=device), 1e-10,
            PAGE_SIZE=page_size, HEAD_DIM=128, num_warps=2,
        )
        bt = torch.arange(max_seq_len // page_size, dtype=torch.int32, device=device).unsqueeze(0).repeat(batch, 1).contiguous()
        seq_lens = torch.tensor([3000 + next_n, 2500], dtype=torch.int32, device=device)
        q_idx = torch.randn(batch * next_n, idx_heads, 128, dtype=torch.bfloat16, device=device)
        w_idx = torch.randn(batch * next_n, idx_heads, dtype=torch.bfloat16, device=device)
        k_new = torch.randn(batch * next_n, 128, dtype=torch.bfloat16, device=device)
        # Write new keys for request 0 in the fused Q+K launch; keep request 1 masked (-1).
        slot_new = torch.full((batch * next_n,), -1, dtype=torch.int32, device=device)
        slot_new[:next_n] = torch.arange(3000, 3000 + next_n, dtype=torch.int32, device=device)
        out_idx = torch.empty((batch * next_n, 2048), dtype=torch.int32, device=device)

        idxer = Sm103NemochonkIndexer(
            q_idx, w_idx, k_new, kv_fused, slot_new, bt, seq_lens, out_idx,
            next_n=next_n, max_seq_len=max_seq_len, page_size=page_size,
        )
        gi = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gi):
            idxer()
        out_idx.fill_(-99)
        gi.replay()
        torch.cuda.synchronize()

        pages_u8 = kv_fused.view(num_pages, page_size * INDEX_RECORD_BYTES)
        total_k = 3000 + next_n
        k_fp8_all = pages_u8[:, :page_size * 128].reshape(-1, 128).view(torch.float8_e4m3fn).float()[:total_k]
        k_sc_all = pages_u8[:, page_size * 128:].contiguous().view(torch.float32).reshape(-1)[:total_k]
        k_eff = k_fp8_all * k_sc_all[:, None]
        for row_i in range(batch * next_n):
            vis = int(seq_lens[row_i // next_n].item()) - (next_n - 1 - (row_i % next_n))
            qr = idxer.q_fp8[row_i, :idx_heads].float()
            wr = idxer.weights_fp32[row_i, :idx_heads].float()
            ref_logits = (wr[:, None] * torch.relu(qr @ k_eff[:vis].T)).sum(dim=0)
            assert (idxer.logits[row_i, :vis] - ref_logits).abs().max().item() < 1e-4
            ref_sum = torch.topk(ref_logits, 2048).values.sum().item()
            got_sum = ref_logits[out_idx[row_i].long()].sum().item()
            assert abs(ref_sum - got_sum) < 1e-2


def test_wide_residual_chunked_prefill_flash() -> None:
    device = _require_sm103()
    torch.manual_seed(11)
    rows, hidden, num_streams = 64, 5632, 3
    streams = torch.randn(rows, num_streams * hidden, dtype=torch.bfloat16, device=device)
    update = torch.randn(rows, hidden, dtype=torch.bfloat16, device=device)
    extra = torch.randn(rows, hidden, dtype=torch.bfloat16, device=device)
    write_logit = torch.randn(num_streams, dtype=torch.bfloat16, device=device)
    ret_logit = torch.randn(num_streams, dtype=torch.bfloat16, device=device)
    read1 = torch.randn(num_streams, dtype=torch.bfloat16, device=device)
    read2 = torch.randn(num_streams, dtype=torch.bfloat16, device=device)
    w1 = torch.randn(hidden, dtype=torch.bfloat16, device=device)
    w2 = torch.randn(hidden, dtype=torch.bfloat16, device=device)

    out_streams = torch.empty_like(streams)
    out1 = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
    out2 = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
    q1 = torch.empty(rows, hidden, dtype=torch.float8_e4m3fn, device=device)
    sf1 = torch.empty(swizzled_mxfp8_scale_shape(rows, hidden), dtype=torch.uint8, device=device)

    step = PreparedWideResidualStep(
        streams,
        num_streams=num_streams,
        hidden_size=hidden,
        new_streams=out_streams,
        update=update,
        extra_update=extra,
        write_logit=write_logit,
        retention_logit=ret_logit,
        read_logit1=read1,
        weight1=w1,
        out1=out1,
        q1=q1,
        scale1=sf1,
        read_logit2=read2,
        weight2=w2,
        out2=out2,
    )
    assert step.chunked
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    out1.zero_()
    g.replay()
    torch.cuda.synchronize()

    # Compare against PyTorch reference.
    s_ref = streams.view(rows, num_streams, hidden).float()
    upd = update.float() + extra.float()
    ws = torch.sigmoid(write_logit.float()) * 2.0
    ret = 1.0 - 0.1 * torch.sigmoid(-ret_logit.float())
    new_s = (s_ref * ret[None, :, None] + upd[:, None, :] * ws[None, :, None]).to(torch.bfloat16)
    assert torch.allclose(out_streams.view(rows, num_streams, hidden), new_s, atol=1e-2, rtol=1e-2)

    r1 = torch.sigmoid(read1.float()).to(torch.bfloat16).float()
    mix1 = (new_s.float() * r1[None, :, None]).sum(dim=1).to(torch.bfloat16).float()
    ref1 = (mix1 * torch.rsqrt((mix1 * mix1).mean(dim=-1, keepdim=True) + 1e-5) * w1.float()).to(torch.bfloat16)
    assert torch.allclose(out1, ref1, atol=2e-2, rtol=1e-2)

    from flashinfer import mxfp8_quantize

    ref_q1, ref_sf1 = mxfp8_quantize(out1, is_sf_swizzled_layout=True)
    assert torch.equal(q1.view(torch.uint8), ref_q1.view(torch.uint8))
    assert torch.equal(sf1.flatten(), ref_sf1.view(torch.uint8).flatten())


@pytest.mark.parametrize(
    "latent_dim,bias_space",
    [(768, "score"), (1536, "logit")],
)
def test_latent_moe_prologue_with_norm_and_padding(latent_dim: int, bias_space: str) -> None:
    device = _require_sm103()
    torch.manual_seed(17)
    rows, num_experts, top_k = 4, 512, 10
    routed_scale = 3.16
    packed = torch.randn(rows, latent_dim + num_experts, dtype=torch.bfloat16, device=device)
    norm_w = torch.randn(latent_dim, dtype=torch.bfloat16, device=device)
    bias = torch.randn(num_experts, dtype=torch.float32, device=device) * 0.2
    is_pad = torch.tensor([False, False, True, False], dtype=torch.bool, device=device)

    q_out = torch.empty(rows, latent_dim, dtype=torch.float8_e4m3fn, device=device)
    sf_out = torch.empty(rows, latent_dim // 32, dtype=torch.uint8, device=device)
    topk_ids = torch.empty(rows, top_k, dtype=torch.int32, device=device)
    topk_w = torch.empty(rows, top_k, dtype=torch.float32, device=device)

    pro = PreparedLatentMoEPrologue(
        packed,
        bias,
        q_out,
        sf_out,
        topk_ids,
        topk_w,
        latent_dim=latent_dim,
        num_experts=num_experts,
        top_k=top_k,
        routed_scale=routed_scale,
        bias_space=bias_space,
        norm_weight=norm_w,
        is_padding=is_pad,
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        pro()
    q_out.zero_()
    topk_ids.fill_(-9)
    g.replay()
    torch.cuda.synchronize()

    # Reference latent RMSNorm + row-major MXFP8 quantize.
    lat = packed[:, :latent_dim].float()
    lat_norm = (lat * torch.rsqrt((lat * lat).mean(dim=-1, keepdim=True) + 1e-5) * norm_w.float()).to(torch.bfloat16)
    ref_q = torch.empty_like(q_out)
    ref_sf = torch.empty_like(sf_out)
    PreparedRowMajorMxfp8Quantize(lat_norm, ref_q, ref_sf)()
    torch.cuda.synchronize()
    assert torch.nn.functional.cosine_similarity(
        q_out.float().flatten(), ref_q.float().flatten(), dim=0
    ).item() > 0.9995
    assert (sf_out == ref_sf).float().mean().item() > 0.99

    # Reference router.
    ref_ids = torch.empty_like(topk_ids)
    ref_w = torch.empty_like(topk_w)
    PreparedSigmoidBiasRouter(
        packed[:, latent_dim:].float().contiguous(),
        bias,
        ref_ids,
        ref_w,
        top_k=top_k,
        routed_scale=routed_scale,
        bias_space=bias_space,
        is_padding=is_pad,
    )()
    torch.cuda.synchronize()
    assert torch.equal(topk_ids, ref_ids)
    assert torch.allclose(topk_w, ref_w, atol=1e-5, rtol=1e-5)
    assert (topk_ids[2] == -1).all() and (topk_w[2] == 0.0).all()


@pytest.mark.parametrize("heads", [24, 40])
def test_gdp_decode_prefill_prep_and_gated_norm(heads: int) -> None:
    device = _require_sm103()
    torch.manual_seed(23)
    num_u, k_dim, v_dim = 3, 128, 64
    q_dim = heads * k_dim
    k_total = num_u * heads * k_dim
    v_total = num_u * heads * v_dim
    conv_dim = q_dim + k_total + v_total
    conv_w = torch.randn(conv_dim, 4, dtype=torch.bfloat16, device=device)

    # 1. Decode / MTP prep with per-token conv_state rollback snapshots & inactive row.
    batch, t_steps = 3, 4
    qkv = torch.randn(batch, t_steps, conv_dim, dtype=torch.bfloat16, device=device)
    conv_state = torch.randn(16, 3, conv_dim, dtype=torch.bfloat16, device=device)
    init_state_copy = conv_state.clone()
    init_idx = torch.tensor([0, -1, 1], dtype=torch.int32, device=device)
    step_idx = torch.tensor([[2, 3, 4, 5], [-1, -1, -1, -1], [6, 7, 8, 9]], dtype=torch.int32, device=device)
    q_out = torch.full((batch, t_steps, heads, k_dim), 7.0, dtype=torch.bfloat16, device=device)
    k_out = torch.full((batch, t_steps, num_u, heads, k_dim), 7.0, dtype=torch.bfloat16, device=device)
    v_out = torch.full((batch, t_steps, num_u, heads, v_dim), 7.0, dtype=torch.bfloat16, device=device)

    dec_prep = PreparedGdpDecodePrep(
        qkv, conv_w, conv_state, init_idx, q_out, k_out, v_out, conv_step_indices=step_idx
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        dec_prep()
    conv_state.copy_(init_state_copy)
    g.replay()
    torch.cuda.synchronize()

    # Inactive row 1 must be zeroed and state slots untouched.
    assert (q_out[1] == 0).all() and (k_out[1] == 0).all() and (v_out[1] == 0).all()
    for b, init_s in [(0, 0), (2, 1)]:
        s0, s1, s2 = (
            init_state_copy[init_s, 0].float(),
            init_state_copy[init_s, 1].float(),
            init_state_copy[init_s, 2].float(),
        )
        for t in range(t_steps):
            x = qkv[b, t].float()
            acc = s0 * conv_w[:, 0].float() + s1 * conv_w[:, 1].float() + s2 * conv_w[:, 2].float() + x * conv_w[:, 3].float()
            y = (acc * torch.sigmoid(acc)).to(torch.bfloat16)
            assert torch.allclose(q_out[b, t], y[:q_dim].view(heads, k_dim), atol=1e-2, rtol=1e-2)
            assert torch.allclose(
                k_out[b, t], y[q_dim : q_dim + k_total].view(heads, num_u, k_dim).transpose(0, 1), atol=1e-2, rtol=1e-2
            )
            assert torch.allclose(
                v_out[b, t], y[q_dim + k_total :].view(heads, num_u, v_dim).transpose(0, 1), atol=1e-2, rtol=1e-2
            )
            s0, s1, s2 = s1, s2, x
            snap = conv_state[step_idx[b, t].item()]
            assert torch.equal(snap[0], s0.to(torch.bfloat16))
            assert torch.equal(snap[1], s1.to(torch.bfloat16))
            assert torch.equal(snap[2], s2.to(torch.bfloat16))

    # 2. Varlen prefill prep testing seq_len in {1, 2, 7, 19} and mixed has_initial_state.
    lengths = [1, 2, 7, 19]
    cu = torch.tensor([0, 1, 3, 10, 29], dtype=torch.int32, device=device)
    total_tok = 29
    qkv_p = torch.randn(total_tok, conv_dim, dtype=torch.bfloat16, device=device)
    cs_p = torch.randn(8, 3, conv_dim, dtype=torch.bfloat16, device=device)
    cs_p_init = cs_p.clone()
    s_idx_p = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
    has_init = torch.tensor([True, True, False, True], dtype=torch.bool, device=device)
    qp = torch.empty((total_tok, heads, k_dim), dtype=torch.bfloat16, device=device)
    kp = torch.empty((total_tok, num_u, heads, k_dim), dtype=torch.bfloat16, device=device)
    vp = torch.empty((total_tok, num_u, heads, v_dim), dtype=torch.bfloat16, device=device)

    pre_prep = PreparedGdpPrefillPrep(
        qkv_p, conv_w, cs_p, cu, s_idx_p, qp, kp, vp, has_initial_state=has_init
    )
    gp = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gp):
        pre_prep()
    cs_p.copy_(cs_p_init)
    gp.replay()
    torch.cuda.synchronize()

    for seq_i, slen in enumerate(lengths):
        st, en = int(cu[seq_i].item()), int(cu[seq_i + 1].item())
        slot = int(s_idx_p[seq_i].item())
        if has_init[seq_i]:
            s0, s1, s2 = cs_p_init[slot, 0].float(), cs_p_init[slot, 1].float(), cs_p_init[slot, 2].float()
        else:
            s0 = s1 = s2 = torch.zeros(conv_dim, dtype=torch.float32, device=device)
        for tok in range(st, en):
            x = qkv_p[tok].float()
            acc = s0 * conv_w[:, 0].float() + s1 * conv_w[:, 1].float() + s2 * conv_w[:, 2].float() + x * conv_w[:, 3].float()
            y = (acc * torch.sigmoid(acc)).to(torch.bfloat16)
            assert torch.allclose(qp[tok], y[:q_dim].view(heads, k_dim), atol=1e-2, rtol=1e-2)
            assert torch.allclose(
                kp[tok], y[q_dim : q_dim + k_total].view(heads, num_u, k_dim).transpose(0, 1), atol=1e-2, rtol=1e-2
            )
            assert torch.allclose(
                vp[tok], y[q_dim + k_total :].view(heads, num_u, v_dim).transpose(0, 1), atol=1e-2, rtol=1e-2
            )
            s0, s1, s2 = s1, s2, x
        assert torch.equal(cs_p[slot, 0], s0.to(torch.bfloat16))
        assert torch.equal(cs_p[slot, 1], s1.to(torch.bfloat16))
        assert torch.equal(cs_p[slot, 2], s2.to(torch.bfloat16))

    # 3. Per-head Mamba-2 gated RMSNorm (group_size=64).
    x_norm = torch.randn(4, heads * v_dim, dtype=torch.bfloat16, device=device)
    gate = torch.randn(4, heads * v_dim, dtype=torch.bfloat16, device=device)
    gn_w = torch.randn(heads * v_dim, dtype=torch.bfloat16, device=device)
    gn_out = torch.empty_like(x_norm)
    gn = PreparedGatedRmsNorm(x_norm, gate, gn_w, gn_out, group_size=v_dim)
    gn_g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gn_g):
        gn()
    gn_out.zero_()
    gn_g.replay()
    torch.cuda.synchronize()

    xg = x_norm.view(4, heads, v_dim).float()
    gg = gate.view(4, heads, v_dim).float()
    wg = gn_w.view(1, heads, v_dim).float()
    gxg = xg * (gg * torch.sigmoid(gg))
    ref_gn = (gxg * torch.rsqrt((gxg * gxg).mean(dim=-1, keepdim=True) + 1e-5) * wg).to(torch.bfloat16)
    assert torch.allclose(gn_out, ref_gn.view(4, heads * v_dim), atol=1e-2, rtol=1e-2)


def test_mxfp4_csf_encode_expand_and_moe_parity() -> None:
    device = _require_sm103()
    torch.manual_seed(31)
    num_experts, latent, inter, top_k = 64, 768, 4096, 10
    # Construct scales with realistic concentrated palette plus adversarial far outliers (|delta| > 63).
    base = torch.randint(120, 128, (num_experts, inter, 1), dtype=torch.int32, device=device)
    s1 = (base + torch.randint(0, 2, (num_experts, inter, latent // 32), dtype=torch.int32, device=device)).to(torch.uint8)
    s1[3, 17, 5] = int(base[3, 17, 0].item()) + 4   # near delta (+4 -> uint16)
    s1[3, 17, 7] = 12                                # far delta (> 63 -> exc_far overflow)

    base2 = torch.randint(120, 128, (num_experts, latent, 1), dtype=torch.int32, device=device)
    s2 = (base2 + torch.randint(0, 2, (num_experts, latent, inter // 32), dtype=torch.int32, device=device)).to(torch.uint8)
    s2[3, 9, 11] = int(base2[3, 9, 0].item()) - 5   # near delta (-5 -> uint16)
    s2[3, 9, 13] = 250                               # far delta (> 63 -> exc_far overflow)

    c1 = encode_mxfp4_csf_plane(s1)
    c2 = encode_mxfp4_csf_plane(s2)
    assert c1.exc_u16.numel() >= 1 and c1.exc_far.numel() >= 1
    assert c2.exc_u16.numel() >= 1 and c2.exc_far.numel() >= 1

    ref_s1 = pack_mxfp4_scales_to_mma(s1)
    ref_s2 = pack_mxfp4_scales_to_mma(s2)
    ref_s1_phys = ref_s1.permute(5, 2, 4, 0, 1, 3).contiguous()
    ref_s2_phys = ref_s2.permute(5, 2, 4, 0, 1, 3).contiguous()

    p1, v1 = allocate_shared_mma_scale_scratch(num_experts, inter, latent // 32, device)
    p2, v2 = allocate_shared_mma_scale_scratch(num_experts, latent, inter // 32, device)

    rows = 4
    topk_ids = torch.stack([torch.randperm(num_experts, dtype=torch.int32, device=device)[:top_k] for _ in range(rows)])
    topk_ids[0, 0] = 3  # Force adversarial expert 3 active.
    topk_w = torch.full((rows, top_k), 0.316, dtype=torch.float32, device=device)

    # 1. Fused single-launch expand + CuTe-DSL MoE bit-exact CUDA-graph parity.
    w1 = torch.randint(0, 256, (num_experts, inter, latent // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (num_experts, latent, inter // 2), dtype=torch.uint8, device=device)
    x = torch.randn(rows, latent, dtype=torch.bfloat16, device=device)
    xq = torch.empty(rows, latent, dtype=torch.float8_e4m3fn, device=device)
    xsf = torch.empty(rows, latent // 32, dtype=torch.uint8, device=device)
    PreparedRowMajorMxfp8Quantize(x, xq, xsf)()

    moe_ref = Sm103Mxfp4ClampedRelu2Experts(
        w1, ref_s1, w2, ref_s2, num_experts=num_experts, top_k=top_k, max_num_tokens=rows, use_fused_finalize=False
    )
    moe_csf = Sm103Mxfp4ClampedRelu2Experts(
        w1, v1, w2, v2, num_experts=num_experts, top_k=top_k, max_num_tokens=rows, use_fused_finalize=False
    )
    out_ref = moe_ref.run_mxfp8(xq, xsf, topk_ids, topk_w).clone()

    exp = PreparedSm103Mxfp4CsfExpand(topk_ids, c1, c2, p1, p2, num_ctas=608)
    p1.fill_(0xAA)
    p2.fill_(0x55)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        exp()
        out_csf = moe_csf.run_mxfp8(xq, xsf, topk_ids, topk_w)
    g.replay()
    torch.cuda.synchronize()
    uniq = torch.unique(topk_ids)
    assert exp.active_count.item() == uniq.numel()
    assert torch.equal(p1[uniq], ref_s1_phys[uniq])
    assert torch.equal(p2[uniq], ref_s2_phys[uniq])
    assert torch.equal(out_ref, out_csf)

    # 2. Split collect_active + expand_w1 + expand_w2 path.
    p1.fill_(0xCC)
    p2.fill_(0x33)
    exp.collect_active()
    exp.expand_w1()
    exp.expand_w2()
    torch.cuda.synchronize()
    assert torch.equal(p1[uniq], ref_s1_phys[uniq])
    assert torch.equal(p2[uniq], ref_s2_phys[uniq])


def test_gdp_prep_fused_beta_transpose_cuda_graph() -> None:
    device = _require_sm103()
    torch.manual_seed(41)
    heads, k_dim, v_dim, num_u = 40, 128, 64, 3
    q_dim = heads * k_dim
    k_total = num_u * heads * k_dim
    v_total = num_u * heads * v_dim
    conv_dim = q_dim + k_total + v_total
    conv_w = torch.randn(conv_dim, 4, dtype=torch.bfloat16, device=device)

    # Decode/MTP fused beta transpose [B, T, H*3] -> [B, T, 3, H] with inactive row zeroing.
    batch, steps = 2, 4
    conv_state = torch.randn(4, 3, conv_dim, dtype=torch.bfloat16, device=device)
    qkv = torch.randn(batch, steps, conv_dim, dtype=torch.bfloat16, device=device)
    beta_in = torch.randn(batch, steps, heads * num_u, dtype=torch.bfloat16, device=device)
    q_out = torch.empty(batch, steps, heads, k_dim, dtype=torch.bfloat16, device=device)
    k_out = torch.empty(batch, steps, num_u, heads, k_dim, dtype=torch.bfloat16, device=device)
    v_out = torch.empty(batch, steps, num_u, heads, v_dim, dtype=torch.bfloat16, device=device)
    beta_out = torch.full((batch, steps, num_u, heads), 99.0, dtype=torch.bfloat16, device=device)
    init_idx = torch.tensor([0, -1], dtype=torch.int32, device=device)

    dec_prep = PreparedGdpDecodePrep(
        qkv,
        conv_w,
        conv_state,
        init_idx,
        q_out,
        k_out,
        v_out,
        beta_in=beta_in,
        beta_out=beta_out,
        update_state=False,
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        dec_prep()
    beta_out.fill_(99.0)
    g.replay()
    torch.cuda.synchronize()
    ref_b = beta_in[0].view(steps, heads, num_u).transpose(1, 2).contiguous()
    assert torch.equal(beta_out[0], ref_b)
    assert (beta_out[1] == 0).all()

    # Prefill fused beta transpose [T, H*3] -> [T, 3, H] (bf16 -> fp32) with trailing pad tokens.
    total_t = 7
    qkv_p = torch.randn(total_t, conv_dim, dtype=torch.bfloat16, device=device)
    beta_in_p = torch.randn(total_t, heads * num_u, dtype=torch.bfloat16, device=device)
    q_p = torch.empty(total_t, heads, k_dim, dtype=torch.bfloat16, device=device)
    k_p = torch.empty(total_t, num_u, heads, k_dim, dtype=torch.bfloat16, device=device)
    v_p = torch.empty(total_t, num_u, heads, v_dim, dtype=torch.bfloat16, device=device)
    beta_out_p = torch.full((total_t, num_u, heads), 99.0, dtype=torch.float32, device=device)
    cu = torch.tensor([0, 5], dtype=torch.int32, device=device)
    s_idx = torch.tensor([1], dtype=torch.int32, device=device)

    pre_prep = PreparedGdpPrefillPrep(
        qkv_p,
        conv_w,
        conv_state,
        cu,
        s_idx,
        q_p,
        k_p,
        v_p,
        beta_in=beta_in_p,
        beta_out=beta_out_p,
        update_state=False,
    )
    gp = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gp):
        pre_prep()
    beta_out_p.fill_(99.0)
    gp.replay()
    torch.cuda.synchronize()
    ref_p = beta_in_p[:5].view(5, heads, num_u).transpose(1, 2).float().contiguous()
    assert torch.equal(beta_out_p[:5], ref_p)
    assert (beta_out_p[5:] == 0).all()


@pytest.mark.parametrize(
    "rows,heads,norm_before_gate",
    [
        (7, 40, False),
        (48, 40, False),
        (129, 40, False),
        (8192, 40, False),
        (129, 24, True),
        (7, 3, False),
    ],
)
def test_gated_rms_norm_inline_mxfp8_cuda_graph_and_mm_parity(
    rows: int, heads: int, norm_before_gate: bool
) -> None:
    """Verify PreparedGatedRmsNorm inline 128x4 swizzled MXFP8 matches FlashInfer bit-for-bit."""
    import flashinfer
    from flashinfer.gemm import mm_mxfp8

    device = _require_sm103()
    torch.manual_seed(51 + rows + heads)
    width = heads * 64
    x = torch.randn(rows, width, dtype=torch.bfloat16, device=device)
    gate = torch.randn(rows, width, dtype=torch.bfloat16, device=device)
    weight = torch.randn(width, dtype=torch.bfloat16, device=device)

    out_ref_only = torch.empty(rows, width, dtype=torch.bfloat16, device=device)
    PreparedGatedRmsNorm(
        x, gate, weight, out_ref_only, group_size=64, norm_before_gate=norm_before_gate
    )()
    torch.cuda.synchronize()
    ref_q, ref_sf = flashinfer.mxfp8_quantize(out_ref_only, is_sf_swizzled_layout=True)

    # 1. Dual output (store_bf16=True + inline MXFP8) under CUDA graph with 0xFF-poisoned scales.
    out_dual = torch.empty(rows, width, dtype=torch.bfloat16, device=device)
    q_dual = torch.empty(rows, width, dtype=torch.float8_e4m3fn, device=device)
    sf_dual = torch.full(swizzled_mxfp8_scale_shape(rows, width), 0xFF, dtype=torch.uint8, device=device)
    op_dual = PreparedGatedRmsNorm(
        x,
        gate,
        weight,
        out_dual,
        group_size=64,
        norm_before_gate=norm_before_gate,
        q_out=q_dual,
        scale_out=sf_dual,
        store_bf16=True,
    )
    g_dual = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_dual):
        op_dual()
    out_dual.zero_()
    q_dual.view(torch.uint8).fill_(0x55)
    sf_dual.fill_(0xFF)
    alloc_before = torch.cuda.memory_allocated(device)
    g_dual.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated(device) == alloc_before
    assert torch.equal(out_dual, out_ref_only)
    assert torch.equal(q_dual.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(sf_dual.view(-1), ref_sf.view(torch.uint8).view(-1))

    # 2. FP8-only output (store_bf16=False) skips BF16 writes and produces identical MXFP8 outputs.
    sentinel_bf16 = torch.full((rows, width), 7.0, dtype=torch.bfloat16, device=device)
    q_only = torch.empty(rows, width, dtype=torch.float8_e4m3fn, device=device)
    sf_only = torch.full(swizzled_mxfp8_scale_shape(rows, width), 0xFF, dtype=torch.uint8, device=device)
    op_fp8 = PreparedGatedRmsNorm(
        x,
        gate,
        weight,
        sentinel_bf16,
        group_size=64,
        norm_before_gate=norm_before_gate,
        q_out=q_only,
        scale_out=sf_only,
        store_bf16=False,
    )
    op_fp8()
    torch.cuda.synchronize()
    assert (sentinel_bf16 == 7.0).all()
    assert torch.equal(q_only.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(sf_only.view(-1), ref_sf.view(torch.uint8).view(-1))

    # 3. Verify downstream mm_mxfp8 parity on 128-aligned K (H in {24, 40}).
    if width % 128 == 0:
        out_features = 256
        w_bf16 = torch.randn(out_features, width, dtype=torch.bfloat16, device=device) * 0.25
        w_q, w_sf = flashinfer.mxfp8_quantize(w_bf16, is_sf_swizzled_layout=True)
        mm_inline = torch.empty(rows, out_features, dtype=torch.bfloat16, device=device)
        mm_ref = torch.empty(rows, out_features, dtype=torch.bfloat16, device=device)
        mm_mxfp8(q_only, w_q.T, sf_only.view(-1), w_sf.view(-1), out=mm_inline, out_dtype=torch.bfloat16)
        mm_mxfp8(ref_q, w_q.T, ref_sf.view(-1), w_sf.view(-1), out=mm_ref, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        assert torch.equal(mm_inline, mm_ref)


def test_gated_rms_norm_inline_mxfp8_rejects_unsupported_fallback() -> None:
    device = _require_sm103()
    x = torch.randn(4, 128, dtype=torch.bfloat16, device=device)
    gate = torch.randn_like(x)
    weight = torch.randn(128, dtype=torch.bfloat16, device=device)
    q_out = torch.empty(4, 128, dtype=torch.float8_e4m3fn, device=device)
    sf_out = torch.empty(swizzled_mxfp8_scale_shape(4, 128), dtype=torch.uint8, device=device)
    with pytest.raises(ValueError, match="group_size == 64"):
        PreparedGatedRmsNorm(
            x, gate, weight, group_size=32, q_out=q_out, scale_out=sf_out, store_bf16=False
        )


@pytest.mark.parametrize(
    "heads,lower_bound,batch,t_steps,read_only,pad_first_row",
    [
        (40, -20.0, 3, 1, False, False),   # Flash regular decode (512T), trailing pad row
        (40, -20.0, 6, 1, False, True),    # Flash regular decode (256T), leading b=0 pad row
        (24, None, 3, 1, False, False),    # Nano regular decode (512T)
        (40, -20.0, 2, 6, True, False),    # Flash v2_ro speculative verify (T=6)
        (40, -20.0, 2, 8, True, True),     # Flash v2_ro speculative verify (T=8, b=0 pad)
        (24, None, 2, 6, True, False),     # Nano v2_ro speculative verify (T=6)
    ],
)
def test_fused_gdp_decode_inline_mxfp8_cuda_graph_and_mm_parity(
    heads: int,
    lower_bound: float | None,
    batch: int,
    t_steps: int,
    read_only: bool,
    pad_first_row: bool,
) -> None:
    """Verify PreparedFusedGdpDecode inline MXFP8 across decode and v2_ro verify paths."""
    import flashinfer
    from flashinfer.gemm import mm_mxfp8

    device = _require_sm103()
    torch.manual_seed(73 + heads + batch * 7 + t_steps * 13)
    num_u, k_dim, v_dim = 3, 128, 64
    conv_dim = heads * (k_dim + num_u * k_dim + num_u * v_dim)
    gate_dim = heads * v_dim
    in_proj_dim = conv_dim + gate_dim + heads + num_u * heads
    total_rows = batch * t_steps

    in_proj = torch.randn(batch, t_steps, in_proj_dim, dtype=torch.bfloat16, device=device) * 0.5
    conv_w = torch.randn(conv_dim, 4, dtype=torch.bfloat16, device=device) * 0.25
    a_log = torch.randn(heads, dtype=torch.float32, device=device) * 0.3
    dt_bias = torch.randn(heads, dtype=torch.float32, device=device) * 0.3
    o_norm = torch.randn(gate_dim, dtype=torch.bfloat16, device=device)

    pool_slots = batch + 2
    conv_init = torch.randn(pool_slots, 3, conv_dim, dtype=torch.bfloat16, device=device) * 0.5
    ssm_init = torch.randn(pool_slots, heads, v_dim, k_dim, dtype=torch.float32, device=device) * 0.1

    init_list = list(range(batch))
    pad_row = 0 if pad_first_row else (batch - 1)
    init_list[pad_row] = -1
    init_idx = torch.tensor(init_list, dtype=torch.int32, device=device)

    vqkv = torch.empty(batch, t_steps, conv_dim, dtype=torch.bfloat16, device=device) if read_only else None
    vdec = torch.empty(batch, t_steps, heads, dtype=torch.bfloat16, device=device) if read_only else None
    vbet = torch.empty(batch, t_steps, num_u * heads, dtype=torch.bfloat16, device=device) if read_only else None

    # Reference BF16-only PreparedFusedGdpDecode + FlashInfer mxfp8_quantize.
    conv_ref = conv_init.clone()
    ssm_ref = ssm_init.clone()
    bf16_ref = torch.empty(total_rows, gate_dim, dtype=torch.bfloat16, device=device)
    PreparedFusedGdpDecode(
        in_proj,
        conv_w,
        a_log,
        dt_bias,
        o_norm,
        conv_ref,
        ssm_ref,
        init_idx,
        bf16_ref,
        out_indices=init_idx if not read_only else None,
        read_only_state=read_only,
        verify_raw_qkv=vqkv,
        verify_decay=vdec,
        verify_beta=vbet,
        lower_bound=lower_bound,
    )()
    torch.cuda.synchronize()
    ref_q, ref_sf = flashinfer.mxfp8_quantize(bf16_ref, is_sf_swizzled_layout=True)

    # 1. Dual output (store_bf16=True + inline MXFP8) under CUDA graph with 0xFF-poisoned scales.
    conv_dual = conv_init.clone()
    ssm_dual = ssm_init.clone()
    out_dual = torch.empty(total_rows, gate_dim, dtype=torch.bfloat16, device=device)
    q_dual = torch.empty(total_rows, gate_dim, dtype=torch.float8_e4m3fn, device=device)
    sf_dual = torch.full(swizzled_mxfp8_scale_shape(total_rows, gate_dim), 0xFF, dtype=torch.uint8, device=device)
    op_dual = PreparedFusedGdpDecode(
        in_proj,
        conv_w,
        a_log,
        dt_bias,
        o_norm,
        conv_dual,
        ssm_dual,
        init_idx,
        out_dual,
        out_indices=init_idx if not read_only else None,
        read_only_state=read_only,
        verify_raw_qkv=vqkv,
        verify_decay=vdec,
        verify_beta=vbet,
        lower_bound=lower_bound,
        q_out=q_dual,
        scale_out=sf_dual,
        store_bf16=True,
    )
    g_dual = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_dual):
        op_dual()
    conv_dual.copy_(conv_init)
    ssm_dual.copy_(ssm_init)
    out_dual.zero_()
    q_dual.view(torch.uint8).fill_(0x55)
    sf_dual.fill_(0xFF)
    alloc_before = torch.cuda.memory_allocated(device)
    g_dual.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated(device) == alloc_before

    assert torch.equal(out_dual, bf16_ref)
    assert torch.equal(q_dual.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(sf_dual.view(-1), ref_sf.view(torch.uint8).view(-1))
    assert (q_dual.view(batch, t_steps, gate_dim)[pad_row].view(torch.uint8) == 0).all()
    if read_only:
        assert torch.equal(conv_dual, conv_init)
        assert torch.equal(ssm_dual, ssm_init)
    else:
        assert torch.equal(conv_dual, conv_ref)
        assert torch.equal(ssm_dual, ssm_ref)

    # 2. FP8-only output (store_bf16=False, 3D q_out) leaves BF16 sentinel untouched.
    conv_fp8 = conv_init.clone()
    ssm_fp8 = ssm_init.clone()
    sentinel_bf16 = torch.full((total_rows, gate_dim), 7.0, dtype=torch.bfloat16, device=device)
    q_only = torch.empty(batch, t_steps, gate_dim, dtype=torch.float8_e4m3fn, device=device)
    sf_only = torch.full(swizzled_mxfp8_scale_shape(total_rows, gate_dim), 0xFF, dtype=torch.uint8, device=device)
    op_fp8 = PreparedFusedGdpDecode(
        in_proj,
        conv_w,
        a_log,
        dt_bias,
        o_norm,
        conv_fp8,
        ssm_fp8,
        init_idx,
        sentinel_bf16,
        out_indices=init_idx if not read_only else None,
        read_only_state=read_only,
        verify_raw_qkv=vqkv,
        verify_decay=vdec,
        verify_beta=vbet,
        lower_bound=lower_bound,
        q_out=q_only,
        scale_out=sf_only,
        store_bf16=False,
    )
    q_only.view(torch.uint8).fill_(0x55)
    sf_only.fill_(0xFF)
    op_fp8()
    torch.cuda.synchronize()
    assert (sentinel_bf16 == 7.0).all()
    assert torch.equal(q_only.view(total_rows, gate_dim).view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(sf_only.view(-1), ref_sf.view(torch.uint8).view(-1))

    # 3. Verify downstream mm_mxfp8 parity.
    out_features = 256
    w_bf16 = torch.randn(out_features, gate_dim, dtype=torch.bfloat16, device=device) * 0.25
    w_q, w_sf = flashinfer.mxfp8_quantize(w_bf16, is_sf_swizzled_layout=True)
    mm_inline = torch.empty(total_rows, out_features, dtype=torch.bfloat16, device=device)
    mm_ref = torch.empty(total_rows, out_features, dtype=torch.bfloat16, device=device)
    mm_mxfp8(
        q_only.view(total_rows, gate_dim),
        w_q.T,
        sf_only.view(-1),
        w_sf.view(-1),
        out=mm_inline,
        out_dtype=torch.bfloat16,
    )
    mm_mxfp8(ref_q, w_q.T, ref_sf.view(-1), w_sf.view(-1), out=mm_ref, out_dtype=torch.bfloat16)
    torch.cuda.synchronize()
    assert torch.equal(mm_inline, mm_ref)
