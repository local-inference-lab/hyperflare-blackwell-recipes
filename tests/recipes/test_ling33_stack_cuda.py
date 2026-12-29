# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA numerical parity and graph-capture tests for Ling-3.3-flash against official reference math."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

from hyperflare_recipes.components.block_fp8 import BlockFP8Weight
from hyperflare_recipes.components.recurrent import DeltaState
from hyperflare_recipes.recipes.ling33.config import Ling33Config
from hyperflare_recipes.recipes.ling33.dcp import (
    ContextShards,
    combine_dcp_attention,
    merge_dcp_candidates,
    pack_candidates,
)
from hyperflare_recipes.recipes.ling33.decoder import PreparedLingDecoder
from hyperflare_recipes.recipes.ling33.indexer import CSAIndexerWeights
from hyperflare_recipes.recipes.ling33.kda import (
    KDALayerWeights,
    KDAMetadata,
    PreparedLingKDA,
)
from hyperflare_recipes.recipes.ling33.mla import MLALayerWeights, PreparedLingMLA
from hyperflare_recipes.recipes.ling33.moe import (
    BlockFP8ExpertsWeights,
    DenseMLPWeights,
    MoELayerWeights,
    PreparedLingMoE,
    route_group_limited_sigmoid,
    swiglu_with_optional_limit,
)
from hyperflare_recipes.recipes.ling33.pool import Ling33Pool
from hyperflare_recipes.recipes.ling33.rotary import (
    BailingRotary,
    apply_interleaved_rope,
    rotate_leading_interleaved,
)
from hyperflare_recipes.recipes.ling33.state import MLAState, StepMetadata
from hyperflare_recipes.recipes.ling33.weights import Ling33LayerWeights, Ling33Weights

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="CUDA tests require FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU",
)


def _new_session(device: torch.device, schema: str) -> RecordedPreparationSession:
    return RecordedPreparationSession(
        device=device,
        checkpoint="ling33-synthetic-parity",
        workload_schema=schema,
        numerical_policy="default",
        autotune_effort="off",
    )


def _finalize_session(
    session: RecordedPreparationSession, workspace: ScratchArena
) -> None:
    session.tune()
    workspace.release_preparation()
    session.freeze()


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().flatten(), b.float().flatten()
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _quantize_block_fp8_128(
    weight_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D BF16 matrix into native 128x128 FP8 E4M3 + FP32 weight_scale_inv."""
    n, k = weight_bf16.shape
    assert n % 128 == 0 and k % 128 == 0
    wf = weight_bf16.float().view(n // 128, 128, k // 128, 128)
    amax = wf.abs().amax(dim=(1, 3)).clamp_min(1e-6)
    scale = (amax / 448.0).to(torch.float32)
    q = (
        (wf / scale[:, None, :, None])
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(n, k)
        .contiguous()
    )
    return q, scale.contiguous()


def _dequantize_block_fp8_128(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    n, k = q.shape
    return (
        (q.float().view(n // 128, 128, k // 128, 128) * scale[:, None, :, None])
        .reshape(n, k)
        .to(torch.bfloat16)
    )


def _hf_kda_reference(
    x: torch.Tensor,
    w: KDALayerWeights,
    *,
    eps: float = 1e-6,
    lower_bound: float = -5.0,
) -> torch.Tensor:
    """Exact ``BailingMoeV3KimiDeltaAttention`` reference (no_kda_lora=True, safe_gate=-5.0, SiLU conv1d)."""
    seq_len, _ = x.shape
    heads = int(w.A_log.numel())
    width = heads * 128
    qkv_w = (
        _dequantize_block_fp8_128(w.qkv_proj.values, w.qkv_proj.scales)
        if isinstance(w.qkv_proj, BlockFP8Weight)
        else w.qkv_proj
    )
    f_w = (
        _dequantize_block_fp8_128(w.f_proj.values, w.f_proj.scales)
        if isinstance(w.f_proj, BlockFP8Weight)
        else w.f_proj
    )
    g_w = (
        _dequantize_block_fp8_128(w.g_proj.values, w.g_proj.scales)
        if isinstance(w.g_proj, BlockFP8Weight)
        else w.g_proj
    )
    o_w = (
        _dequantize_block_fp8_128(w.o_proj.values, w.o_proj.scales)
        if isinstance(w.o_proj, BlockFP8Weight)
        else w.o_proj
    )

    qkv = F.linear(x, qkv_w)  # [T, 3*W]
    # Causal depthwise conv1d (kernel=4) + SiLU.
    qkv_t = qkv.transpose(0, 1).unsqueeze(0)  # [1, 3*W, T]
    conv_w = w.convolution.unsqueeze(1)  # [3*W, 1, 4]
    conv_out = F.conv1d(F.pad(qkv_t, (3, 0)), conv_w, groups=3 * width)[0].transpose(
        0, 1
    )
    conv_out = F.silu(conv_out)
    q, k, v = (t.view(seq_len, heads, 128) for t in conv_out.split(width, dim=-1))

    raw_g = F.linear(x, f_w).view(seq_len, heads, 128)
    g_out = F.linear(x, g_w).view(seq_len, heads, 128)
    beta = torch.sigmoid(F.linear(x, w.b_proj).float())  # [T, H]

    # Exact safe_gate lower_bounded_kda recurrence in FP32.
    q_norm = F.normalize(q.float(), p=2, dim=-1, eps=1e-6) * (128**-0.5)
    k_norm = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
    v_f = v.float()
    rate = torch.exp(w.A_log.float())[None, :, None]
    dt_b = w.dt_bias.float().view(1, heads, 128)
    log_decay = lower_bound * torch.sigmoid(rate * (raw_g.float() + dt_b))
    decay = torch.exp(log_decay)

    state = torch.zeros((heads, 128, 128), dtype=torch.float32, device=x.device)
    outs = []
    for t in range(seq_len):
        state = state * decay[t, :, :, None]
        kv_mem = (state * k_norm[t, :, :, None]).sum(dim=1)  # [H, 128]
        delta = (v_f[t] - kv_mem) * beta[t, :, None]
        state = state + k_norm[t, :, :, None] * delta[:, None, :]
        o_t = (state * q_norm[t, :, :, None]).sum(dim=1)
        outs.append(o_t)
    o = torch.stack(outs, dim=0)  # [T, H, 128]
    # FusedRMSNormGated(128, eps=1e-6, activation='sigmoid')
    rms = torch.rsqrt(o.pow(2).mean(dim=-1, keepdim=True) + eps)
    o_gated = (o * rms * w.o_norm.float() * torch.sigmoid(g_out.float())).to(x.dtype)
    return F.linear(o_gated.reshape(seq_len, width), o_w)


def _hf_csa_mla_reference(
    x: torch.Tensor,
    w: MLALayerWeights,
    rotary: BailingRotary,
    *,
    pool_topk: int = 512,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact ``BailingMoeV3MultiLatentAttention`` + ``BailingCSAIndexer`` reference."""
    seq_len, _ = x.shape
    heads = int(w.w_kc.shape[0])
    pos = torch.arange(seq_len, dtype=torch.int64, device=x.device)
    cos, sin = rotary.cos_sin(pos, dtype=x.dtype)

    def _rms(t, weight):
        tf = t.float()
        return (tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + eps)).to(
            t.dtype
        ) * weight

    q_a_w = (
        _dequantize_block_fp8_128(w.q_a_proj.values, w.q_a_proj.scales)
        if isinstance(w.q_a_proj, BlockFP8Weight)
        else w.q_a_proj
    )
    q_b_w = (
        _dequantize_block_fp8_128(w.q_b_proj.values, w.q_b_proj.scales)
        if isinstance(w.q_b_proj, BlockFP8Weight)
        else w.q_b_proj
    )
    kv_a_w = (
        _dequantize_block_fp8_128(w.kv_a_proj.values, w.kv_a_proj.scales)
        if isinstance(w.kv_a_proj, BlockFP8Weight)
        else w.kv_a_proj
    )
    dense_w = (
        _dequantize_block_fp8_128(w.dense.values, w.dense.scales)
        if isinstance(w.dense, BlockFP8Weight)
        else w.dense
    )

    q_lora = _rms(F.linear(x, q_a_w), w.q_a_layernorm)
    q_states = F.linear(q_lora, q_b_w).view(seq_len, heads, 192)
    q_pass, q_rot = q_states.split((128, 64), dim=-1)
    q_rot = apply_interleaved_rope(q_rot, cos, sin)

    kv_raw = F.linear(x, kv_a_w)[:, :576]
    k_pass, k_rot = kv_raw.split((512, 64), dim=-1)
    latent = _rms(k_pass, w.kv_a_layernorm)
    k_rot = apply_interleaved_rope(k_rot.unsqueeze(1), cos, sin).squeeze(1)

    q_abs = torch.einsum("thd,hdr->thr", q_pass, w.w_kc)
    query = torch.cat((q_abs, q_rot), dim=-1).transpose(0, 1)  # [H, T, 576]
    key = torch.cat((latent, k_rot), dim=-1).unsqueeze(0)  # [1, T, 576]

    # Exact BailingCSAIndexer mask.
    visible = pos[None, :] <= pos[:, None]
    r = 4
    num_blocks = seq_len // r
    if num_blocks > pool_topk:
        idx_w = w.indexer
        iq = F.linear(q_lora, idx_w.wq_b).view(seq_len, 32, 128)
        iq = rotate_leading_interleaved(iq, cos, sin, 64)
        iw = F.linear(x, idx_w.weights_proj).float()
        raw_k = F.linear(x[: num_blocks * r], idx_w.wk).view(num_blocks, r, 128)
        gate_k = F.linear(x[: num_blocks * r], idx_w.wk_gate).view(num_blocks, r, 128)
        logits_p = gate_k.float() + idx_w.wk_gate_ape.float().unsqueeze(0)
        pooled = (raw_k.float() * logits_p.softmax(dim=1)).sum(dim=1).to(x.dtype)
        normed_k = F.layer_norm(
            pooled, (128,), idx_w.k_norm_weight, idx_w.k_norm_bias, eps
        )
        blk_cos, blk_sin = cos[0 : num_blocks * r : r], sin[0 : num_blocks * r : r]
        ik = rotate_leading_interleaved(normed_k, blk_cos, blk_sin, 64)

        scores = torch.einsum("qhd,kd->qhk", iq.float(), ik.float())
        scores = (scores.relu() * iw[:, :, None]).sum(dim=1)  # [T, num_blocks]
        blk_vis = visible[:, : num_blocks * r].view(seq_len, num_blocks, r)
        complete = blk_vis.all(dim=-1)
        scores.masked_fill_(~complete, float("-inf"))
        top = scores.topk(pool_topk, dim=-1).indices
        keep_blk = (~complete).scatter(1, top, True)
        selected = visible.clone()
        selected[:, : num_blocks * r] = (blk_vis & keep_blk[:, :, None]).reshape(
            seq_len, num_blocks * r
        )
    else:
        selected = visible

    scale = 192**-0.5
    logits = torch.matmul(query.float(), key.float().transpose(-2, -1)) * scale
    logits.masked_fill_(~selected.unsqueeze(0), torch.finfo(logits.dtype).min)
    attn_w = (
        logits.softmax(dim=-1).masked_fill(~selected.unsqueeze(0), 0.0).to(query.dtype)
    )
    ctx = torch.matmul(attn_w, key[..., :512]).transpose(0, 1)  # [T, H, 512]
    attn_out = torch.einsum("thr,hrd->thd", ctx, w.w_vc)
    if w.g_proj is not None:
        gate = torch.sigmoid(F.linear(x, w.g_proj).float()).to(x.dtype)
        attn_out = attn_out * gate.unsqueeze(-1)
    return F.linear(attn_out.reshape(seq_len, heads * 128), dense_w)


def _make_block_fp8_experts(
    num_experts: int, inter: int, hidden: int, device: torch.device
) -> BlockFP8ExpertsWeights:
    w1_q = torch.empty(
        (num_experts, 2 * inter, hidden), dtype=torch.float8_e4m3fn, device=device
    )
    w1_s = torch.empty(
        (num_experts, hidden // 128, (2 * inter) // 128),
        dtype=torch.float32,
        device=device,
    )
    w2_q = torch.empty(
        (num_experts, hidden, inter), dtype=torch.float8_e4m3fn, device=device
    )
    w2_s = torch.empty(
        (num_experts, inter // 128, hidden // 128), dtype=torch.float32, device=device
    )
    for e in range(num_experts):
        q1, s1 = _quantize_block_fp8_128(
            torch.randn(2 * inter, hidden, dtype=torch.bfloat16, device=device) * 0.03
        )
        q2, s2 = _quantize_block_fp8_128(
            torch.randn(hidden, inter, dtype=torch.bfloat16, device=device) * 0.03
        )
        w1_q[e].copy_(q1)
        w1_s[e].copy_(s1.transpose(0, 1))
        w2_q[e].copy_(q2)
        w2_s[e].copy_(s2.transpose(0, 1))
    return BlockFP8ExpertsWeights(
        w1_weight=w1_q,
        w1_weight_sf=w1_s,
        w2_weight=w2_q,
        w2_weight_sf=w2_s,
        expert_offset=0,
        total_experts=num_experts,
    )


def _make_kda_weights(
    heads: int, hidden: int, device: torch.device, *, block_fp8: bool = False
) -> KDALayerWeights:
    width = heads * 128
    qkv = torch.randn(3 * width, hidden, dtype=torch.bfloat16, device=device) * 0.02
    f_proj = torch.randn(width, hidden, dtype=torch.bfloat16, device=device) * 0.02
    g_proj = torch.randn(width, hidden, dtype=torch.bfloat16, device=device) * 0.02
    b_proj = torch.randn(heads, hidden, dtype=torch.bfloat16, device=device) * 0.05
    o_proj = torch.randn(hidden, width, dtype=torch.bfloat16, device=device) * 0.02
    if block_fp8:
        qkv = BlockFP8Weight(*_quantize_block_fp8_128(qkv))
        f_proj = BlockFP8Weight(*_quantize_block_fp8_128(f_proj))
        g_proj = BlockFP8Weight(*_quantize_block_fp8_128(g_proj))
        o_proj = BlockFP8Weight(*_quantize_block_fp8_128(o_proj))
    return KDALayerWeights(
        qkv_proj=qkv,
        f_proj=f_proj,
        g_proj=g_proj,
        b_proj=b_proj,
        o_proj=o_proj,
        convolution=torch.randn(3 * width, 4, dtype=torch.bfloat16, device=device)
        * 0.1,
        A_log=torch.log(
            torch.empty(heads, dtype=torch.float32, device=device).uniform_(1.0, 4.0)
        ),
        dt_bias=torch.randn(width, dtype=torch.float32, device=device) * 0.1,
        o_norm=torch.ones(128, dtype=torch.bfloat16, device=device)
        + torch.randn(128, dtype=torch.bfloat16, device=device) * 0.05,
    )


def _make_mla_weights(
    heads: int, hidden: int, device: torch.device, *, block_fp8: bool = False
) -> MLALayerWeights:
    q_a = torch.randn(1536, hidden, dtype=torch.bfloat16, device=device) * 0.02
    q_b = torch.randn(heads * 192, 1536, dtype=torch.bfloat16, device=device) * 0.02
    kv_a = (
        torch.randn(
            640 if block_fp8 else 576, hidden, dtype=torch.bfloat16, device=device
        )
        * 0.02
    )
    if block_fp8:
        kv_a[576:].zero_()
    dense = torch.randn(hidden, heads * 128, dtype=torch.bfloat16, device=device) * 0.02
    if block_fp8:
        q_a = BlockFP8Weight(*_quantize_block_fp8_128(q_a))
        q_b = BlockFP8Weight(*_quantize_block_fp8_128(q_b))
        kv_a = BlockFP8Weight(*_quantize_block_fp8_128(kv_a))
        dense = BlockFP8Weight(*_quantize_block_fp8_128(dense))
    indexer = CSAIndexerWeights(
        wq_b=torch.randn(4096, 1536, dtype=torch.bfloat16, device=device) * 0.02,
        wk=torch.randn(128, hidden, dtype=torch.bfloat16, device=device) * 0.02,
        wk_gate=torch.randn(128, hidden, dtype=torch.bfloat16, device=device) * 0.05,
        wk_gate_ape=torch.randn(4, 128, dtype=torch.bfloat16, device=device) * 0.05,
        weights_proj=torch.randn(32, hidden, dtype=torch.bfloat16, device=device)
        * 0.05,
        k_norm_weight=torch.ones(128, dtype=torch.bfloat16, device=device),
        k_norm_bias=torch.zeros(128, dtype=torch.bfloat16, device=device),
    )
    return MLALayerWeights(
        q_a_proj=q_a,
        q_a_layernorm=torch.ones(1536, dtype=torch.bfloat16, device=device),
        q_b_proj=q_b,
        kv_a_proj=kv_a,
        kv_a_layernorm=torch.ones(512, dtype=torch.bfloat16, device=device),
        w_kc=torch.randn(heads, 128, 512, dtype=torch.bfloat16, device=device) * 0.02,
        w_vc=torch.randn(heads, 512, 128, dtype=torch.bfloat16, device=device) * 0.02,
        g_proj=torch.randn(heads, hidden, dtype=torch.bfloat16, device=device) * 0.05,
        dense=dense,
        indexer=indexer,
    )


@pytest.mark.parametrize("block_fp8", [False, True])
def test_kda_prefill_and_decode_parity_against_hf_reference(block_fp8: bool):
    torch.manual_seed(101)
    device = torch.device("cuda:0")
    heads, hidden = 16, 4096
    prefill_len, decode_steps = 16, 4
    total_len = prefill_len + decode_steps
    w = _make_kda_weights(heads, hidden, device, block_fp8=block_fp8)
    x_all = torch.randn(total_len, hidden, dtype=torch.bfloat16, device=device) * 0.3
    ref = _hf_kda_reference(x_all, w)

    state = DeltaState(
        convolution=torch.zeros(
            (3, 3 * heads * 128, 3), dtype=torch.bfloat16, device=device
        ),
        recurrent=torch.zeros((3, heads, 128, 128), dtype=torch.float32, device=device),
    )
    session = _new_session(device, "ling33-test-1")
    workspace = ScratchArena(device)
    session.register_scratch(workspace)
    pre_meta = KDAMetadata.allocate(1, device)
    dec_meta = KDAMetadata.allocate(1, device)
    pre_kda = PreparedLingKDA(
        w,
        x_all[:prefill_len],
        state,
        pre_meta,
        mode="prefill",
        session=session,
        name="kda_pre",
        workspace=workspace,
    )
    dec_kda = PreparedLingKDA(
        w,
        x_all[:1],
        state,
        dec_meta,
        mode="decode",
        session=session,
        name="kda_dec",
        workspace=workspace,
    )
    _finalize_session(session, workspace)

    pre_meta.query_start_loc.copy_(
        torch.tensor([0, prefill_len], dtype=torch.int32, device=device)
    )
    pre_meta.convolution_slots.copy_(
        torch.tensor([1], dtype=torch.int64, device=device)
    )
    pre_meta.fresh.copy_(torch.tensor([True], dtype=torch.bool, device=device))
    pre_meta.accepted_tokens.copy_(
        torch.tensor([prefill_len], dtype=torch.int32, device=device)
    )
    pre_meta.initial_state_indices.copy_(
        torch.tensor([0], dtype=torch.int64, device=device)
    )
    pre_meta.final_state_indices.copy_(
        torch.tensor([1], dtype=torch.int64, device=device)
    )
    pre_meta.num_seqs.fill_(1)
    pre_meta.num_tokens.fill_(prefill_len)
    out_pre = pre_kda(x_all[:prefill_len], pre_meta)

    dec_outs = []
    for step in range(decode_steps):
        dec_meta.query_start_loc.copy_(
            torch.tensor([0, 1], dtype=torch.int32, device=device)
        )
        dec_meta.convolution_slots.copy_(
            torch.tensor([1], dtype=torch.int64, device=device)
        )
        dec_meta.fresh.copy_(torch.tensor([False], dtype=torch.bool, device=device))
        dec_meta.accepted_tokens.copy_(
            torch.tensor([1], dtype=torch.int32, device=device)
        )
        dec_meta.state_indices.copy_(
            torch.tensor([[1]], dtype=torch.int64, device=device)
        )
        dec_meta.num_seqs.fill_(1)
        dec_meta.num_tokens.fill_(1)
        dec_outs.append(
            dec_kda(x_all[prefill_len + step : prefill_len + step + 1], dec_meta)
        )

    got = torch.cat([out_pre, *dec_outs], dim=0)
    cos = _cosine(got, ref)
    threshold = 0.998 if block_fp8 else 0.9995
    assert cos > threshold, (
        f"KDA(block_fp8={block_fp8}) prefill+decode cosine={cos:.6f}"
    )


def test_csa_sparse_mla_prefill_decode_and_sparse_selection_parity():
    torch.manual_seed(202)
    device = torch.device("cuda:0")
    heads, hidden = 16, 4096
    # Test past the CSA sparse threshold with pool_topk=512 (threshold = 512 * 4 = 2048 tokens)
    # plus incomplete trailing tokens (2061 -> 515 complete blocks + 1 trailing token -> decode through 2065).
    pool_topk = 512
    prefill_len, decode_steps = 2061, 4
    total_len = prefill_len + decode_steps
    w = _make_mla_weights(heads, hidden, device, block_fp8=True)
    x_all = torch.randn(total_len, hidden, dtype=torch.bfloat16, device=device) * 0.25
    rotary = BailingRotary(64, 20_000_000.0, device)
    ref = _hf_csa_mla_reference(x_all, w, rotary, pool_topk=pool_topk)

    state = MLAState.allocate(pages=10, slots=3, device=device)
    shards = ContextShards.on(0, 1, device)
    session = _new_session(device, "ling33-test-2")
    workspace = ScratchArena(device)
    session.register_scratch(workspace)
    pre_meta = StepMetadata.allocate(prefill_len, 1, 10, device)
    dec_meta = StepMetadata.allocate(1, 1, 10, device)
    pre_mla = PreparedLingMLA(
        w,
        x_all[:prefill_len],
        state,
        pre_meta,
        rotary,
        mode="prefill",
        shards=shards,
        pool_topk=pool_topk,
        session=session,
        name="mla_pre",
        workspace=workspace,
    )
    dec_mla = PreparedLingMLA(
        w,
        x_all[:1],
        state,
        dec_meta,
        rotary,
        mode="decode",
        shards=shards,
        pool_topk=pool_topk,
        session=session,
        name="mla_dec",
        workspace=workspace,
    )
    _finalize_session(session, workspace)

    pre_meta.positions.copy_(
        torch.arange(prefill_len, dtype=torch.int64, device=device)
    )
    pre_meta.requests.zero_()
    pre_meta.state_slots.copy_(torch.tensor([1], dtype=torch.int64, device=device))
    pre_meta.query_start_loc.copy_(
        torch.tensor([0, prefill_len], dtype=torch.int32, device=device)
    )
    pre_meta.block_table[0] = torch.arange(10, dtype=torch.int32, device=device)
    pre_meta.live_tokens.fill_(prefill_len)
    pre_meta.live_sequences.fill_(1)
    out_pre = pre_mla(x_all[:prefill_len], pre_meta)

    dec_outs = []
    for step in range(decode_steps):
        dec_meta.positions.fill_(prefill_len + step)
        dec_meta.requests.zero_()
        dec_meta.state_slots.copy_(torch.tensor([1], dtype=torch.int64, device=device))
        dec_meta.query_start_loc.copy_(
            torch.tensor([0, 1], dtype=torch.int32, device=device)
        )
        dec_meta.block_table[0] = torch.arange(10, dtype=torch.int32, device=device)
        dec_meta.live_tokens.fill_(1)
        dec_meta.live_sequences.fill_(1)
        dec_outs.append(
            dec_mla(x_all[prefill_len + step : prefill_len + step + 1], dec_meta)
        )

    got = torch.cat([out_pre, *dec_outs], dim=0)
    cos = _cosine(got, ref)
    assert cos > 0.995, f"CSA Sparse MLA prefill+decode cosine={cos:.6f}"


def test_dcp4_csa_sparse_mla_matches_single_rank_exactly():
    torch.manual_seed(303)
    device = torch.device("cuda:0")
    heads, hidden = 16, 4096
    pool_topk = 512
    prefill_len, decode_steps = 2061, 4
    total_len = prefill_len + decode_steps
    world = 4
    pages_per_rank = 3  # 3 * 256 * 4 = 3072 global tokens
    w = _make_mla_weights(heads, hidden, device, block_fp8=False)
    x = torch.randn(total_len, hidden, dtype=torch.bfloat16, device=device) * 0.25
    rotary = BailingRotary(64, 20_000_000.0, device)
    ref = _hf_csa_mla_reference(x, w, rotary, pool_topk=pool_topk)

    states = [
        MLAState.allocate(pages=pages_per_rank, slots=3, device=device)
        for _ in range(world)
    ]
    shards = [ContextShards.on(r, world, device) for r in range(world)]
    session = _new_session(device, "ling33-test-3")
    workspace = ScratchArena(device)
    session.register_scratch(workspace)
    pre_metas = [
        StepMetadata.allocate(prefill_len, 1, pages_per_rank, device)
        for _ in range(world)
    ]
    dec_metas = [
        StepMetadata.allocate(1, 1, pages_per_rank, device) for _ in range(world)
    ]
    pre_mlas = [
        PreparedLingMLA(
            w,
            x[:prefill_len],
            states[r],
            pre_metas[r],
            rotary,
            mode="prefill",
            shards=shards[r],
            pool_topk=pool_topk,
            session=session,
            name=f"dcp4_pre_r{r}",
            workspace=workspace,
        )
        for r in range(world)
    ]
    dec_mlas = [
        PreparedLingMLA(
            w,
            x[:1],
            states[r],
            dec_metas[r],
            rotary,
            mode="decode",
            shards=shards[r],
            pool_topk=pool_topk,
            return_lse=True,
            session=session,
            name=f"dcp4_dec_r{r}",
            workspace=workspace,
        )
        for r in range(world)
    ]
    _finalize_session(session, workspace)

    # Prefill 2,061 tokens into each simulated DCP4 rank (striped by 4-token CSA blocks).
    x_pre = x[:prefill_len]
    cos_p, sin_p = rotary.cos_sin(
        torch.arange(prefill_len, dtype=torch.int64, device=device), dtype=x.dtype
    )
    kv_raw_p = F.linear(x_pre, w.kv_a_proj)[:, :576]
    kp_p, kr_p = kv_raw_p.split((512, 64), dim=-1)
    lat_p = F.rms_norm(kp_p.contiguous(), (512,), w.kv_a_layernorm, 1e-6).contiguous()
    kpe_p = (
        apply_interleaved_rope(kr_p.unsqueeze(1), cos_p, sin_p).squeeze(1).contiguous()
    )
    for r in range(world):
        pre_metas[r].positions.copy_(
            torch.arange(prefill_len, dtype=torch.int64, device=device)
        )
        pre_metas[r].requests.zero_()
        pre_metas[r].state_slots.fill_(1)
        pre_metas[r].query_start_loc.copy_(
            torch.tensor([0, prefill_len], dtype=torch.int32, device=device)
        )
        pre_metas[r].block_table[0] = torch.arange(
            pages_per_rank, dtype=torch.int32, device=device
        )
        pre_metas[r].live_tokens.fill_(prefill_len)
        pre_metas[r].live_sequences.fill_(1)
        pre_mlas[r]._write_kv_cache(lat_p, kpe_p, pre_metas[r])
        pre_mlas[r].indexer._update_pools(
            pre_mlas[r].indexer.wk(x_pre),
            pre_mlas[r].indexer.wk_gate(x_pre),
            pre_metas[r],
        )

    # Run 4 DCP4 decode steps past the 2048-token sparse CSA threshold with global top-512 merge + LSE combine.
    from hyperflare_recipes.recipes.ling33.dcp import (
        expand_selected_pools_to_local_slots,
    )

    dec_outputs = []
    for step in range(decode_steps):
        t = prefill_len + step
        xt = x[t : t + 1]
        for r in range(world):
            dec_metas[r].positions.fill_(t)
            dec_metas[r].requests.zero_()
            dec_metas[r].state_slots.fill_(1)
            dec_metas[r].query_start_loc.copy_(
                torch.tensor([0, 1], dtype=torch.int32, device=device)
            )
            dec_metas[r].block_table[0] = torch.arange(
                pages_per_rank, dtype=torch.int32, device=device
            )
            dec_metas[r].live_tokens.fill_(1)
            dec_metas[r].live_sequences.fill_(1)

        cos, sin = rotary.cos_sin(dec_metas[0].positions, dtype=xt.dtype)
        q_lora = F.rms_norm(F.linear(xt, w.q_a_proj), (1536,), w.q_a_layernorm, 1e-6)
        q_states = F.linear(q_lora, w.q_b_proj).view(1, heads, 192)
        q_nope, q_rope = q_states.split((128, 64), dim=-1)
        q_rope = apply_interleaved_rope(q_rope, cos, sin)
        kv_raw = F.linear(xt, w.kv_a_proj)[:, :576]
        k_pass, k_rope = kv_raw.split((512, 64), dim=-1)
        lat_d = F.rms_norm(
            k_pass.contiguous(), (512,), w.kv_a_layernorm, 1e-6
        ).contiguous()
        kpe_d = (
            apply_interleaved_rope(k_rope.unsqueeze(1), cos, sin)
            .squeeze(1)
            .contiguous()
        )
        query = torch.cat(
            (torch.einsum("thd,hdr->thr", q_nope, w.w_kc), q_rope), dim=-1
        ).contiguous()

        g_pools, g_scores = [], []
        for r in range(world):
            dec_mlas[r]._write_kv_cache(lat_d, kpe_d, dec_metas[r])
            dec_mlas[r].indexer._update_pools(
                dec_mlas[r].indexer.wk(xt),
                dec_mlas[r].indexer.wk_gate(xt),
                dec_metas[r],
            )
            iq = rotate_leading_interleaved(
                dec_mlas[r].indexer.wq_b(q_lora).view(1, 32, 128), cos, sin, 64
            ).contiguous()
            iw = dec_mlas[r].indexer.weights_proj(xt)
            tok_tbl = (
                dec_metas[r].block_table[dec_metas[r].requests.long()].contiguous()
            )
            loc_pools = (
                shards[r]
                .local_pools(
                    ((dec_metas[r].positions + 1).clamp_min(0) // 4).to(torch.int64)
                )
                .to(torch.int32)
            )
            lp, ls = dec_mlas[r].indexer.selectors[0](
                iq,
                iw,
                tok_tbl,
                loc_pools,
                None,
                cache=states[r].index.cache.view(pages_per_rank, -1),
            )
            gp, gs = pack_candidates(lp, ls, shards[r])
            g_pools.append(gp)
            g_scores.append(gs)

        merged = merge_dcp_candidates(
            torch.cat(g_pools, dim=-1), torch.cat(g_scores, dim=-1), topk=pool_topk
        )
        partials, lses = [], []
        for r in range(world):
            tok_tbl = (
                dec_metas[r].block_table[dec_metas[r].requests.long()].contiguous()
            )
            slots, cnts = expand_selected_pools_to_local_slots(
                merged, dec_metas[r].positions, tok_tbl, shards[r], pool_topk=pool_topk
            )
            loc_lens = (
                shards[r]
                .local_tokens((dec_metas[r].positions + 1).clamp_min(0))
                .to(torch.int32)
            )
            p_out, p_lse = dec_mlas[r].attention(query, slots, loc_lens, cnts)
            partials.append(p_out)
            lses.append(p_lse)

        ctx = combine_dcp_attention(
            torch.stack(partials, 0), torch.stack(lses, 0), lse_base2=False
        )
        attn_out = torch.einsum("thr,hrd->thd", ctx, w.w_vc)
        gate = torch.sigmoid(F.linear(xt, w.g_proj).float()).to(xt.dtype)
        dec_outputs.append(
            F.linear((attn_out * gate.unsqueeze(-1)).reshape(1, heads * 128), w.dense)
        )

    got = torch.cat(dec_outputs, dim=0)
    cos = _cosine(got, ref[prefill_len:])
    assert cos > 0.995, f"DCP4 CSA Sparse MLA decode cosine={cos:.6f}"


@pytest.mark.parametrize("swiglu_limit", [None, 10.0])
def test_moe_block_fp8_sm12x_and_swiglu_limit_parity(swiglu_limit):
    torch.manual_seed(404)
    device = torch.device("cuda:0")
    tokens, hidden, inter, num_experts = 8, 512, 256, 32
    x = (
        torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 2.5
    )  # large activations to trigger clamp=10
    router_w = (
        torch.randn(num_experts, hidden, dtype=torch.float32, device=device) * 0.1
    )
    bias = torch.randn(num_experts, dtype=torch.float32, device=device) * 0.1

    w1_bf16 = (
        torch.randn(num_experts, 2 * inter, hidden, dtype=torch.bfloat16, device=device)
        * 0.08
    )
    w2_bf16 = (
        torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16, device=device)
        * 0.05
    )
    w1_q_list, w1_s_list, w2_q_list, w2_s_list = [], [], [], []
    w1_deq, w2_deq = [], []
    for e in range(num_experts):
        q1, s1 = _quantize_block_fp8_128(w1_bf16[e])
        q2, s2 = _quantize_block_fp8_128(w2_bf16[e])
        w1_q_list.append(q1)
        w1_s_list.append(s1)
        w2_q_list.append(q2)
        w2_s_list.append(s2)
        w1_deq.append(_dequantize_block_fp8_128(q1, s1))
        w2_deq.append(_dequantize_block_fp8_128(q2, s2))

    sh_gu_bf16 = (
        torch.randn(2 * inter, hidden, dtype=torch.bfloat16, device=device) * 0.08
    )
    sh_d_bf16 = torch.randn(hidden, inter, dtype=torch.bfloat16, device=device) * 0.05
    sh_gu_q, sh_gu_s = _quantize_block_fp8_128(sh_gu_bf16)
    sh_d_q, sh_d_s = _quantize_block_fp8_128(sh_d_bf16)

    moe_w = MoELayerWeights(
        router_weight=router_w,
        expert_bias=bias,
        experts=BlockFP8ExpertsWeights(
            w1_weight=torch.stack(w1_q_list, 0).contiguous(),
            w1_weight_sf=torch.stack(w1_s_list, 0).transpose(1, 2).contiguous(),
            w2_weight=torch.stack(w2_q_list, 0).contiguous(),
            w2_weight_sf=torch.stack(w2_s_list, 0).transpose(1, 2).contiguous(),
        ),
        shared_expert=DenseMLPWeights(
            gate_up_proj=BlockFP8Weight(sh_gu_q, sh_gu_s),
            down_proj=BlockFP8Weight(sh_d_q, sh_d_s),
        ),
    )
    session = _new_session(device, "ling33-test-4")
    workspace = ScratchArena(device)
    session.register_scratch(workspace)
    moe = PreparedLingMoE(
        moe_w,
        x,
        num_experts_per_tok=4,
        n_group=4,
        topk_group=2,
        routed_scaling_factor=2.5,
        expert_swiglu_limit=swiglu_limit,
        shared_swiglu_limit=swiglu_limit,
        session=session,
        name=f"moe_lim_{swiglu_limit}",
        workspace=workspace,
    )
    _finalize_session(session, workspace)
    got = moe(x)

    # Reference in BF16/FP32 using exact dequantized FP8 weights + BailingMoeV3SparseMoeBlock math.
    router_logits = F.linear(x.float(), router_w.float())
    topk_idx, topk_wt = route_group_limited_sigmoid(
        router_logits,
        bias,
        num_experts_per_tok=4,
        n_group=4,
        topk_group=2,
        routed_scaling_factor=2.5,
    )
    ref = torch.zeros_like(x, dtype=torch.float32)
    for t in range(tokens):
        for k in range(4):
            e = int(topk_idx[t, k].item())
            ug = F.linear(x[t : t + 1], w1_deq[e])
            u, g = ug.split(inter, dim=-1)
            mid = swiglu_with_optional_limit(g, u, swiglu_limit=swiglu_limit)
            ref[t : t + 1] += F.linear(mid, w2_deq[e]).float() * topk_wt[t, k]
    sh_gu = F.linear(x, _dequantize_block_fp8_128(sh_gu_q, sh_gu_s))
    sg, su = sh_gu.split(inter, dim=-1)
    ref = ref.to(x.dtype) + F.linear(
        swiglu_with_optional_limit(sg, su, swiglu_limit=swiglu_limit),
        _dequantize_block_fp8_128(sh_d_q, sh_d_s),
    )

    cos = _cosine(got, ref)
    assert cos > 0.995, f"Block-FP8 SM12x MoE (limit={swiglu_limit}) cosine={cos:.6f}"


def test_hybrid_stack_prefill_decode_cuda_graph_and_scratch_poisoning():
    """End-to-end 2-layer hybrid stack (KDA+Dense -> CSA MLA+MoE limit=10) with CUDA graph capture & scratch poison."""
    torch.manual_seed(707)
    device = torch.device("cuda:0")
    heads, hidden, vocab = 16, 4096, 1024
    raw = {
        "text_config": {
            "num_hidden_layers": 2,
            "hidden_size": hidden,
            "intermediate_size": 512,
            "first_k_dense_replace": 1,
            "moe_intermediate_size": 256,
            "num_experts_per_tok": 4,
            "num_attention_heads": heads,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "num_experts": 16,
            "rope_theta": 20_000_000.0,
            "rms_norm_eps": 1e-6,
            "head_dim": 128,
            "vocab_size": vocab,
            "routed_scaling_factor": 2.5,
            "n_group": 4,
            "topk_group": 2,
            "moe_shared_expert_intermediate_size": 256,
            "num_shared_experts": 1,
            "layer_group_size": [1, 0],
            "short_conv_kernel_size": 4,
            "gated_attention_proj_granularity_type": "head_wise",
            "no_kda_lora": True,
            "kda_safe_gate": True,
            "kda_lower_bound": -5.0,
            "norm_topk_prob": True,
            "use_attention_residual": False,
            "expert_swiglu_limit_list": [0, 10],
            "share_expert_swiglu_limit_list": [0, 10],
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "index_compress_ratio": 4,
            "index_weighted_pooling": True,
            "index_k_norm_type": "LayerNorm",
            "index_k_norm_eps": 1e-6,
            "indexer_rope_interleave": True,
            "rope_interleave": True,
        }
    }
    cfg = Ling33Config.from_dict(raw)

    l0 = Ling33LayerWeights(
        kind="kda",
        input_layernorm=torch.ones(hidden, dtype=torch.bfloat16, device=device),
        post_attention_layernorm=torch.ones(
            hidden, dtype=torch.bfloat16, device=device
        ),
        attention=_make_kda_weights(heads, hidden, device, block_fp8=False),
        mlp=DenseMLPWeights(
            gate_up_proj=torch.randn(1024, hidden, dtype=torch.bfloat16, device=device)
            * 0.02,
            down_proj=torch.randn(hidden, 512, dtype=torch.bfloat16, device=device)
            * 0.02,
        ),
    )
    l1 = Ling33LayerWeights(
        kind="csa_mla",
        input_layernorm=torch.ones(hidden, dtype=torch.bfloat16, device=device),
        post_attention_layernorm=torch.ones(
            hidden, dtype=torch.bfloat16, device=device
        ),
        attention=_make_mla_weights(heads, hidden, device, block_fp8=False),
        mlp=MoELayerWeights(
            router_weight=torch.randn(16, hidden, dtype=torch.float32, device=device)
            * 0.05,
            expert_bias=torch.zeros(16, dtype=torch.float32, device=device),
            experts=_make_block_fp8_experts(16, 256, hidden, device),
            shared_expert=DenseMLPWeights(
                gate_up_proj=torch.randn(
                    512, hidden, dtype=torch.bfloat16, device=device
                )
                * 0.03,
                down_proj=torch.randn(hidden, 256, dtype=torch.bfloat16, device=device)
                * 0.03,
            ),
        ),
    )
    weights = Ling33Weights(
        config=cfg,
        rank=0,
        world_size=1,
        embedding=torch.randn(vocab, hidden, dtype=torch.bfloat16, device=device)
        * 0.05,
        norm=torch.ones(hidden, dtype=torch.bfloat16, device=device),
        head=torch.randn(vocab, hidden, dtype=torch.bfloat16, device=device) * 0.05,
        layers=(l0, l1),
        allocated_bytes=0,
    )

    pool = Ling33Pool.allocate(
        cfg.layer_types, world_size=4, slots=3, pages=2, device=device
    )
    shards = ContextShards.on(0, 1, device)
    session = _new_session(device, "ling33-test-6")
    workspace = ScratchArena(device)
    session.register_scratch(workspace)
    pre_len = 8
    pre_src = torch.zeros((pre_len, hidden), dtype=torch.bfloat16, device=device)
    dec_src = torch.zeros((2, hidden), dtype=torch.bfloat16, device=device)
    pre_kda_m = KDAMetadata.allocate(1, device)
    dec_kda_m = KDAMetadata.allocate(2, device)
    pre_step_m = StepMetadata.allocate(pre_len, 1, 2, device)
    dec_step_m = StepMetadata.allocate(2, 2, 2, device)

    pre_dec = PreparedLingDecoder(
        weights,
        pre_src,
        pool.decoder,
        pre_kda_m,
        pre_step_m,
        mode="prefill",
        shards=shards,
        session=session,
        name="pre",
        workspace=workspace,
    )
    dec_dec = PreparedLingDecoder(
        weights,
        dec_src,
        pool.decoder,
        dec_kda_m,
        dec_step_m,
        mode="decode",
        shards=shards,
        session=session,
        name="dec",
        workspace=workspace,
    )
    _finalize_session(session, workspace)

    # Prefill 8 tokens on sequence slot 1.
    pre_kda_m.query_start_loc.copy_(
        torch.tensor([0, pre_len], dtype=torch.int32, device=device)
    )
    pre_kda_m.convolution_slots.copy_(
        torch.tensor([1], dtype=torch.int64, device=device)
    )
    pre_kda_m.fresh.copy_(torch.tensor([True], dtype=torch.bool, device=device))
    pre_kda_m.accepted_tokens.copy_(
        torch.tensor([pre_len], dtype=torch.int32, device=device)
    )
    pre_kda_m.initial_state_indices.copy_(
        torch.tensor([0], dtype=torch.int64, device=device)
    )
    pre_kda_m.final_state_indices.copy_(
        torch.tensor([1], dtype=torch.int64, device=device)
    )
    pre_kda_m.num_seqs.fill_(1)
    pre_kda_m.num_tokens.fill_(pre_len)
    pre_step_m.positions.copy_(torch.arange(pre_len, dtype=torch.int64, device=device))
    pre_step_m.requests.zero_()
    pre_step_m.state_slots.copy_(torch.tensor([1], dtype=torch.int64, device=device))
    pre_step_m.query_start_loc.copy_(
        torch.tensor([0, pre_len], dtype=torch.int32, device=device)
    )
    pre_step_m.block_table[0, 0] = 0
    pre_step_m.live_tokens.fill_(pre_len)
    pre_step_m.live_sequences.fill_(1)

    pre_ids = torch.arange(1, pre_len + 1, dtype=torch.long, device=device)
    logits_pre = pre_dec(pre_ids, pre_kda_m, pre_step_m)
    assert logits_pre.shape == (pre_len, vocab) and torch.isfinite(logits_pre).all()

    # Prepare decode batch with row 0 active (slot 1) and row 1 inactive (slot -1, pos -1).
    dec_kda_m.query_start_loc.copy_(
        torch.tensor([0, 1, 1], dtype=torch.int32, device=device)
    )
    dec_kda_m.convolution_slots.copy_(
        torch.tensor([1, 0], dtype=torch.int64, device=device)
    )
    dec_kda_m.fresh.copy_(torch.tensor([False, False], dtype=torch.bool, device=device))
    dec_kda_m.accepted_tokens.copy_(
        torch.tensor([1, 0], dtype=torch.int32, device=device)
    )
    dec_kda_m.state_indices.copy_(
        torch.tensor([[1], [0]], dtype=torch.int64, device=device)
    )
    dec_kda_m.num_seqs.fill_(1)
    dec_kda_m.num_tokens.fill_(1)
    dec_step_m.positions.copy_(
        torch.tensor([pre_len, -1], dtype=torch.int64, device=device)
    )
    dec_step_m.requests.copy_(torch.tensor([0, 1], dtype=torch.int32, device=device))
    dec_step_m.state_slots.copy_(
        torch.tensor([1, -1], dtype=torch.int64, device=device)
    )
    dec_step_m.query_start_loc.copy_(
        torch.tensor([0, 1, 1], dtype=torch.int32, device=device)
    )
    dec_step_m.block_table[0, 0] = 0
    dec_step_m.live_tokens.fill_(1)
    dec_step_m.live_sequences.fill_(1)
    dec_ids = torch.tensor([42, 0], dtype=torch.long, device=device)

    # Snapshot state before eager vs CUDA-graph replay + disposable scratch poisoning.
    saved_backing = pool.backing.clone()
    saved_pages = {k: v.clone() for k, v in pool.pages.items()}
    eager_logits = dec_dec(dec_ids, dec_kda_m, dec_step_m)
    eager_backing = pool.backing.clone()

    # Restore state, warm up, capture CUDA graph, poison scratch, and replay.
    pool.backing.copy_(saved_backing)
    for k, v in saved_pages.items():
        pool.pages[k].copy_(v)

    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        graph_logits = dec_dec(dec_ids, dec_kda_m, dec_step_m)

    # Restore exact pre-step state, poison workspace/scratch memory, then replay graph.
    pool.backing.copy_(saved_backing)
    for k, v in saved_pages.items():
        pool.pages[k].copy_(v)
    graph_logits.fill_(float("nan"))
    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_allocated(device)
    g.replay()
    torch.cuda.synchronize()
    alloc_after = torch.cuda.memory_allocated(device)

    assert alloc_after == alloc_before, (
        f"CUDA graph replay allocated {alloc_after - alloc_before} bytes"
    )
    assert torch.isfinite(graph_logits[0]).all()
    g_cos = _cosine(graph_logits[0], eager_logits[0])
    assert g_cos > 0.99999
    assert torch.equal(pool.backing[1], eager_backing[1])


def test_moe_ep_rank0_and_tp_sharded_shared_expert_parity():
    """Verify EP rank-0 out-of-range expert masking (offset=0, world=4) and TP4-sharded padded shared_experts."""
    torch.manual_seed(808)
    device = torch.device("cuda:0")
    hidden, inter_moe, inter_shared, total_experts, world = 512, 256, 640, 64, 4
    tokens = 12
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.2
    router_w = (
        torch.randn(total_experts, hidden, dtype=torch.float32, device=device) * 0.05
    )
    bias = torch.randn(total_experts, dtype=torch.float32, device=device) * 0.02

    # Build full 64-expert Block-FP8 weights and full 640-intermediate shared expert.
    w1_fp8 = torch.empty(
        (total_experts, 2 * inter_moe, hidden), dtype=torch.float8_e4m3fn, device=device
    )
    w1_sf = torch.empty(
        (total_experts, hidden // 128, (2 * inter_moe) // 128),
        dtype=torch.float32,
        device=device,
    )
    w2_fp8 = torch.empty(
        (total_experts, hidden, inter_moe), dtype=torch.float8_e4m3fn, device=device
    )
    w2_sf = torch.empty(
        (total_experts, inter_moe // 128, hidden // 128),
        dtype=torch.float32,
        device=device,
    )
    for e in range(total_experts):
        up_q, up_s = _quantize_block_fp8_128(
            torch.randn(inter_moe, hidden, dtype=torch.bfloat16, device=device) * 0.04
        )
        gt_q, gt_s = _quantize_block_fp8_128(
            torch.randn(inter_moe, hidden, dtype=torch.bfloat16, device=device) * 0.04
        )
        dn_q, dn_s = _quantize_block_fp8_128(
            torch.randn(hidden, inter_moe, dtype=torch.bfloat16, device=device) * 0.04
        )
        w1_fp8[e, :inter_moe].copy_(up_q)
        w1_fp8[e, inter_moe:].copy_(gt_q)
        w1_sf[e].copy_(torch.cat((up_s, gt_s), dim=0).transpose(0, 1))
        w2_fp8[e].copy_(dn_q)
        w2_sf[e].copy_(dn_s.transpose(0, 1))

    sh_g_bf = (
        torch.randn(inter_shared, hidden, dtype=torch.bfloat16, device=device) * 0.04
    )
    sh_u_bf = (
        torch.randn(inter_shared, hidden, dtype=torch.bfloat16, device=device) * 0.04
    )
    sh_d_bf = (
        torch.randn(hidden, inter_shared, dtype=torch.bfloat16, device=device) * 0.04
    )

    # Full single-rank reference (rank owns all 64 experts and full 640 shared intermediate).
    full_w = MoELayerWeights(
        router_weight=router_w,
        expert_bias=bias,
        experts=BlockFP8ExpertsWeights(
            w1_fp8, w1_sf, w2_fp8, w2_sf, expert_offset=0, total_experts=total_experts
        ),
        shared_expert=DenseMLPWeights(
            gate_up_proj=BlockFP8Weight(
                *_quantize_block_fp8_128(torch.cat((sh_g_bf, sh_u_bf), dim=0))
            ),
            down_proj=BlockFP8Weight(*_quantize_block_fp8_128(sh_d_bf)),
            valid_intermediate=inter_shared,
        ),
    )
    sess = _new_session(device, "ling33-ep-test")
    ws = ScratchArena(device)
    sess.register_scratch(ws)
    full_moe = PreparedLingMoE(
        full_w,
        x,
        num_experts_per_tok=8,
        n_group=8,
        topk_group=4,
        routed_scaling_factor=2.5,
        expert_swiglu_limit=10.0,
        shared_swiglu_limit=10.0,
        session=sess,
        name="full",
        workspace=ws,
    )

    # 4 EP+TP ranks: each rank owns 16 experts (rank 0 has offset=0 and MUST mask global IDs 16..63!)
    # and 128-aligned shared-expert blocks (640 = 5x128 -> [256, 128, 128, 128] padded to 256, matching
    # weights._block_aligned_partition with exact Block-FP8 scale alignment!).
    from hyperflare_recipes.recipes.ling33.weights import _block_aligned_partition

    e_local = total_experts // world
    rank_moes = []
    for r in range(world):
        r0, r1, sh_pad = _block_aligned_partition(inter_shared, r, world)
        sh_local = r1 - r0
        g_pad = torch.zeros((sh_pad, hidden), dtype=torch.bfloat16, device=device)
        u_pad = torch.zeros((sh_pad, hidden), dtype=torch.bfloat16, device=device)
        d_pad = torch.zeros((hidden, sh_pad), dtype=torch.bfloat16, device=device)
        g_pad[:sh_local].copy_(sh_g_bf[r0:r1])
        u_pad[:sh_local].copy_(sh_u_bf[r0:r1])
        d_pad[:, :sh_local].copy_(sh_d_bf[:, r0:r1])
        rw = MoELayerWeights(
            router_weight=router_w,
            expert_bias=bias,
            experts=BlockFP8ExpertsWeights(
                w1_fp8[r * e_local : (r + 1) * e_local].contiguous(),
                w1_sf[r * e_local : (r + 1) * e_local].contiguous(),
                w2_fp8[r * e_local : (r + 1) * e_local].contiguous(),
                w2_sf[r * e_local : (r + 1) * e_local].contiguous(),
                expert_offset=r * e_local,
                total_experts=total_experts,
            ),
            shared_expert=DenseMLPWeights(
                gate_up_proj=BlockFP8Weight(
                    *_quantize_block_fp8_128(torch.cat((g_pad, u_pad), dim=0))
                ),
                down_proj=BlockFP8Weight(*_quantize_block_fp8_128(d_pad)),
                valid_intermediate=sh_local,
            ),
        )
        rank_moes.append(
            PreparedLingMoE(
                rw,
                x,
                num_experts_per_tok=8,
                n_group=8,
                topk_group=4,
                routed_scaling_factor=2.5,
                expert_swiglu_limit=10.0,
                shared_swiglu_limit=10.0,
                session=sess,
                name=f"r{r}",
                workspace=ws,
            )
        )
    _finalize_session(sess, ws)

    ref_out = full_moe(x)
    tp_sum = sum(m(x).float() for m in rank_moes).to(torch.bfloat16)
    cos = _cosine(tp_sum, ref_out)
    assert cos > 0.999, f"EP4+TP4 padded shared expert cosine={cos:.6f}"


def test_prefill_cuda_graph_capture_and_chunked_csa_carryover():
    """Verify vectorized prefill captures cleanly in a CUDA graph (zero host syncs) and preserves cross-chunk CSA tail."""
    torch.manual_seed(909)
    device = torch.device("cuda:0")
    heads, hidden = 16, 4096
    w = _make_mla_weights(heads, hidden, device, block_fp8=False)
    x = torch.randn(12, hidden, dtype=torch.bfloat16, device=device) * 0.25
    rotary = BailingRotary(64, 20_000_000.0, device)

    # Single-chunk 12-token reference prefill.
    st_ref = MLAState.allocate(pages=2, slots=3, device=device)
    st_chk = MLAState.allocate(pages=2, slots=3, device=device)
    shards = ContextShards.on(0, 1, device)
    sess = _new_session(device, "ling33-prefill-cg")
    ws = ScratchArena(device)
    sess.register_scratch(ws)
    m_full = StepMetadata.allocate(12, 1, 2, device)
    m_c1 = StepMetadata.allocate(5, 1, 2, device)
    m_c2 = StepMetadata.allocate(7, 1, 2, device)
    mla_full = PreparedLingMLA(
        w,
        x,
        st_ref,
        m_full,
        rotary,
        mode="prefill",
        shards=shards,
        session=sess,
        name="full",
        workspace=ws,
    )
    mla_c1 = PreparedLingMLA(
        w,
        x[:5],
        st_chk,
        m_c1,
        rotary,
        mode="prefill",
        shards=shards,
        session=sess,
        name="c1",
        workspace=ws,
    )
    mla_c2 = PreparedLingMLA(
        w,
        x[5:],
        st_chk,
        m_c2,
        rotary,
        mode="prefill",
        shards=shards,
        session=sess,
        name="c2",
        workspace=ws,
    )
    _finalize_session(sess, ws)

    m_full.positions.copy_(torch.arange(12, dtype=torch.int64, device=device))
    m_full.requests.zero_()
    m_full.state_slots.fill_(1)
    m_full.query_start_loc.copy_(
        torch.tensor([0, 12], dtype=torch.int32, device=device)
    )
    m_full.block_table[0] = torch.arange(2, dtype=torch.int32, device=device)
    m_full.live_tokens.fill_(12)
    m_full.live_sequences.fill_(1)
    out_full = mla_full(x, m_full)

    # Chunk 1: [0..4] (stores token 4 in state.tail[1, :, 0]) inside a CUDA graph!
    m_c1.positions.copy_(torch.arange(5, dtype=torch.int64, device=device))
    m_c1.requests.zero_()
    m_c1.state_slots.fill_(1)
    m_c1.query_start_loc.copy_(torch.tensor([0, 5], dtype=torch.int32, device=device))
    m_c1.block_table[0] = torch.arange(2, dtype=torch.int32, device=device)
    m_c1.live_tokens.fill_(5)
    m_c1.live_sequences.fill_(1)

    # Warmup & capture prefill Chunk 1 in a CUDA graph (fails immediately if any .item() host sync exists!).
    _ = mla_c1(x[:5], m_c1)
    st_chk.cache.zero_()
    st_chk.index.cache.zero_()
    st_chk.index.tail.zero_()
    st_chk.index.tail_positions.zero_()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_c1 = mla_c1(x[:5], m_c1)
    g.replay()
    torch.cuda.synchronize()

    # Chunk 2: [5..11] reads carry-over token 4 from state.tail to flush pool 1 ([4,5,6,7]) and pool 2 ([8,9,10,11]).
    m_c2.positions.copy_(torch.arange(5, 12, dtype=torch.int64, device=device))
    m_c2.requests.zero_()
    m_c2.state_slots.fill_(1)
    m_c2.query_start_loc.copy_(torch.tensor([0, 7], dtype=torch.int32, device=device))
    m_c2.block_table[0] = torch.arange(2, dtype=torch.int32, device=device)
    m_c2.live_tokens.fill_(7)
    m_c2.live_sequences.fill_(1)
    out_c2 = mla_c2(x[5:], m_c2)

    out_chunked = torch.cat((out_c1, out_c2), dim=0)
    assert _cosine(out_chunked, out_full) > 0.9999
    assert torch.equal(st_chk.index.cache, st_ref.index.cache)


def test_make_fx_traces_ling33_moe_custom_op():
    """Verify PreparedLingMoE traces cleanly under make_fx via the registered custom_op."""
    from torch.fx.experimental.proxy_tensor import make_fx

    torch.manual_seed(919)
    device = torch.device("cuda:0")
    tokens, hidden, inter, num_experts = 4, 512, 256, 16
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device)
    router_w = (
        torch.randn(num_experts, hidden, dtype=torch.float32, device=device) * 0.1
    )
    bias = torch.randn(num_experts, dtype=torch.float32, device=device) * 0.1

    w1_q, w1_s, w2_q, w2_s = [], [], [], []
    for _ in range(num_experts):
        q1, s1 = _quantize_block_fp8_128(
            torch.randn(2 * inter, hidden, dtype=torch.bfloat16, device=device) * 0.05
        )
        q2, s2 = _quantize_block_fp8_128(
            torch.randn(hidden, inter, dtype=torch.bfloat16, device=device) * 0.05
        )
        w1_q.append(q1)
        w1_s.append(s1)
        w2_q.append(q2)
        w2_s.append(s2)
    sh_gu_q, sh_gu_s = _quantize_block_fp8_128(
        torch.randn(2 * inter, hidden, dtype=torch.bfloat16, device=device) * 0.05
    )
    sh_d_q, sh_d_s = _quantize_block_fp8_128(
        torch.randn(hidden, inter, dtype=torch.bfloat16, device=device) * 0.05
    )
    moe_w = MoELayerWeights(
        router_weight=router_w,
        expert_bias=bias,
        experts=BlockFP8ExpertsWeights(
            w1_weight=torch.stack(w1_q, 0).contiguous(),
            w1_weight_sf=torch.stack(w1_s, 0).transpose(1, 2).contiguous(),
            w2_weight=torch.stack(w2_q, 0).contiguous(),
            w2_weight_sf=torch.stack(w2_s, 0).transpose(1, 2).contiguous(),
        ),
        shared_expert=DenseMLPWeights(
            gate_up_proj=BlockFP8Weight(sh_gu_q, sh_gu_s),
            down_proj=BlockFP8Weight(sh_d_q, sh_d_s),
        ),
    )
    session = _new_session(device, "ling33-make-fx-moe")
    workspace = ScratchArena(device)
    session.register_scratch(workspace)
    moe = PreparedLingMoE(
        moe_w,
        x,
        num_experts_per_tok=4,
        n_group=4,
        topk_group=2,
        routed_scaling_factor=2.5,
        expert_swiglu_limit=10.0,
        shared_swiglu_limit=10.0,
        session=session,
        name="moe_fx",
        workspace=workspace,
    )
    _finalize_session(session, workspace)

    eager_out = moe(x)
    gm = make_fx(lambda inp: moe(inp))(x)
    assert any(
        "ling33_sm12x_block_fp8_moe" in str(node.target)
        for node in gm.graph.nodes
        if node.op == "call_function"
    )
    traced_out = gm(x)
    assert _cosine(traced_out, eager_out) > 0.9999
    assert torch.allclose(traced_out, eager_out, atol=3e-2, rtol=3e-2)


def _write_tiny_ling33_checkpoint(tmp_path):
    """Write a minimal 2-layer (KDA+Dense, CSA-MLA+MoE) indexed Block-FP8 checkpoint."""
    import json
    from safetensors.torch import save_file

    torch.manual_seed(2026)
    hidden, vocab = 256, 256
    heads, head_dim = 8, 128
    inter_dense, inter_moe, inter_shared = 256, 256, 256
    num_experts = 8

    raw_cfg = {
        "text_config": {
            "num_hidden_layers": 2,
            "hidden_size": hidden,
            "intermediate_size": inter_dense,
            "first_k_dense_replace": 1,
            "moe_intermediate_size": inter_moe,
            "num_experts_per_tok": 2,
            "num_attention_heads": heads,
            "q_lora_rank": 128,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "num_experts": num_experts,
            "rope_theta": 20_000_000.0,
            "rms_norm_eps": 1e-6,
            "head_dim": head_dim,
            "vocab_size": vocab,
            "routed_scaling_factor": 2.5,
            "n_group": 2,
            "topk_group": 1,
            "moe_shared_expert_intermediate_size": inter_shared,
            "num_shared_experts": 1,
            "layer_group_size": [1, 0],
            "short_conv_kernel_size": 4,
            "gated_attention_proj_granularity_type": "head_wise",
            "no_kda_lora": True,
            "kda_safe_gate": True,
            "kda_lower_bound": -5.0,
            "norm_topk_prob": True,
            "expert_swiglu_limit_list": [0, 10],
            "share_expert_swiglu_limit_list": [0, 10],
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "index_compress_ratio": 4,
            "index_weighted_pooling": True,
            "index_k_norm_type": "LayerNorm",
            "index_k_norm_eps": 1e-6,
            "indexer_rope_interleave": True,
            "rope_interleave": True,
            "eos_token_id": 1,
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(raw_cfg))
    (tmp_path / "tokenizer.json").write_text(json.dumps({"version": "1.0"}))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<s>", "eos_token": "</s>"})
    )

    def _put_fp8(store, name, rows, cols):
        store[f"{name}.weight"] = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
        store[f"{name}.weight_scale_inv"] = torch.ones(
            ((rows + 127) // 128, (cols + 127) // 128), dtype=torch.float32
        )

    tensors: dict[str, torch.Tensor] = {
        "model.word_embeddings.weight": torch.randn(vocab, hidden, dtype=torch.bfloat16)
        * 0.02,
        "model.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(vocab, hidden, dtype=torch.bfloat16) * 0.02,
    }
    tensors["model.layers.0.input_layernorm.weight"] = torch.ones(
        hidden, dtype=torch.bfloat16
    )
    tensors["model.layers.0.post_attention_layernorm.weight"] = torch.ones(
        hidden, dtype=torch.bfloat16
    )
    for proj in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj"):
        _put_fp8(tensors, f"model.layers.0.attention.{proj}", heads * head_dim, hidden)
    _put_fp8(tensors, "model.layers.0.attention.o_proj", hidden, heads * head_dim)
    tensors["model.layers.0.attention.b_proj.weight"] = (
        torch.randn(heads, hidden, dtype=torch.bfloat16) * 0.02
    )
    for conv in ("q_conv1d", "k_conv1d", "v_conv1d"):
        tensors[f"model.layers.0.attention.{conv}.weight"] = (
            torch.randn(heads * head_dim, 1, 4, dtype=torch.bfloat16) * 0.05
        )
    tensors["model.layers.0.attention.A_log"] = torch.zeros(heads, dtype=torch.float32)
    tensors["model.layers.0.attention.dt_bias"] = torch.zeros(
        heads * head_dim, dtype=torch.float32
    )
    tensors["model.layers.0.attention.o_norm.weight"] = torch.ones(
        head_dim, dtype=torch.bfloat16
    )
    _put_fp8(tensors, "model.layers.0.mlp.gate_proj", inter_dense, hidden)
    _put_fp8(tensors, "model.layers.0.mlp.up_proj", inter_dense, hidden)
    _put_fp8(tensors, "model.layers.0.mlp.down_proj", hidden, inter_dense)

    tensors["model.layers.1.input_layernorm.weight"] = torch.ones(
        hidden, dtype=torch.bfloat16
    )
    tensors["model.layers.1.post_attention_layernorm.weight"] = torch.ones(
        hidden, dtype=torch.bfloat16
    )
    _put_fp8(tensors, "model.layers.1.attention.q_a_proj", 128, hidden)
    tensors["model.layers.1.attention.q_a_layernorm.weight"] = torch.ones(
        128, dtype=torch.bfloat16
    )
    _put_fp8(tensors, "model.layers.1.attention.q_b_proj", heads * 192, 128)
    _put_fp8(tensors, "model.layers.1.attention.kv_a_proj_with_mqa", 576, hidden)
    tensors["model.layers.1.attention.kv_a_layernorm.weight"] = torch.ones(
        512, dtype=torch.bfloat16
    )
    tensors["model.layers.1.attention.w_kc"] = (
        torch.randn(heads, 128, 512, dtype=torch.bfloat16) * 0.02
    )
    tensors["model.layers.1.attention.w_vc"] = (
        torch.randn(heads, 512, 128, dtype=torch.bfloat16) * 0.02
    )
    tensors["model.layers.1.attention.g_proj.weight"] = (
        torch.randn(heads, hidden, dtype=torch.bfloat16) * 0.02
    )
    _put_fp8(tensors, "model.layers.1.attention.dense", hidden, heads * 128)
    tensors["model.layers.1.attention.indexer.wq_b.weight"] = (
        torch.randn(32 * 128, 128, dtype=torch.bfloat16) * 0.02
    )
    tensors["model.layers.1.attention.indexer.wk.weight"] = (
        torch.randn(128, hidden, dtype=torch.bfloat16) * 0.02
    )
    tensors["model.layers.1.attention.indexer.wk_gate.weight"] = (
        torch.randn(128, hidden, dtype=torch.bfloat16) * 0.02
    )
    tensors["model.layers.1.attention.indexer.wk_gate_ape"] = (
        torch.randn(4, 128, dtype=torch.bfloat16) * 0.02
    )
    tensors["model.layers.1.attention.indexer.k_norm.weight"] = torch.ones(
        128, dtype=torch.bfloat16
    )
    tensors["model.layers.1.attention.indexer.k_norm.bias"] = torch.zeros(
        128, dtype=torch.bfloat16
    )
    tensors["model.layers.1.attention.indexer.weights_proj.weight"] = (
        torch.randn(32, hidden, dtype=torch.bfloat16) * 0.02
    )
    tensors["model.layers.1.mlp.gate.weight"] = (
        torch.randn(num_experts, hidden, dtype=torch.float32) * 0.02
    )
    tensors["model.layers.1.mlp.gate.expert_bias"] = torch.zeros(
        num_experts, dtype=torch.float32
    )
    _put_fp8(
        tensors, "model.layers.1.mlp.shared_experts.gate_proj", inter_shared, hidden
    )
    _put_fp8(tensors, "model.layers.1.mlp.shared_experts.up_proj", inter_shared, hidden)
    _put_fp8(
        tensors, "model.layers.1.mlp.shared_experts.down_proj", hidden, inter_shared
    )
    for e in range(num_experts):
        _put_fp8(
            tensors, f"model.layers.1.mlp.experts.{e}.gate_proj", inter_moe, hidden
        )
        _put_fp8(tensors, f"model.layers.1.mlp.experts.{e}.up_proj", inter_moe, hidden)
        _put_fp8(
            tensors, f"model.layers.1.mlp.experts.{e}.down_proj", hidden, inter_moe
        )

    shard_file = "model-00001-of-00001.safetensors"
    save_file(tensors, str(tmp_path / shard_file))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "total_size": sum(
                        t.numel() * t.element_size() for t in tensors.values()
                    )
                },
                "weight_map": {k: shard_file for k in tensors},
            }
        )
    )


def _run_prepare_rank_end_to_end(tmp_path_str: str, compile_decoder: bool) -> None:
    """Execute end-to-end prepare_rank() + usage() + padded decode2 step (supports CoreStorage spawn)."""
    from contextlib import nullcontext
    from dataclasses import replace
    from pathlib import Path

    from hyperflare_recipes.recipes.ling33.bootstrap import (
        PreparationConfig,
        prepare_rank,
    )
    from hyperflare_recipes.recipes.ling33.recipe import (
        RECIPE,
        PromptLogprobsParameters,
        usage,
    )

    tmp_path = Path(tmp_path_str)
    params = replace(
        RECIPE.parameters,
        max_concurrency=2,
        prefill_chunk=512,
        compiled_forwards=compile_decoder,
        prompt_logprobs=PromptLogprobsParameters(enabled=True),
    )
    prep_cfg = PreparationConfig(
        parameters=params,
        devices=(0,),
        context=2048,
        pages=16,
        minimum_pages=8,
        kernel_cache=tmp_path / "kcache",
    )
    if compile_decoder:
        from ignition.preparation.core_storage import CoreStorage

        storage = CoreStorage(rank=0, world=1, device=0)
    else:
        storage = nullcontext(None)
    with storage as core_storage:
        prepared = prepare_rank(
            tmp_path, prep_cfg, rank=0, group=None, core_storage=core_storage
        )
        try:
            rank_usage = usage(prepared)
            assert len(rank_usage) == 1
            assert rank_usage[0].pages == 16
            assert rank_usage[0].free_bytes > 0
            kinds = {sig.kind for sig in prepared.signatures.values()}
            expected_kinds = {
                "prefill",
                "terminal_prefill",
                "scored_prefill",
                "decode",
                "resume",
                "init",
                "restore",
                "snapshot",
            }
            assert expected_kinds <= kinds
            assert "vision" not in kinds and "speculative" not in kinds
            assert "model_contract" in prepared.server_config
            assert prepared.rebuild_weights is not None

            # Verify null-sink row 0 + live state rows allocation.
            state_rows = prepared.server_config["state_rows"]
            assert prepared.buffers["state_pool"].shape[0] == state_rows + 1

            # Exercise padded decode2 graph (batch_capacity=2 with only 1 live row, row 1 inactive)
            # and verify KDA inactive-row masking leaves unowned state rows untouched.
            dec_step = prepared.forwards["decode2"]
            bufs = prepared.buffers
            state_pool = bufs["state_pool"]
            state_pool.zero_()
            state_pool[2].fill_(0x5A)
            bufs["live_rows"].fill_(1)
            bufs["row_slot_ids"].zero_()
            bufs["row_generations"].zero_()
            bufs["request_state_rows"][0] = 1
            bufs["request_state_rows"][1] = 2
            bufs["sample_enabled"].fill_(True)
            bufs["page_tables"].zero_()
            bufs["frame_index"].zero_()
            bufs["submission_sequence"].fill_(1)
            requests = prepared.resources[2]
            requests.status.zero_()
            requests.status[0] = 1
            requests.generation.zero_()
            requests.consumed_tokens.zero_()
            requests.pending_token.zero_()
            requests.pending_token[0] = 7

            with torch.no_grad():
                dec_step()
            torch.cuda.synchronize()
            assert (state_pool[2] == 0x5A).all(), (
                "Inactive padded decode row corrupted unowned state row!"
            )
            owner = getattr(dec_step, "owner", dec_step)
            if hasattr(owner, "kda_meta"):
                assert owner.kda_meta.convolution_slots.tolist() == [1, -1]
                assert owner.kda_meta.fresh.tolist() == [True, False]
                assert owner.kda_meta.accepted_tokens.tolist() == [1, 1]
        finally:
            prepared.close()


@pytest.mark.parametrize("compile_decoder", [False, True])
def test_prepare_rank_end_to_end_text_and_padded_step(tmp_path, compile_decoder):
    """End-to-end prepare_rank() + usage() + padded multi-row _PreparedTextStep execution (compile_decoder False/True)."""
    import subprocess
    import sys

    _write_tiny_ling33_checkpoint(tmp_path)
    if not compile_decoder:
        _run_prepare_rank_end_to_end(str(tmp_path), False)
        return
    # CoreStorage reserves the low CUDA address window before any CUDA allocations exist,
    # matching how ignition export launches each rank in a fresh process.
    script = (
        "import importlib.util, sys; "
        "spec = importlib.util.spec_from_file_location('_ling33_cuda_worker', sys.argv[1]); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "mod._run_prepare_rank_end_to_end(sys.argv[2], True)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, __file__, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, (
        f"CoreStorage compile_decoder=True worker failed (exit={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


@torch.no_grad()
def test_ling33_pool_reserved_backing_and_dynamic_state_rows_growth():
    """Verify Blocker #1: Ling33Pool binds reserved_backing so STATE_ROWS can grow without recapture."""
    from ignition.components.sampling import DeviceRequestState
    from ignition.components.state_transfer import PreparedStateTransfer, StateCommands
    from ignition.preparation.virtual_storage import VirtualStorage

    device = torch.device("cuda:0")
    layer_types = ("kda", "csa_mla")
    declared, backed, max_rows = 12, 8, 24
    pages, max_pages = 8, 16
    storage = VirtualStorage(device)
    try:
        pool = Ling33Pool.allocate(
            layer_types,
            world_size=1,
            slots=declared,
            pages=pages,
            device=device,
            num_heads=4,
            head_dim=128,
            hidden_size=512,
            storage=storage,
            maximum_pages=max_pages,
            maximum_rows=max_rows,
            backed_slots=backed,
        )
        assert pool.backing.shape == (declared, pool.layout.row_bytes)
        assert pool.reserved_backing.shape == (max_rows, pool.layout.row_bytes)
        assert pool.reserved_backing.data_ptr() == pool.backing.data_ptr()

        # Verify every KDA, CSA tail, last_hidden, and consumed_tokens view spans max_rows.
        kda_state = pool.decoder.layers[0]
        mla_state = pool.decoder.layers[1]
        assert kda_state.convolution.shape[0] == max_rows
        assert kda_state.recurrent.shape[0] == max_rows
        assert mla_state.index.tail.shape[0] == max_rows
        assert mla_state.index.tail_positions.shape[0] == max_rows
        assert pool.last_hidden.shape[0] == max_rows
        assert pool.consumed_tokens.shape[0] == max_rows
        assert pool.reserved_region("last_hidden").shape == (max_rows, 512)

        # Prepare a KDA decode layer and confirm max_state_slots == max_rows (not declared/backed).
        w_kda = _make_kda_weights(4, 512, device, block_fp8=False)
        session = _new_session(device, "ling33-state-growth")
        workspace = ScratchArena(device)
        session.register_scratch(workspace)
        kda_meta = KDAMetadata.allocate(1, device)
        x_dec = torch.randn(1, 512, dtype=torch.bfloat16, device=device) * 0.2
        kda_op = PreparedLingKDA(
            w_kda,
            x_dec,
            kda_state,
            kda_meta,
            mode="decode",
            session=session,
            name="growth_kda",
            workspace=workspace,
        )
        _finalize_session(session, workspace)
        assert kda_op.state.convolution.shape[0] == max_rows
        assert kda_op.state.recurrent.shape[0] == max_rows

        # Snapshot/transfer + dynamically grow STATE_ROWS past initial backed_slots without recapture.
        requests = DeviceRequestState.allocate(device, vocab_size=128, capacity=2)
        commands = StateCommands.allocate(device, capacity=2)
        states = (
            torch.tensor([[1], [2]], dtype=torch.int64, device=device)
            .expand(-1, 8)
            .contiguous()
        )
        tables = torch.zeros((2, 2), dtype=torch.int32, device=device)
        transfer = PreparedStateTransfer(
            pool,
            commands,
            tables,
            pages=pool.partial_pages(),
            page_tokens=256,
            state_rows=states,
            requests=requests,
        )
        transfer.prepare()

        pool.clear_for_preparation()
        grown_row = max_rows - 1  # strictly >= declared and >= backed
        storage.grow("STATE_ROWS", max_rows)
        pool.memory_capacity[0] = max_rows
        pool.reserved_backing[grown_row].zero_()

        # Execute KDA decode directly on the dynamically grown state row.
        kda_meta.query_start_loc.copy_(
            torch.tensor([0, 1], dtype=torch.int32, device=device)
        )
        kda_meta.convolution_slots.fill_(grown_row)
        kda_meta.fresh.fill_(True)
        kda_meta.state_indices.fill_(grown_row)
        kda_meta.accepted_tokens.fill_(1)
        kda_meta.num_seqs.fill_(1)
        kda_meta.num_tokens.fill_(1)
        out = kda_op(x_dec, kda_meta)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()
        assert kda_state.recurrent[grown_row].abs().sum().item() > 0.0
    finally:
        storage.close()


@torch.no_grad()
def test_decode_csa_mla_with_inactive_leading_row_left_packed_requests():
    """Verify Blocker #1: decode with active=[False, True, True] (requests=[1, 2, 2]) uses each token's own pages."""
    torch.manual_seed(4242)
    device = torch.device("cuda:0")
    heads, hidden = 8, 4096
    pool_topk = 512
    # Two distinct sequences with >2048 tokens so sparse FP8 indexer selection is active on both.
    len_a, len_b = 2056, 2060
    pages_per_seq = 9  # 9 * 256 = 2304 tokens per sequence
    total_pages = 2 * pages_per_seq

    w = _make_mla_weights(heads, hidden, device, block_fp8=False)
    x_a = torch.randn(len_a + 1, hidden, dtype=torch.bfloat16, device=device) * 0.25
    x_b = torch.randn(len_b + 1, hidden, dtype=torch.bfloat16, device=device) * 0.25
    rotary = BailingRotary(64, 20_000_000.0, device)

    state = MLAState.allocate(pages=total_pages, slots=4, device=device)
    shards = ContextShards(0, 1)
    session = _new_session(device, "ling33-left-packed-decode")
    workspace = ScratchArena(device)
    session.register_scratch(workspace)

    pre_meta_a = StepMetadata.allocate(len_a, 1, pages_per_seq, device)
    pre_meta_b = StepMetadata.allocate(len_b, 1, pages_per_seq, device)
    dec_single_meta = StepMetadata.allocate(
        1, 1, pages_per_seq, device, token_table=True
    )
    dec_batch_meta = StepMetadata.allocate(
        3, 3, pages_per_seq, device, token_table=True
    )

    pre_a = PreparedLingMLA(
        w,
        x_a[:len_a],
        state,
        pre_meta_a,
        rotary,
        mode="prefill",
        shards=shards,
        pool_topk=pool_topk,
        session=session,
        name="lp_pre_a",
        workspace=workspace,
    )
    pre_b = PreparedLingMLA(
        w,
        x_b[:len_b],
        state,
        pre_meta_b,
        rotary,
        mode="prefill",
        shards=shards,
        pool_topk=pool_topk,
        session=session,
        name="lp_pre_b",
        workspace=workspace,
    )
    dec_single = PreparedLingMLA(
        w,
        x_a[:1],
        state,
        dec_single_meta,
        rotary,
        mode="decode",
        shards=shards,
        pool_topk=pool_topk,
        session=session,
        name="lp_dec_1",
        workspace=workspace,
    )
    dec_batch = PreparedLingMLA(
        w,
        torch.zeros((3, hidden), dtype=torch.bfloat16, device=device),
        state,
        dec_batch_meta,
        rotary,
        mode="decode",
        shards=shards,
        pool_topk=pool_topk,
        session=session,
        name="lp_dec_3",
        workspace=workspace,
    )
    _finalize_session(session, workspace)

    # Prefill seq A into pages [0..8], state slot 1; seq B into pages [9..17], state slot 2.
    pages_a = torch.arange(0, pages_per_seq, dtype=torch.int32, device=device)
    pages_b = torch.arange(
        pages_per_seq, 2 * pages_per_seq, dtype=torch.int32, device=device
    )
    pre_meta_a.positions.copy_(torch.arange(len_a, dtype=torch.int64, device=device))
    pre_meta_a.requests.zero_()
    pre_meta_a.state_slots.fill_(1)
    pre_meta_a.query_start_loc.copy_(
        torch.tensor([0, len_a], dtype=torch.int32, device=device)
    )
    pre_meta_a.block_table[0].copy_(pages_a)
    pre_meta_a.live_tokens.fill_(len_a)
    pre_meta_a.live_sequences.fill_(1)
    pre_a(x_a[:len_a], pre_meta_a)

    pre_meta_b.positions.copy_(torch.arange(len_b, dtype=torch.int64, device=device))
    pre_meta_b.requests.zero_()
    pre_meta_b.state_slots.fill_(2)
    pre_meta_b.query_start_loc.copy_(
        torch.tensor([0, len_b], dtype=torch.int32, device=device)
    )
    pre_meta_b.block_table[0].copy_(pages_b)
    pre_meta_b.live_tokens.fill_(len_b)
    pre_meta_b.live_sequences.fill_(1)
    pre_b(x_b[:len_b], pre_meta_b)

    # Snapshot state so single-row reference and 3-row left-packed batch run from identical caches.
    snap_kv = state.cache.clone()
    snap_idx = state.index.cache.clone()
    snap_tail = state.index.tail.clone()
    snap_tpos = state.index.tail_positions.clone()

    # Single-row reference decode for seq A and seq B.
    dec_single_meta.requests.zero_()
    dec_single_meta.query_start_loc.copy_(
        torch.tensor([0, 1], dtype=torch.int32, device=device)
    )
    dec_single_meta.live_tokens.fill_(1)
    dec_single_meta.live_sequences.fill_(1)

    dec_single_meta.positions.fill_(len_a)
    dec_single_meta.state_slots.fill_(1)
    dec_single_meta.block_table[0].copy_(pages_a)
    dec_single_meta.token_block_table[0].copy_(pages_a)
    ref_a = dec_single(x_a[len_a : len_a + 1], dec_single_meta).clone()

    dec_single_meta.positions.fill_(len_b)
    dec_single_meta.state_slots.fill_(2)
    dec_single_meta.block_table[0].copy_(pages_b)
    dec_single_meta.token_block_table[0].copy_(pages_b)
    ref_b = dec_single(x_b[len_b : len_b + 1], dec_single_meta).clone()

    # Restore exact pre-decode cache state and run 3-row decode with active=[False, True, True]:
    # submission row 0 is inactive (-1 pages, state_slot 0); row 1 = seq A; row 2 = seq B;
    # live tokens are left-packed at token 0 (request 1) and token 1 (request 2), token 2 padded (-1).
    for use_token_table in (True, False):
        state.cache.copy_(snap_kv)
        state.index.cache.copy_(snap_idx)
        state.index.tail.copy_(snap_tail)
        state.index.tail_positions.copy_(snap_tpos)

        meta = (
            dec_batch_meta
            if use_token_table
            else StepMetadata(
                positions=dec_batch_meta.positions,
                requests=dec_batch_meta.requests,
                state_slots=dec_batch_meta.state_slots,
                query_start_loc=dec_batch_meta.query_start_loc,
                block_table=dec_batch_meta.block_table,
                live_tokens=dec_batch_meta.live_tokens,
                live_sequences=dec_batch_meta.live_sequences,
                token_block_table=None,
            )
        )
        meta.positions.copy_(
            torch.tensor([len_a, len_b, -1], dtype=torch.int64, device=device)
        )
        meta.requests.copy_(torch.tensor([1, 2, 2], dtype=torch.int32, device=device))
        meta.state_slots.copy_(
            torch.tensor([0, 1, 2], dtype=torch.int64, device=device)
        )
        meta.query_start_loc.copy_(
            torch.tensor([0, 0, 1, 2], dtype=torch.int32, device=device)
        )
        meta.block_table[0].fill_(-1)
        meta.block_table[1].copy_(pages_a)
        meta.block_table[2].copy_(pages_b)
        if meta.token_block_table is not None:
            meta.token_block_table.copy_(meta.block_table[meta.requests.long()])
        meta.live_tokens.fill_(2)
        meta.live_sequences.fill_(2)

        x_batch = torch.cat(
            (
                x_a[len_a : len_a + 1],
                x_b[len_b : len_b + 1],
                torch.zeros_like(x_a[:1]),
            ),
            dim=0,
        )
        out_batch = dec_batch(x_batch, meta)
        torch.cuda.synchronize()
        cos_a = _cosine(out_batch[0], ref_a[0])
        cos_b = _cosine(out_batch[1], ref_b[0])
        assert cos_a > 0.9999, (
            f"use_token_table={use_token_table}: seq A cos={cos_a:.6f}"
        )
        assert cos_b > 0.9999, (
            f"use_token_table={use_token_table}: seq B cos={cos_b:.6f}"
        )


@pytest.mark.parametrize(
    "pattern",
    (
        "balanced",
        "skewed_empty_experts",
        "unrouted_tail",
        "mixed_unrouted_per_token",
        "all_unrouted",
        "multi_tile_boundary",
    ),
)
@pytest.mark.parametrize(
    "poison_byte", (0x7F, 0xFF, 0x7E), ids=("pos_nan", "neg_nan", "max_finite")
)
def test_ling33_sm12x_block_fp8_moe_poisoned_q1_and_graph_reuse(
    pattern: str, poison_byte: int
):
    """Skipping q1.zero_() stays finite and matches zeroed q1 across NaN/finite tails and graph replay."""
    from hyperflare_recipes.recipes.ling33.moe import (
        _sm12x_block_fp8_moe_op,
        _sm12x_moe_scratch_shapes,
        _supports_predicated_fc2_scatter,
    )

    device = torch.device("cuda", 0)
    if torch.cuda.get_device_capability(device)[0] < 12:
        pytest.skip("requires SM120+ device")
    if not _supports_predicated_fc2_scatter():
        pytest.skip(
            "requires FlashInfer SM12x predicated FC2 scatter "
            "(local-inference-lab/flashinfer#825)"
        )

    gen = torch.Generator(device=device).manual_seed(2026)
    if pattern == "multi_tile_boundary":
        # Exercise expert populations of 127 (M_tile - 1), 128 (M_tile), and 129 (M_tile + 1).
        tokens, hidden, inter, num_experts, top_k = 130, 256, 256, 8, 4
    else:
        tokens, hidden, inter, num_experts, top_k = 33, 256, 256, 16, 4
    x = (
        torch.randn(
            (tokens, hidden), generator=gen, device=device, dtype=torch.bfloat16
        )
        * 0.5
    ).contiguous()

    w1_q = torch.empty(
        (num_experts, 2 * inter, hidden), device=device, dtype=torch.float8_e4m3fn
    )
    w1_s = torch.empty(
        (num_experts, hidden // 128, (2 * inter) // 128),
        device=device,
        dtype=torch.float32,
    )
    w2_q = torch.empty(
        (num_experts, hidden, inter), device=device, dtype=torch.float8_e4m3fn
    )
    w2_s = torch.empty(
        (num_experts, inter // 128, hidden // 128), device=device, dtype=torch.float32
    )
    for e in range(num_experts):
        q1_e, s1_e = _quantize_block_fp8_128(
            torch.randn(
                (2 * inter, hidden), generator=gen, device=device, dtype=torch.bfloat16
            )
            * 0.05
        )
        q2_e, s2_e = _quantize_block_fp8_128(
            torch.randn(
                (hidden, inter), generator=gen, device=device, dtype=torch.bfloat16
            )
            * 0.05
        )
        w1_q[e], w1_s[e] = q1_e, s1_e.transpose(0, 1)
        w2_q[e], w2_s[e] = q2_e, s2_e.transpose(0, 1)

    route_idx = (
        torch.arange(tokens * top_k, device=device, dtype=torch.int32) % num_experts
    ).view(tokens, top_k)
    if pattern == "skewed_empty_experts":
        route_idx = (
            torch.tensor([0, 3, 7, 15], device=device, dtype=torch.int32)
            .expand(tokens, -1)
            .contiguous()
        )
    elif pattern == "unrouted_tail":
        route_idx = route_idx.clone()
        route_idx[tokens // 2 :] = -1
    elif pattern == "mixed_unrouted_per_token":
        route_idx = route_idx.clone()
        route_idx[:, 1::2] = -1
    elif pattern == "all_unrouted":
        route_idx = torch.full((tokens, top_k), -1, device=device, dtype=torch.int32)
    elif pattern == "multi_tile_boundary":
        # Expert 0 gets 127 rows, expert 1 gets 128 rows, expert 2 gets 129 rows;
        # remaining assignments are unrouted (-1) to leave a poisoned q1 tail.
        route_idx = torch.full((tokens, top_k), -1, device=device, dtype=torch.int32)
        route_idx[:127, 0] = 0
        route_idx[:128, 1] = 1
        route_idx[:129, 2] = 2
    route_w = torch.rand(
        (tokens, top_k), generator=gen, device=device, dtype=torch.float32
    )

    sh13, sh2, q1_sh, sf1_sh = _sm12x_moe_scratch_shapes(
        tokens, top_k, hidden, inter, num_experts
    )

    def _run_fresh_zeroed(r_idx: torch.Tensor) -> torch.Tensor:
        ws13_ref = torch.empty(sh13, device=device, dtype=torch.bfloat16)
        ws2_ref = torch.empty(sh2, device=device, dtype=torch.bfloat16)
        sf1_ref = torch.empty(sf1_sh, device=device, dtype=torch.float32)
        q1_ref = torch.zeros(q1_sh, device=device, dtype=torch.float8_e4m3fn)
        out_ref = torch.empty((tokens, hidden), device=device, dtype=torch.bfloat16)
        _sm12x_block_fp8_moe_op(
            x,
            r_idx,
            route_w,
            w1_q,
            w1_s,
            w2_q,
            w2_s,
            ws13_ref,
            ws2_ref,
            q1_ref,
            sf1_ref,
            out_ref,
            0.0,
        )
        return out_ref

    # Independent fresh workspaces for clean reference vs poisoned invocation.
    out_c = _run_fresh_zeroed(route_idx)

    ws13_p = torch.empty(sh13, device=device, dtype=torch.bfloat16)
    ws2_p = torch.empty(sh2, device=device, dtype=torch.bfloat16)
    sf1_p = torch.empty(sf1_sh, device=device, dtype=torch.float32)
    q1_p = torch.full(q1_sh, poison_byte, device=device, dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    out_p = torch.empty((tokens, hidden), device=device, dtype=torch.bfloat16)
    _sm12x_block_fp8_moe_op(
        x,
        route_idx,
        route_w,
        w1_q,
        w1_s,
        w2_q,
        w2_s,
        ws13_p,
        ws2_p,
        q1_p,
        sf1_p,
        out_p,
        0.0,
    )
    torch.cuda.synchronize()

    assert torch.isfinite(out_p).all()
    if pattern == "all_unrouted":
        assert bool((out_p == 0).all().item())
        assert bool((out_c == 0).all().item())
    else:
        assert out_p.abs().sum().item() > 0
        assert torch.allclose(out_p.float(), out_c.float(), atol=2e-2, rtol=2e-2)
        if pattern == "unrouted_tail":
            assert bool((out_p[tokens // 2 :] == 0).all().item())
        elif pattern == "multi_tile_boundary":
            assert bool((out_p[129:] == 0).all().item())

    # Same-address workspace reuse under CUDAGraph replay across changing routes:
    # balanced -> unrouted_tail (stale finite q1 tail) -> all_unrouted -> poisoned unrouted_tail -> balanced.
    if poison_byte == 0x7F and pattern == "balanced":
        route_buf = route_idx.clone()
        out_g = torch.empty((tokens, hidden), device=device, dtype=torch.bfloat16)
        _sm12x_block_fp8_moe_op(
            x,
            route_buf,
            route_w,
            w1_q,
            w1_s,
            w2_q,
            w2_s,
            ws13_p,
            ws2_p,
            q1_p,
            sf1_p,
            out_g,
            0.0,
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _sm12x_block_fp8_moe_op(
                x,
                route_buf,
                route_w,
                w1_q,
                w1_s,
                w2_q,
                w2_s,
                ws13_p,
                ws2_p,
                q1_p,
                sf1_p,
                out_g,
                0.0,
            )

        route_tail = route_idx.clone()
        route_tail[tokens // 2 :] = -1
        route_none = torch.full((tokens, top_k), -1, device=device, dtype=torch.int32)
        for route_name, next_route, repoison in (
            ("balanced", route_idx, None),
            ("unrouted_tail", route_tail, None),
            ("all_unrouted", route_none, None),
            ("unrouted_tail", route_tail, 0x7F),
            ("balanced", route_idx, 0x7E),
        ):
            route_buf.copy_(next_route)
            if repoison is not None:
                q1_p.view(torch.uint8).fill_(repoison)
            out_g.fill_(float("nan"))
            graph.replay()
            ref_step = _run_fresh_zeroed(next_route)
            torch.cuda.synchronize()
            assert torch.isfinite(out_g).all()
            assert torch.allclose(out_g.float(), ref_step.float(), atol=2e-2, rtol=2e-2)
            if route_name == "unrouted_tail":
                assert bool((out_g[tokens // 2 :] == 0).all().item())
            elif route_name == "all_unrouted":
                assert bool((out_g == 0).all().item())
