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
from hyperflare_recipes.recipes.ling33.config import (
    DSparkConfig,
    Ling33Config,
    VisionConfig,
)
from hyperflare_recipes.recipes.ling33.dcp import (
    ContextShards,
    combine_dcp_attention,
    merge_dcp_candidates,
    pack_candidates,
)
from hyperflare_recipes.recipes.ling33.decoder import PreparedLingDecoder
from hyperflare_recipes.recipes.ling33.dspark import (
    DSparkAttentionWeights,
    DSparkLayerWeights,
    DSparkWeights,
    PreparedDSparkModel,
)
from hyperflare_recipes.recipes.ling33.state import DSparkState
from hyperflare_recipes.recipes.ling33.indexer import CSAIndexerWeights
from hyperflare_recipes.recipes.ling33.kda import (
    KDALayerWeights,
    KDAMetadata,
    PreparedLingKDA,
)
from hyperflare_recipes.recipes.ling33.mla import MLALayerWeights, PreparedLingMLA
from hyperflare_recipes.recipes.ling33.moe import (
    BF16ExpertsWeights,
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
from hyperflare_recipes.recipes.ling33.vision import (
    PreparedLingVision,
    VisionBlockWeights,
    VisionWeights,
    apply_vision_rope,
    build_vision_metadata,
)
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
    fg_w = (
        _dequantize_block_fp8_128(w.fg_proj.values, w.fg_proj.scales)
        if isinstance(w.fg_proj, BlockFP8Weight)
        else w.fg_proj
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

    fg = F.linear(x, fg_w)
    raw_g, g_out = (t.view(seq_len, heads, 128) for t in fg.split(width, dim=-1))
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


def _make_kda_weights(
    heads: int, hidden: int, device: torch.device, *, block_fp8: bool = False
) -> KDALayerWeights:
    width = heads * 128
    qkv = torch.randn(3 * width, hidden, dtype=torch.bfloat16, device=device) * 0.02
    fg = torch.randn(2 * width, hidden, dtype=torch.bfloat16, device=device) * 0.02
    b_proj = torch.randn(heads, hidden, dtype=torch.bfloat16, device=device) * 0.05
    o_proj = torch.randn(hidden, width, dtype=torch.bfloat16, device=device) * 0.02
    if block_fp8:
        qkv = BlockFP8Weight(*_quantize_block_fp8_128(qkv))
        fg = BlockFP8Weight(*_quantize_block_fp8_128(fg))
        o_proj = BlockFP8Weight(*_quantize_block_fp8_128(o_proj))
    return KDALayerWeights(
        qkv_proj=qkv,
        fg_proj=fg,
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
    rotary = BailingRotary(64, 20_000_000.0, device, mrope_section=(8, 12, 12))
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
    rotary = BailingRotary(64, 20_000_000.0, device, mrope_section=(8, 12, 12))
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
            lp, ls = dec_mlas[r].indexer.selector(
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
        torch.randn(num_experts, hidden, dtype=torch.bfloat16, device=device) * 0.1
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


def test_vision_encoder_and_linear_proj_parity_against_hf_reference():
    torch.manual_seed(505)
    device = torch.device("cuda:0")
    vcfg = VisionConfig(
        depth=2,
        hidden_size=256,
        intermediate_size=512,
        num_heads=4,
        in_channels=3,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=64,  # 8x8
        out_hidden_size=1024,
        disable_merger_proj=True,
        image_token_id=157157,
        video_token_id=156909,
        vision_start_token_id=157158,
        vision_end_token_id=157159,
    )
    h, inter, out_h = vcfg.hidden_size, vcfg.intermediate_size, 512
    blocks = tuple(
        VisionBlockWeights(
            norm1_weight=torch.ones(h, dtype=torch.bfloat16, device=device),
            norm1_bias=torch.zeros(h, dtype=torch.bfloat16, device=device),
            norm2_weight=torch.ones(h, dtype=torch.bfloat16, device=device),
            norm2_bias=torch.zeros(h, dtype=torch.bfloat16, device=device),
            qkv_weight=torch.randn(3 * h, h, dtype=torch.bfloat16, device=device)
            * 0.04,
            qkv_bias=torch.randn(3 * h, dtype=torch.bfloat16, device=device) * 0.01,
            proj_weight=torch.randn(h, h, dtype=torch.bfloat16, device=device) * 0.04,
            proj_bias=torch.randn(h, dtype=torch.bfloat16, device=device) * 0.01,
            fc1_weight=torch.randn(inter, h, dtype=torch.bfloat16, device=device)
            * 0.04,
            fc1_bias=torch.randn(inter, dtype=torch.bfloat16, device=device) * 0.01,
            fc2_weight=torch.randn(h, inter, dtype=torch.bfloat16, device=device)
            * 0.04,
            fc2_bias=torch.randn(h, dtype=torch.bfloat16, device=device) * 0.01,
        )
        for _ in range(vcfg.depth)
    )
    vw = VisionWeights(
        patch_weight=torch.randn(
            h, 3 * 2 * 16 * 16, dtype=torch.bfloat16, device=device
        )
        * 0.02,
        patch_bias=torch.randn(h, dtype=torch.bfloat16, device=device) * 0.01,
        pos_embed=torch.randn(64, h, dtype=torch.bfloat16, device=device) * 0.02,
        blocks=blocks,
        merger_norm_weight=torch.ones(h, dtype=torch.bfloat16, device=device),
        merger_norm_bias=torch.zeros(h, dtype=torch.bfloat16, device=device),
        linear_proj_0_weight=torch.randn(
            out_h, 4 * h, dtype=torch.bfloat16, device=device
        )
        * 0.03,
        linear_proj_0_bias=torch.randn(out_h, dtype=torch.bfloat16, device=device)
        * 0.01,
        linear_proj_2_weight=torch.randn(
            out_h, out_h, dtype=torch.bfloat16, device=device
        )
        * 0.03,
        linear_proj_2_bias=torch.randn(out_h, dtype=torch.bfloat16, device=device)
        * 0.01,
    )
    grid = torch.tensor(
        [[1, 4, 4], [1, 4, 6]], dtype=torch.long, device=device
    )  # 16 + 24 = 40 patches
    vm = build_vision_metadata(
        grid, num_grid_per_side=8, spatial_merge_size=2, device=device
    )
    pixels = torch.randn(40, 3 * 2 * 16 * 16, dtype=torch.bfloat16, device=device)

    session = _new_session(device, "ling33-test-5")
    workspace = ScratchArena(device)
    session.register_scratch(workspace)
    vision = PreparedLingVision(
        vcfg,
        vw,
        patches=40,
        images=2,
        device=device,
        session=session,
        workspace=workspace,
    )
    _finalize_session(session, workspace)
    got = vision(pixels, vm)

    # Exact reference with eager SDPA per image segment.
    x = F.linear(pixels, vw.patch_weight, vw.patch_bias)
    x = x + (
        F.embedding(vm.interpolation_indices, vw.pos_embed)
        * vm.interpolation_weights.unsqueeze(-1).to(x.dtype)
    ).sum(dim=1)
    cos, sin = vision._rot_pos_emb(vm.position_ids)
    lengths = (vm.cu_seqlens[1:] - vm.cu_seqlens[:-1]).tolist()
    for blk in vw.blocks:
        n1 = F.layer_norm(x, (h,), blk.norm1_weight, blk.norm1_bias, 1e-6)
        q, k, v = F.linear(n1, blk.qkv_weight, blk.qkv_bias).split(h, dim=-1)
        q, k = apply_vision_rope(q.view(40, 4, 64), k.view(40, 4, 64), cos, sin)
        v = v.view(40, 4, 64)
        outs = []
        for qs, ks, vs in zip(
            q.split(lengths), k.split(lengths), v.split(lengths), strict=True
        ):
            o = F.scaled_dot_product_attention(
                qs.transpose(0, 1).unsqueeze(0),
                ks.transpose(0, 1).unsqueeze(0),
                vs.transpose(0, 1).unsqueeze(0),
                is_causal=False,
            )
            outs.append(o.squeeze(0).transpose(0, 1))
        x = x + F.linear(
            torch.cat(outs, 0).reshape(40, h), blk.proj_weight, blk.proj_bias
        )
        n2 = F.layer_norm(x, (h,), blk.norm2_weight, blk.norm2_bias, 1e-6)
        x = x + F.linear(
            F.gelu(F.linear(n2, blk.fc1_weight, blk.fc1_bias), approximate="tanh"),
            blk.fc2_weight,
            blk.fc2_bias,
        )
    merged = F.layer_norm(
        x, (h,), vw.merger_norm_weight, vw.merger_norm_bias, 1e-6
    ).reshape(-1, 4 * h)
    ref = F.linear(
        F.gelu(F.linear(merged, vw.linear_proj_0_weight, vw.linear_proj_0_bias)),
        vw.linear_proj_2_weight,
        vw.linear_proj_2_bias,
    )

    cos_sim = _cosine(got, ref)
    assert got.shape == (10, out_h)
    assert cos_sim > 0.9999, f"Vision tower parity cosine={cos_sim:.6f}"


def test_dspark_three_layer_swa_mla_markov_and_confidence_head():
    """Verify PreparedDSparkModel (3L SWA-MLA + MoE + shared expert + Markov + confidence head) & CUDA graph."""
    torch.manual_seed(606)
    device = torch.device("cuda:0")
    hidden, heads, n_exp, inter, vocab = 512, 8, 16, 128, 512
    q_rank, kv_rank, m_rank = 128, 128, 64
    dcfg = DSparkConfig(
        num_hidden_layers=3,
        num_attention_heads=heads,
        num_target_layers=3,
        target_layer_ids=(55, 63, 71),
        block_size=5,
        mask_token_id=500,
        markov_rank=m_rank,
        markov_head_type="low_rank",
        confidence_head_with_markov=True,
        confidence_head_pre_norm=True,
        swa_window_size=64,
        num_experts=n_exp,
        num_experts_per_tok=4,
        q_lora_rank=q_rank,
        kv_lora_rank=kv_rank,
        qk_nope_head_dim=32,
        qk_rope_head_dim=32,
        v_head_dim=32,
        hidden_size=hidden,
        moe_intermediate_size=inter,
        moe_shared_expert_intermediate_size=inter,
        num_shared_experts=1,
        routed_scaling_factor=2.5,
        rms_norm_eps=1e-6,
        rope_theta=20_000_000.0,
        vocab_size=vocab,
        n_group=4,
        topk_group=2,
    )
    layers = []
    for _ in range(3):
        attn = DSparkAttentionWeights(
            q_a_proj=torch.randn(q_rank, hidden, dtype=torch.bfloat16, device=device)
            * 0.04,
            q_a_layernorm=torch.ones(q_rank, dtype=torch.bfloat16, device=device),
            q_b_proj=torch.randn(
                heads * 64, q_rank, dtype=torch.bfloat16, device=device
            )
            * 0.04,
            kv_a_proj=torch.randn(
                kv_rank + 32, hidden, dtype=torch.bfloat16, device=device
            )
            * 0.04,
            kv_a_layernorm=torch.ones(kv_rank, dtype=torch.bfloat16, device=device),
            w_kc=torch.randn(heads, 32, kv_rank, dtype=torch.bfloat16, device=device)
            * 0.04,
            w_vc=torch.randn(heads, kv_rank, 32, dtype=torch.bfloat16, device=device)
            * 0.04,
            g_proj=torch.randn(heads, hidden, dtype=torch.bfloat16, device=device)
            * 0.05,
            dense=torch.randn(hidden, heads * 32, dtype=torch.bfloat16, device=device)
            * 0.04,
        )
        moe = MoELayerWeights(
            router_weight=torch.randn(
                n_exp, hidden, dtype=torch.bfloat16, device=device
            )
            * 0.05,
            expert_bias=torch.zeros(n_exp, dtype=torch.float32, device=device),
            experts=BF16ExpertsWeights(
                w1_weight=torch.randn(
                    n_exp, 2 * inter, hidden, dtype=torch.bfloat16, device=device
                )
                * 0.04,
                w2_weight=torch.randn(
                    n_exp, hidden, inter, dtype=torch.bfloat16, device=device
                )
                * 0.04,
                total_experts=n_exp,
            ),
            shared_expert=DenseMLPWeights(
                gate_up_proj=torch.randn(
                    2 * inter, hidden, dtype=torch.bfloat16, device=device
                )
                * 0.04,
                down_proj=torch.randn(
                    hidden, inter, dtype=torch.bfloat16, device=device
                )
                * 0.04,
            ),
        )
        layers.append(
            DSparkLayerWeights(
                input_layernorm=torch.ones(hidden, dtype=torch.bfloat16, device=device),
                post_attention_layernorm=torch.ones(
                    hidden, dtype=torch.bfloat16, device=device
                ),
                attention=attn,
                mlp=moe,
            )
        )
    dw = DSparkWeights(
        config=dcfg,
        target_proj=torch.randn(hidden, 3 * hidden, dtype=torch.bfloat16, device=device)
        * 0.04,
        target_norm=torch.ones(hidden, dtype=torch.bfloat16, device=device),
        final_layernorm=torch.ones(hidden, dtype=torch.bfloat16, device=device),
        markov_w1=torch.randn(vocab, m_rank, dtype=torch.bfloat16, device=device)
        * 0.05,
        markov_w2=torch.randn(vocab, m_rank, dtype=torch.bfloat16, device=device)
        * 0.05,
        confidence_proj_weight=torch.randn(
            1, hidden + m_rank, dtype=torch.bfloat16, device=device
        )
        * 0.05,
        confidence_proj_bias=torch.zeros(1, dtype=torch.bfloat16, device=device),
        layers=tuple(layers),
    )
    emb = torch.randn(vocab, hidden, dtype=torch.bfloat16, device=device) * 0.05
    head = torch.randn(vocab, hidden, dtype=torch.bfloat16, device=device) * 0.05
    rotary = BailingRotary(32, 20_000_000.0, device, mrope_section=(4, 6, 6))

    sess = _new_session(device, "ling33-dspark-test")
    ws = ScratchArena(device)
    sess.register_scratch(ws)
    dspark = PreparedDSparkModel(
        dw, emb, head, rotary, block_size=5, session=sess, name="dspark", workspace=ws
    )
    _finalize_session(sess, ws)

    tapped = tuple(
        torch.randn(1, hidden, dtype=torch.bfloat16, device=device) for _ in range(3)
    )
    fused = dspark.fuse_target_hidden(tapped)
    ref_fused = F.rms_norm(
        F.linear(torch.cat(tapped, dim=-1), dw.target_proj),
        (hidden,),
        dw.target_norm,
        1e-6,
    )
    assert _cosine(fused, ref_fused) > 0.99999

    dstate = DSparkState(
        swa_latent=torch.zeros(
            (2, 3, 64, kv_rank + 32), dtype=torch.bfloat16, device=device
        ),
        target_hidden=torch.zeros((2, 3, hidden), dtype=torch.bfloat16, device=device),
    )
    toks = torch.tensor([10, 500, 500, 500, 500], dtype=torch.long, device=device)
    pos = torch.arange(5, dtype=torch.int64, device=device)
    logits, conf, h_out, kv_out = dspark.draft_step(
        toks, pos, fused, dstate, slot=1, ring_len=0
    )
    assert logits.shape == (5, vocab)
    assert conf.shape == (5,) and torch.all((conf >= 0.0) & (conf <= 1.0))
    assert h_out.shape == (5, hidden) and len(kv_out) == 3
    assert torch.isfinite(logits).all() and torch.isfinite(conf).all()

    dspark.commit_accepted(dstate, 1, tuple(k[:3] for k in kv_out), start_pos=0)
    pos2 = torch.arange(3, 8, dtype=torch.int64, device=device)
    eager_l2, eager_c2, _, _ = dspark.draft_step(
        toks, pos2, fused, dstate, slot=1, ring_len=3
    )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cg_l2, cg_c2, _, _ = dspark.draft_step(
            toks, pos2, fused, dstate, slot=1, ring_len=3
        )
    g.replay()
    torch.cuda.synchronize()
    assert _cosine(cg_l2, eager_l2) > 0.99999 and torch.allclose(
        cg_c2, eager_c2, atol=1e-4
    )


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
            "mrope_section": [8, 12, 12],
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
            router_weight=torch.randn(16, hidden, dtype=torch.bfloat16, device=device)
            * 0.05,
            expert_bias=torch.zeros(16, dtype=torch.float32, device=device),
            experts=BF16ExpertsWeights(
                w1_weight=torch.randn(
                    16, 512, hidden, dtype=torch.bfloat16, device=device
                )
                * 0.03,
                w2_weight=torch.randn(
                    16, hidden, 256, dtype=torch.bfloat16, device=device
                )
                * 0.03,
            ),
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
        tap_layer_ids=(1,),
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
        tap_layer_ids=(1,),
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
    logits_pre, tapped_pre = pre_dec(pre_ids, pre_kda_m, pre_step_m)
    assert (
        logits_pre.shape == (pre_len, vocab)
        and len(tapped_pre) == 1
        and torch.isfinite(logits_pre).all()
    )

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
    eager_logits, _ = dec_dec(dec_ids, dec_kda_m, dec_step_m)
    eager_backing = pool.backing.clone()

    # Restore state, warm up, capture CUDA graph, poison scratch, and replay.
    pool.backing.copy_(saved_backing)
    for k, v in saved_pages.items():
        pool.pages[k].copy_(v)

    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        graph_logits, _ = dec_dec(dec_ids, dec_kda_m, dec_step_m)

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
        torch.randn(total_experts, hidden, dtype=torch.bfloat16, device=device) * 0.05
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
    rotary = BailingRotary(64, 20_000_000.0, device, mrope_section=(8, 12, 12))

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
        torch.randn(num_experts, hidden, dtype=torch.bfloat16, device=device) * 0.1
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


def test_prepare_rank_end_to_end_text_vision_and_dspark(tmp_path):
    """End-to-end single-GPU prepare_rank() + recipe.usage() on a tiny 2-layer indexed checkpoint (text + vision + DSpark)."""
    import json
    from dataclasses import replace
    from safetensors.torch import save_file

    from hyperflare_recipes.recipes.ling33.bootstrap import (
        PreparationConfig,
        prepare_rank,
    )
    from hyperflare_recipes.recipes.ling33.recipe import (
        RECIPE,
        PromptLogprobsParameters,
        usage,
    )

    torch.manual_seed(2026)
    hidden, vocab = 256, 256
    heads, head_dim = 8, 128
    inter_dense, inter_moe, inter_shared = 256, 256, 256
    num_experts = 8
    v_hidden, v_inter, v_heads, v_depth = 128, 256, 4, 1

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
            "mrope_section": [8, 12, 12],
            "eos_token_id": 1,
        },
        "vision_config": {
            "depth": v_depth,
            "hidden_size": v_hidden,
            "intermediate_size": v_inter,
            "num_heads": v_heads,
            "in_channels": 3,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": v_hidden * 4,
            "num_position_embeddings": 16,
            "disable_merger_proj": True,
        },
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
    # Layer 0: KDA + Dense MLP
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

    # Layer 1: CSA MLA + MoE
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
        torch.randn(num_experts, hidden, dtype=torch.bfloat16) * 0.02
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

    # Vision weights
    tensors["model.visual.patch_embed.proj.weight"] = (
        torch.randn(v_hidden, 3, 2, 16, 16, dtype=torch.bfloat16) * 0.02
    )
    tensors["model.visual.patch_embed.proj.bias"] = torch.zeros(
        v_hidden, dtype=torch.bfloat16
    )
    tensors["model.visual.pos_embed.weight"] = (
        torch.randn(16, v_hidden, dtype=torch.bfloat16) * 0.02
    )
    tensors["model.visual.blocks.0.norm1.weight"] = torch.ones(
        v_hidden, dtype=torch.bfloat16
    )
    tensors["model.visual.blocks.0.norm1.bias"] = torch.zeros(
        v_hidden, dtype=torch.bfloat16
    )
    tensors["model.visual.blocks.0.attn.qkv.weight"] = (
        torch.randn(3 * v_hidden, v_hidden, dtype=torch.bfloat16) * 0.02
    )
    tensors["model.visual.blocks.0.attn.qkv.bias"] = torch.zeros(
        3 * v_hidden, dtype=torch.bfloat16
    )
    tensors["model.visual.blocks.0.attn.proj.weight"] = (
        torch.randn(v_hidden, v_hidden, dtype=torch.bfloat16) * 0.02
    )
    tensors["model.visual.blocks.0.attn.proj.bias"] = torch.zeros(
        v_hidden, dtype=torch.bfloat16
    )
    tensors["model.visual.blocks.0.norm2.weight"] = torch.ones(
        v_hidden, dtype=torch.bfloat16
    )
    tensors["model.visual.blocks.0.norm2.bias"] = torch.zeros(
        v_hidden, dtype=torch.bfloat16
    )
    tensors["model.visual.blocks.0.mlp.linear_fc1.weight"] = (
        torch.randn(v_inter, v_hidden, dtype=torch.bfloat16) * 0.02
    )
    tensors["model.visual.blocks.0.mlp.linear_fc1.bias"] = torch.zeros(
        v_inter, dtype=torch.bfloat16
    )
    tensors["model.visual.blocks.0.mlp.linear_fc2.weight"] = (
        torch.randn(v_hidden, v_inter, dtype=torch.bfloat16) * 0.02
    )
    tensors["model.visual.blocks.0.mlp.linear_fc2.bias"] = torch.zeros(
        v_hidden, dtype=torch.bfloat16
    )
    tensors["model.visual.merger.norm.weight"] = torch.ones(
        v_hidden, dtype=torch.bfloat16
    )
    tensors["model.visual.merger.norm.bias"] = torch.zeros(
        v_hidden, dtype=torch.bfloat16
    )
    tensors["linear_proj.0.weight"] = (
        torch.randn(hidden, v_hidden * 4, dtype=torch.bfloat16) * 0.02
    )
    tensors["linear_proj.0.bias"] = torch.zeros(hidden, dtype=torch.bfloat16)
    tensors["linear_proj.2.weight"] = (
        torch.randn(hidden, hidden, dtype=torch.bfloat16) * 0.02
    )
    tensors["linear_proj.2.bias"] = torch.zeros(hidden, dtype=torch.bfloat16)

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

    # Tiny 1-layer DSpark indexed checkpoint
    dspark_dir = tmp_path / "dspark"
    dspark_dir.mkdir()
    d_cfg = {
        "hidden_size": hidden,
        "vocab_size": vocab,
        "moe_intermediate_size": 128,
        "moe_shared_expert_intermediate_size": 128,
        "num_shared_experts": 1,
        "n_group": 1,
        "topk_group": 1,
        "routed_scaling_factor": 1.0,
        "norm_topk_prob": True,
        "dspark_config": {
            "num_hidden_layers": 1,
            "num_target_layers": 2,
            "num_attention_heads": 4,
            "q_lora_rank": 128,
            "kv_lora_rank": 128,
            "qk_nope_head_dim": 64,
            "qk_rope_head_dim": 64,
            "v_head_dim": 64,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "target_layer_ids": [0, 1],
            "block_size": 5,
            "mask_token_id": 2,
            "markov_rank": 32,
            "confidence_head_with_markov": True,
            "confidence_head_pre_norm": True,
            "swa_window_size": 64,
        },
    }
    (dspark_dir / "config.json").write_text(json.dumps(d_cfg))
    d_tensors = {
        "dspark.target_proj.weight": torch.randn(
            hidden, hidden * 2, dtype=torch.bfloat16
        )
        * 0.02,
        "dspark.target_norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "dspark.final_layernorm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "dspark.markov_head.markov_w1.weight": torch.randn(
            vocab, 32, dtype=torch.bfloat16
        )
        * 0.02,
        "dspark.markov_head.markov_w2.weight": torch.randn(
            vocab, 32, dtype=torch.bfloat16
        )
        * 0.02,
        "dspark.confidence_head.proj.weight": torch.randn(
            1, hidden + 32, dtype=torch.bfloat16
        )
        * 0.02,
        "dspark.confidence_head.proj.bias": torch.zeros(1, dtype=torch.bfloat16),
        "dspark.layers.0.input_layernorm.weight": torch.ones(
            hidden, dtype=torch.bfloat16
        ),
        "dspark.layers.0.post_attention_layernorm.weight": torch.ones(
            hidden, dtype=torch.bfloat16
        ),
        "dspark.layers.0.attention.q_a_proj.weight": torch.randn(
            128, hidden, dtype=torch.bfloat16
        )
        * 0.02,
        "dspark.layers.0.attention.q_a_layernorm.weight": torch.ones(
            128, dtype=torch.bfloat16
        ),
        "dspark.layers.0.attention.q_b_proj.weight": torch.randn(
            4 * 128, 128, dtype=torch.bfloat16
        )
        * 0.02,
        "dspark.layers.0.attention.kv_a_proj_with_mqa.weight": torch.randn(
            192, hidden, dtype=torch.bfloat16
        )
        * 0.02,
        "dspark.layers.0.attention.kv_a_layernorm.weight": torch.ones(
            128, dtype=torch.bfloat16
        ),
        "dspark.layers.0.attention.kv_b_proj.weight": torch.randn(
            4 * 128, 128, dtype=torch.bfloat16
        )
        * 0.02,
        "dspark.layers.0.attention.g_proj.weight": torch.randn(
            4, hidden, dtype=torch.bfloat16
        )
        * 0.02,
        "dspark.layers.0.attention.dense.weight": torch.randn(
            hidden, 4 * 64, dtype=torch.bfloat16
        )
        * 0.02,
        "dspark.layers.0.mlp.gate.weight": torch.randn(4, hidden, dtype=torch.bfloat16)
        * 0.02,
        "dspark.layers.0.mlp.gate.expert_bias": torch.zeros(4, dtype=torch.float32),
        "dspark.layers.0.mlp.shared_experts.gate_proj.weight": torch.randn(
            128, hidden, dtype=torch.bfloat16
        )
        * 0.02,
        "dspark.layers.0.mlp.shared_experts.up_proj.weight": torch.randn(
            128, hidden, dtype=torch.bfloat16
        )
        * 0.02,
        "dspark.layers.0.mlp.shared_experts.down_proj.weight": torch.randn(
            hidden, 128, dtype=torch.bfloat16
        )
        * 0.02,
    }
    for e in range(4):
        d_tensors[f"dspark.layers.0.mlp.experts.{e}.gate_proj.weight"] = (
            torch.randn(128, hidden, dtype=torch.bfloat16) * 0.02
        )
        d_tensors[f"dspark.layers.0.mlp.experts.{e}.up_proj.weight"] = (
            torch.randn(128, hidden, dtype=torch.bfloat16) * 0.02
        )
        d_tensors[f"dspark.layers.0.mlp.experts.{e}.down_proj.weight"] = (
            torch.randn(hidden, 128, dtype=torch.bfloat16) * 0.02
        )
    d_shard = "draft_model-00001-of-00001.safetensors"
    save_file(d_tensors, str(dspark_dir / d_shard))
    (dspark_dir / "draft_model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "total_size": sum(
                        t.numel() * t.element_size() for t in d_tensors.values()
                    )
                },
                "weight_map": {k: d_shard for k in d_tensors},
            }
        )
    )

    params = replace(
        RECIPE.parameters,
        max_concurrency=2,
        prefill_chunk=128,
        compiled_forwards=False,
        prompt_logprobs=PromptLogprobsParameters(enabled=True),
    )
    # 1. Fail-closed check when dspark_snapshot is supplied to prepare_rank().
    dspark_cfg = PreparationConfig(
        parameters=params,
        devices=(0,),
        context=1024,
        pages=8,
        minimum_pages=4,
        dspark_snapshot=str(dspark_dir),
        vision_patch_capacities=(16,),
    )
    with pytest.raises(NotImplementedError, match="DSpark speculative serving"):
        prepare_rank(tmp_path, dspark_cfg, rank=0, group=None)

    # 2. Full end-to-end text + vision + scored_prefill with pages=None so
    #    materialize_cache exercises VirtualStorage.grow("KV_PAGES", pages)
    #    from preparation_pages (4) -> minimum_pages (12).
    prep_cfg = PreparationConfig(
        parameters=params,
        devices=(0,),
        context=1024,
        pages=None,
        minimum_pages=12,
        vision_patch_capacities=(16,),
    )
    assert prep_cfg.preparation_pages < prep_cfg.page_capacity == 12
    prepared = prepare_rank(tmp_path, prep_cfg, rank=0, group=None)
    try:
        rank_usage = usage(prepared)
        assert len(rank_usage) == 1
        assert rank_usage[0].pages == 12
        assert rank_usage[0].free_bytes > 0
        kinds = {sig.kind for sig in prepared.signatures.values()}
        assert {
            "prefill",
            "scored_prefill",
            "decode",
            "vision",
            "resume",
            "init",
            "restore",
            "snapshot",
        } <= kinds
        assert "speculative" not in kinds
        assert "model_contract" in prepared.server_config
        assert prepared.rebuild_weights is not None

        # Verify null-sink row 0 + live state rows allocation (B5).
        state_rows = prepared.server_config["state_rows"]
        assert prepared.buffers["state_pool"].shape[0] == state_rows + 1

        # Verify multimodal 3D prefill_positions (B1) & vision interpolation buffers (B6).
        assert "prefill_positions" in prepared.buffers
        assert "prefill_positions" in prepared.signatures["prefill128"].inputs
        assert "prefill_positions" not in prepared.signatures["decode2"].inputs
        assert "vision_interpolation_indices" in prepared.buffers
        assert "vision_interpolation_weights" in prepared.buffers
        assert "vision_interpolation_indices" in prepared.signatures["vision16"].inputs
        assert "vision_interpolation_weights" in prepared.signatures["vision16"].inputs
    finally:
        prepared.close()


def test_vision_generation_non_square_bilinear_interpolation_parity():
    """Verify PreparedLingVisionGeneration uses uploaded bilinear interpolation on non-square grids (B6)."""
    from hyperflare_recipes.components.paged_batch import RotaryBatchInputs
    from hyperflare_recipes.recipes.ling33.config import VisionConfig
    from hyperflare_recipes.recipes.ling33.vision import (
        PreparedLingVision,
        PreparedLingVisionGeneration,
        VisionBlockWeights,
        VisionInputs,
        VisionWeights,
        build_vision_metadata,
    )
    from ignition.components.completion import VECTOR_TOKENS_FIELD, CompletionOutputs
    from ignition.components.sampling import DeviceRequestState
    from ignition.components.vision_state import PrefillVisionInputs, VisionState
    from b12x.preparation import PreparationSession

    torch.manual_seed(1337)
    device = torch.device("cuda")
    v_hidden, v_inter, v_heads, out_hidden = 128, 256, 4, 256
    # Non-square grid (1, 6, 8) = 48 patches against a 4x4 (16-entry) pos_embed table!
    grid_thw = torch.tensor([[1, 6, 8]], dtype=torch.int64, device=device)
    num_patches = 48
    capacity = 64

    vcfg = VisionConfig(
        depth=1,
        hidden_size=v_hidden,
        intermediate_size=v_inter,
        num_heads=v_heads,
        in_channels=3,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
        out_hidden_size=v_hidden * 4,
        disable_merger_proj=True,
        image_token_id=157157,
        video_token_id=156909,
        vision_start_token_id=157158,
        vision_end_token_id=157159,
    )
    vw = VisionWeights(
        patch_weight=torch.randn(v_hidden, 1536, device=device, dtype=torch.bfloat16)
        * 0.02,
        patch_bias=torch.zeros(v_hidden, device=device, dtype=torch.bfloat16),
        pos_embed=torch.randn(16, v_hidden, device=device, dtype=torch.bfloat16) * 0.5,
        blocks=(
            VisionBlockWeights(
                norm1_weight=torch.ones(v_hidden, device=device, dtype=torch.bfloat16),
                norm1_bias=torch.zeros(v_hidden, device=device, dtype=torch.bfloat16),
                qkv_weight=torch.randn(
                    3 * v_hidden, v_hidden, device=device, dtype=torch.bfloat16
                )
                * 0.02,
                qkv_bias=torch.zeros(3 * v_hidden, device=device, dtype=torch.bfloat16),
                proj_weight=torch.randn(
                    v_hidden, v_hidden, device=device, dtype=torch.bfloat16
                )
                * 0.02,
                proj_bias=torch.zeros(v_hidden, device=device, dtype=torch.bfloat16),
                norm2_weight=torch.ones(v_hidden, device=device, dtype=torch.bfloat16),
                norm2_bias=torch.zeros(v_hidden, device=device, dtype=torch.bfloat16),
                fc1_weight=torch.randn(
                    v_inter, v_hidden, device=device, dtype=torch.bfloat16
                )
                * 0.02,
                fc1_bias=torch.zeros(v_inter, device=device, dtype=torch.bfloat16),
                fc2_weight=torch.randn(
                    v_hidden, v_inter, device=device, dtype=torch.bfloat16
                )
                * 0.02,
                fc2_bias=torch.zeros(v_hidden, device=device, dtype=torch.bfloat16),
            ),
        ),
        merger_norm_weight=torch.ones(v_hidden, device=device, dtype=torch.bfloat16),
        merger_norm_bias=torch.zeros(v_hidden, device=device, dtype=torch.bfloat16),
        linear_proj_0_weight=torch.randn(
            out_hidden, v_hidden * 4, device=device, dtype=torch.bfloat16
        )
        * 0.02,
        linear_proj_0_bias=torch.zeros(out_hidden, device=device, dtype=torch.bfloat16),
        linear_proj_2_weight=torch.randn(
            out_hidden, out_hidden, device=device, dtype=torch.bfloat16
        )
        * 0.02,
        linear_proj_2_bias=torch.zeros(out_hidden, device=device, dtype=torch.bfloat16),
    )

    with PreparationSession(autotune=False) as session:
        encoder = PreparedLingVision(
            vcfg, vw, capacity, 1, device, session=session, name="vis_interp_test"
        )
        requests = DeviceRequestState.allocate(device, vocab_size=256, capacity=4)
        requests.generation[0] = 7
        requests.status[0] = 1
        batch_inputs = RotaryBatchInputs.allocate(
            64, 4, device, capacity=4, steering=False
        )
        prefill_vis = PrefillVisionInputs.allocate(64, device)
        vis_state = VisionState(
            batch_inputs,
            prefill_vis,
            requests,
            image_token=157157,
            video_token=156909,
            features=64,
            hidden=out_hidden,
            image_slots=2,
        )
        vis_state.feature_slot.fill_(0)
        vis_inputs = VisionInputs.allocate(device, max_patches=capacity, patch_dim=1536)
        completion = CompletionOutputs.allocate(
            (2, 4, VECTOR_TOKENS_FIELD + 1), device=device
        )
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.ones(1, dtype=torch.int64, device=device)
        gen = PreparedLingVisionGeneration(
            encoder, vis_inputs, vis_state, completion, frame, sequence
        )

    from hyperflare_recipes.recipes.ling33.vision import VisionMetadata

    meta_raw = build_vision_metadata(
        grid_thw, num_grid_per_side=4, spatial_merge_size=2, device=device
    )
    meta_ref = VisionMetadata.allocate(capacity, 1, device)
    meta_ref.interpolation_indices[:num_patches].copy_(meta_raw.interpolation_indices)
    meta_ref.interpolation_weights[:num_patches].copy_(meta_raw.interpolation_weights)
    meta_ref.position_ids[:num_patches].copy_(meta_raw.position_ids)
    meta_ref.cu_seqlens.copy_(meta_raw.cu_seqlens)

    pixels = torch.randn(num_patches, 1536, device=device, dtype=torch.float32) * 0.1
    padded_pixels = torch.zeros(capacity, 1536, device=device, dtype=torch.bfloat16)
    padded_pixels[:num_patches] = pixels.to(torch.bfloat16)

    # Reference direct encoder output with bilinear interpolation metadata
    ref_out = encoder(padded_pixels, meta_ref)[: num_patches // 4]

    # Populate VisionInputs exactly as Helios QWEN_IMAGE_PREPARATION uploads
    vis_inputs.vision_pixel_values[:num_patches].copy_(pixels)
    vis_inputs.vision_interpolation_indices[:capacity].copy_(
        meta_ref.interpolation_indices
    )
    vis_inputs.vision_interpolation_weights[:capacity].copy_(
        meta_ref.interpolation_weights
    )
    vis_inputs.vision_position_ids[:capacity].copy_(meta_ref.position_ids)
    vis_inputs.vision_cu_seqlens[0] = 0
    vis_inputs.vision_cu_seqlens[1] = num_patches
    vis_inputs.vision_num_patches[0] = num_patches
    vis_inputs.vision_slot[0] = 0
    vis_inputs.vision_generation[0] = 7
    vis_inputs.vision_feature_offset[0] = 0

    gen()
    torch.cuda.synchronize()
    pub_out = vis_state.arena[0, : num_patches // 4]
    max_diff = (pub_out.float() - ref_out.float()).abs().max().item()
    assert max_diff == 0.0, (
        f"expected exact bilinear interpolation match, got max_diff={max_diff}"
    )
    assert int(vis_state.count[0].item()) == num_patches // 4
