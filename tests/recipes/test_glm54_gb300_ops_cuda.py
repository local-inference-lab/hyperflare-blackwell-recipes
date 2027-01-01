# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 CUDA parity and CUDA-graph tests for GLM-5.4 fused ops against upstream GlmLoop equations."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.recipes.glm54_gb300.sm103_ops import (
    compute_mrope_axes,
    glm54_indexer_k_norm_mrope_hadamard_fp8_write,
    glm54_indexer_q_mrope_hadamard_fp8_quant,
    glm54_kv_norm_mrope_fp8_write,
    glm54_loop_damp_blend,
    glm54_loop_damp_gate,
    glm54_q_mrope_fp8_pack,
    make_glm54_rope_tables,
    make_hadamard_matrix_128,
)


def _require_sm103():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (10, 3):
        pytest.skip("SM103 GPU required")


def _ref_mrope_cos_sin(positions_3d: torch.Tensor, rope_theta: float = 8_000_000.0):
    """Reference GlmLoopRotaryEmbedding.forward matching HF PR #52355."""
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, 64, 2, dtype=torch.float32, device=positions_3d.device) / 64.0))
    axes = torch.tensor(compute_mrope_axes((8, 12, 12)), dtype=torch.long, device=positions_3d.device)
    freqs = positions_3d[..., None].float() * inv_freq  # [3, M, 32]
    cos_all = freqs.cos()
    sin_all = freqs.sin()
    axes_idx = axes.view(1, 1, 32).expand(1, positions_3d.shape[1], 32)
    cos = cos_all.gather(0, axes_idx).squeeze(0)  # [M, 32]
    sin = sin_all.gather(0, axes_idx).squeeze(0)  # [M, 32]
    return cos, sin


def _ref_interleave_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Reference apply_rotary_pos_emb_interleave on [..., 64]."""
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    c = cos.unsqueeze(-2) if x.ndim == 3 else cos
    s = sin.unsqueeze(-2) if x.ndim == 3 else sin
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)


def _ref_normalized_hadamard(x: torch.Tensor) -> torch.Tensor:
    """Exact butterfly reference matching GlmLoopIndexer normalized_hadamard."""
    width = x.shape[-1]
    vals = x.float()
    stride = 1
    while stride < width:
        pairs = vals.reshape(*x.shape[:-1], -1, 2, stride)
        left, right = pairs.unbind(-2)
        vals = torch.stack((left + right, left - right), dim=-2).reshape_as(x)
        stride *= 2
    return vals * (width ** -0.5)


def test_glm54_kv_and_q_mrope_fp8_ops_cuda():
    _require_sm103()
    device = torch.device("cuda:0")
    torch.manual_seed(540)
    M, H = 8, 64
    inv_freq, axes = make_glm54_rope_tables(device)

    # Non-trivial 3D MRoPE positions (simulating image/video grid + text)
    pos_3d = torch.tensor(
        [
            [0, 1, 5, 5, 5, 5, 10, 11],
            [0, 1, 5, 5, 6, 6, 10, 11],
            [0, 1, 5, 6, 5, 6, 10, 11],
        ],
        dtype=torch.int64,
        device=device,
    )
    cos_ref, sin_ref = _ref_mrope_cos_sin(pos_3d)

    # 1. KV norm + MRoPE + 576B FP8 write
    qkv_a = torch.randn((M, 2624), dtype=torch.bfloat16, device=device) * 0.5
    norm_w = torch.randn((512,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    slots = torch.tensor([0, 1, 2, 64, 65, 128, -1, 130], dtype=torch.int32, device=device)
    kv_cache = torch.zeros((4, 64, 576), dtype=torch.float8_e4m3fn, device=device)
    kv_norm_out = torch.zeros((M, 512), dtype=torch.bfloat16, device=device)

    glm54_kv_norm_mrope_fp8_write(
        qkv_a,
        norm_w,
        pos_3d,
        inv_freq,
        axes,
        slots,
        kv_cache,
        kv_a_col_offset=2048,
        kv_norm_bf16_out=kv_norm_out,
    )
    torch.cuda.synchronize(device)

    kv_pass = qkv_a[:, 2048:2560].float()
    k_rope = qkv_a[:, 2560:2624].float()
    kv_ref = kv_pass * torch.rsqrt(kv_pass.pow(2).mean(-1, keepdim=True) + 1e-5) * norm_w.float()
    k_rope_ref = _ref_interleave_rope(k_rope, cos_ref, sin_ref)

    kv_flat = kv_cache.view(-1, 576)
    for t in range(M):
        s = int(slots[t].item())
        if s < 0:
            continue
        assert F.cosine_similarity(kv_norm_out[t].float(), kv_ref[t], dim=0).item() > 0.99999
        written = kv_flat[s].float()
        expected = torch.cat((kv_ref[t], k_rope_ref[t]), dim=0).to(torch.float8_e4m3fn).float()
        assert F.cosine_similarity(written, expected, dim=0).item() > 0.9999

    # 2. Q MRoPE + FP8 pack
    q_abs = torch.randn((M, H, 512), dtype=torch.bfloat16, device=device) * 0.5
    q_b = torch.randn((M, H, 256), dtype=torch.bfloat16, device=device) * 0.5
    q_rope_raw = q_b[:, :, 192:256]  # non-contiguous strided slice
    q_out = torch.empty((M, H, 576), dtype=torch.float8_e4m3fn, device=device)

    glm54_q_mrope_fp8_pack(q_abs, q_rope_raw, pos_3d, inv_freq, axes, q_out)
    torch.cuda.synchronize(device)

    q_rope_ref = _ref_interleave_rope(q_rope_raw.float(), cos_ref, sin_ref)
    q_expected = torch.cat((q_abs.float(), q_rope_ref), dim=-1).to(torch.float8_e4m3fn).float()
    assert F.cosine_similarity(q_out.float().flatten(), q_expected.flatten(), dim=0).item() > 0.9999


def test_glm54_indexer_hadamard_and_fp8_mqa_logits_parity_cuda():
    _require_sm103()
    import flashinfer

    device = torch.device("cuda:0")
    torch.manual_seed(541)
    M = 8
    H_idx = 32
    D_idx = 128
    inv_freq, axes = make_glm54_rope_tables(device)
    h128 = make_hadamard_matrix_128(device)

    # Verify Hadamard matrix matches butterfly reference bit-closely
    probe = torch.randn((16, D_idx), dtype=torch.float32, device=device)
    assert (probe @ h128.T - _ref_normalized_hadamard(probe)).abs().max().item() < 1e-5

    pos_3d = torch.stack((torch.arange(M), torch.arange(M) + 2, torch.arange(M) + 4)).to(device=device, dtype=torch.int64)
    cos_ref, sin_ref = _ref_mrope_cos_sin(pos_3d)

    wk_out = torch.randn((M, D_idx), dtype=torch.bfloat16, device=device) * 0.6
    kn_w = torch.randn((D_idx,), dtype=torch.float32, device=device) * 0.2 + 1.0
    kn_b = torch.randn((D_idx,), dtype=torch.float32, device=device) * 0.1
    slots = torch.arange(M, dtype=torch.int32, device=device)
    index_cache = torch.zeros((2, 64, 132), dtype=torch.uint8, device=device)

    glm54_indexer_k_norm_mrope_hadamard_fp8_write(
        wk_out, kn_w, kn_b, h128, pos_3d, inv_freq, axes, slots, index_cache
    )

    wq_out = torch.randn((M, H_idx, D_idx), dtype=torch.bfloat16, device=device) * 0.6
    raw_w = torch.randn((M, H_idx), dtype=torch.float32, device=device) * 0.5
    q_fp8 = torch.empty((M, H_idx, D_idx), dtype=torch.float8_e4m3fn, device=device)
    w_folded = torch.empty((M, H_idx), dtype=torch.float32, device=device)

    glm54_indexer_q_mrope_hadamard_fp8_quant(
        wq_out, raw_w, h128, pos_3d, inv_freq, axes, q_fp8, w_folded
    )
    torch.cuda.synchronize(device)

    # Reference GlmLoopIndexer scoring in FP32
    k_ln = F.layer_norm(wk_out.float(), (D_idx,), kn_w, kn_b, eps=1e-6)
    k_rot = _ref_interleave_rope(k_ln[:, :64], cos_ref, sin_ref)
    k_had = _ref_normalized_hadamard(torch.cat((k_rot, k_ln[:, 64:]), dim=-1))

    q_rot = _ref_interleave_rope(wq_out[:, :, :64].float(), cos_ref, sin_ref)
    q_had = _ref_normalized_hadamard(torch.cat((q_rot, wq_out[:, :, 64:].float()), dim=-1))

    # scores[q_tok, h, k_tok] = relu(dot(q_had[q_tok, h], k_had[k_tok]) * 128^-0.5)
    ref_scores = F.relu(torch.einsum("mhd,nd->mhn", q_had, k_had) * (D_idx ** -0.5))
    ref_logits = torch.einsum("mh,mhn->mn", raw_w * (H_idx ** -0.5), ref_scores)

    # Score via FlashInfer fp8_paged_mqa_logits (B=1, next_n=8, H=32, D=128)
    seq_lens = torch.tensor([M], dtype=torch.int32, device=device)
    block_tables = torch.tensor([[0]], dtype=torch.int32, device=device)
    sched = flashinfer.compute_paged_mqa_logits_schedule(seq_lens, device, next_n=M, variant="fp8")
    out_logits = torch.empty((M, 256), dtype=torch.float32, device=device)
    flashinfer.fp8_paged_mqa_logits(
        q_fp8.view(1, M, H_idx, D_idx),
        index_cache.view(2, 64, 1, 132),
        w_folded,
        block_tables,
        seq_lens,
        256,
        schedule_meta=sched,
        output_dtype=torch.float32,
        out=out_logits,
    )
    torch.cuda.synchronize(device)

    # Causal lower-triangular entries (fp8_paged_mqa_logits applies causal mask on next_n!)
    mask = torch.tril(torch.ones((M, M), dtype=torch.bool, device=device))
    got = out_logits[:, :M][mask]
    exp = ref_logits[mask]
    cos = F.cosine_similarity(got, exp, dim=0).item()
    assert cos > 0.996, f"GlmLoopIndexer fp8_paged_mqa_logits parity cos={cos}"


def test_glm54_loop_damp_gate_and_blend_cuda():
    _require_sm103()
    device = torch.device("cuda:0")
    torch.manual_seed(542)
    M, H = 8, 6144
    x0 = torch.randn((M, H), dtype=torch.bfloat16, device=device) * 0.5
    x1 = torch.randn((M, H), dtype=torch.bfloat16, device=device) * 0.5
    w = torch.randn((1, H), dtype=torch.bfloat16, device=device) * 0.05
    b = torch.tensor([-0.3], dtype=torch.bfloat16, device=device)

    beta = torch.empty((M,), dtype=torch.float32, device=device)
    h_got = x1.clone()
    glm54_loop_damp_gate(x0, w, b, beta)
    glm54_loop_damp_blend(x0, h_got, beta)
    torch.cuda.synchronize(device)

    gate_in = F.rms_norm(x0.float(), (H,))
    beta_ref = torch.sigmoid(F.linear(gate_in, w.float(), b.float())).squeeze(-1)
    h_ref = (x0.float() + beta_ref[:, None] * (x1.float() - x0.float())).to(torch.bfloat16)

    assert (beta - beta_ref).abs().max().item() < 1e-4
    assert F.cosine_similarity(h_got.float().flatten(), h_ref.float().flatten(), dim=0).item() > 0.99999


def test_glm54_prefill_indexer_h32_virt_next_n8_cuda():
    """Verify Sm103PrefillIndexer selects virt_next_n=8 at H=32 (GLM-5.4) and stays within SM103 SMEM."""
    _require_sm103()
    from hyperflare_recipes.components.sm103_indexer_prefill import Sm103PrefillIndexer

    device = torch.device("cuda:0")
    torch.manual_seed(543)
    T = 64
    H_idx = 32
    D_idx = 128
    max_seq = 4096
    pages = max_seq // 64

    q = torch.randn((T, H_idx, D_idx), dtype=torch.bfloat16, device=device) * 0.5
    w = torch.randn((T, H_idx), dtype=torch.bfloat16, device=device) * 0.5
    k = torch.randn((T, D_idx), dtype=torch.bfloat16, device=device) * 0.5
    kv_fused = torch.zeros((pages, 64 * 132), dtype=torch.uint8, device=device)
    # Seed 3072 historical keys in FlashInfer planar layout [64*128 FP8 keys | 64*4 FP32 scales]
    k_hist = (torch.randn((3072, D_idx), dtype=torch.float32, device=device) * 0.5).clamp(-448, 448).to(torch.float8_e4m3fn)
    kv_fused[:48, : 64 * 128] = k_hist.view(48, 64 * 128).view(torch.uint8)
    kv_fused[:48, 64 * 128 :] = torch.ones((48, 64), dtype=torch.float32, device=device).view(torch.uint8)

    slots = torch.arange(3072, 3072 + T, dtype=torch.int32, device=device)
    block_tables = torch.arange(pages, dtype=torch.int32, device=device).unsqueeze(0)
    seq_lens = torch.tensor([3072 + T], dtype=torch.int32, device=device)
    out_indices = torch.full((T, 2048), -1, dtype=torch.int32, device=device)

    indexer = Sm103PrefillIndexer(
        q, w, k, kv_fused, slots, block_tables, seq_lens, out_indices,
        next_n=T, max_seq_len=max_seq, page_size=64,
    )
    assert indexer.virt_next_n == 8
    indexer()
    torch.cuda.synchronize(device)

    # Every row must return 2048 valid, distinct causal indices in [0, 3072 + r]
    for r in (0, 31, T - 1):
        sel = out_indices[r]
        assert int((sel >= 0).sum().item()) == 2048
        assert int(sel.max().item()) <= 3072 + r
        assert int(sel.unique().numel()) == 2048
