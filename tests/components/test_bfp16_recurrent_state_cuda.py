# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, strided-view, inactive-slot, and CUDAGraph replay tests for BFP16-Row recurrent state."""

import math
import os

import pytest
import torch

from hyperflare_recipes.components.bfp16_recurrent_state import (
    Bfp16RecurrentStateSpec,
    dequantize_bfp16_row,
    quantize_bfp16_row,
    recurrent_bfp16_decode,
    recurrent_bfp16_pack,
    recurrent_bfp16_unpack,
)
from ignition.preparation.compilation import compile_forward

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned GPU",
)


def _reference_gdn_decode_step(
    state_fp32: torch.Tensor,
    qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    z: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    key_heads: int,
    value_heads: int,
    head_dim: int,
    scale: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference single-token FP32 Gated DeltaNet recurrence + SiLU-gated RMSNorm."""
    group = value_heads // key_heads
    q_raw = qkv[: key_heads * head_dim].view(key_heads, head_dim).float()
    k_raw = qkv[key_heads * head_dim : 2 * key_heads * head_dim].view(key_heads, head_dim).float()
    v_raw = qkv[2 * key_heads * head_dim :].view(value_heads, head_dim).float()

    q = q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + 1e-6) * scale
    k = k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + 1e-6)
    q_hv = q.repeat_interleave(group, dim=0)
    k_hv = k.repeat_interleave(group, dim=0)

    sp = torch.nn.functional.softplus(a.float() + dt_bias.float(), threshold=20.0)
    alpha = torch.exp(-torch.exp(a_log.float()) * sp)
    beta = torch.sigmoid(b.float())

    s = state_fp32 * alpha[:, None, None]
    proj = (s * k_hv[:, None, :]).sum(dim=-1)
    s = s + (beta[:, None] * (v_raw - proj))[:, :, None] * k_hv[:, None, :]
    r = (s * q_hv[:, None, :]).sum(dim=-1)

    inv_rms = torch.rsqrt((r * r).mean(dim=-1, keepdim=True) + eps)
    zf = z.view(value_heads, head_dim).float()
    gated = ((r * inv_rms * norm_weight.float().unsqueeze(0)) * (zf * torch.sigmoid(zf))).bfloat16()
    return s, gated


def test_recurrent_bfp16_unpack_and_pack_staging_roundtrip_and_fresh_prefill_skip():
    device = torch.device("cuda", 0)
    spec = Bfp16RecurrentStateSpec(value_heads=8, head_dim=128)
    slots = 8
    max_seqs = 4

    gen = torch.Generator(device=device).manual_seed(401)
    mantissa = torch.zeros((slots, *spec.mantissa_shape), dtype=torch.int16, device=device)
    scales = torch.zeros((slots, *spec.scale_shape), dtype=torch.float32, device=device)

    init_state_2 = torch.randn(spec.mantissa_shape, device=device, generator=gen) * 0.4
    m2, sc2 = quantize_bfp16_row(init_state_2)
    mantissa[2].copy_(m2)
    scales[2].copy_(sc2)

    # Sentinel in unused slot 7 must remain untouched.
    sentinel_m, sentinel_sc = quantize_bfp16_row(torch.full(spec.mantissa_shape, 3.25, device=device))
    mantissa[7].copy_(sentinel_m)
    scales[7].copy_(sentinel_sc)

    staging = torch.zeros(spec.staging_shape(max_seqs), dtype=torch.float32, device=device)
    # Poison staging slot 1 (seq 0 has init_idx=0 fresh prefill -> must skip unpack and use local_init=0).
    staging[1].fill_(99.0)

    # Active num_seqs = 2 out of max_seqs = 4:
    # - seq 0: fresh prefill (init=0, final=3, ckpt=4)
    # - seq 1: resumed prefill (init=2, final=5, ckpt=0)
    # - seq 2..3: inactive rows (must emit 0 local indices and perform no writes)
    init_idx = torch.tensor([0, 2, 7, 7], dtype=torch.int64, device=device)
    final_idx = torch.tensor([3, 5, 7, 7], dtype=torch.int64, device=device)
    ckpt_idx = torch.tensor([4, 0, 7, 7], dtype=torch.int64, device=device)
    local_init = torch.full((max_seqs,), -1, dtype=torch.int64, device=device)
    local_final = torch.full((max_seqs,), -1, dtype=torch.int64, device=device)
    local_ckpt = torch.full((max_seqs,), -1, dtype=torch.int64, device=device)
    num_seqs = torch.tensor([2], dtype=torch.int32, device=device)

    recurrent_bfp16_unpack(
        mantissa,
        scales,
        staging,
        init_idx,
        final_idx,
        ckpt_idx,
        local_init,
        local_final,
        local_ckpt,
        num_seqs,
    )
    assert local_init.tolist() == [0, 2, 0, 0]
    assert local_final.tolist() == [1, 2, 0, 0]
    assert local_ckpt.tolist() == [5, 0, 0, 0]
    # Fresh prefill seq 0 skipped overwriting staging[1], while resumed seq 1 unpacked slot 2 into staging[2].
    assert torch.all(staging[0] == 0.0)
    assert torch.all(staging[1] == 99.0)
    torch.testing.assert_close(staging[2], dequantize_bfp16_row(m2, sc2), rtol=0, atol=0)

    # Simulate prefill writing final states into local_final (1, 2) and checkpoint into local_ckpt (5).
    fin_0 = torch.randn(spec.mantissa_shape, device=device, generator=gen) * 0.7
    fin_1 = torch.randn(spec.mantissa_shape, device=device, generator=gen) * 0.3
    ck_0 = torch.randn(spec.mantissa_shape, device=device, generator=gen) * 0.5
    staging[1].copy_(fin_0)
    staging[2].copy_(fin_1)
    staging[5].copy_(ck_0)

    recurrent_bfp16_pack(staging, mantissa, scales, final_idx, ckpt_idx, num_seqs)

    for slot_id, ref_tensor in ((3, fin_0), (4, ck_0), (5, fin_1)):
        ref_m, ref_sc = quantize_bfp16_row(ref_tensor)
        torch.testing.assert_close(scales[slot_id], ref_sc, rtol=1e-6, atol=1e-7)
        assert int((mantissa[slot_id].int() - ref_m.int()).abs().max().item()) <= 1

    # Inactive rows 2..3 never touched slot 7.
    assert torch.equal(mantissa[7], sentinel_m)
    assert torch.equal(scales[7], sentinel_sc)


def test_recurrent_bfp16_decode_strided_views_speculative_steps_and_cudagraph_replay():
    device = torch.device("cuda", 0)
    key_heads, value_heads, head_dim = 4, 12, 128
    spec = Bfp16RecurrentStateSpec(value_heads=value_heads, head_dim=head_dim)
    slots = 16
    max_seqs = 3
    cols = 4
    # Active num_seqs = 2: seq 0 runs 3 speculative tokens, seq 1 runs 2 tokens, seq 2 inactive.
    total_tokens = 5
    scale = 1.0 / math.sqrt(head_dim)
    eps = 1e-6

    gen = torch.Generator(device=device).manual_seed(509)
    mantissa = torch.zeros((slots, *spec.mantissa_shape), dtype=torch.int16, device=device)
    scales = torch.zeros((slots, *spec.scale_shape), dtype=torch.float32, device=device)

    init_s0 = torch.randn(spec.mantissa_shape, device=device, generator=gen) * 0.25
    init_s1 = torch.randn(spec.mantissa_shape, device=device, generator=gen) * 0.25
    m0, sc0 = quantize_bfp16_row(init_s0)
    m1, sc1 = quantize_bfp16_row(init_s1)

    sentinel_m, sentinel_sc = quantize_bfp16_row(torch.full(spec.mantissa_shape, -1.5, device=device))

    conv_dim = (2 * key_heads + value_heads) * head_dim
    v_dim = value_heads * head_dim
    # Use packed qkvz and packed ba column-slice views matching GDNScratch strided layouts.
    packed_qkvz = (torch.randn((total_tokens, conv_dim + v_dim), device=device, dtype=torch.bfloat16, generator=gen) * 0.3).contiguous()
    packed_ba = (torch.randn((total_tokens, 2 * value_heads), device=device, dtype=torch.bfloat16, generator=gen) * 0.4).contiguous()
    convolved = (torch.randn((total_tokens, conv_dim), device=device, dtype=torch.bfloat16, generator=gen) * 0.3).contiguous()
    z_strided = packed_qkvz[:, conv_dim:]
    b_strided = packed_ba[:, :value_heads]
    a_strided = packed_ba[:, value_heads:]
    assert not z_strided.is_contiguous() and not a_strided.is_contiguous() and not b_strided.is_contiguous()

    a_log = (torch.randn((value_heads,), device=device, dtype=torch.float32, generator=gen) * 0.2 - 1.5).contiguous()
    dt_bias = (torch.randn((value_heads,), device=device, dtype=torch.float32, generator=gen) * 0.1).contiguous()
    norm_weight = (torch.ones((head_dim,), device=device, dtype=torch.bfloat16) + 0.05).contiguous()

    # Seq 0 has accepted_tokens=2 -> resumes from state_indices[0, 1] (slot 4), writes steps 0,1,2 -> slots 3,4,5.
    # Seq 1 has accepted_tokens=1 -> resumes from state_indices[1, 0] (slot 6), writes steps 0,1 -> slots 6,7.
    # Seq 2 is inactive (pid_s >= num_seqs) and must leave slot 15 untouched.
    query_start_loc = torch.tensor([0, 3, 5, 5], dtype=torch.int32, device=device)
    accepted_tokens = torch.tensor([2, 1, 1], dtype=torch.int32, device=device)
    state_indices = torch.tensor(
        [
            [3, 4, 5, 0],
            [6, 7, 8, 0],
            [15, 15, 15, 15],
        ],
        dtype=torch.int32,
        device=device,
    )

    num_seqs = torch.tensor([2], dtype=torch.int32, device=device)
    out_buf = torch.zeros((total_tokens, v_dim), dtype=torch.bfloat16, device=device)

    def forward():
        recurrent_bfp16_decode(
            convolved,
            a_strided,
            b_strided,
            z_strided,
            a_log,
            dt_bias,
            norm_weight,
            mantissa,
            scales,
            query_start_loc,
            accepted_tokens,
            state_indices,
            num_seqs,
            eps=eps,
            scale=scale,
            key_heads=key_heads,
            value_heads=value_heads,
            out=out_buf,
        )

    compiled = compile_forward(forward)

    # Reset initial states before capture and before replay verification so reference matches exact single execution.
    def reset_states():
        mantissa.zero_()
        scales.zero_()
        mantissa[4].copy_(m0)
        scales[4].copy_(sc0)
        m1, sc1 = quantize_bfp16_row(init_s1)
        mantissa[6].copy_(m1)
        scales[6].copy_(sc1)
        mantissa[15].copy_(sentinel_m)
        scales[15].copy_(sentinel_sc)

    reset_states()
    compiled()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()

    reset_states()
    before = torch.cuda.memory_stats(device)
    graph.replay()
    torch.cuda.synchronize()
    after = torch.cuda.memory_stats(device)
    assert before["allocation.all.allocated"] == after["allocation.all.allocated"]

    # Compute exact PyTorch reference starting from dequantized initial BFP16-Row slots (4 and 6).
    ref_out = torch.zeros((total_tokens, value_heads, head_dim), dtype=torch.bfloat16, device=device)
    s_cur = dequantize_bfp16_row(m0, sc0)
    for step, tok in enumerate((0, 1, 2)):
        s_cur, ref_out[tok] = _reference_gdn_decode_step(
            s_cur,
            convolved[tok],
            a_strided[tok],
            b_strided[tok],
            z_strided[tok],
            a_log,
            dt_bias,
            norm_weight,
            key_heads=key_heads,
            value_heads=value_heads,
            head_dim=head_dim,
            scale=scale,
            eps=eps,
        )
        dst_slot = int(state_indices[0, step].item())
        actual_state = dequantize_bfp16_row(mantissa[dst_slot], scales[dst_slot])
        ref_m, ref_sc = quantize_bfp16_row(s_cur)
        expected_state = dequantize_bfp16_row(ref_m, ref_sc)
        torch.testing.assert_close(actual_state, expected_state, rtol=1e-4, atol=1e-4)

    m1, sc1 = quantize_bfp16_row(init_s1)
    s_cur = dequantize_bfp16_row(m1, sc1)
    for step, tok in enumerate((3, 4)):
        s_cur, ref_out[tok] = _reference_gdn_decode_step(
            s_cur,
            convolved[tok],
            a_strided[tok],
            b_strided[tok],
            z_strided[tok],
            a_log,
            dt_bias,
            norm_weight,
            key_heads=key_heads,
            value_heads=value_heads,
            head_dim=head_dim,
            scale=scale,
            eps=eps,
        )
        dst_slot = int(state_indices[1, step].item())
        actual_state = dequantize_bfp16_row(mantissa[dst_slot], scales[dst_slot])
        ref_m, ref_sc = quantize_bfp16_row(s_cur)
        expected_state = dequantize_bfp16_row(ref_m, ref_sc)
        torch.testing.assert_close(actual_state, expected_state, rtol=1e-4, atol=1e-4)

    torch.testing.assert_close(out_buf.view(total_tokens, value_heads, head_dim).float(), ref_out.float(), rtol=1e-2, atol=1e-2)
    assert torch.equal(mantissa[15], sentinel_m)
    assert torch.equal(scales[15], sentinel_sc)
    graph.reset()
