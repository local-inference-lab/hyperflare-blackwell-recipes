# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 numerical accuracy, CUDA-graph zero-allocation, and regression tests for
optimized GDP linear-attention and wide-residual kernels.

Covers NemoChonk Nano (dim=3072, H=24, lower_bound=None) and NemoChonk Flash
(dim=5632, H=40, lower_bound=-20.0) across decode (M=1, 4), multi-request verify
(B=4, T=4, counts in 0..4, padded/inactive slots), and prefill (T=8192, varlen
sequences with seq_len in {1, 2, 3, >3} and has_initial_state={False, True}).
"""

from __future__ import annotations

import math

import pytest
import torch

from hyperflare_recipes.components.gdp_sm103 import (
    PreparedBoundedLogDecay,
    PreparedFusedGdpDecode,
    PreparedGatedRmsNorm,
    PreparedGdpDecodePrep,
    PreparedGdpPrefillPrep,
    PreparedGdpStateAdvance,
    Sm103GdpDecodeMtp,
    Sm103GdpPrefill,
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


def _dequant_mxfp8(q_fp8: torch.Tensor, sf_u8: torch.Tensor) -> torch.Tensor:
    scales = torch.where(
        sf_u8 == 0,
        torch.zeros_like(sf_u8, dtype=torch.float32),
        torch.pow(2.0, sf_u8.float() - 127.0),
    )
    return (q_fp8.float().reshape(q_fp8.shape[0], -1, 32) * scales.unsqueeze(-1)).reshape_as(q_fp8).float()


def _unswizzle_mxfp8_scales(scale_swizzled: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    scale_cols = ((cols // 32 + 3) // 4) * 4
    n_groups = cols // 32
    r = torch.arange(rows, device=scale_swizzled.device, dtype=torch.int64)[:, None]
    g = torch.arange(n_groups, device=scale_swizzled.device, dtype=torch.int64)[None, :]
    offs = (
        (g % 4)
        + (g // 4) * 512
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + (r // 128) * 128 * scale_cols
    )
    return scale_swizzled.reshape(-1)[offs]


def _ref_conv1d_prefill(
    qkv: torch.Tensor,
    conv_w: torch.Tensor,
    conv_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    has_init: torch.Tensor | None,
    h_qk: int,
    h_v: int,
    k_dim: int,
    v_dim: int,
    num_u: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    total_tokens, conv_dim = qkv.shape
    q_dim = h_qk * k_dim
    k_total = num_u * h_qk * k_dim
    q_out = torch.zeros(total_tokens, h_qk, k_dim, dtype=torch.bfloat16, device=qkv.device)
    k_out = torch.zeros(total_tokens, num_u, h_qk, k_dim, dtype=torch.bfloat16, device=qkv.device)
    v_out = torch.zeros(total_tokens, num_u, h_v, v_dim, dtype=torch.bfloat16, device=qkv.device)
    new_state = conv_state.clone()
    w = conv_w.float()

    num_seqs = state_indices.shape[0]
    cu = cu_seqlens.tolist()
    sidx = state_indices.tolist()
    hinit = [True] * num_seqs if has_init is None else has_init.tolist()

    for s in range(num_seqs):
        st, en = cu[s], cu[s + 1]
        slot = sidx[s]
        use_init = (slot >= 0) and bool(hinit[s])
        taps = (
            conv_state[slot].float().clone()
            if use_init
            else torch.zeros(3, conv_dim, dtype=torch.float32, device=qkv.device)
        )
        for tok in range(st, en):
            x3 = qkv[tok].float()
            acc = taps[0] * w[:, 0] + taps[1] * w[:, 1] + taps[2] * w[:, 2] + x3 * w[:, 3]
            y = (acc * torch.sigmoid(acc)).to(torch.bfloat16)
            q_out[tok] = y[:q_dim].view(h_qk, k_dim)
            k_out[tok] = y[q_dim : q_dim + k_total].view(h_qk, num_u, k_dim).transpose(0, 1)
            v_out[tok] = y[q_dim + k_total :].view(h_v, num_u, v_dim).transpose(0, 1)
            taps = torch.stack([taps[1], taps[2], x3], dim=0)
        if slot >= 0 and en > st:
            new_state[slot] = taps.to(torch.bfloat16)

    return q_out, k_out, v_out, new_state


def _ref_gated_rms_norm(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    group_size: int = 64,
    eps: float = 1e-5,
    norm_before_gate: bool = False,
) -> torch.Tensor:
    rows, width = x.shape
    n_groups = width // group_size
    xf = x.float().view(rows, n_groups, group_size)
    gf = gate.float().view(rows, n_groups, group_size)
    wf = weight.float().view(1, n_groups, group_size)
    silu_g = gf * torch.sigmoid(gf)
    if norm_before_gate:
        var = (xf * xf).mean(dim=-1, keepdim=True)
        out = xf * torch.rsqrt(var + eps) * wf * silu_g
    else:
        gx = xf * silu_g
        var = (gx * gx).mean(dim=-1, keepdim=True)
        out = gx * torch.rsqrt(var + eps) * wf
    return out.view(rows, width).to(x.dtype)


# ---------------------------------------------------------------------------
# Task 1: Prefill conv1d + SiLU + scatter + race-free save + fused bounded decay
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("heads,lower_bound", [(24, None), (40, -20.0)])
def test_prefill_prep_varlen_edge_cases_and_fused_decay(heads: int, lower_bound: float | None) -> None:
    device = _require_sm103()
    torch.manual_seed(101 + heads)
    num_u, k_dim, v_dim = 3, 128, 64
    conv_dim = heads * (k_dim + num_u * k_dim + num_u * v_dim)
    gate_dim = heads * v_dim

    # Include seq_len = 1, 2, 3, 25, 0 (empty), 19 + trailing padding tokens,
    # mixed has_initial_state and an inactive slot (-1).
    seq_lens = [1, 2, 3, 25, 0, 19]
    pad_tokens = 7
    total_tokens = sum(seq_lens) + pad_tokens
    cu_list = [0]
    for sl in seq_lens:
        cu_list.append(cu_list[-1] + sl)
    cu_seqlens = torch.tensor(cu_list, dtype=torch.int32, device=device)
    state_indices = torch.tensor([0, 1, 2, 3, 4, -1], dtype=torch.int32, device=device)
    has_init = torch.tensor([True, True, False, True, True, True], dtype=torch.bool, device=device)

    in_proj = torch.randn(total_tokens, conv_dim + gate_dim + heads + num_u * heads, dtype=torch.bfloat16, device=device)
    qkv = in_proj[:, :conv_dim]
    decay = in_proj[:, conv_dim + gate_dim : conv_dim + gate_dim + heads]
    beta_in = in_proj[:, conv_dim + gate_dim + heads :]
    conv_w = torch.randn(conv_dim, 4, dtype=torch.bfloat16, device=device) * 0.25
    conv_state_init = torch.randn(6, 3, conv_dim, dtype=torch.bfloat16, device=device)
    conv_state = conv_state_init.clone()

    q_out = torch.empty(total_tokens, heads, k_dim, dtype=torch.bfloat16, device=device)
    k_out = torch.empty(total_tokens, num_u, heads, k_dim, dtype=torch.bfloat16, device=device)
    v_out = torch.empty(total_tokens, num_u, heads, v_dim, dtype=torch.bfloat16, device=device)
    beta_out = torch.empty(total_tokens, num_u, heads, dtype=torch.float32, device=device)

    extra_kw = {}
    if lower_bound is not None:
        a_log = torch.randn(heads, dtype=torch.float32, device=device) * 0.5
        dt_bias = torch.randn(heads, dtype=torch.float32, device=device) * 0.5
        log_decay_out = torch.empty(total_tokens, heads, dtype=torch.float32, device=device)
        extra_kw = dict(
            decay_in=decay,
            a_log=a_log,
            dt_bias=dt_bias,
            log_decay_out=log_decay_out,
            lower_bound=lower_bound,
        )

    prep = PreparedGdpPrefillPrep(
        qkv,
        conv_w,
        conv_state,
        cu_seqlens,
        state_indices,
        q_out,
        k_out,
        v_out,
        has_initial_state=has_init,
        beta_in=beta_in,
        beta_out=beta_out,
        **extra_kw,
    )
    # Preparation must not mutate live conv_state before launch.
    torch.testing.assert_close(conv_state, conv_state_init, rtol=0.0, atol=0.0)

    prep()
    torch.cuda.synchronize()

    ref_q, ref_k, ref_v, ref_state = _ref_conv1d_prefill(
        qkv, conv_w, conv_state_init, cu_seqlens, state_indices, has_init, heads, heads, k_dim, v_dim, num_u
    )
    torch.testing.assert_close(q_out, ref_q, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k_out, ref_k, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(v_out, ref_v, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(conv_state, ref_state, rtol=0.0, atol=0.0)

    # Check beta transpose and trailing padding zero-fill.
    valid_tokens = sum(seq_lens)
    ref_beta = torch.zeros(total_tokens, num_u, heads, dtype=torch.float32, device=device)
    ref_beta[:valid_tokens] = beta_in[:valid_tokens].float().view(valid_tokens, heads, num_u).transpose(1, 2)
    torch.testing.assert_close(beta_out, ref_beta, rtol=0.0, atol=0.0)

    if lower_bound is not None:
        ref_log_decay = torch.empty_like(log_decay_out)
        bd = PreparedBoundedLogDecay(decay, a_log, dt_bias, ref_log_decay, lower_bound=lower_bound)
        bd()
        torch.cuda.synchronize()
        torch.testing.assert_close(log_decay_out, ref_log_decay, rtol=1e-5, atol=1e-5)

        # Also verify Sm103GdpPrefill with precomputed_log_decay=True matches standalone mode.
        ssm_a = torch.randn(6, heads, v_dim, k_dim, dtype=torch.float32, device=device) * 0.05
        ssm_b = ssm_a.clone()
        out_a = torch.empty(total_tokens, heads, v_dim, dtype=torch.bfloat16, device=device)
        out_b = torch.empty_like(out_a)
        valid_cu = torch.tensor([0, total_tokens], dtype=torch.int32, device=device)
        valid_idx = torch.tensor([0], dtype=torch.int32, device=device)
        core_ref = Sm103GdpPrefill(
            q_out, k_out, v_out, decay, beta_out, a_log, dt_bias, ssm_a, valid_idx, valid_cu, out_a,
            lower_bound=lower_bound,
        )
        core_pre = Sm103GdpPrefill(
            q_out, k_out, v_out, decay, beta_out, a_log, dt_bias, ssm_b, valid_idx, valid_cu, out_b,
            lower_bound=lower_bound, log_decay_buf=log_decay_out, precomputed_log_decay=True,
        )
        assert core_pre.bounded_decay is None
        core_ref()
        core_pre()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_b, out_a, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(ssm_b, ssm_a, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# Task 2: Packed PreparedGatedRmsNorm across decode & prefill shapes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("heads", [24, 40])
@pytest.mark.parametrize("rows", [1, 4, 257, 8192])
@pytest.mark.parametrize("norm_before_gate", [False, True])
def test_gated_rms_norm_accuracy_and_cuda_graph(heads: int, rows: int, norm_before_gate: bool) -> None:
    device = _require_sm103()
    torch.manual_seed(202 + heads + rows)
    width = heads * 64
    x = torch.randn(rows, width, dtype=torch.bfloat16, device=device)
    # Test strided gate slice (matching in_proj layout).
    gate_parent = torch.randn(rows, width + 512, dtype=torch.bfloat16, device=device)
    gate = gate_parent[:, 128 : 128 + width]
    weight = torch.randn(width, dtype=torch.bfloat16, device=device)
    out = torch.empty(rows, width, dtype=torch.bfloat16, device=device)

    gn = PreparedGatedRmsNorm(x, gate, weight, out, group_size=64, eps=1e-5, norm_before_gate=norm_before_gate)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gn()
    torch.cuda.synchronize()

    alloc_before = torch.cuda.memory_allocated(device)
    g.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated(device) == alloc_before

    ref = _ref_gated_rms_norm(x, gate, weight, group_size=64, eps=1e-5, norm_before_gate=norm_before_gate)
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)


# ---------------------------------------------------------------------------
# Task 3: 4-in-1 PreparedFusedGdpDecode + Multi-Layer PreparedGdpStateAdvance
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("heads,lower_bound", [(24, None), (40, -20.0)])
@pytest.mark.parametrize("batch,t_steps", [(1, 1), (1, 4), (4, 4)])
def test_fused_gdp_decode_matches_3kernel_pipeline(
    heads: int, lower_bound: float | None, batch: int, t_steps: int
) -> None:
    device = _require_sm103()
    torch.manual_seed(303 + heads + batch * 10 + t_steps)
    num_u, k_dim, v_dim = 3, 128, 64
    conv_dim = heads * (k_dim + num_u * k_dim + num_u * v_dim)
    gate_dim = heads * v_dim
    in_proj_dim = conv_dim + gate_dim + heads + num_u * heads

    in_proj = torch.randn(batch, t_steps, in_proj_dim, dtype=torch.bfloat16, device=device) * 0.5
    conv_w = torch.randn(conv_dim, 4, dtype=torch.bfloat16, device=device) * 0.25
    a_log = torch.randn(heads, dtype=torch.float32, device=device) * 0.3
    dt_bias = torch.randn(heads, dtype=torch.float32, device=device) * 0.3
    o_norm = torch.randn(gate_dim, dtype=torch.bfloat16, device=device)

    pool_slots = batch + 2
    conv_init = torch.randn(pool_slots, 3, conv_dim, dtype=torch.bfloat16, device=device) * 0.5
    ssm_init = torch.randn(pool_slots, heads, v_dim, k_dim, dtype=torch.float32, device=device) * 0.1

    # Include an inactive padding batch row (-1) when batch > 1.
    init_list = list(range(batch))
    if batch > 1:
        init_list[-1] = -1
    init_idx = torch.tensor(init_list, dtype=torch.int32, device=device)

    # Reference 3-kernel pipeline.
    ref_conv = conv_init.clone()
    ref_ssm = ssm_init.clone()
    q_buf = torch.empty(batch, t_steps, heads, k_dim, dtype=torch.bfloat16, device=device)
    k_buf = torch.empty(batch, t_steps, num_u, heads, k_dim, dtype=torch.bfloat16, device=device)
    v_buf = torch.empty(batch, t_steps, num_u, heads, v_dim, dtype=torch.bfloat16, device=device)
    b_buf = torch.empty(batch, t_steps, num_u, heads, dtype=torch.bfloat16, device=device)
    raw_out = torch.zeros(batch, t_steps, heads, v_dim, dtype=torch.bfloat16, device=device)
    ref_out = torch.empty(batch * t_steps, gate_dim, dtype=torch.bfloat16, device=device)

    prep = PreparedGdpDecodePrep(
        in_proj[:, :, :conv_dim],
        conv_w,
        ref_conv,
        init_idx,
        q_buf,
        k_buf,
        v_buf,
        out_indices=init_idx,
        beta_in=in_proj[:, :, conv_dim + gate_dim + heads :],
        beta_out=b_buf,
    )
    core = Sm103GdpDecodeMtp(
        q_buf,
        k_buf,
        v_buf,
        ref_ssm,
        init_idx,
        a_log,
        in_proj[:, :, conv_dim + gate_dim : conv_dim + gate_dim + heads],
        dt_bias,
        b_buf,
        raw_out,
        output_state_indices=init_idx,
        lower_bound=lower_bound,
    )
    gn = PreparedGatedRmsNorm(
        raw_out.view(batch * t_steps, gate_dim),
        in_proj[:, :, conv_dim : conv_dim + gate_dim].reshape(batch * t_steps, gate_dim),
        o_norm,
        ref_out,
        group_size=v_dim,
    )
    prep()
    core()
    gn()
    torch.cuda.synchronize()

    # Test 4-in-1 fused decode in-place update mode (read_only_state=False) under CUDA graph.
    fused_conv = conv_init.clone()
    fused_ssm = ssm_init.clone()
    fused_out = torch.empty(batch * t_steps, gate_dim, dtype=torch.bfloat16, device=device)
    fused = PreparedFusedGdpDecode(
        in_proj,
        conv_w,
        a_log,
        dt_bias,
        o_norm,
        fused_conv,
        fused_ssm,
        init_idx,
        fused_out,
        out_indices=init_idx,
        read_only_state=False,
        lower_bound=lower_bound,
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fused()
    torch.cuda.synchronize()

    # Reset state to initial values and replay graph once to verify exact single-step semantics and 0 allocs.
    fused_conv.copy_(conv_init)
    fused_ssm.copy_(ssm_init)
    alloc_before = torch.cuda.memory_allocated(device)
    g.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated(device) == alloc_before

    torch.testing.assert_close(fused_out, ref_out, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(fused_conv, ref_conv, rtol=0.0, atol=0.0)
    ssm_diff = (fused_ssm - ref_ssm).abs()
    assert ssm_diff.max().item() <= 1e-3, f"FP32 S max diff {ssm_diff.max().item()} exceeded 1e-3"
    assert ssm_diff.quantile(0.999).item() <= 1e-5, f"FP32 S p99.9 diff {ssm_diff.quantile(0.999).item()} exceeded 1e-5"


@pytest.mark.parametrize("heads,lower_bound", [(24, None), (40, -20.0)])
def test_read_only_verify_and_multilayer_state_advance_all_counts(
    heads: int, lower_bound: float | None
) -> None:
    """Verify read_only_state=True + PreparedGdpStateAdvance matches per-token rollback commit
    for all counts in (0, 1, 2, 3, 4) plus an inactive row (-1) across multiple GDP layers."""
    device = _require_sm103()
    torch.manual_seed(404 + heads)
    num_layers = 4
    batch = 6  # rows cover counts 0, 1, 2, 3, 4 and an inactive slot (-1)
    t_steps = 4
    num_u, k_dim, v_dim = 3, 128, 64
    conv_dim = heads * (k_dim + num_u * k_dim + num_u * v_dim)
    gate_dim = heads * v_dim
    in_proj_dim = conv_dim + gate_dim + heads + num_u * heads

    # Pool layout: slots 0..4 are live rows; rollback slots sit at 5.. for reference pipeline.
    live_slots = [0, 1, 2, 3, 4, -1]
    counts_list = [0, 1, 2, 3, 4, 2]
    init_idx = torch.tensor(live_slots, dtype=torch.int32, device=device)
    counts = torch.tensor(counts_list, dtype=torch.int32, device=device)

    # Reference step_indices: each active row b gets 4 dedicated rollback rows.
    step_rows = torch.full((batch, t_steps), -1, dtype=torch.int32, device=device)
    next_slot = 5
    for b in range(batch):
        if live_slots[b] >= 0:
            for t in range(t_steps):
                step_rows[b, t] = next_slot
                next_slot += 1
    total_pool_slots = next_slot

    in_projs = [torch.randn(batch, t_steps, in_proj_dim, dtype=torch.bfloat16, device=device) * 0.5 for _ in range(num_layers)]
    conv_ws = [torch.randn(conv_dim, 4, dtype=torch.bfloat16, device=device) * 0.25 for _ in range(num_layers)]
    a_logs = [torch.randn(heads, dtype=torch.float32, device=device) * 0.3 for _ in range(num_layers)]
    dt_biases = [torch.randn(heads, dtype=torch.float32, device=device) * 0.3 for _ in range(num_layers)]
    o_norms = [torch.randn(gate_dim, dtype=torch.bfloat16, device=device) for _ in range(num_layers)]

    conv_inits = [torch.randn(total_pool_slots, 3, conv_dim, dtype=torch.bfloat16, device=device) * 0.5 for _ in range(num_layers)]
    ssm_inits = [torch.randn(total_pool_slots, heads, v_dim, k_dim, dtype=torch.float32, device=device) * 0.1 for _ in range(num_layers)]

    # Compact verify scratch buffers shared across all layers (fits in Region U).
    verify_raw_qkv = torch.empty(num_layers, batch, t_steps, conv_dim, dtype=torch.bfloat16, device=device)
    verify_decay = torch.empty(num_layers, batch, t_steps, heads, dtype=torch.bfloat16, device=device)
    verify_beta = torch.empty(num_layers, batch, t_steps, num_u * heads, dtype=torch.bfloat16, device=device)

    fused_convs = [c[:5].clone() for c in conv_inits]
    fused_ssms = [s[:5].clone() for s in ssm_inits]
    ref_convs = [c.clone() for c in conv_inits]
    ref_ssms = [s.clone() for s in ssm_inits]

    for l_idx in range(num_layers):
        # 1. Run read-only 4-in-1 verify and assert state pools are strictly untouched.
        fused_out = torch.empty(batch, t_steps, gate_dim, dtype=torch.bfloat16, device=device)
        fused = PreparedFusedGdpDecode(
            in_projs[l_idx],
            conv_ws[l_idx],
            a_logs[l_idx],
            dt_biases[l_idx],
            o_norms[l_idx],
            fused_convs[l_idx],
            fused_ssms[l_idx],
            init_idx,
            fused_out,
            read_only_state=True,
            verify_raw_qkv=verify_raw_qkv[l_idx],
            verify_decay=verify_decay[l_idx],
            verify_beta=verify_beta[l_idx],
            lower_bound=lower_bound,
        )
        fused()
        torch.cuda.synchronize()
        torch.testing.assert_close(fused_convs[l_idx], conv_inits[l_idx][:5], rtol=0.0, atol=0.0)
        torch.testing.assert_close(fused_ssms[l_idx], ssm_inits[l_idx][:5], rtol=0.0, atol=0.0)

        # 2. Run reference 3-kernel pipeline with per-token rollback snapshots.
        q_buf = torch.empty(batch, t_steps, heads, k_dim, dtype=torch.bfloat16, device=device)
        k_buf = torch.empty(batch, t_steps, num_u, heads, k_dim, dtype=torch.bfloat16, device=device)
        v_buf = torch.empty(batch, t_steps, num_u, heads, v_dim, dtype=torch.bfloat16, device=device)
        b_buf = torch.empty(batch, t_steps, num_u, heads, dtype=torch.bfloat16, device=device)
        raw_out = torch.zeros(batch, t_steps, heads, v_dim, dtype=torch.bfloat16, device=device)
        ref_out = torch.empty(batch * t_steps, gate_dim, dtype=torch.bfloat16, device=device)

        prep = PreparedGdpDecodePrep(
            in_projs[l_idx][:, :, :conv_dim],
            conv_ws[l_idx],
            ref_convs[l_idx],
            init_idx,
            q_buf,
            k_buf,
            v_buf,
            conv_step_indices=step_rows,
            beta_in=in_projs[l_idx][:, :, conv_dim + gate_dim + heads :],
            beta_out=b_buf,
        )
        core = Sm103GdpDecodeMtp(
            q_buf,
            k_buf,
            v_buf,
            ref_ssms[l_idx],
            init_idx,
            a_logs[l_idx],
            in_projs[l_idx][:, :, conv_dim + gate_dim : conv_dim + gate_dim + heads],
            dt_biases[l_idx],
            b_buf,
            raw_out,
            ssm_state_indices=step_rows,
            lower_bound=lower_bound,
        )
        gn = PreparedGatedRmsNorm(
            raw_out.view(batch * t_steps, gate_dim),
            in_projs[l_idx][:, :, conv_dim : conv_dim + gate_dim].reshape(batch * t_steps, gate_dim),
            o_norms[l_idx],
            ref_out,
            group_size=v_dim,
        )
        prep()
        core()
        gn()
        torch.cuda.synchronize()

        torch.testing.assert_close(fused_out.view(batch * t_steps, gate_dim), ref_out, rtol=2e-2, atol=2e-2)

        # Reference rollback commit: copy step (count - 1) into live row when count > 0.
        for b in range(batch):
            if live_slots[b] >= 0 and counts_list[b] > 0:
                src_slot = int(step_rows[b, counts_list[b] - 1].item())
                ref_convs[l_idx][live_slots[b]].copy_(ref_convs[l_idx][src_slot])
                ref_ssms[l_idx][live_slots[b]].copy_(ref_ssms[l_idx][src_slot])

    # 3. Advance ALL layers in ONE single CUDA-graph-captured PreparedGdpStateAdvance launch!
    adv = PreparedGdpStateAdvance(
        fused_convs,
        fused_ssms,
        conv_ws,
        a_logs,
        dt_biases,
        verify_raw_qkv,
        verify_decay,
        verify_beta,
        state_rows=init_idx,
        counts=counts,
        lower_bound=lower_bound,
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        adv()
    torch.cuda.synchronize()

    # Reset live states and replay captured advance graph once, checking 0 allocations.
    for l_idx in range(num_layers):
        fused_convs[l_idx].copy_(conv_inits[l_idx][:5])
        fused_ssms[l_idx].copy_(ssm_inits[l_idx][:5])
    alloc_before = torch.cuda.memory_allocated(device)
    g.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated(device) == alloc_before

    for l_idx in range(num_layers):
        torch.testing.assert_close(fused_convs[l_idx], ref_convs[l_idx][:5], rtol=0.0, atol=0.0)
        ssm_diff = (fused_ssms[l_idx] - ref_ssms[l_idx][:5]).abs()
        assert ssm_diff.max().item() <= 1e-3, f"Layer {l_idx} FP32 S max diff {ssm_diff.max().item()} exceeded 1e-3"
        assert ssm_diff.quantile(0.999).item() <= 1e-5, (
            f"Layer {l_idx} FP32 S p99.9 diff {ssm_diff.quantile(0.999).item()} exceeded 1e-5"
        )

        # Also assert exact bit-for-bit (0.0) agreement against PreparedFusedGdpDecode(read_only_state=False)
        # run for each row's exact accepted count (count in 0..4).
        for b in range(batch):
            slot = live_slots[b]
            cnt = counts_list[b]
            if slot < 0:
                continue
            if cnt == 0:
                torch.testing.assert_close(fused_convs[l_idx][slot], conv_inits[l_idx][slot], rtol=0.0, atol=0.0)
                torch.testing.assert_close(fused_ssms[l_idx][slot], ssm_inits[l_idx][slot], rtol=0.0, atol=0.0)
            else:
                chk_conv = conv_inits[l_idx][:5].clone()
                chk_ssm = ssm_inits[l_idx][:5].clone()
                chk_out = torch.empty(1, cnt, gate_dim, dtype=torch.bfloat16, device=device)
                chk_idx = torch.tensor([slot], dtype=torch.int32, device=device)
                PreparedFusedGdpDecode(
                    in_projs[l_idx][b : b + 1, :cnt, :].contiguous(),
                    conv_ws[l_idx],
                    a_logs[l_idx],
                    dt_biases[l_idx],
                    o_norms[l_idx],
                    chk_conv,
                    chk_ssm,
                    chk_idx,
                    chk_out,
                    read_only_state=False,
                    lower_bound=lower_bound,
                )()
                torch.cuda.synchronize()
                torch.testing.assert_close(fused_convs[l_idx][slot], chk_conv[slot], rtol=0.0, atol=0.0)
                torch.testing.assert_close(fused_ssms[l_idx][slot], chk_ssm[slot], rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# Task 4: PreparedWideResidualStep fused init_from_embeddings + fused ln1 + MXFP8
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("hidden", [3072, 5632])
@pytest.mark.parametrize("rows", [1, 4, 129])
def test_wide_residual_init_from_embeddings_and_fused_ln1(hidden: int, rows: int) -> None:
    device = _require_sm103()
    torch.manual_seed(505 + hidden + rows)
    num_streams = 3

    # 1. init_from_embeddings + read1 + read2 + fused ln1 (BF16 + MXFP8) in one launch.
    emb = torch.randn(rows, hidden, dtype=torch.bfloat16, device=device)
    streams = torch.empty(rows, num_streams * hidden, dtype=torch.bfloat16, device=device)
    new_streams = torch.empty_like(streams)
    r_logit1 = torch.randn(num_streams, dtype=torch.bfloat16, device=device)
    r_logit2 = torch.randn(num_streams, dtype=torch.bfloat16, device=device)
    w1 = torch.randn(hidden, dtype=torch.bfloat16, device=device)
    w2 = torch.randn(hidden, dtype=torch.bfloat16, device=device)
    ln1_w = torch.randn(hidden, dtype=torch.bfloat16, device=device)
    ln1_b = torch.randn(hidden, dtype=torch.bfloat16, device=device)

    out1 = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
    out2 = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
    q1 = torch.empty(rows, hidden, dtype=torch.float8_e4m3fn, device=device)
    sf1 = torch.full(swizzled_mxfp8_scale_shape(rows, hidden), 77, dtype=torch.uint8, device=device)
    ln1_out = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
    ln1_q = torch.empty(rows, hidden, dtype=torch.float8_e4m3fn, device=device)
    ln1_sf = torch.full(swizzled_mxfp8_scale_shape(rows, hidden), 77, dtype=torch.uint8, device=device)

    step = PreparedWideResidualStep(
        streams,
        num_streams=num_streams,
        hidden_size=hidden,
        new_streams=new_streams,
        init_from_embeddings=emb,
        read_logit1=r_logit1,
        weight1=w1,
        out1=out1,
        q1=q1,
        scale1=sf1,
        eps1=1e-5,
        ln1_weight=ln1_w,
        ln1_bias=ln1_b,
        ln1_out=ln1_out,
        ln1_q_out=ln1_q,
        ln1_scale_out=ln1_sf,
        ln1_eps=1e-6,
        read_logit2=r_logit2,
        weight2=w2,
        out2=out2,
        eps2=1e-5,
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_allocated(device)
    g.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated(device) == alloc_before

    # Reference: broadcast embeddings into all 3 streams, compute read1/read2 RMSNorm + LayerNorm.
    ref_streams = emb.repeat(1, num_streams)
    torch.testing.assert_close(new_streams, ref_streams, rtol=0.0, atol=0.0)

    f1 = torch.sigmoid(r_logit1.float()).to(torch.bfloat16).float()
    mix1 = (ref_streams.view(rows, num_streams, hidden).float() * f1[None, :, None]).sum(dim=1).to(torch.bfloat16).float()
    ref_out1 = (mix1 * torch.rsqrt((mix1 * mix1).mean(dim=-1, keepdim=True) + 1e-5) * w1.float()).to(torch.bfloat16)
    torch.testing.assert_close(out1, ref_out1, rtol=2e-2, atol=2e-2)

    f2 = torch.sigmoid(r_logit2.float()).to(torch.bfloat16).float()
    mix2 = (ref_streams.view(rows, num_streams, hidden).float() * f2[None, :, None]).sum(dim=1).to(torch.bfloat16).float()
    ref_out2 = (mix2 * torch.rsqrt((mix2 * mix2).mean(dim=-1, keepdim=True) + 1e-5) * w2.float()).to(torch.bfloat16)
    torch.testing.assert_close(out2, ref_out2, rtol=2e-2, atol=2e-2)

    # LayerNorm(out1, ln1_w, ln1_b, eps=1e-6)
    x_ln = ref_out1.float()
    mean = x_ln.mean(dim=-1, keepdim=True)
    centered = x_ln - mean
    var = (centered * centered).mean(dim=-1, keepdim=True)
    ref_ln1 = (centered * torch.rsqrt(var + 1e-6) * ln1_w.float() + ln1_b.float()).to(torch.bfloat16)
    torch.testing.assert_close(ln1_out, ref_ln1, rtol=2e-2, atol=2e-2)

    # Verify MXFP8 dequantization for both q1 and ln1_q, and zero-filled padding scales.
    sf1_unswizzled = _unswizzle_mxfp8_scales(sf1, rows, hidden)
    deq1 = _dequant_mxfp8(q1, sf1_unswizzled)
    torch.testing.assert_close(deq1, out1.float(), rtol=0.15, atol=0.15)

    ln1_sf_unswizzled = _unswizzle_mxfp8_scales(ln1_sf, rows, hidden)
    deq_ln1 = _dequant_mxfp8(ln1_q, ln1_sf_unswizzled)
    torch.testing.assert_close(deq_ln1, ln1_out.float(), rtol=0.15, atol=0.15)

    padded_rows = ((rows + 127) // 128) * 128
    if padded_rows > rows:
        sf1_all = _unswizzle_mxfp8_scales(sf1, padded_rows, hidden)
        ln1_sf_all = _unswizzle_mxfp8_scales(ln1_sf, padded_rows, hidden)
        assert (sf1_all[rows:] == 0).all()
        assert (ln1_sf_all[rows:] == 0).all()


@pytest.mark.parametrize("hidden,inter", [(3072, 12288), (5632, 22528)])
def test_wide_residual_write_read_fused_ln1_prefill(hidden: int, inter: int) -> None:
    """Verify full write + extra_update + read1 + fused ln1 + read2 at prefill width (rows=256)."""
    device = _require_sm103()
    torch.manual_seed(606 + hidden)
    rows, num_streams = 256, 3

    streams = torch.randn(rows, num_streams * hidden, dtype=torch.bfloat16, device=device)
    new_streams = torch.empty_like(streams)
    update = torch.randn(rows, hidden, dtype=torch.bfloat16, device=device)
    extra = torch.randn(rows, hidden, dtype=torch.bfloat16, device=device)
    wl = torch.randn(num_streams, dtype=torch.bfloat16, device=device)
    rl = torch.randn(num_streams, dtype=torch.bfloat16, device=device)
    r1 = torch.randn(num_streams, dtype=torch.bfloat16, device=device)
    w1 = torch.randn(hidden, dtype=torch.bfloat16, device=device)
    ln1_w = torch.randn(hidden, dtype=torch.bfloat16, device=device)
    ln1_b = torch.randn(hidden, dtype=torch.bfloat16, device=device)
    out1 = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
    ln1_out = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)

    step = PreparedWideResidualStep(
        streams,
        num_streams=num_streams,
        hidden_size=hidden,
        max_forget=0.1,
        new_streams=new_streams,
        update=update,
        extra_update=extra,
        write_logit=wl,
        retention_logit=rl,
        read_logit1=r1,
        weight1=w1,
        out1=out1,
        ln1_weight=ln1_w,
        ln1_bias=ln1_b,
        ln1_out=ln1_out,
        ln1_eps=1e-6,
    )
    step()
    torch.cuda.synchronize()

    upd_f = update.float() + extra.float()
    ws = torch.sigmoid(wl.float()) * 2.0
    ret = 1.0 - 0.1 * torch.sigmoid(-rl.float())
    ref_s = (
        streams.view(rows, num_streams, hidden).float() * ret[None, :, None]
        + upd_f[:, None, :] * ws[None, :, None]
    ).to(torch.bfloat16)
    torch.testing.assert_close(new_streams.view(rows, num_streams, hidden), ref_s, rtol=2e-2, atol=2e-2)

    f1 = torch.sigmoid(r1.float()).to(torch.bfloat16).float()
    mix1 = (ref_s.float() * f1[None, :, None]).sum(dim=1).to(torch.bfloat16).float()
    ref_out1 = (mix1 * torch.rsqrt((mix1 * mix1).mean(dim=-1, keepdim=True) + 1e-5) * w1.float()).to(torch.bfloat16)
    torch.testing.assert_close(out1, ref_out1, rtol=2e-2, atol=2e-2)

    x_ln = ref_out1.float()
    centered = x_ln - x_ln.mean(dim=-1, keepdim=True)
    ref_ln1 = (centered * torch.rsqrt((centered * centered).mean(dim=-1, keepdim=True) + 1e-6) * ln1_w.float() + ln1_b.float()).to(torch.bfloat16)
    torch.testing.assert_close(ln1_out, ref_ln1, rtol=2e-2, atol=2e-2)

    # Also verify PreparedClampedReLU2 BF16 and MXFP8 paths.
    x_act = torch.randn(rows, inter, dtype=torch.bfloat16, device=device) * 4.0
    y_act = torch.empty_like(x_act)
    q_act = torch.empty(rows, inter, dtype=torch.float8_e4m3fn, device=device)
    sf_act = torch.empty(swizzled_mxfp8_scale_shape(rows, inter), dtype=torch.uint8, device=device)
    act_bf16 = PreparedClampedReLU2(x_act, clamp_scale=16.0, out=y_act)
    act_fp8 = PreparedClampedReLU2(x_act, clamp_scale=16.0, q_out=q_act, scale_out=sf_act)
    act_bf16()
    act_fp8()
    torch.cuda.synchronize()

    ref_act = torch.relu(16.0 * torch.tanh(x_act.float() / 16.0)).square().to(torch.bfloat16)
    torch.testing.assert_close(y_act, ref_act, rtol=2e-2, atol=2e-2)
    deq_act = _dequant_mxfp8(q_act, _unswizzle_mxfp8_scales(sf_act, rows, inter))
    torch.testing.assert_close(deq_act, ref_act.float(), rtol=0.15, atol=0.25)
