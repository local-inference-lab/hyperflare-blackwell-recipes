# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, specialization, compilation, and CUDAGraph tests for GLM-5.4 loop ops."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components import loop_gate, swa_slot_builder
from hyperflare_recipes.components.loop_gate import (
    DEFAULT_LOOP_GATE_EPS,
    PreparedLoopDampGate,
    apply_loop_damp_residual,
    compute_loop_gate_beta,
)
from hyperflare_recipes.components.swa_slot_builder import (
    DEFAULT_SWA_WINDOW,
    PreparedSwaSlotBuilder,
    build_swa_slots,
)
from tests.components._triton_test_support import assert_cuda_graph_zero_alloc_replay


def _require_cuda() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires assigned CUDA device (FLARE_RUN_CUDA_TESTS=1)")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    return torch.device("cuda:0")


def _triton_cache_entries(kernel, device_index: int = 0) -> list[str]:
    entry = kernel.device_caches.get(device_index)
    if entry is None:
        return []
    return list(entry[0].keys())


def _reference_loop_gate_pytorch(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference matching GlmLoopTextModel (F.rms_norm + F.linear + sigmoid + residual blend)."""
    hidden_size = cycle_input.shape[-1]
    gate_input = F.rms_norm(cycle_input, (hidden_size,))
    beta = torch.sigmoid(F.linear(gate_input, weight, bias))
    out = cycle_input + beta * (cycle_output - cycle_input)
    return beta, out


def _reference_loop_gate_fp32(
    cycle_input: torch.Tensor,
    cycle_output: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    eps: float = DEFAULT_LOOP_GATE_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 mathematical reference for fused loop gate beta and residual blend."""
    x_in = cycle_input.float()
    x_out = cycle_output.float()
    w = weight.reshape(1, -1).float()
    b = bias.float()
    rstd = torch.rsqrt((x_in * x_in).mean(dim=-1, keepdim=True) + eps)
    beta = torch.sigmoid(F.linear(x_in * rstd, w, b))
    out = (x_in + beta * (x_out - x_in)).to(torch.bfloat16)
    return beta, out


def _reference_swa_slots(
    positions: torch.Tensor,
    requests: torch.Tensor,
    page_tables: torch.Tensor,
    *,
    page_size: int,
    window_size: int,
    max_window: int,
    ring_capacity: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU reference for causal sliding-window physical KV slot addressing."""
    pos_list = positions.detach().to("cpu", dtype=torch.int64).tolist()
    req_list = requests.detach().to("cpu", dtype=torch.int64).tolist()
    pt_list = page_tables.detach().to("cpu", dtype=torch.int32).tolist()
    max_requests = len(pt_list)
    max_pages = len(pt_list[0])
    tokens = len(pos_list)

    indices = torch.full((tokens, max_window), -1, dtype=torch.int32)
    lengths = torch.zeros((tokens,), dtype=torch.int32)
    for row in range(tokens):
        pos = pos_list[row]
        req = req_list[row]
        if pos < 0 or req < 0 or req >= max_requests:
            continue
        start = max(0, pos - window_size + 1)
        count = pos - start + 1
        lengths[row] = count
        pt_row = pt_list[req]
        for k in range(count):
            p = start + k
            mapped = (p % ring_capacity) if ring_capacity > 0 else p
            page_idx = mapped // page_size
            page_off = mapped % page_size
            if 0 <= page_idx < max_pages:
                page_id = pt_row[page_idx]
                if page_id >= 0:
                    indices[row, k] = page_id * page_size + page_off
    return indices.to(positions.device), lengths.to(positions.device)


def _make_randomized_page_tables(
    max_requests: int,
    max_pages: int,
    device: torch.device,
    *,
    seed: int,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total = max_requests * max_pages
    perm = torch.randperm(total, generator=gen, dtype=torch.int32)
    return perm.view(max_requests, max_pages).to(device)


# ---------------------------------------------------------------------------
# CPU input-validation contract tests (always runnable without GPU)
# ---------------------------------------------------------------------------


def test_loop_gate_input_validation_cpu():
    w = torch.zeros((1, 256), dtype=torch.bfloat16)
    b = torch.zeros((1,), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA"):
        PreparedLoopDampGate(w, b, warmup=False)
    with pytest.raises(ValueError, match="eps"):
        compute_loop_gate_beta(torch.zeros((2, 256), dtype=torch.bfloat16), w, b, eps=0.0)
    with pytest.raises(ValueError, match="eps"):
        compute_loop_gate_beta(torch.zeros((2, 256), dtype=torch.bfloat16), w, b, eps=-1e-6)
    with pytest.raises(ValueError, match="beta_dtype"):
        compute_loop_gate_beta(torch.zeros((2, 256), dtype=torch.bfloat16), w, b, beta_dtype=torch.float16)


def test_swa_slot_builder_input_validation_cpu():
    with pytest.raises(ValueError, match="page_size"):
        PreparedSwaSlotBuilder(page_size=0, window_size=128, warmup=False)
    with pytest.raises(ValueError, match="window_size"):
        PreparedSwaSlotBuilder(page_size=64, window_size=0, warmup=False)
    with pytest.raises(ValueError, match="ring_capacity"):
        PreparedSwaSlotBuilder(page_size=64, window_size=128, ring_capacity=64, warmup=False)
    with pytest.raises(ValueError, match="max_window"):
        PreparedSwaSlotBuilder(page_size=64, window_size=128, max_window=64, warmup=False)
    with pytest.raises(ValueError, match="CUDA"):
        PreparedSwaSlotBuilder(page_size=64, window_size=128, device="cpu", warmup=False)
    with pytest.raises(ValueError, match="CUDA"):
        build_swa_slots(
            torch.zeros((4,), dtype=torch.int64),
            torch.zeros((4,), dtype=torch.int32),
            torch.zeros((2, 4), dtype=torch.int32),
            page_size=64,
            window_size=128,
        )


# ---------------------------------------------------------------------------
# Loop damping gate CUDA tests
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_loop_gate_default_eps_matches_pytorch_rms_norm_cuda():
    """DEFAULT_LOOP_GATE_EPS matches PyTorch F.rms_norm default eps across tiny BF16 scales."""
    device = _require_cuda()
    assert DEFAULT_LOOP_GATE_EPS == float(torch.finfo(torch.float32).eps)
    for magnitude in (0.0, 1e-6, 1e-5, 1e-4, 5e-4, 1e-3, 1e-2):
        x = torch.full((4, 6144), magnitude, dtype=torch.bfloat16, device=device)
        w = torch.ones((1, 6144), dtype=torch.bfloat16, device=device) * (1.0 / 6144.0)
        b = torch.tensor([0.125], dtype=torch.bfloat16, device=device)
        beta = compute_loop_gate_beta(x, w, b, beta_dtype=torch.float32)
        ref_beta_bf16 = torch.sigmoid(F.linear(F.rms_norm(x, (6144,)), w, b))
        ref_beta_fp32, _ = _reference_loop_gate_fp32(x, x, w, b)
        assert torch.isfinite(beta).all()
        torch.testing.assert_close(beta, ref_beta_fp32, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(beta.to(torch.bfloat16), ref_beta_bf16, rtol=1e-2, atol=1e-2)


@torch.no_grad()
@pytest.mark.parametrize("hidden_size", [256, 6144])
@pytest.mark.parametrize("tokens", [1, 17, 128, 4096])
@pytest.mark.parametrize("beta_dtype", [torch.float32, torch.bfloat16])
def test_prepared_loop_damp_gate_parity_and_inplace_alias_cuda(hidden_size, tokens, beta_dtype):
    """PreparedLoopDampGate matches PyTorch reference and supports in-place cycle_output aliasing."""
    device = _require_cuda()
    torch.manual_seed(1009 + hidden_size + tokens * 13 + (1 if beta_dtype == torch.bfloat16 else 0))

    cycle_input = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device) * 1.5
    cycle_output = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device) * 1.5
    weight = torch.randn((1, hidden_size), dtype=torch.bfloat16, device=device) * (hidden_size ** -0.5)
    bias = torch.randn((1,), dtype=torch.bfloat16, device=device) * 0.5

    out_beta_buf = torch.empty((tokens, 1), dtype=beta_dtype, device=device)
    out_buf = torch.empty((tokens, hidden_size), dtype=torch.bfloat16, device=device)
    gate = PreparedLoopDampGate(
        weight,
        bias,
        beta_dtype=beta_dtype,
        out_beta=out_beta_buf,
        out=out_buf,
    )

    beta = gate.compute_beta(cycle_input)
    assert beta is out_beta_buf
    out = gate.apply_residual(cycle_input, cycle_output, beta)
    assert out is out_buf

    # In-place aliasing out is cycle_output must match disjoint output bit-for-bit.
    aliased_output = cycle_output.clone()
    out_inplace = gate.apply_residual(cycle_input, aliased_output, beta, inplace=True)
    assert out_inplace is aliased_output
    assert torch.equal(out_inplace, out)

    # Direct 4-arg helper with out aliasing cycle_output (via distinct view with identical storage).
    aliased_view_base = cycle_output.clone()
    out_view = apply_loop_damp_residual(cycle_input, aliased_view_base, beta, aliased_view_base[:])
    assert torch.equal(out_view, out)

    # Functional mode produces bit-identical results without caller-owned buffers.
    gate.functional()
    beta_func = gate.compute_beta(cycle_input)
    out_func = gate.apply_residual(cycle_input, cycle_output, beta_func)
    assert beta_func is not out_beta_buf and out_func is not out_buf
    assert torch.equal(beta_func, beta)
    assert torch.equal(out_func, out)

    ref_beta_pt, ref_out_pt = _reference_loop_gate_pytorch(cycle_input, cycle_output, weight, bias)
    ref_beta_f32, ref_out_f32 = _reference_loop_gate_fp32(cycle_input, cycle_output, weight, bias)

    assert torch.isfinite(beta).all()
    assert torch.isfinite(out).all()
    if beta_dtype == torch.float32:
        torch.testing.assert_close(beta, ref_beta_f32, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(out, ref_out_f32, rtol=1e-2, atol=1e-2)
    else:
        torch.testing.assert_close(beta, ref_beta_f32.to(torch.bfloat16), rtol=1e-2, atol=1e-2)
        ref_out_f32_bf16_beta = (
            cycle_input.float() + ref_beta_f32.to(torch.bfloat16).float() * (cycle_output.float() - cycle_input.float())
        ).to(torch.bfloat16)
        torch.testing.assert_close(out, ref_out_f32_bf16_beta, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(beta.float(), ref_beta_pt.float(), rtol=2e-2, atol=2e-2)
    # Eager BF16 PyTorch rounds (cycle_output - cycle_input), beta * diff, and the sum in BF16.
    torch.testing.assert_close(out, ref_out_pt, rtol=2e-2, atol=8e-2)
    rel_l2 = (out.float() - ref_out_pt.float()).norm() / ref_out_pt.float().norm().clamp_min(1e-6)
    assert rel_l2.item() <= 5e-3


@torch.no_grad()
def test_loop_gate_inactive_and_edge_rows_no_nan_cuda():
    """Zero inactive rows, poisoned non-finite rows, and beta endpoints produce no NaNs."""
    device = _require_cuda()
    torch.manual_seed(2027)
    tokens, hidden_size = 8, 6144

    cycle_input = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device)
    cycle_output = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device)
    weight = torch.randn((1, hidden_size), dtype=torch.bfloat16, device=device) * (hidden_size ** -0.5)
    bias = torch.tensor([-0.25], dtype=torch.bfloat16, device=device)

    # Rows 2 and 5 are zeroed inactive rows; row 6 has poisoned Inf/NaN input.
    cycle_input[2].zero_()
    cycle_output[2].zero_()
    cycle_input[5].zero_()
    cycle_output[5].zero_()
    cycle_input[6].fill_(float("inf"))
    cycle_input[6, 0] = float("nan")

    gate = PreparedLoopDampGate(weight, bias, beta_dtype=torch.float32)
    beta = gate.compute_beta(cycle_input)
    expected_zero_beta = torch.sigmoid(bias.float())

    assert torch.isfinite(beta).all()
    torch.testing.assert_close(beta[2], expected_zero_beta, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(beta[5], expected_zero_beta, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(beta[6], expected_zero_beta, rtol=1e-6, atol=1e-6)

    # Zero inactive rows stay exact zero through exit residual blend.
    cycle_input[6].zero_()
    cycle_output[6].zero_()
    out = gate.apply_residual(cycle_input, cycle_output, beta)
    assert torch.isfinite(out).all()
    assert (out[2] == 0).all()
    assert (out[5] == 0).all()
    assert (out[6] == 0).all()

    # Exact beta=0 and beta=1 endpoints avoid 0 * inf or inf - inf NaNs.
    endpoint_beta = torch.tensor([[0.0], [1.0]], dtype=torch.float32, device=device)
    ep_in = torch.zeros((2, 256), dtype=torch.bfloat16, device=device)
    ep_out = torch.ones((2, 256), dtype=torch.bfloat16, device=device)
    ep_out[0].fill_(float("inf"))
    ep_in[1].fill_(float("inf"))
    ep_res = apply_loop_damp_residual(ep_in, ep_out, endpoint_beta)
    assert (ep_res[0] == 0.0).all()
    assert (ep_res[1] == 1.0).all()

    # Zero-token tensors exit cleanly without launching a 0-CTA grid.
    empty_in = torch.empty((0, hidden_size), dtype=torch.bfloat16, device=device)
    empty_beta = gate.compute_beta(empty_in)
    empty_out = gate.apply_residual(empty_in, empty_in, empty_beta)
    assert empty_beta.shape == (0, 1) and empty_out.shape == (0, hidden_size)

    # Partially overlapping out slice is rejected cleanly.
    buf = torch.zeros((4, 256), dtype=torch.bfloat16, device=device)
    small_beta = torch.full((2, 1), 0.5, dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="partially overlap"):
        apply_loop_damp_residual(buf[0:2], buf[1:3], small_beta, buf[2:4])


@torch.no_grad()
def test_loop_gate_single_cubin_across_hidden_and_tokens_cuda():
    """Both loop gate Triton kernels compile 1 cubin per beta_dtype across D=(256, 6144) and T=1..4096."""
    device = _require_cuda()
    beta_kernel = loop_gate._loop_gate_beta_kernel
    res_kernel = loop_gate._loop_damp_residual_kernel

    beta_kernel.device_caches.clear()
    res_kernel.device_caches.clear()

    for hidden_size in (256, 6144):
        w = torch.randn((1, hidden_size), dtype=torch.bfloat16, device=device) * (hidden_size ** -0.5)
        b = torch.randn((1,), dtype=torch.bfloat16, device=device) * 0.25
        gate = PreparedLoopDampGate(w, b, beta_dtype=torch.float32)
        for tokens in (1, 17, 128, 4096):
            x_in = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device)
            x_out = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device)
            beta = gate.compute_beta(x_in)
            gate.apply_residual(x_in, x_out, beta)
            gate.apply_residual(x_in, x_out, beta, inplace=True)

    assert len(_triton_cache_entries(beta_kernel)) == 1
    assert len(_triton_cache_entries(res_kernel)) == 1

    # Adding BF16 beta adds strictly 1 specialization per kernel across both hidden sizes.
    for hidden_size in (256, 6144):
        w = torch.randn((1, hidden_size), dtype=torch.bfloat16, device=device) * (hidden_size ** -0.5)
        b = torch.randn((1,), dtype=torch.bfloat16, device=device) * 0.25
        gate_bf16 = PreparedLoopDampGate(w, b, beta_dtype=torch.bfloat16)
        x_in = torch.randn((17, hidden_size), dtype=torch.bfloat16, device=device)
        x_out = torch.randn((17, hidden_size), dtype=torch.bfloat16, device=device)
        beta = gate_bf16.compute_beta(x_in)
        gate_bf16.apply_residual(x_in, x_out, beta)

    assert len(_triton_cache_entries(beta_kernel)) == 2
    assert len(_triton_cache_entries(res_kernel)) == 2


@torch.no_grad()
@pytest.mark.parametrize("hidden_size,tokens,inplace", [(256, 1, False), (6144, 17, True), (6144, 4096, False)])
def test_loop_gate_cudagraph_capture_and_zero_alloc_replay_cuda(hidden_size, tokens, inplace):
    """PreparedLoopDampGate captures as 2 graph nodes and replays with zero GPU allocations."""
    device = _require_cuda()
    from cuda.bindings import driver

    torch.manual_seed(3037 + hidden_size + tokens)
    cycle_input = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device)
    cycle_output = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device)
    cycle_output_initial = cycle_output.clone()
    weight = torch.randn((1, hidden_size), dtype=torch.bfloat16, device=device) * (hidden_size ** -0.5)
    bias = torch.randn((1,), dtype=torch.bfloat16, device=device) * 0.25
    out_beta = torch.empty((tokens, 1), dtype=torch.float32, device=device)
    out = None if inplace else torch.empty((tokens, hidden_size), dtype=torch.bfloat16, device=device)

    gate = PreparedLoopDampGate(weight, bias, out_beta=out_beta, out=out)

    expected_beta = compute_loop_gate_beta(cycle_input, weight, bias, beta_dtype=torch.float32)
    expected_out = apply_loop_damp_residual(cycle_input, cycle_output_initial, expected_beta)

    def run_once():
        beta = gate.compute_beta(cycle_input)
        gate.apply_residual(cycle_input, cycle_output, beta, inplace=inplace)

    def reset_buffers():
        out_beta.fill_(-1.0)
        if inplace:
            cycle_output.copy_(cycle_output_initial)
        else:
            assert out is not None
            out.zero_()

    target_out = cycle_output if inplace else out
    assert target_out is not None
    assert_cuda_graph_zero_alloc_replay(
        run_once,
        outputs=(out_beta, target_out),
        reset=reset_buffers,
        check_determinism=True,
    )
    assert torch.equal(out_beta, expected_beta)
    assert torch.equal(target_out, expected_out)

    # Verify exact node count (2 kernels) and live input mutation updates on replay.
    reset_buffers()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        run_once()
    try:
        status, _, count = driver.cuGraphGetNodes(graph.raw_cuda_graph())
        assert status == driver.CUresult.CUDA_SUCCESS
        assert count == 2

        updated_in = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device)
        updated_out_src = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device)
        cycle_input.copy_(updated_in)
        cycle_output.copy_(updated_out_src)
        graph.replay()
        torch.cuda.synchronize()

        ref_beta = compute_loop_gate_beta(updated_in, weight, bias, beta_dtype=torch.float32)
        ref_out = apply_loop_damp_residual(updated_in, updated_out_src, ref_beta)
        assert torch.equal(out_beta, ref_beta)
        assert torch.equal(target_out, ref_out)
    finally:
        graph.reset()


@torch.no_grad()
def test_loop_gate_torch_compile_and_storage_backend_cuda():
    """Loop gate custom ops compile with torch.compile(fullgraph=True) and Helios StorageBackend."""
    device = _require_cuda()
    from ignition.preparation.aot import StorageBackend

    torch.manual_seed(4049)
    tokens, hidden_size = 17, 256
    w = torch.randn((1, hidden_size), dtype=torch.bfloat16, device=device) * (hidden_size ** -0.5)
    b = torch.randn((1,), dtype=torch.bfloat16, device=device) * 0.25
    x_in = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device)
    x_out = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device)
    gate = PreparedLoopDampGate(w, b, beta_dtype=torch.float32)

    def fn_disjoint(a, c):
        beta = gate.compute_beta(a)
        return beta, gate.apply_residual(a, c, beta)

    def fn_inplace(a, c):
        beta = gate.compute_beta(a)
        buf = c.clone()
        gate.apply_residual(a, buf, beta, inplace=True)
        return beta, buf

    eager_b, eager_o = fn_disjoint(x_in, x_out)
    for backend in ("inductor", StorageBackend):
        b1, o1 = torch.compile(fn_disjoint, backend=backend, fullgraph=True, dynamic=False)(x_in, x_out)
        b2, o2 = torch.compile(fn_inplace, backend=backend, fullgraph=True, dynamic=False)(x_in, x_out)
        assert torch.equal(b1, eager_b) and torch.equal(o1, eager_o)
        assert torch.equal(b2, eager_b) and torch.equal(o2, eager_o)


@torch.no_grad()
def test_loop_gate_aliasing_self_overlap_direct_custom_ops_and_compile_cuda():
    """Aliasing, self-overlap, and lazy-view guards hold across eager, direct custom ops, and torch.compile."""
    device = _require_cuda()
    torch.manual_seed(4101)
    tokens, hidden_size = 4, 256

    buf = torch.randn((tokens + 1, hidden_size), dtype=torch.bfloat16, device=device)
    w = torch.randn((1, hidden_size), dtype=torch.bfloat16, device=device) * (hidden_size**-0.5)
    b = torch.randn((1,), dtype=torch.bfloat16, device=device) * 0.25
    beta = torch.full((tokens, 1), 0.35, dtype=torch.float32, device=device)

    # 1. compute_loop_gate_beta rejects out_beta overlapping cycle_input, weight, or bias (including mixed dtype).
    # Direct view onto first row of buf as FP32 [1, 1]: shares exact storage with buf[0, :2].
    beta_in_alias = buf[0:1, :2].view(torch.float32).view(1, 1)
    with pytest.raises(ValueError, match="overlap cycle_input"):
        compute_loop_gate_beta(buf[0:1], w, b, beta_in_alias)
    with pytest.raises(ValueError, match="overlap weight"):
        compute_loop_gate_beta(buf[0:1], w, b, w[:, :1])
    with pytest.raises(ValueError, match="overlap bias"):
        compute_loop_gate_beta(buf[0:1], w, b, b.view(1, 1))
    with pytest.raises(ValueError, match="overlap weight"):
        torch.ops.flare.loop_gate_beta.default(buf[0:1], w, b, w[:, :1], DEFAULT_LOOP_GATE_EPS)

    # 2. In-place fast paths must reject cross-row partial overlap with the other activation and beta overlap.
    x_part = buf[0:tokens]
    y_part = buf[1 : tokens + 1]
    with pytest.raises(ValueError, match="partially overlap cycle_input"):
        apply_loop_damp_residual(x_part, y_part, beta, out=y_part)
    with pytest.raises(ValueError, match="partially overlap cycle_output"):
        apply_loop_damp_residual(x_part, y_part, beta, out=x_part)
    with pytest.raises(ValueError, match="partially overlap cycle_input"):
        torch.ops.flare.loop_damp_residual_inplace.default(x_part, y_part, beta)
    with pytest.raises(ValueError, match="partially overlap cycle_output"):
        torch.ops.flare.loop_damp_residual_inplace_input.default(x_part, y_part, beta)

    beta_bf16_alias = y_part[0:1, :1]
    with pytest.raises(ValueError, match="overlap beta"):
        apply_loop_damp_residual(buf[0:1].clone(), y_part[0:1], beta_bf16_alias, out=y_part[0:1])

    # 3. Runtime guards reject partial overlap under both Inductor and aot_eager functionalization
    # without mutating destination storage on rejection.
    x_ok = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device)
    y_ok = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device)
    expected = apply_loop_damp_residual(x_ok, y_ok.clone(), beta)
    for backend in ("inductor", "aot_eager"):
        torch._dynamo.reset()

        def compiled_inplace(a, c, bt):
            return apply_loop_damp_residual(a, c, bt, out=c)

        compiled_fn = torch.compile(compiled_inplace, backend=backend, fullgraph=True, dynamic=False)
        got = compiled_fn(x_ok, y_ok.clone(), beta)
        assert torch.equal(got, expected)
        buf_snap = buf.clone()
        with pytest.raises(ValueError, match="partially overlap"):
            compiled_fn(x_part, y_part, beta)
        assert torch.equal(buf.view(torch.uint8), buf_snap.view(torch.uint8))

        # Distinct view sharing storage with input also rejected without mutation.
        torch._dynamo.reset()

        def compiled_out(a, c, bt, dst):
            return apply_loop_damp_residual(a, c, bt, out=dst)

        compiled_out_fn = torch.compile(compiled_out, backend=backend, fullgraph=True, dynamic=False)
        got_out = compiled_out_fn(x_ok, y_ok, beta, torch.empty_like(x_ok))
        assert torch.equal(got_out, expected)
        with pytest.raises(ValueError, match="partially overlap"):
            compiled_out_fn(x_part, y_ok, beta, y_part)
        assert torch.equal(buf.view(torch.uint8), buf_snap.view(torch.uint8))

        # Direct mutating custom ops reject aliased storage (both shared-storage views and distinct
        # DLPack wrappers covering the same CUDA memory) under both backends without mutating bytes.
        w_direct_snap = w.clone()
        w_dlpack_alias = torch.from_dlpack(w)
        assert w_dlpack_alias.data_ptr() == w.data_ptr()
        assert w_dlpack_alias.untyped_storage() is not w.untyped_storage()
        buf_dlpack_alias = torch.from_dlpack(buf)
        assert buf_dlpack_alias.data_ptr() == buf.data_ptr()
        assert buf_dlpack_alias.untyped_storage() is not buf.untyped_storage()
        y_part_dlpack = buf_dlpack_alias[1 : tokens + 1]

        torch._dynamo.reset()

        def direct_beta(a, wt, bs, dst_b):
            torch.ops.flare.loop_gate_beta.default(a, wt, bs, dst_b, DEFAULT_LOOP_GATE_EPS)
            return dst_b

        compiled_direct_beta = torch.compile(direct_beta, backend=backend, fullgraph=True, dynamic=False)
        compiled_direct_beta(x_ok[:1], w, b, torch.empty((1, 1), dtype=torch.bfloat16, device=device))
        with pytest.raises((ValueError, RuntimeError), match="overlap weight"):
            compiled_direct_beta(x_ok[:1], w, b, w[:, :1])
        assert torch.equal(w.view(torch.uint8), w_direct_snap.view(torch.uint8))
        with pytest.raises((ValueError, RuntimeError), match="overlap weight"):
            compiled_direct_beta(x_ok[:1], w, b, w_dlpack_alias[:, :1])
        assert torch.equal(w.view(torch.uint8), w_direct_snap.view(torch.uint8))

        for mode_name, direct_fn, call_ok, call_bad_shared, call_bad_dlpack in (
            (
                "disjoint",
                lambda a, c, bt, d: (torch.ops.flare.loop_damp_residual.default(a, c, bt, d), d)[1],
                (x_ok, y_ok, beta, torch.empty_like(x_ok)),
                (x_part, y_ok, beta, y_part),
                (x_part, y_ok, beta, y_part_dlpack),
            ),
            (
                "inplace",
                lambda a, c, bt: (torch.ops.flare.loop_damp_residual_inplace.default(a, c, bt), c)[1],
                (x_ok, y_ok.clone(), beta),
                (x_part, y_part, beta),
                (x_part, y_part_dlpack, beta),
            ),
            (
                "inplace_input",
                lambda a, c, bt: (torch.ops.flare.loop_damp_residual_inplace_input.default(a, c, bt), a)[1],
                (x_ok.clone(), y_ok, beta),
                (x_part, y_part, beta),
                (x_part, y_part_dlpack, beta),
            ),
        ):
            torch._dynamo.reset()
            compiled_direct = torch.compile(direct_fn, backend=backend, fullgraph=True, dynamic=False)
            compiled_direct(*call_ok)
            with pytest.raises((ValueError, RuntimeError), match="partially overlap"):
                compiled_direct(*call_bad_shared)
            assert torch.equal(buf.view(torch.uint8), buf_snap.view(torch.uint8)), mode_name
            with pytest.raises((ValueError, RuntimeError), match="partially overlap"):
                compiled_direct(*call_bad_dlpack)
            assert torch.equal(buf.view(torch.uint8), buf_snap.view(torch.uint8)), mode_name

    # 4. Self-overlapping writable outputs and lazy neg views are rejected; identical & disjoint padded views work.
    with pytest.raises(ValueError, match="self-overlap"):
        apply_loop_damp_residual(x_ok, y_ok, beta, out=y_ok[:1].expand(tokens, hidden_size))
    neg_x = torch._neg_view(x_ok)
    assert neg_x.is_neg()
    with pytest.raises(ValueError, match="negated or conjugated"):
        compute_loop_gate_beta(neg_x, w, b)
    with pytest.raises(ValueError, match="negated or conjugated"):
        torch.ops.flare.loop_gate_beta.default(neg_x, w, b, beta, DEFAULT_LOOP_GATE_EPS)

    # Contiguous transposed singleton-column beta [T, 1] with stride=(1, T) works end-to-end.
    beta_transposed = torch.empty((1, tokens), dtype=torch.float32, device=device).T
    assert beta_transposed.stride() == (1, tokens) and beta_transposed.is_contiguous()
    got_beta_t = compute_loop_gate_beta(x_ok, w, b, beta_transposed)
    assert got_beta_t is beta_transposed
    assert torch.equal(got_beta_t, compute_loop_gate_beta(x_ok, w, b))

    # Identical cycle_input == cycle_output == out is race-free and preserves x_ok.
    ident_buf = x_ok.clone()
    ident_out = apply_loop_damp_residual(ident_buf, ident_buf, beta, out=ident_buf)
    assert ident_out is ident_buf
    assert torch.equal(ident_out, x_ok)

    # Disjoint padded 2D views sharing one storage buffer succeed and match contiguous reference bit-for-bit.
    padded = torch.randn((tokens, hidden_size * 3), dtype=torch.bfloat16, device=device)
    p_in = padded[:, :hidden_size]
    p_out_src = padded[:, hidden_size : 2 * hidden_size]
    p_dst = padded[:, 2 * hidden_size :]
    got_padded = apply_loop_damp_residual(p_in, p_out_src, beta, out=p_dst)
    ref_padded = apply_loop_damp_residual(p_in.contiguous(), p_out_src.contiguous(), beta)
    assert got_padded is p_dst
    assert torch.equal(got_padded, ref_padded)

    # PreparedLoopDampGate protects persistent weight and bias from prepared and per-call output aliasing.
    with pytest.raises(ValueError, match="overlap weight"):
        PreparedLoopDampGate(w, b, out=w, warmup=False)
    with pytest.raises(ValueError, match="overlap bias"):
        PreparedLoopDampGate(w, b, out_beta=b.view(1, 1), warmup=False)
    shared_out = torch.empty((1, hidden_size), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="overlap out_beta"):
        PreparedLoopDampGate(w, b, out_beta=shared_out[:, :1], out=shared_out, warmup=False)
    gate = PreparedLoopDampGate(w, b, beta_dtype=torch.float32, warmup=False)
    with pytest.raises(ValueError, match="overlap weight"):
        gate.apply_residual(x_ok[:1], y_ok[:1], beta[:1], out=w)

    # Compiled PreparedLoopDampGate.apply_residual protects persistent weight/bias under both
    # Inductor and aot_eager functionalization, leaving protected weights byte-for-byte unchanged.
    w_snap = w.clone()
    for backend in ("inductor", "aot_eager"):
        torch._dynamo.reset()

        def compiled_prepared_residual(a, c, bt, dst):
            return gate.apply_residual(a, c, bt, out=dst)

        compiled_prep = torch.compile(
            compiled_prepared_residual, backend=backend, fullgraph=True, dynamic=False
        )
        ok_dst = torch.empty((1, hidden_size), dtype=torch.bfloat16, device=device)
        got_prep = compiled_prep(x_ok[:1], y_ok[:1], beta[:1], ok_dst)
        assert torch.equal(got_prep, apply_loop_damp_residual(x_ok[:1], y_ok[:1], beta[:1]))
        with pytest.raises((ValueError, RuntimeError), match="overlap weight"):
            compiled_prep(x_ok[:1], y_ok[:1], beta[:1], w[:])
        assert torch.equal(w.view(torch.uint8), w_snap.view(torch.uint8))

        # Compiled compute_loop_gate_beta rejects out_beta overlapping weight without mutating weight.
        torch._dynamo.reset()

        def compiled_beta_out(a, dst_beta):
            return compute_loop_gate_beta(a, w, b, dst_beta)

        compiled_beta_fn = torch.compile(
            compiled_beta_out, backend=backend, fullgraph=True, dynamic=False
        )
        ok_beta = torch.empty((1, 1), dtype=torch.bfloat16, device=device)
        got_beta = compiled_beta_fn(x_ok[:1], ok_beta)
        assert torch.equal(got_beta, compute_loop_gate_beta(x_ok[:1], w, b, beta_dtype=torch.bfloat16))
        with pytest.raises((ValueError, RuntimeError), match="overlap weight"):
            compiled_beta_fn(x_ok[:1], w[:, :1])
        assert torch.equal(w.view(torch.uint8), w_snap.view(torch.uint8))

    # Standalone make_fx(tracing_mode="fake", _allow_non_fake_inputs=True) and ignition compile_forward
    # support mixing concrete weights/buffers with fake arguments across PreparedLoopDampGate.compute_beta,
    # bound output buffers, and zero-arg closures, while default FakeTensorMode(allow_non_fake_inputs=False)
    # and escaped permissive FakeTensors outside their owning mode continue to reject mixed fake/concrete operands.
    from ignition.preparation.compilation import compile_forward
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    x_one = x_ok[:1].contiguous()
    y_one = y_ok[:1].contiguous()
    beta_one = beta[:1].contiguous()

    with FakeTensorMode(allow_non_fake_inputs=False):
        fake_x = torch.empty((1, hidden_size), dtype=torch.bfloat16, device=device)
        with pytest.raises(ValueError, match="FakeTensorMode"):
            gate.compute_beta(fake_x)

    with FakeTensorMode(allow_non_fake_inputs=True):
        escaped_x = torch.empty((1, hidden_size), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="FakeTensorMode"):
        gate.compute_beta(escaped_x)
    with pytest.raises(ValueError, match="FakeTensorMode"):
        compute_loop_gate_beta(escaped_x, w, b)

    # Eager mutations through PreparedLoopDampGate preserve PyTorch autograd version tracking
    # when a non-grad destination buffer was saved for backward.
    with torch.enable_grad():
        dst_saved = torch.randn((1, hidden_size), dtype=torch.bfloat16, device=device)
        p_res = torch.randn((1, hidden_size), dtype=torch.bfloat16, device=device, requires_grad=True)
        loss_res = (p_res * dst_saved).sum()
        v_dst_before = dst_saved._version
        gate.apply_residual(x_one, y_one, beta_one, out=dst_saved)
        assert dst_saved._version > v_dst_before
        with pytest.raises(RuntimeError, match="inplace operation"):
            loss_res.backward()

        beta_saved = torch.randn((1, 1), dtype=torch.float32, device=device)
        p_beta = torch.randn((1, 1), dtype=torch.float32, device=device, requires_grad=True)
        loss_beta = (p_beta * beta_saved).sum()
        v_beta_before = beta_saved._version
        gate.compute_beta(x_one, out_beta=beta_saved)
        assert beta_saved._version > v_beta_before
        with pytest.raises(RuntimeError, match="inplace operation"):
            loss_beta.backward()

        # Identical-storage aliases created via set_() have independent version counters; both
        # cycle_output and cycle_input in-place alias paths must increment the caller's out version.
        y_set_base = y_one.clone()
        dst_set_out = torch.empty(0, device=device, dtype=torch.bfloat16).set_(y_set_base)
        p_set_out = torch.randn_like(dst_set_out, requires_grad=True)
        loss_set_out = (p_set_out * dst_set_out).sum()
        v_set_out = dst_set_out._version
        gate.apply_residual(x_one, y_set_base, beta_one, out=dst_set_out)
        assert dst_set_out._version > v_set_out
        with pytest.raises(RuntimeError, match="inplace operation"):
            loss_set_out.backward()

        x_set_base = x_one.clone()
        dst_set_in = torch.empty(0, device=device, dtype=torch.bfloat16).set_(x_set_base)
        p_set_in = torch.randn_like(dst_set_in, requires_grad=True)
        loss_set_in = (p_set_in * dst_set_in).sum()
        v_set_in = dst_set_in._version
        apply_loop_damp_residual(x_set_base, y_one, beta_one, out=dst_set_in)
        assert dst_set_in._version > v_set_in
        with pytest.raises(RuntimeError, match="inplace operation"):
            loss_set_in.backward()

        y_set_inplace = y_one.clone()
        dst_set_inplace = torch.empty(0, device=device, dtype=torch.bfloat16).set_(y_set_inplace)
        p_set_inplace = torch.randn_like(dst_set_inplace, requires_grad=True)
        loss_set_inplace = (p_set_inplace * dst_set_inplace).sum()
        v_set_inplace = dst_set_inplace._version
        gate.apply_residual(x_one, y_set_inplace, beta_one, out=dst_set_inplace, inplace=True)
        assert dst_set_inplace._version > v_set_inplace
        with pytest.raises(RuntimeError, match="inplace operation"):
            loss_set_inplace.backward()

    # Post-construction eps mutation on PreparedLoopDampGate is still rejected at launch.
    gate_bad_eps = PreparedLoopDampGate(w, b, beta_dtype=torch.float32, warmup=False)
    gate_bad_eps.eps = 0.0
    with pytest.raises(ValueError, match="eps"):
        gate_bad_eps.compute_beta(x_one)

    def fx_prepared_beta(a):
        return gate.compute_beta(a)

    traced_beta_fx = make_fx(fx_prepared_beta, tracing_mode="fake", _allow_non_fake_inputs=True)(x_one)
    assert torch.equal(traced_beta_fx(x_one), gate.compute_beta(x_one))

    bound_beta = torch.empty((1, 1), dtype=torch.float32, device=device)
    bound_out = torch.empty((1, hidden_size), dtype=torch.bfloat16, device=device)
    bound_gate = PreparedLoopDampGate(
        w, b, beta_dtype=torch.float32, out_beta=bound_beta, out=bound_out, warmup=False
    )

    def fx_bound_gate(a, c):
        bt = bound_gate.compute_beta(a)
        return bound_gate.apply_residual(a, c, bt)

    traced_bound_fx = make_fx(fx_bound_gate, tracing_mode="fake", _allow_non_fake_inputs=True)(
        x_one, y_one
    )
    expected_beta = gate.compute_beta(x_one)
    expected_bound = apply_loop_damp_residual(x_one, y_one, expected_beta)
    assert torch.equal(traced_bound_fx(x_one, y_one), expected_bound)

    def fx_zero_arg_functional():
        bt = compute_loop_gate_beta(x_one, w, b)
        return apply_loop_damp_residual(x_one, y_one, bt)

    traced_zero_arg_fx = make_fx(
        fx_zero_arg_functional, tracing_mode="fake", _allow_non_fake_inputs=True
    )()
    assert torch.equal(traced_zero_arg_fx(), expected_bound)

    # ignition compile_forward (ForwardTracer) compiles both functional and bound PreparedLoopDampGate closures.
    cf_readback = torch.empty((1, hidden_size), dtype=torch.bfloat16, device=device)

    def cf_functional_gate():
        bt = gate.compute_beta(x_one)
        cf_readback.copy_(gate.apply_residual(x_one, y_one, bt))

    compiled_cf_func = compile_forward(cf_functional_gate)
    cf_readback.zero_()
    compiled_cf_func()
    assert torch.equal(cf_readback, expected_bound)

    def cf_bound_gate():
        bt = bound_gate.compute_beta(x_one)
        cf_readback.copy_(bound_gate.apply_residual(x_one, y_one, bt))

    compiled_cf_bound = compile_forward(cf_bound_gate)
    bound_beta.fill_(float("nan"))
    bound_out.fill_(float("nan"))
    cf_readback.zero_()
    compiled_cf_bound()
    assert torch.equal(bound_beta, expected_beta)
    assert torch.equal(bound_out, expected_bound)
    assert torch.equal(cf_readback, expected_bound)

    def fx_prepared_residual(a, c, bt, dst):
        return gate.apply_residual(a, c, bt, out=dst)

    traced_fx = make_fx(fx_prepared_residual, tracing_mode="fake", _allow_non_fake_inputs=True)(
        x_ok[:1], y_ok[:1], beta[:1], torch.empty((1, hidden_size), dtype=torch.bfloat16, device=device)
    )
    ok_fx = traced_fx(x_ok[:1], y_ok[:1], beta[:1], torch.empty((1, hidden_size), dtype=torch.bfloat16, device=device))
    assert torch.equal(ok_fx, apply_loop_damp_residual(x_ok[:1], y_ok[:1], beta[:1]))
    w_dlpack = torch.from_dlpack(w)
    assert w_dlpack.data_ptr() == w.data_ptr()
    assert w_dlpack.untyped_storage() is not w.untyped_storage()
    with pytest.raises(ValueError, match="overlap weight"):
        traced_fx(x_ok[:1], y_ok[:1], beta[:1], w_dlpack)
    assert torch.equal(w.view(torch.uint8), w_snap.view(torch.uint8))

    # Tracing an identical-view destination preserves explicit destination semantics on replay with
    # a distinct destination and DLPack-backed activation, never mutating the read-only activation.
    traced_ident_view = make_fx(fx_prepared_residual, tracing_mode="fake", _allow_non_fake_inputs=True)(
        x_ok[:1], y_ok[:1], beta[:1], y_ok[:1].view_as(y_ok[:1])
    )
    replay_dst = torch.empty((1, hidden_size), dtype=torch.bfloat16, device=device)
    got_replay = traced_ident_view(x_ok[:1], w_dlpack, beta[:1], replay_dst)
    ref_replay = apply_loop_damp_residual(x_ok[:1], w.clone(), beta[:1])
    assert got_replay is replay_dst
    assert torch.equal(replay_dst, ref_replay)
    assert torch.equal(w.view(torch.uint8), w_snap.view(torch.uint8))

    # Read-only guard custom ops satisfy torch.library.opcheck.
    opcheck_checks = ("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_static")
    torch.library.opcheck(
        torch.ops.flare.loop_gate_guard_beta.default,
        (x_ok, w, b, beta),
        test_utils=opcheck_checks,
    )
    torch.library.opcheck(
        torch.ops.flare.loop_gate_guard_residual.default,
        (x_ok, y_ok, beta, torch.empty_like(x_ok), w, b),
        test_utils=opcheck_checks,
    )


@torch.no_grad()
def test_loop_gate_unaligned_slices_odd_hidden_and_single_cubin_cuda():
    """Odd hidden sizes, padded strides, and 2-byte offset slices share 1 cubin without divisibility assumptions."""
    device = _require_cuda()
    torch.manual_seed(4202)

    beta_kernel = loop_gate._loop_gate_beta_kernel
    res_kernel = loop_gate._loop_damp_residual_kernel
    beta_kernel.device_caches.clear()
    res_kernel.device_caches.clear()

    # Warm on aligned 256, then execute on odd hidden=257 with padded stride and 2-byte / 4-byte offset slices.
    w256 = torch.randn((1, 256), dtype=torch.bfloat16, device=device) * (256**-0.5)
    b0 = torch.tensor([0.125], dtype=torch.bfloat16, device=device)
    PreparedLoopDampGate(w256, b0, beta_dtype=torch.float32)

    tokens, odd_hidden = 11, 257
    backing = torch.randn((tokens, odd_hidden + 7), dtype=torch.bfloat16, device=device)
    backing_out = torch.randn((tokens, odd_hidden + 11), dtype=torch.bfloat16, device=device)
    dst_backing = torch.empty((tokens, odd_hidden + 5), dtype=torch.bfloat16, device=device)
    beta_backing = torch.empty((tokens + 3, 1), dtype=torch.float32, device=device)
    w_backing = torch.randn((odd_hidden + 3,), dtype=torch.bfloat16, device=device) * (odd_hidden**-0.5)
    b_backing = torch.randn((3,), dtype=torch.bfloat16, device=device) * 0.25

    x_in = backing[:, 1 : 1 + odd_hidden]
    x_out = backing_out[:, 3 : 3 + odd_hidden]
    dst = dst_backing[:, 1 : 1 + odd_hidden]
    out_beta = beta_backing[1 : 1 + tokens]
    w_odd = w_backing[1 : 1 + odd_hidden]
    b_odd = b_backing[1:2]
    assert x_in.data_ptr() % 16 != 0
    assert out_beta.data_ptr() % 16 != 0
    assert w_odd.data_ptr() % 16 != 0

    beta = compute_loop_gate_beta(x_in, w_odd, b_odd, out_beta)
    out = apply_loop_damp_residual(x_in, x_out, beta, dst)
    ref_beta, ref_out = _reference_loop_gate_fp32(
        x_in.contiguous(), x_out.contiguous(), w_odd.contiguous(), b_odd.contiguous()
    )
    torch.testing.assert_close(beta, ref_beta, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out, ref_out, rtol=1e-2, atol=1e-2)

    # Single cubin preserved across aligned (256) and unaligned/odd-stride (257) invocations,
    # and live warmed TTIR emits zero tt.divisibility assumptions.
    assert len(_triton_cache_entries(beta_kernel)) == 1
    assert len(_triton_cache_entries(res_kernel)) == 1
    for kernel in (beta_kernel, res_kernel):
        compiled_obj = next(iter(kernel.device_caches[0][0].values()))
        assert "tt.divisibility" not in compiled_obj.asm["ttir"]


# ---------------------------------------------------------------------------
# SWA slot builder CUDA tests
# ---------------------------------------------------------------------------


@torch.no_grad()
@pytest.mark.parametrize("page_size", [64, 256])
@pytest.mark.parametrize("positions_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("tokens", [1, 17, 32, 4096])
def test_swa_slot_builder_paged_mode_decode_and_prefill_cuda(page_size, positions_dtype, tokens):
    """Paged mode matches CPU reference across page boundaries, 1M positions, and inactive rows."""
    device = _require_cuda()
    max_requests = 4
    max_pos = 1_048_575
    max_pages = (max_pos // page_size) + 1  # 16384 for page_size=64, 4096 for page_size=256.
    page_tables = _make_randomized_page_tables(max_requests, max_pages, device, seed=5003 + page_size)

    if tokens == 4096:
        # Chunked prefill across two requests: one starting at 0, one ending at 1,048,575, plus inactive tail.
        pos_vals = (
            list(range(0, 2000))
            + list(range(max_pos - 1999, max_pos + 1))
            + [-1] * 96
        )
        req_vals = [0] * 2000 + [2] * 2000 + [0] * 96
    else:
        edge_positions = [
            0,
            1,
            page_size - 1,
            page_size,
            page_size + 1,
            DEFAULT_SWA_WINDOW - 2,
            DEFAULT_SWA_WINDOW - 1,
            DEFAULT_SWA_WINDOW,
            DEFAULT_SWA_WINDOW + 1,
            255,
            256,
            257,
            511,
            1024,
            max_pos - 129,
            max_pos - 1,
            max_pos,
            -1,
            -7,
        ]
        pos_vals = [edge_positions[i % len(edge_positions)] for i in range(tokens)]
        if tokens == 1:
            pos_vals = [max_pos]
        req_vals = [i % max_requests for i in range(tokens)]

    positions = torch.tensor(pos_vals, dtype=positions_dtype, device=device)
    requests = torch.tensor(req_vals, dtype=torch.int32, device=device)

    # Poison caller-owned buffers to prove trailing and inactive slots are overwritten cleanly.
    out_indices = torch.full((tokens, DEFAULT_SWA_WINDOW), 999_999, dtype=torch.int32, device=device)
    out_lengths = torch.full((tokens,), 777, dtype=torch.int32, device=device)

    builder = PreparedSwaSlotBuilder(
        page_size=page_size,
        window_size=DEFAULT_SWA_WINDOW,
        device=device,
        positions_dtype=positions_dtype,
        extra_selected_indices=out_indices,
        extra_selected_lengths=out_lengths,
    )
    got_indices, got_lengths = builder(positions, requests, page_tables)
    assert got_indices is out_indices and got_lengths is out_lengths

    ref_indices, ref_lengths = _reference_swa_slots(
        positions,
        requests,
        page_tables,
        page_size=page_size,
        window_size=DEFAULT_SWA_WINDOW,
        max_window=DEFAULT_SWA_WINDOW,
        ring_capacity=0,
    )
    assert torch.equal(got_indices, ref_indices)
    assert torch.equal(got_lengths, ref_lengths)

    # Functional mode returns bit-identical newly allocated tensors.
    builder.functional()
    func_indices, func_lengths = builder(positions, requests, page_tables)
    assert func_indices is not out_indices and func_lengths is not out_lengths
    assert torch.equal(func_indices, ref_indices)
    assert torch.equal(func_lengths, ref_lengths)


@torch.no_grad()
@pytest.mark.parametrize(
    "page_size,ring_capacity,max_pages",
    [
        (64, 128, 2),
        (64, 256, 4),
        (256, 256, 1),
        (256, 128, 1),
    ],
)
@pytest.mark.parametrize("tokens", [1, 17, 32, 4096])
def test_swa_slot_builder_ring_mode_decode_and_prefill_cuda(page_size, ring_capacity, max_pages, tokens):
    """Ring mode maps arbitrary positions up to 1,048,575 into fixed 1-4 page tables per request."""
    device = _require_cuda()
    max_requests = 8
    max_pos = 1_048_575
    page_tables = _make_randomized_page_tables(
        max_requests, max_pages, device, seed=6007 + page_size + ring_capacity
    )

    if tokens == 4096:
        pos_vals = (
            list(range(0, 1500))
            + list(range(max_pos - 2499, max_pos + 1))
            + [-1] * 96
        )
        req_vals = [1] * 1500 + [5] * 2500 + [0] * 96
    else:
        edge_positions = [
            0,
            63,
            64,
            126,
            127,
            128,
            129,
            191,
            192,
            255,
            256,
            300,
            1023,
            1024,
            max_pos - 128,
            max_pos - 1,
            max_pos,
            -1,
        ]
        pos_vals = [edge_positions[i % len(edge_positions)] for i in range(tokens)]
        req_vals = [i % max_requests for i in range(tokens)]

    positions = torch.tensor(pos_vals, dtype=torch.int64, device=device)
    requests = torch.tensor(req_vals, dtype=torch.int32, device=device)

    out_indices = torch.full((tokens, DEFAULT_SWA_WINDOW), 123_456, dtype=torch.int32, device=device)
    out_lengths = torch.full((tokens,), 888, dtype=torch.int32, device=device)

    builder = PreparedSwaSlotBuilder(
        page_size=page_size,
        window_size=DEFAULT_SWA_WINDOW,
        ring_capacity=ring_capacity,
        device=device,
        extra_selected_indices=out_indices,
        extra_selected_lengths=out_lengths,
    )
    got_indices, got_lengths = builder(positions, requests, page_tables)
    ref_indices, ref_lengths = _reference_swa_slots(
        positions,
        requests,
        page_tables,
        page_size=page_size,
        window_size=DEFAULT_SWA_WINDOW,
        max_window=DEFAULT_SWA_WINDOW,
        ring_capacity=ring_capacity,
    )
    assert torch.equal(got_indices, ref_indices)
    assert torch.equal(got_lengths, ref_lengths)


@torch.no_grad()
def test_swa_slot_builder_partial_window_unallocated_pages_and_empty_cuda():
    """Partial window_size < max_window, unallocated page (-1), invalid req, and tokens=0 behave safely."""
    device = _require_cuda()
    page_tables = torch.tensor(
        [
            [5, -1, 9, 12],
            [2, 3, -1, 4],
        ],
        dtype=torch.int32,
        device=device,
    )
    positions = torch.tensor([0, 63, 64, 150, 200, -1, 10, 10], dtype=torch.int64, device=device)
    # Last two rows exercise out-of-range request indices (-1 and 2).
    requests = torch.tensor([0, 0, 0, 0, 1, 0, -1, 2], dtype=torch.int32, device=device)

    got_indices, got_lengths = build_swa_slots(
        positions,
        requests,
        page_tables,
        page_size=64,
        window_size=64,
        max_window=128,
    )
    ref_indices, ref_lengths = _reference_swa_slots(
        positions,
        requests,
        page_tables,
        page_size=64,
        window_size=64,
        max_window=128,
        ring_capacity=0,
    )
    assert got_indices.shape == (8, 128)
    assert torch.equal(got_indices, ref_indices)
    assert torch.equal(got_lengths, ref_lengths)
    assert (got_indices[:, 64:] == -1).all()
    assert got_lengths[5].item() == 0 and got_lengths[6].item() == 0 and got_lengths[7].item() == 0

    # Zero-token input exits cleanly.
    empty_idx, empty_len = build_swa_slots(
        torch.empty((0,), dtype=torch.int64, device=device),
        torch.empty((0,), dtype=torch.int32, device=device),
        page_tables,
        page_size=64,
        window_size=128,
    )
    assert empty_idx.shape == (0, 128) and empty_len.shape == (0,)


@torch.no_grad()
def test_swa_slot_builder_single_cubin_across_modes_and_shapes_cuda():
    """_swa_slot_builder_kernel compiles strictly 1 cubin for (int64 pos, int32 req, BLOCK_W=128)."""
    device = _require_cuda()
    kernel = swa_slot_builder._swa_slot_builder_kernel
    kernel.device_caches.clear()

    configs = [
        (64, 128, 0, 16384),
        (256, 128, 0, 4096),
        (64, 64, 0, 16384),
        (64, 128, 128, 2),
        (64, 128, 256, 4),
        (256, 128, 256, 1),
    ]
    for page_size, window_size, ring_capacity, max_pages in configs:
        builder = PreparedSwaSlotBuilder(
            page_size=page_size,
            window_size=window_size,
            max_window=128,
            ring_capacity=ring_capacity,
            device=device,
            positions_dtype=torch.int64,
            requests_dtype=torch.int32,
        )
        pt = torch.arange(2 * max_pages, dtype=torch.int32, device=device).view(2, max_pages)
        for tokens in (1, 17, 32, 4096):
            pos = torch.randint(0, 1_048_576, (tokens,), dtype=torch.int64, device=device)
            pos[-1] = -1
            req = torch.randint(0, 2, (tokens,), dtype=torch.int32, device=device)
            builder(pos, req, pt)

    assert len(_triton_cache_entries(kernel)) == 1

    # Adding int32 positions compiles strictly 1 additional cubin across all modes/sizes.
    for page_size, ring_capacity, max_pages in ((64, 0, 16384), (256, 256, 1)):
        builder32 = PreparedSwaSlotBuilder(
            page_size=page_size,
            window_size=128,
            ring_capacity=ring_capacity,
            device=device,
            positions_dtype=torch.int32,
        )
        pt = torch.arange(max_pages, dtype=torch.int32, device=device).view(1, max_pages)
        pos32 = torch.tensor([0, 127, 1_048_575, -1], dtype=torch.int32, device=device)
        req = torch.zeros((4,), dtype=torch.int32, device=device)
        builder32(pos32, req, pt)

    assert len(_triton_cache_entries(kernel)) == 2


@torch.no_grad()
@pytest.mark.parametrize(
    "page_size,ring_capacity,max_pages,tokens",
    [
        (64, 0, 16384, 16),
        (256, 0, 4096, 4096),
        (64, 128, 2, 32),
        (256, 256, 1, 4096),
    ],
)
def test_swa_slot_builder_cudagraph_capture_and_zero_alloc_replay_cuda(
    page_size, ring_capacity, max_pages, tokens
):
    """PreparedSwaSlotBuilder captures as 1 graph node and replays with zero allocations."""
    device = _require_cuda()
    from cuda.bindings import driver

    max_requests = 4
    page_tables = _make_randomized_page_tables(
        max_requests, max_pages, device, seed=7001 + page_size + ring_capacity + tokens
    )
    positions = torch.arange(tokens, dtype=torch.int64, device=device)
    positions[-1] = -1
    requests = (torch.arange(tokens, dtype=torch.int32, device=device) % max_requests).contiguous()
    out_indices = torch.empty((tokens, DEFAULT_SWA_WINDOW), dtype=torch.int32, device=device)
    out_lengths = torch.empty((tokens,), dtype=torch.int32, device=device)

    builder = PreparedSwaSlotBuilder(
        page_size=page_size,
        window_size=DEFAULT_SWA_WINDOW,
        ring_capacity=ring_capacity,
        device=device,
        extra_selected_indices=out_indices,
        extra_selected_lengths=out_lengths,
    )

    ref_idx_1, ref_len_1 = _reference_swa_slots(
        positions,
        requests,
        page_tables,
        page_size=page_size,
        window_size=DEFAULT_SWA_WINDOW,
        max_window=DEFAULT_SWA_WINDOW,
        ring_capacity=ring_capacity,
    )

    def run_once():
        builder(positions, requests, page_tables)

    def reset_outputs():
        out_indices.fill_(555_555)
        out_lengths.fill_(333)

    assert_cuda_graph_zero_alloc_replay(
        run_once,
        outputs=(out_indices, out_lengths),
        reset=reset_outputs,
        check_determinism=True,
    )
    assert torch.equal(out_indices, ref_idx_1)
    assert torch.equal(out_lengths, ref_len_1)

    # Verify single kernel node and live in-place mutation of positions, requests, and page_tables.
    reset_outputs()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        run_once()
    try:
        status, _, count = driver.cuGraphGetNodes(graph.raw_cuda_graph())
        assert status == driver.CUresult.CUDA_SUCCESS
        assert count == 1

        new_pos = torch.linspace(0, 1_048_575, steps=tokens, device="cpu").to(torch.int64).to(device)
        new_pos[0] = -1
        new_req = ((requests + 1) % max_requests).to(torch.int32)
        new_pt = _make_randomized_page_tables(
            max_requests, max_pages, device, seed=8009 + page_size + ring_capacity + tokens
        )
        positions.copy_(new_pos)
        requests.copy_(new_req)
        page_tables.copy_(new_pt)
        reset_outputs()

        graph.replay()
        torch.cuda.synchronize()

        ref_idx_2, ref_len_2 = _reference_swa_slots(
            positions,
            requests,
            page_tables,
            page_size=page_size,
            window_size=DEFAULT_SWA_WINDOW,
            max_window=DEFAULT_SWA_WINDOW,
            ring_capacity=ring_capacity,
        )
        assert torch.equal(out_indices, ref_idx_2)
        assert torch.equal(out_lengths, ref_len_2)
    finally:
        graph.reset()


@torch.no_grad()
def test_swa_slot_builder_torch_compile_and_storage_backend_cuda():
    """SWA slot builder custom op compiles cleanly under torch.compile and Helios StorageBackend."""
    device = _require_cuda()
    from ignition.preparation.aot import StorageBackend

    builder = PreparedSwaSlotBuilder(page_size=64, window_size=128, ring_capacity=128, device=device)
    positions = torch.tensor([0, 63, 127, 128, 1_048_575, -1], dtype=torch.int64, device=device)
    requests = torch.tensor([0, 0, 1, 1, 2, 0], dtype=torch.int32, device=device)
    page_tables = torch.tensor([[10, 11], [20, 21], [30, 31]], dtype=torch.int32, device=device)

    def fn(p, r, pt):
        return builder(p, r, pt)

    eager_idx, eager_len = fn(positions, requests, page_tables)
    for backend in ("inductor", StorageBackend):
        c_idx, c_len = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)(
            positions, requests, page_tables
        )
        assert torch.equal(c_idx, eager_idx)
        assert torch.equal(c_len, eager_len)


@torch.no_grad()
def test_custom_op_schemas_with_opcheck_cuda():
    """All registered flare:: loop gate and SWA slot custom ops pass torch.library.opcheck."""
    device = _require_cuda()
    checks = ("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_static")

    x_in = torch.randn((8, 256), dtype=torch.bfloat16, device=device)
    x_out = torch.randn((8, 256), dtype=torch.bfloat16, device=device)
    w = torch.randn((1, 256), dtype=torch.bfloat16, device=device)
    b = torch.randn((1,), dtype=torch.bfloat16, device=device)
    out_beta = torch.empty((8, 1), dtype=torch.float32, device=device)
    out = torch.empty((8, 256), dtype=torch.bfloat16, device=device)

    torch.library.opcheck(
        torch.ops.flare.loop_gate_beta.default,
        (x_in, w, b, out_beta, DEFAULT_LOOP_GATE_EPS),
        test_utils=checks,
    )
    torch.library.opcheck(
        torch.ops.flare.loop_damp_residual.default,
        (x_in, x_out, out_beta, out),
        test_utils=checks,
    )
    torch.library.opcheck(
        torch.ops.flare.loop_damp_residual_inplace.default,
        (x_in, x_out.clone(), out_beta),
        test_utils=checks,
    )
    torch.library.opcheck(
        torch.ops.flare.loop_damp_residual_inplace_input.default,
        (x_in.clone(), x_out, out_beta),
        test_utils=checks,
    )

    positions = torch.tensor([0, 63, 127, 128, 1_048_575, -1], dtype=torch.int64, device=device)
    requests = torch.tensor([0, 0, 1, 1, 0, 0], dtype=torch.int32, device=device)
    page_tables = torch.tensor([[10, 11], [20, 21]], dtype=torch.int32, device=device)
    extra_idx = torch.empty((6, 128), dtype=torch.int32, device=device)
    extra_len = torch.empty((6,), dtype=torch.int32, device=device)
    torch.library.opcheck(
        torch.ops.flare.build_swa_slots.default,
        (positions, requests, page_tables, extra_idx, extra_len, 64, 128, 128),
        test_utils=checks,
    )


@torch.no_grad()
def test_loop_gate_aligned_fast_path_cubin_sass_and_fallback_dispatch_cuda():
    """Aligned inputs dispatch to 128-bit vectorized kernels with 1 cubin per beta_dtype and zero spills."""
    from pathlib import Path
    import re
    import shutil
    import subprocess
    import tempfile

    import triton

    device = _require_cuda()
    torch.manual_seed(4277)

    aligned_beta = loop_gate._loop_gate_beta_aligned_kernel
    aligned_res = loop_gate._loop_damp_residual_aligned_kernel
    aligned_beta.device_caches.clear()
    aligned_res.device_caches.clear()

    for hidden_size in (256, 6144):
        w = torch.randn((1, hidden_size), dtype=torch.bfloat16, device=device) * (hidden_size**-0.5)
        b = torch.randn((1,), dtype=torch.bfloat16, device=device) * 0.25
        gate = PreparedLoopDampGate(w, b, beta_dtype=torch.float32)
        for tokens in (1, 17, 128):
            x_in = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device)
            x_out = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device)
            beta = gate.compute_beta(x_in)
            out = gate.apply_residual(x_in, x_out, beta)

            # Compare aligned fast-path result directly against unaligned fallback kernel.
            ref_beta = torch.empty_like(beta)
            ref_out = torch.empty_like(out)
            loop_gate._loop_gate_beta_kernel[(tokens,)](
                x_in, w, b, ref_beta, x_in.stride(0), ref_beta.stride(0), hidden_size,
                loop_gate.DEFAULT_LOOP_GATE_EPS, **loop_gate._LAUNCH_OPTIONS,
            )
            loop_gate._loop_damp_residual_kernel[(tokens, triton.cdiv(hidden_size, loop_gate._BLOCK_D))](
                x_in, x_out, ref_beta, ref_out,
                x_in.stride(0), x_out.stride(0), ref_beta.stride(0), ref_out.stride(0),
                hidden_size, **loop_gate._LAUNCH_OPTIONS,
            )
            torch.testing.assert_close(beta, ref_beta, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(out.float(), ref_out.float(), rtol=1e-2, atol=1e-2)

    assert len(_triton_cache_entries(aligned_beta)) == 1
    assert len(_triton_cache_entries(aligned_res)) == 1

    # Unaligned slice routes cleanly to fallback without adding aligned cache entries.
    backing = torch.randn((4, 272), dtype=torch.bfloat16, device=device)
    x_un = backing[:, 1:257]
    y_un = backing[:, 1:257].clone()
    w_un = torch.randn((272,), dtype=torch.bfloat16, device=device)[1:257]
    b_un = torch.randn((1,), dtype=torch.bfloat16, device=device)
    un_beta = compute_loop_gate_beta(x_un, w_un, b_un)
    un_out = apply_loop_damp_residual(x_un, y_un, un_beta)
    assert torch.isfinite(un_beta).all() and torch.isfinite(un_out).all()
    assert len(_triton_cache_entries(aligned_beta)) == 1
    assert len(_triton_cache_entries(aligned_res)) == 1

    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        for cand in sorted(Path("/usr/local").glob("cuda*/bin/cuobjdump"), reverse=True):
            if cand.is_file():
                cuobjdump = str(cand)
                break
    if cuobjdump is None:
        return

    for tag, kernel in (("beta", aligned_beta), ("damp", aligned_res)):
        compiled = next(iter(kernel.device_caches[0][0].values()))
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
            tf.write(compiled.asm["cubin"])
            cpath = tf.name
        try:
            res = subprocess.check_output([cuobjdump, "--dump-resource-usage", cpath], text=True)
            sass = subprocess.check_output([cuobjdump, "--dump-sass", cpath], text=True)
        finally:
            Path(cpath).unlink(missing_ok=True)
        stack = int(re.search(r"STACK:(\d+)", res).group(1))
        opcodes = [
            m.group(1)
            for line in sass.splitlines()
            if (m := re.search(r"\*/\s*(?:@!?P\d+\s+)?([A-Z0-9_.]+)", line))
        ]
        ldg128_ef = sum(op.startswith("LDG.E") and ".128" in op and ".EF" in op for op in opcodes)
        stg_ef = sum(op.startswith("STG.E") and ".EF" in op for op in opcodes)
        assert stack == 0, f"{tag}: {res}"
        assert ldg128_ef > 0, f"{tag}: expected 128-bit streaming LDG.E*.EF"
        assert stg_ef == 0, f"{tag}: stores must remain write-back"
        if tag == "damp":
            stg128 = sum(op.startswith("STG.E") and ".128" in op for op in opcodes)
            assert stg128 > 0, "damp: expected 128-bit write-back STG.E.128"
