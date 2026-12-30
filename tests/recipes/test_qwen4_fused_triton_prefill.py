# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU guard/shape tests and SM120 CUDA parity tests for width-generalized Qwen4 Triton prefill kernels."""

from __future__ import annotations

import math
import os
from types import SimpleNamespace

import pytest
import torch

@pytest.fixture(autouse=True)
def _reset_dynamo_cache():
    yield
    torch._dynamo.reset()


CUDA = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)


def _require_sm120() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    device = torch.device("cuda", 0)
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("requires SM120 GPU")
    return device


def _require_sm12x() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    device = torch.device("cuda", 0)
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("requires SM120 or SM121 GPU")
    return device


# ---------------------------------------------------------------------------
# Pure-PyTorch FP32 references
# ---------------------------------------------------------------------------


def _ref_rmsnorm_grouped_fp32(x: torch.Tensor, gain: torch.Tensor, *, hidden: int, eps: float) -> torch.Tensor:
    xf = x.float().view(-1, 4, hidden)
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * gain.float().view(1, 4, hidden)).flatten(1).to(torch.bfloat16)


def _ref_combine_norm_fp32(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    *,
    hidden: int,
    eps: float,
    shared_projected: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if shared_projected is not None and shared_gate is not None:
        sg = torch.sigmoid(shared_gate.float()).to(torch.bfloat16).float()
        blk = (block_output.float() + (shared_projected.float() * sg).to(torch.bfloat16).float()).to(torch.bfloat16).float()
    else:
        blk = block_output.float()
    scale = 2.0 * torch.sigmoid(injection_logits.float() * 0.25)
    combined = (state.float().view(-1, 4, hidden) + scale.unsqueeze(-1) * blk.unsqueeze(1)).flatten(1).to(torch.bfloat16)
    normalized = _ref_rmsnorm_grouped_fp32(combined, norm_gain, hidden=hidden, eps=eps)
    return combined, normalized


def _ref_combine_down_silu_fp32(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    hidden: int,
    lowrank: int,
    eps: float,
    has_next_injection: bool,
    shared_projected: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    combined, normalized = _ref_combine_norm_fp32(
        state,
        block_output,
        injection_logits,
        norm_gain,
        hidden=hidden,
        eps=eps,
        shared_projected=shared_projected,
        shared_gate=shared_gate,
    )
    projected = (normalized.float() @ down_weight.float().t()).to(torch.bfloat16)
    scaled = (projected[:, :lowrank].float() * 0.25).to(torch.bfloat16).float()
    bottleneck = (scaled * torch.sigmoid(scaled)).to(torch.bfloat16)
    next_inj = projected[:, lowrank:lowrank + 4].contiguous() if has_next_injection else None
    return combined, normalized, bottleneck, next_inj


def _ref_gate_fp32(
    bottleneck: torch.Tensor,
    weight: torch.Tensor,
    normalized: torch.Tensor,
    *,
    hidden: int,
) -> torch.Tensor:
    logits = (bottleneck.float() @ weight.float().t()).to(torch.bfloat16).float().view(-1, 4, hidden)
    gates = torch.sigmoid(logits).to(torch.bfloat16).float()
    norm = normalized.float().view(-1, 4, hidden)
    prod = (gates * norm).to(torch.bfloat16).float()
    return (prod.sum(dim=1) * 0.25).to(torch.bfloat16)


def _ref_ple_fp32(
    key_raw: torch.Tensor,
    value: torch.Tensor,
    source: torch.Tensor,
    convolved: torch.Tensor,
    w_key: torch.Tensor,
    w_query: torch.Tensor,
    w_conv: torch.Tensor,
    w_next: torch.Tensor,
    starts: torch.Tensor,
    slots: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    *,
    hidden: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = source.shape[0]
    sequences = slots.numel()
    key = _ref_rmsnorm_grouped_fp32(key_raw, w_key, hidden=hidden, eps=eps).view(tokens, 4, hidden)
    query = _ref_rmsnorm_grouped_fp32(source, w_query, hidden=hidden, eps=eps).view(tokens, 4, hidden)
    dot = (key.float() * query.float()).to(torch.bfloat16).float().sum(dim=-1, keepdim=True).to(torch.bfloat16).float()
    gate = (dot / math.sqrt(hidden)).to(torch.bfloat16).float()
    gate = (gate.abs().clamp_min(1e-6).to(torch.bfloat16).float().sqrt().to(torch.bfloat16).float() * gate.sign()).to(
        torch.bfloat16
    ).float()
    sig = torch.sigmoid(gate).to(torch.bfloat16).float()
    gated = (sig * value.float().unsqueeze(1)).to(torch.bfloat16).flatten(1)
    norm_ref = _ref_rmsnorm_grouped_fp32(gated, w_conv, hidden=hidden, eps=eps)
    token_rows = torch.arange(tokens, dtype=torch.int32, device=source.device).view(-1, 1)
    seq_rows = torch.arange(sequences, dtype=torch.int32, device=source.device).view(1, -1)
    live = (
        (token_rows >= starts[:-1].view(1, -1))
        & (token_rows < starts[1:].view(1, -1))
        & (seq_rows < num_seqs)
        & (slots.view(1, -1) >= 0)
        & (token_rows < num_tokens)
    ).any(dim=1, keepdim=True)
    gated_ref = gated.masked_fill(~live, 0)
    norm_ref = norm_ref.masked_fill(~live, 0)
    ple_ref = (gated_ref.float() + convolved.float()).to(torch.bfloat16)
    res_ref = (source.float() + ple_ref.float()).to(torch.bfloat16)
    next_ref = _ref_rmsnorm_grouped_fp32(res_ref, w_next, hidden=hidden, eps=eps)
    return norm_ref, ple_ref, res_ref, next_ref


def _make_hc_module(
    device: torch.device,
    *,
    hidden_size: int,
    lowrank: int,
    has_injection: bool,
    seed: int,
    norm_dtype: torch.dtype = torch.float32,
) -> torch.nn.Module:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    residual_width = 4 * hidden_size
    module = torch.nn.Module()
    module.hc_count = 4
    module.hidden_size = hidden_size
    module.hc_norm = torch.nn.Module()
    module.hc_norm.weight = torch.nn.Parameter(
        (torch.randn(residual_width, generator=gen) * 0.05).to(dtype=norm_dtype, device=device),
        requires_grad=False,
    )
    module.hc_norm.eps = 1e-6
    module.input_mix_weight_down = torch.nn.Module()
    module.input_mix_weight_down.weight = torch.nn.Parameter(
        (torch.randn(lowrank, residual_width, generator=gen) * 0.01).bfloat16().to(device),
        requires_grad=False,
    )
    module.input_mix_weight_up = torch.nn.Module()
    module.input_mix_weight_up.weight = torch.nn.Parameter(
        (torch.randn(residual_width, lowrank, generator=gen) * 0.05).bfloat16().to(device),
        requires_grad=False,
    )
    if has_injection:
        module.block_inject_weight = torch.nn.Module()
        module.block_inject_weight.weight = torch.nn.Parameter(
            (torch.randn(4, residual_width, generator=gen) * 0.01).bfloat16().to(device),
            requires_grad=False,
        )
    else:
        module.block_inject_weight = None
    return module


def _assert_close_rel(label: str, got: torch.Tensor, ref: torch.Tensor, *, rel_tol: float = 2e-3, atol: float = 2e-2):
    diff = (got.float() - ref.float()).norm()
    denom = ref.float().norm().clamp_min(1e-12)
    rel = (diff / denom).item()
    assert rel < rel_tol, f"{label} rel_l2={rel} >= {rel_tol}"
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=atol)


# ---------------------------------------------------------------------------
# CPU tests (eligibility, guards, shapes, dispatch)
# ---------------------------------------------------------------------------


def test_qwen4_and_future_width_eligibility_guards(monkeypatch):
    from hyperflare_recipes.components.hyperconnection_combine import (
        supports_tiled_combine_down,
        supports_triton_combine_norm,
    )
    from hyperflare_recipes.components.hyperconnection_gate import supports_triton_gate
    from hyperflare_recipes.recipes.qwen38.ple import _supports_fused_ple_triton

    cuda_dev = torch.device("cuda:0")
    cpu_dev = torch.device("cpu")

    # Non-SM12x GPUs opt out across every kernel; SM121 opts into the Triton gate
    # (through rank=320), fused PLE, tiled_combine_down (rank 256/320, tokens>=4096),
    # and standalone combine_norm at its measured GB10 thresholds (1024/2048).
    for cap in ((10, 3), (12, 1)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev, c=cap: c)
        assert supports_triton_combine_norm(1024, cuda_dev, hidden=2048, fuse_mlp=False) is False
        assert supports_triton_combine_norm(2048, cuda_dev, hidden=2048, fuse_mlp=False) is (cap == (12, 1))
        assert supports_triton_combine_norm(1024, cuda_dev, hidden=2048, fuse_mlp=True) is False
        assert supports_triton_combine_norm(2048, cuda_dev, hidden=2048, fuse_mlp=True) is (cap == (12, 1))
        assert supports_triton_combine_norm(1024, cuda_dev, hidden=2560, fuse_mlp=False) is False
        assert supports_triton_combine_norm(2048, cuda_dev, hidden=2560, fuse_mlp=False) is (cap == (12, 1))
        assert supports_triton_combine_norm(512, cuda_dev, hidden=2560, fuse_mlp=True) is False
        assert supports_triton_combine_norm(1024, cuda_dev, hidden=2560, fuse_mlp=True) is (cap == (12, 1))
        assert supports_triton_combine_norm(8192, cuda_dev, hidden=2560, fuse_mlp=True) is (cap == (12, 1))
        assert supports_tiled_combine_down(
            4095, 4095, 256, torch.empty((272, 8192), dtype=torch.bfloat16), cuda_dev, has_next_injection=True
        ) is False
        assert supports_tiled_combine_down(
            4096, 4096, 256, torch.empty((272, 8192), dtype=torch.bfloat16), cuda_dev, has_next_injection=True
        ) is (cap == (12, 1))
        assert supports_tiled_combine_down(
            4096, 4096, 320, torch.empty((336, 10240), dtype=torch.bfloat16), cuda_dev, has_next_injection=True
        ) is (cap == (12, 1))
        assert supports_tiled_combine_down(
            8192, 8192, 384, torch.empty((388, 12288), dtype=torch.bfloat16), cuda_dev, has_next_injection=True
        ) is False
        assert supports_triton_gate(64, 128, 2048, 4, cuda_dev) is (cap == (12, 1))
        assert supports_triton_gate(64, 256, 2048, 4, cuda_dev) is (cap == (12, 1))
        assert supports_triton_gate(64, 320, 2560, 4, cuda_dev) is (cap == (12, 1))
        assert supports_triton_gate(64, 352, 2560, 4, cuda_dev) is False
        assert supports_triton_gate(64, 384, 3072, 4, cuda_dev) is False
        assert supports_triton_gate(64, 512, 4096, 4, cuda_dev) is False
        assert supports_triton_gate(63, 256, 2048, 4, cuda_dev) is False
        assert supports_triton_gate(64, 256, 2048, 4, cuda_dev, allow_triton_gate=False) is False
        assert _supports_fused_ple_triton("prefill", cuda_dev, 1, allow_fused_triton=True, hidden_size=2048) is (cap == (12, 1))

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))

    # 1. combine_norm: Qwen4-35B (2048), Qwen3.8 (2560), and future multiples of 512 (3072, 4096).
    for hidden in (2048, 2560, 3072, 4096):
        assert supports_triton_combine_norm(63, cuda_dev, hidden=hidden, fuse_mlp=True) is False
        assert supports_triton_combine_norm(64, cuda_dev, hidden=hidden, fuse_mlp=True) is True
        assert supports_triton_combine_norm(1023, cuda_dev, hidden=hidden, fuse_mlp=False) is False
        assert supports_triton_combine_norm(1024, cuda_dev, hidden=hidden, fuse_mlp=False) is True
    for bad_hidden in (0, -512, 256, 2304, 2500):
        assert supports_triton_combine_norm(4096, cuda_dev, hidden=bad_hidden, fuse_mlp=True) is False
    assert supports_triton_combine_norm(4096, cuda_dev, hidden=2048, streams=2, fuse_mlp=True) is False
    assert supports_triton_combine_norm(4096, cpu_dev, hidden=2048, fuse_mlp=True) is False

    # 2. tiled combine_down: Qwen4-35B (2048/256 + sharded 128), Qwen3.8 (2560/320), future (3072/384, 4096/512).
    for hidden, lowrank in ((2048, 256), (2048, 128), (2560, 320), (3072, 384), (4096, 512)):
        res_w = 4 * hidden
        packed_rows = ((lowrank + 4 + 15) // 16) * 16
        w_inj = torch.empty((packed_rows, res_w), dtype=torch.bfloat16)
        w_plain = torch.empty((lowrank, res_w), dtype=torch.bfloat16)
        assert supports_tiled_combine_down(4096, 4096, lowrank, w_inj, cuda_dev, has_next_injection=True) is False
        assert supports_tiled_combine_down(4097, 4097, lowrank, w_inj, cuda_dev, has_next_injection=True) is True
        assert supports_tiled_combine_down(
            8192, 8192, lowrank, w_inj, cuda_dev, has_next_injection=True, hidden=hidden
        ) is True
        assert supports_tiled_combine_down(8192, 8192, lowrank, w_plain, cuda_dev, has_next_injection=True) is False
        assert supports_tiled_combine_down(8192, 8192, lowrank, w_plain, cuda_dev, has_next_injection=False) is True
        assert supports_tiled_combine_down(8192, 8192, lowrank, w_inj, cpu_dev, has_next_injection=True) is False

    # Reject bad lowrank, bad hidden, dtype, contiguity, mismatched hidden/weight.
    w_q4 = torch.empty((272, 8192), dtype=torch.bfloat16)
    assert supports_tiled_combine_down(8192, 8192, 160, torch.empty((336, 10240), dtype=torch.bfloat16), cuda_dev, has_next_injection=True) is False
    assert supports_tiled_combine_down(8192, 8192, 32, w_q4, cuda_dev, has_next_injection=True) is False
    assert supports_tiled_combine_down(8192, 8192, 300, torch.empty((320, 8192), dtype=torch.bfloat16), cuda_dev, has_next_injection=True) is False
    assert supports_tiled_combine_down(8192, 8192, 256, torch.empty((272, 9216), dtype=torch.bfloat16), cuda_dev, has_next_injection=True) is False
    assert supports_tiled_combine_down(8192, 8192, 256, w_q4.float(), cuda_dev, has_next_injection=True) is False
    assert supports_tiled_combine_down(8192, 8192, 256, torch.empty((8192, 272), dtype=torch.bfloat16).t(), cuda_dev, has_next_injection=True) is False
    assert supports_tiled_combine_down(8192, 8192, 256, w_q4, cuda_dev, has_next_injection=True, hidden=2560) is False
    assert supports_tiled_combine_down(8192, 8192, 256, w_q4, cuda_dev, has_next_injection=True, streams=2) is False

    # 3. hyperconnection gate: multiple-of-32 rank and hidden.
    for hidden, rank in ((2048, 256), (2560, 320), (3072, 384), (4096, 512)):
        assert supports_triton_gate(63, rank, hidden, 4, cuda_dev) is False
        assert supports_triton_gate(64, rank, hidden, 4, cuda_dev) is True
        assert supports_triton_gate(64, rank, hidden, 4, cuda_dev, allow_triton_gate=False) is False
    assert supports_triton_gate(64, 0, 2048, 4, cuda_dev) is False
    assert supports_triton_gate(64, 250, 2048, 4, cuda_dev) is False
    assert supports_triton_gate(64, 256, 2000, 4, cuda_dev) is False
    assert supports_triton_gate(64, 256, 0, 4, cuda_dev) is False
    assert supports_triton_gate(64, 256, 2048, 2, cuda_dev) is False
    assert supports_triton_gate(64, 256, 2048, 4, cpu_dev) is False

    # 4. fused PLE: positive multiples of 512 on SM120 prefill.
    for hidden in (2048, 2560, 3072, 4096):
        assert _supports_fused_ple_triton("prefill", cuda_dev, 1, allow_fused_triton=True, hidden_size=hidden) is True
        assert _supports_fused_ple_triton("prefill", cuda_dev, 512, allow_fused_triton=True, hidden_size=hidden) is True
        assert _supports_fused_ple_triton("prefill", cuda_dev, 513, allow_fused_triton=True, hidden_size=hidden) is False
        assert _supports_fused_ple_triton("decode", cuda_dev, 1, allow_fused_triton=True, hidden_size=hidden) is False
    for bad_hidden in (0, -512, 2304):
        assert _supports_fused_ple_triton("prefill", cuda_dev, 1, allow_fused_triton=True, hidden_size=bad_hidden) is False


@pytest.mark.parametrize(
    "hidden,lowrank,has_next_inj",
    [(2048, 256, True), (2048, 256, False), (3072, 384, True)],
)
def test_launch_combine_norm_and_tiled_down_validate_qwen4_and_general_widths(
    hidden: int, lowrank: int, has_next_inj: bool
):
    from hyperflare_recipes.components.hyperconnection_combine import (
        launch_combine_norm,
        launch_tiled_combine_down,
    )

    tokens = 64
    res_w = 4 * hidden
    out_rows = lowrank + (4 if has_next_inj else 0)
    down_rows = ((out_rows + 15) // 16) * 16 if has_next_inj else lowrank

    state = torch.empty((tokens, res_w), dtype=torch.bfloat16, device="meta")
    block = torch.empty((tokens, hidden), dtype=torch.bfloat16, device="meta")
    inj = torch.empty((tokens, 4), dtype=torch.bfloat16, device="meta")
    gain = torch.empty((res_w,), dtype=torch.float32, device="meta")
    down_w = torch.empty((down_rows, res_w), dtype=torch.bfloat16, device="meta")
    shared_proj = torch.empty((tokens, hidden), dtype=torch.bfloat16, device="meta")
    shared_gate = torch.empty((tokens, 1), dtype=torch.bfloat16, device="meta")

    wrong_hidden = 2560 if hidden != 2560 else 2048
    wrong_state = torch.empty((tokens, 4 * wrong_hidden), dtype=torch.bfloat16, device="meta")
    wrong_block = torch.empty((tokens, wrong_hidden), dtype=torch.bfloat16, device="meta")
    wrong_gain = torch.empty((4 * wrong_hidden,), dtype=torch.float32, device="meta")
    wrong_down_cols = torch.empty((down_rows, 4 * wrong_hidden), dtype=torch.bfloat16, device="meta")

    cn_grid = (tokens * 4, 1, 1)
    cn_opts = {"H": hidden, "S": 4, "FUSE_MLP": False}
    cn_fused = {"H": hidden, "S": 4, "FUSE_MLP": True}

    # Invalid H/S options fail fast.
    with pytest.raises(ValueError, match="multiple-of-512"):
        launch_combine_norm(state, block, inj, gain, grid=cn_grid, options={"H": 2304, "S": 4, "FUSE_MLP": False})
    with pytest.raises(ValueError, match="S=4"):
        launch_combine_norm(state, block, inj, gain, grid=cn_grid, options={"H": hidden, "S": 2, "FUSE_MLP": False})

    # Cross-width mismatches fail fast.
    with pytest.raises(ValueError, match="state"):
        launch_combine_norm(wrong_state, block, inj, gain, grid=cn_grid, options=cn_opts)
    with pytest.raises(ValueError, match="block_output"):
        launch_combine_norm(state, wrong_block, inj, gain, grid=cn_grid, options=cn_opts)
    with pytest.raises(ValueError, match="norm_gain"):
        launch_combine_norm(state, block, inj, wrong_gain, grid=cn_grid, options=cn_opts)
    with pytest.raises(ValueError, match="shared_projected"):
        launch_combine_norm(
            state, block, inj, gain, grid=cn_grid, options=cn_fused,
            shared_projected=wrong_block, shared_gate=shared_gate,
        )
    with pytest.raises(ValueError, match="shared_gate"):
        launch_combine_norm(
            state, block, inj, gain, grid=cn_grid, options=cn_fused,
            shared_projected=shared_proj, shared_gate=shared_gate.float(),
        )

    # Tiled combine_down spec and input guards.
    spec_plain = (
        cn_grid,
        {"H": hidden, "S": 4, "DOWN_ROWS": down_rows, "FUSE_MLP": False},
        (1, 1, 1),
        {"R": lowrank, "HAS_NEXT_INJ": has_next_inj},
        out_rows,
        tokens,
    )
    spec_fused = (
        cn_grid,
        {"H": hidden, "S": 4, "DOWN_ROWS": down_rows, "FUSE_MLP": True},
        (1, 1, 1),
        {"R": lowrank, "HAS_NEXT_INJ": has_next_inj},
        out_rows,
        tokens,
    )
    bad_r_spec = (cn_grid, {"H": hidden, "S": 4, "FUSE_MLP": False}, (1, 1, 1), {"R": 160}, 164, tokens)
    bad_out_spec = (cn_grid, {"H": hidden, "S": 4, "FUSE_MLP": False}, (1, 1, 1), {"R": lowrank}, lowrank + 2, tokens)

    with pytest.raises(ValueError, match="multiple-of-64"):
        launch_tiled_combine_down(state, block, inj, gain, down_w, spec=bad_r_spec)
    with pytest.raises(ValueError, match="out_rows"):
        launch_tiled_combine_down(state, block, inj, gain, down_w, spec=bad_out_spec)
    with pytest.raises(ValueError, match="state"):
        launch_tiled_combine_down(wrong_state, block, inj, gain, down_w, spec=spec_plain)
    with pytest.raises(ValueError, match="block_output"):
        launch_tiled_combine_down(state, wrong_block, inj, gain, down_w, spec=spec_plain)
    with pytest.raises(ValueError, match="norm_gain"):
        launch_tiled_combine_down(state, block, inj, wrong_gain, down_w, spec=spec_plain)
    with pytest.raises(ValueError, match="down_weight"):
        launch_tiled_combine_down(state, block, inj, gain, wrong_down_cols, spec=spec_plain)
    with pytest.raises(ValueError, match="shared_projected"):
        launch_tiled_combine_down(
            state, block, inj, gain, down_w, spec=spec_fused,
            shared_projected=wrong_block, shared_gate=shared_gate,
        )


def test_prepared_hyperconnection_gate_triton_validates_qwen4_inputs():
    from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate

    gate = object.__new__(PreparedHyperconnectionGate)
    gate.implementation = "triton_bptr_4acc"
    gate.rows, gate.rank, gate.hidden, gate.streams = 64, 256, 2048, 4
    gate.output_shape = (64, 2048)
    gate.weight = torch.empty((8192, 256), dtype=torch.bfloat16, device="meta")

    good_src = torch.empty((64, 256), dtype=torch.bfloat16, device="meta")
    good_norm = torch.empty((64, 8192), dtype=torch.bfloat16, device="meta")

    # Reject Qwen3.8 shapes, non-contiguous strides, and wrong dtypes.
    with pytest.raises(ValueError, match="source"):
        gate(torch.empty((64, 320), dtype=torch.bfloat16, device="meta"), good_norm)
    with pytest.raises(ValueError, match="source"):
        gate(torch.empty((256, 64), dtype=torch.bfloat16, device="meta").t(), good_norm)
    with pytest.raises(ValueError, match="source"):
        gate(torch.empty((64, 256), dtype=torch.float32, device="meta"), good_norm)
    with pytest.raises(ValueError, match="normalized"):
        gate(good_src, torch.empty((64, 10240), dtype=torch.bfloat16, device="meta"))
    with pytest.raises(ValueError, match="normalized"):
        gate(good_src, torch.empty((8192, 64), dtype=torch.bfloat16, device="meta").t())
    with pytest.raises(ValueError, match="normalized"):
        gate(good_src, torch.empty((64, 8192), dtype=torch.float32, device="meta"))


def test_qwen4_hyperconnection_and_ple_cpu_geometry():
    from hyperflare_recipes.recipes.qwen38.hyperconnection import HyperconnectionScratch
    from hyperflare_recipes.recipes.qwen38.ple import (
        PLEScratch,
        PreparedPLE,
        _ple_norm_gains,
        _validate_geometry,
        allocate_convolution_state,
    )

    # Qwen4-35B hyperconnection scratch (replicated R=256 and sharded R=128, 64).
    for lowrank in (256, 128, 64):
        scratch = HyperconnectionScratch.allocate(37, torch.device("cpu"), lowrank=lowrank, hidden_size=2048)
        assert scratch.normalized.shape == (37, 8192)
        assert scratch.block_input.shape == (37, 2048)
        assert scratch.bottleneck.shape == (37, lowrank)
        assert scratch.injection_logits.shape == (37, 4)
        assert scratch.down_and_injection.shape == (37, ((lowrank + 4 + 15) // 16) * 16)
        assert (scratch.gate_logits is not None) is (lowrank < 256)
        priming = scratch.priming_arguments(torch.zeros((37, 8192), dtype=torch.bfloat16), torch.ones(8192))
        assert set(priming) == {"grouped_rmsnorm", "scaled_silu", "combine"}

    # Qwen4-35B PLE scratch, conv state, geometry validation (BF16 and FP32 norm weights), gains, and guard.
    ple_scratch = PLEScratch.allocate(37, torch.device("cpu"), hidden_size=2048)
    assert ple_scratch.embedding.shape == (37, 2048)
    assert ple_scratch.key.shape == (37, 8192)
    assert ple_scratch.value.shape == (37, 2048)
    assert ple_scratch.normalized.shape == (37, 8192)
    assert ple_scratch.output.shape == (37, 8192)

    conv_state = allocate_convolution_state(4, torch.device("cpu"), speculative_tokens=3, hidden_size=2048)
    assert conv_state.shape == (4, 8192, 12)

    for norm_dtype in (torch.bfloat16, torch.float32):
        mod = SimpleNamespace(
            hidden_size=2048,
            hc_count=4,
            short_conv_state_len=9,
            conv1d=SimpleNamespace(weight=torch.zeros((8192, 1, 4), dtype=torch.bfloat16), bias=None),
            norm_key=SimpleNamespace(weight=torch.full((8192,), 0.25, dtype=norm_dtype), group_size=2048, eps=1e-6),
            norm_query=SimpleNamespace(weight=torch.full((8192,), 0.5, dtype=norm_dtype), group_size=2048, eps=1e-6),
            norm_conv=SimpleNamespace(weight=torch.full((8192,), 0.75, dtype=norm_dtype), group_size=2048, eps=1e-6),
        )
        _validate_geometry(mod)
        gains = _ple_norm_gains(mod)
        assert all(g.shape == (8192,) and g.dtype == torch.float32 and g.is_contiguous() for g in gains)
        assert torch.allclose(gains[0], torch.full((8192,), 1.25))

    ple = object.__new__(PreparedPLE)
    ple._fused_triton = True
    ple.scratch = ple_scratch
    ple.residual_width = 8192
    with pytest.raises(ValueError, match="8192"):
        ple.prepare_residual_norm(torch.ones(10240, dtype=torch.float32), eps=1e-6)
    with pytest.raises(ValueError, match="norm_gain"):
        ple.prepare_residual_norm(torch.ones(8192, dtype=torch.bfloat16), eps=1e-6)


def test_qwen4_prepared_hyperconnection_dispatch_cpu_mock(monkeypatch):
    """PreparedHyperconnection.prepare_combine_norm selects SM120 Triton paths for H=2048, R=256."""
    from hyperflare_recipes.recipes.qwen38 import hyperconnection as hc_mod

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    warmup_calls = []

    def fake_warmup_tiled(*args, **kwargs):
        warmup_calls.append(("tiled", kwargs))
        return ("tiled_spec", kwargs)

    def fake_warmup_cn(*args, **kwargs):
        warmup_calls.append(("cn", kwargs))
        return ("cn_spec", kwargs)

    monkeypatch.setattr(hc_mod, "warmup_tiled_combine_down", fake_warmup_tiled)
    monkeypatch.setattr(hc_mod, "warmup_combine_norm", fake_warmup_cn)

    class _SliceStub:
        def __init__(self, tag: str, device=None):
            self.tag = tag
            self.device = device

        def __getitem__(self, _slice):
            return self.tag

    def make_stub(tokens: int, *, has_inj: bool):
        stub = object.__new__(hc_mod.PreparedHyperconnection)
        stub.hidden_size = 2048
        stub.residual_width = 8192
        stub.full_lowrank = 256
        stub.lowrank = 256
        stub.tokens = tokens
        stub.eps = 1e-6
        stub.norm_gain = torch.empty((8192,), dtype=torch.float32, device="meta")
        down_rows = 272 if has_inj else 256
        stub.down = SimpleNamespace(weight=torch.empty((down_rows, 8192), dtype=torch.bfloat16, device="meta"))
        gate = object.__new__(hc_mod.PreparedHyperconnectionGate)
        gate.weight = torch.empty((4, 256), dtype=torch.bfloat16, device="meta")
        stub.gate = gate
        fake_cuda_dev = torch.device("cuda:0")
        stub.scratch = SimpleNamespace(
            normalized=_SliceStub("norm", device=fake_cuda_dev),
            block_input=_SliceStub("blk"),
            injection_logits=_SliceStub("inj"),
            gate_workspace=_SliceStub("gw"),
            bottleneck=_SliceStub("bn"),
        )
        stub.injection = "inj" if has_inj else None
        stub.plans = {}
        return stub

    priming = _SliceStub("priming")

    # 1. tokens=4100 + allow_combine_mix=True selects tiled combine_down for H=2048, R=256.
    first = make_stub(4100, has_inj=True)
    second = make_stub(4100, has_inj=True)
    first.prepare_combine_norm(
        second, priming_state=priming, session=None, name="q4_tiled",
        fuse_mlp=True, allow_triton_combine_norm=True, allow_combine_mix=True,
    )
    assert first.has_combine_mix_mlp is True
    assert first.has_combine_mix is False
    assert "combine_norm" not in first.plans
    assert warmup_calls[-1] == ("tiled", {"eps": 1e-6, "has_next_injection": True, "fuse_mlp": True})

    # 2. tokens=1024 + allow_triton_combine_norm=True selects Triton combine_norm for H=2048.
    first_cn = make_stub(1024, has_inj=True)
    second_cn = make_stub(1024, has_inj=False)
    first_cn.prepare_combine_norm(
        second_cn, priming_state=priming, session=None, name="q4_cn",
        fuse_mlp=False, allow_triton_combine_norm=True, allow_combine_mix=True,
    )
    assert first_cn._triton_combine_norm is not None
    assert first_cn.has_combine_mix is False
    assert "combine_norm" not in first_cn.plans
    assert warmup_calls[-1] == ("cn", {"eps": 1e-6, "fuse_mlp": False})


# ---------------------------------------------------------------------------
# CUDA numerical parity tests (SM120, H=2048/R=256 and H=2560/R=320 and H=3072/R=384)
# ---------------------------------------------------------------------------


@CUDA
@torch.no_grad()
@pytest.mark.parametrize(
    "hidden,tokens",
    [
        (2048, 64),
        (2048, 77),
        (2048, 1024),
        (2048, 2053),
        (2048, 4096),
        (2560, 77),
        (2560, 2053),
        (3072, 77),
        (3072, 2053),
    ],
)
@pytest.mark.parametrize("fuse_mlp", [False, True])
def test_combine_norm_fused_triton_cuda_parity(hidden: int, tokens: int, fuse_mlp: bool):
    device = _require_sm120()
    from hyperflare_recipes.components.hyperconnection_combine import (
        launch_combine_norm,
        warmup_combine_norm,
    )

    res_w = 4 * hidden
    gen = torch.Generator(device=device).manual_seed(3001 + hidden + tokens * 7 + int(fuse_mlp))
    state = (torch.randn((tokens, res_w), generator=gen, device=device) * 0.2).bfloat16().contiguous()
    routed = (torch.randn((tokens, hidden), generator=gen, device=device) * 0.2).bfloat16().contiguous()
    shared = (torch.randn((tokens, hidden), generator=gen, device=device) * 0.2).bfloat16().contiguous()
    sgate = (torch.randn((tokens, 1), generator=gen, device=device) * 0.5).bfloat16().contiguous()
    inj_full = (torch.randn((tokens, 272), generator=gen, device=device) * 0.5).bfloat16().contiguous()
    inj = inj_full[:, 256:260]
    gain = (1.0 + torch.randn(res_w, generator=gen, device=device) * 0.05).float().contiguous()

    c_tmp, n_tmp = torch.empty_like(state), torch.empty_like(state)
    grid, opts = warmup_combine_norm(state, routed, inj, gain, c_tmp, n_tmp, eps=1e-6, fuse_mlp=fuse_mlp)
    assert opts["H"] == hidden

    def run(s, b, i, g, sp, sg):
        if fuse_mlp:
            return launch_combine_norm(s, b, i, g, grid=grid, options=opts, shared_projected=sp, shared_gate=sg)
        return launch_combine_norm(s, b, i, g, grid=grid, options=opts)

    compiled = torch.compile(run, fullgraph=True)
    got_c, got_n = compiled(state, routed, inj, gain, shared, sgate)
    ref_c, ref_n = _ref_combine_norm_fp32(
        state,
        routed,
        inj,
        gain,
        hidden=hidden,
        eps=1e-6,
        shared_projected=shared if fuse_mlp else None,
        shared_gate=sgate if fuse_mlp else None,
    )
    _assert_close_rel("combined", got_c, ref_c)
    _assert_close_rel("normalized", got_n, ref_n)


@CUDA
@torch.no_grad()
@pytest.mark.parametrize(
    "hidden,lowrank,tokens",
    [
        (2048, 256, 4100),
        (2048, 256, 4133),
        (2048, 256, 8192),
        (2048, 128, 4133),
        (2048, 64, 4133),
        (2560, 320, 4133),
        (2560, 320, 8192),
        (3072, 384, 4133),
    ],
)
@pytest.mark.parametrize("fuse_mlp", [False, True])
@pytest.mark.parametrize("has_next_inj", [True, False])
def test_tiled_combine_down_fused_triton_cuda_parity(
    hidden: int, lowrank: int, tokens: int, fuse_mlp: bool, has_next_inj: bool
):
    device = _require_sm120()
    from hyperflare_recipes.components.hyperconnection_combine import (
        launch_tiled_combine_down,
        warmup_tiled_combine_down,
    )

    res_w = 4 * hidden
    down_rows = ((lowrank + 4 + 15) // 16) * 16 if has_next_inj else lowrank
    gen = torch.Generator(device=device).manual_seed(4001 + hidden + lowrank * 3 + tokens + int(fuse_mlp) * 11 + int(has_next_inj))
    state = (torch.randn((tokens, res_w), generator=gen, device=device) * 0.2).bfloat16().contiguous()
    routed = (torch.randn((tokens, hidden), generator=gen, device=device) * 0.2).bfloat16().contiguous()
    shared = (torch.randn((tokens, hidden), generator=gen, device=device) * 0.2).bfloat16().contiguous()
    sgate_full = (torch.randn((tokens, 4), generator=gen, device=device) * 0.5).bfloat16().contiguous()
    sgate = sgate_full[:, :1]
    inj_full = (torch.randn((tokens, lowrank + 16), generator=gen, device=device) * 0.5).bfloat16().contiguous()
    inj = inj_full[:, lowrank:lowrank + 4]
    gain = (1.0 + torch.randn(res_w, generator=gen, device=device) * 0.05).float().contiguous()
    down_w = (torch.randn((down_rows, res_w), generator=gen, device=device) * 0.01).bfloat16().contiguous()

    c_tmp, n_tmp = torch.empty_like(state), torch.empty_like(state)
    bn_tmp = torch.empty((tokens, lowrank), dtype=torch.bfloat16, device=device)
    spec = warmup_tiled_combine_down(
        state, routed, inj, gain, down_w, c_tmp, n_tmp, bn_tmp,
        eps=1e-6, has_next_injection=has_next_inj, fuse_mlp=fuse_mlp,
    )

    def run(s, b, i, g, w, sp, sg):
        if fuse_mlp:
            return launch_tiled_combine_down(s, b, i, g, w, spec=spec, shared_projected=sp, shared_gate=sg)
        return launch_tiled_combine_down(s, b, i, g, w, spec=spec)

    compiled = torch.compile(run, fullgraph=True)
    got_c, got_n, got_bn, got_inj = compiled(state, routed, inj, gain, down_w, shared, sgate)
    ref_c, ref_n, ref_bn, ref_inj = _ref_combine_down_silu_fp32(
        state,
        routed,
        inj,
        gain,
        down_w,
        hidden=hidden,
        lowrank=lowrank,
        eps=1e-6,
        has_next_injection=has_next_inj,
        shared_projected=shared if fuse_mlp else None,
        shared_gate=sgate if fuse_mlp else None,
    )
    _assert_close_rel("combined", got_c, ref_c)
    _assert_close_rel("normalized", got_n, ref_n)
    _assert_close_rel("bottleneck", got_bn, ref_bn)
    if has_next_inj:
        assert got_inj is not None and ref_inj is not None
        _assert_close_rel("next_injection", got_inj, ref_inj)
    else:
        assert got_inj is None


@CUDA
@torch.no_grad()
@pytest.mark.parametrize(
    "hidden,rank,rows",
    [
        (2048, 256, 64),
        (2048, 256, 77),
        (2048, 256, 520),
        (2048, 256, 4096),
        (2560, 320, 77),
        (2560, 320, 520),
        (3072, 384, 77),
    ],
)
def test_hyperconnection_gate_fused_triton_cuda_parity(hidden: int, rank: int, rows: int):
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    device = torch.device("cuda", 0)
    cap = torch.cuda.get_device_capability(device)
    if cap == (12, 1):
        if rank > 320:
            pytest.skip("SM121 Triton hyperconnection gate caps eligibility at rank <= 320")
    elif cap != (12, 0):
        pytest.skip("requires SM120 or SM121 GPU")
    from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate
    from ignition.preparation.tuning import RecordedPreparationSession

    res_w = 4 * hidden
    gen = torch.Generator(device="cpu").manual_seed(5001 + hidden + rank + rows)
    weight = (torch.randn((res_w, rank), generator=gen) * 0.05).bfloat16().to(device).contiguous()
    bottleneck = (torch.randn((rows, rank), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    normalized = (torch.randn((rows, res_w), generator=gen) * 0.5).bfloat16().to(device).contiguous()

    expected = _ref_gate_fp32(bottleneck, weight, normalized, hidden=hidden)

    with RecordedPreparationSession(
        device=device,
        checkpoint=f"test-q4-gate-{hidden}-{rank}-{rows}",
        workload_schema="test-q4-gate",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        src_ex = torch.zeros((rows, rank), dtype=torch.bfloat16, device=device)
        norm_ex = torch.zeros((rows, res_w), dtype=torch.bfloat16, device=device)
        out_ex = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
        ws_ex = torch.zeros((rows, res_w), dtype=torch.bfloat16, device=device)
        gate = PreparedHyperconnectionGate(
            src_ex, weight, norm_ex, out_ex, ws_ex,
            session=session, name="gate", allow_triton_gate=True,
        )
        assert gate.implementation == "triton_bptr_4acc"
        if cap == (12, 1):
            assert gate._options["BM"] == 64
            assert gate._options["EVICT_NORM"] is True
        gate.functional(session=session)
        if gate.plan is not None:
            session.tune(show_progress=False)

        compiled = torch.compile(gate, fullgraph=True)
        got = compiled(bottleneck, normalized)
    _assert_close_rel("gate", got, expected)


@CUDA
@torch.no_grad()
@pytest.mark.parametrize("rows,expect_tiled", [(1024, False), (4133, True)])
@pytest.mark.parametrize("fuse_mlp", [False, True])
@pytest.mark.parametrize("has_next_inj", [True, False])
@pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float32])
def test_qwen4_prepared_hyperconnection_cuda(
    rows: int, expect_tiled: bool, fuse_mlp: bool, has_next_inj: bool, norm_dtype: torch.dtype
):
    device = _require_sm120()
    from hyperflare_recipes.recipes.qwen38.hyperconnection import (
        HyperconnectionScratch,
        PreparedHyperconnection,
    )
    from ignition.preparation.tuning import RecordedPreparationSession

    hidden, lowrank = 2048, 256
    res_w = 4 * hidden
    first_mod = _make_hc_module(
        device, hidden_size=hidden, lowrank=lowrank, has_injection=True, seed=6100 + rows, norm_dtype=norm_dtype
    )
    second_mod = _make_hc_module(
        device, hidden_size=hidden, lowrank=lowrank, has_injection=has_next_inj, seed=6200 + rows, norm_dtype=norm_dtype
    )

    gen = torch.Generator(device="cpu").manual_seed(6300 + rows + int(fuse_mlp) * 3 + int(has_next_inj))
    residual = (torch.randn((rows, res_w), generator=gen) * 0.2).bfloat16().to(device).contiguous()
    routed = (torch.randn((rows, hidden), generator=gen) * 0.2).bfloat16().to(device).contiguous()
    shared = (torch.randn((rows, hidden), generator=gen) * 0.2).bfloat16().to(device).contiguous()
    sgate = (torch.randn((rows, 1), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    inj = (torch.randn((rows, 272), generator=gen) * 0.5).bfloat16().to(device).contiguous()[:, 256:260]

    with RecordedPreparationSession(
        device=device,
        checkpoint=f"test-q4-hc-{rows}-{int(fuse_mlp)}-{int(has_next_inj)}-{norm_dtype}",
        workload_schema="test-q4-hc",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        scratch = HyperconnectionScratch.allocate(rows, device, lowrank=lowrank, hidden_size=hidden)
        priming = torch.zeros_like(scratch.normalized)
        first = PreparedHyperconnection(
            first_mod, scratch, priming_state=priming, session=session, name="first", allow_triton_gate=True
        )
        second = PreparedHyperconnection(
            second_mod, scratch, priming_state=priming, session=session, name="second", allow_triton_gate=True
        )
        assert first.gate.implementation == "triton_bptr_4acc"
        assert second.gate.implementation == "triton_bptr_4acc"

        first.prepare_combine_norm(
            second, priming_state=priming, session=session, name="cn",
            fuse_mlp=fuse_mlp, allow_triton_combine_norm=True, allow_combine_mix=True,
        )
        assert "combine_norm" not in first.plans
        assert first.has_combine_mix_mlp is (expect_tiled and fuse_mlp)
        assert first.has_combine_mix is (expect_tiled and not fuse_mlp)
        if not expect_tiled:
            assert (first._triton_combine_norm_mlp if fuse_mlp else first._triton_combine_norm) is not None

        first.functional(session=session)
        second.functional(session=session)
        session.tune(show_progress=False)

        if expect_tiled:
            got_c, got_mixed, got_next_inj = (
                first.combine_mix_mlp_runtime(residual, routed, shared, sgate, inj)
                if fuse_mlp
                else first.combine_mix_runtime(residual, routed, inj)
            )
        else:
            got_c, got_n = (
                first.combine_norm_mlp_runtime(residual, routed, shared, sgate, inj)
                if fuse_mlp
                else first.combine_norm_runtime(residual, routed, inj)
            )
            got_mixed, got_next_inj = second.mix_runtime(got_c, got_n)

    ref_c, ref_n, ref_bn, ref_next_inj = _ref_combine_down_silu_fp32(
        residual,
        routed,
        inj,
        second.norm_gain,
        second.down.weight,
        hidden=hidden,
        lowrank=lowrank,
        eps=second.eps,
        has_next_injection=has_next_inj,
        shared_projected=shared if fuse_mlp else None,
        shared_gate=sgate if fuse_mlp else None,
    )
    ref_mixed = _ref_gate_fp32(ref_bn, second_mod.input_mix_weight_up.weight, ref_n, hidden=hidden)
    _assert_close_rel("combined", got_c, ref_c)
    _assert_close_rel("mixed", got_mixed, ref_mixed)
    if has_next_inj:
        assert got_next_inj is not None and ref_next_inj is not None
        _assert_close_rel("next_injection", got_next_inj, ref_next_inj)
    else:
        assert got_next_inj is None


@CUDA
@torch.no_grad()
@pytest.mark.parametrize(
    "hidden,weight_dtype",
    [(2048, torch.bfloat16), (2048, torch.float32), (2560, torch.float32), (3072, torch.float32)],
)
@pytest.mark.parametrize("tokens,sequences", [(1, 1), (37, 3), (128, 16), (2053, 1)])
def test_ple_fused_triton_cuda_parity(hidden: int, weight_dtype: torch.dtype, tokens: int, sequences: int):
    device = _require_sm12x()
    import triton
    from hyperflare_recipes.recipes.qwen38.ple import (
        _PLE_KERNEL_CONFIG,
        _ple_combine_output_512,
        _ple_gate_norm_512,
    )
    from ignition.preparation.triton import warmup_triton

    res_w = 4 * hidden
    gen = torch.Generator(device=device).manual_seed(7001 + hidden + tokens * 17 + sequences)
    key_raw = torch.randn((tokens, res_w), generator=gen, dtype=torch.bfloat16, device=device) * 0.2
    value = torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16, device=device) * 0.2
    source = torch.randn((tokens, res_w), generator=gen, dtype=torch.bfloat16, device=device) * 0.2
    convolved = torch.randn((tokens, res_w), generator=gen, dtype=torch.bfloat16, device=device) * 0.2

    def make_gain():
        w = (torch.randn(res_w, generator=gen, device=device) * 0.1).to(weight_dtype)
        return (1.0 + w.float()).contiguous()

    w_key, w_query, w_conv, w_next = make_gain(), make_gain(), make_gain(), make_gain()
    active_tokens = max(1, tokens - (3 if tokens > 4 else 0))
    starts = torch.linspace(0, active_tokens, sequences + 1, dtype=torch.int32, device=device)
    slots = torch.arange(sequences, dtype=torch.int64, device=device)
    if sequences > 1:
        slots[-1] = -1
    num_seqs = torch.tensor([sequences], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([active_tokens], dtype=torch.int32, device=device)

    grid = (tokens * 4, 1, 1)
    gate_opts = {
        "EPS_K": 1e-6,
        "EPS_Q": 1e-6,
        "EPS_C": 1e-6,
        "MAX_SEQS": sequences,
        "SEQ_BLOCK": triton.next_power_of_2(sequences),
        "EVICT_IO": tokens >= 2048,
        "H": hidden,
        "enable_fp_fusion": False,
    }
    sig_tmp = torch.empty((tokens, 4), dtype=torch.bfloat16, device=device)
    norm_tmp = torch.empty_like(source)
    out_tmp = torch.empty_like(source)
    next_tmp = torch.empty_like(source)
    warmup_triton(
        _ple_gate_norm_512.fn,
        (key_raw, value, source, w_key, w_query, w_conv, starts, slots, num_seqs, num_tokens, sig_tmp, norm_tmp),
        grid,
        num_warps=_PLE_KERNEL_CONFIG.num_warps,
        num_stages=_PLE_KERNEL_CONFIG.num_stages,
        **gate_opts,
    )
    for add_res, emit_norm in ((False, False), (True, False), (True, True)):
        warmup_triton(
            _ple_combine_output_512.fn,
            (source, convolved, value, sig_tmp, w_next, out_tmp, next_tmp),
            grid,
            num_warps=_PLE_KERNEL_CONFIG.num_warps,
            num_stages=_PLE_KERNEL_CONFIG.num_stages,
            ADD_RESIDUAL=add_res,
            EMIT_NORM=emit_norm,
            NORM_EPS=1e-6 if emit_norm else 0.0,
            EVICT_IO=tokens >= 2048,
            H=hidden,
            enable_fp_fusion=False,
        )

    def run_fused(k_in, v_in, s_in, c_in, st, sl, ns, nt):
        sig = torch.empty((tokens, 4), dtype=torch.bfloat16, device=device)
        norm = torch.empty_like(s_in)
        torch.library.wrap_triton(_ple_gate_norm_512)[grid](
            k_in, v_in, s_in, w_key, w_query, w_conv, st, sl, ns, nt, sig, norm, **gate_opts,
        )
        ple_only = torch.empty_like(s_in)
        dummy = torch.empty((1,), dtype=torch.bfloat16, device=device)
        torch.library.wrap_triton(_ple_combine_output_512)[grid](
            s_in, c_in, v_in, sig, w_conv, ple_only, dummy,
            ADD_RESIDUAL=False, EMIT_NORM=False, NORM_EPS=0.0,
            EVICT_IO=tokens >= 2048, H=hidden, enable_fp_fusion=False,
        )
        res_out = torch.empty_like(s_in)
        next_norm = torch.empty_like(s_in)
        torch.library.wrap_triton(_ple_combine_output_512)[grid](
            s_in, c_in, v_in, sig, w_next, res_out, next_norm,
            ADD_RESIDUAL=True, EMIT_NORM=True, NORM_EPS=1e-6,
            EVICT_IO=tokens >= 2048, H=hidden, enable_fp_fusion=False,
        )
        return norm, ple_only, res_out, next_norm

    compiled = torch.compile(run_fused, fullgraph=True)
    for ns_val, nt_val in ((sequences, active_tokens), (0, 0)):
        num_seqs.fill_(ns_val)
        num_tokens.fill_(nt_val)
        norm_got, ple_got, res_got, next_got = compiled(
            key_raw, value, source, convolved, starts, slots, num_seqs, num_tokens,
        )
        norm_ref, ple_ref, res_ref, next_ref = _ref_ple_fp32(
            key_raw, value, source, convolved, w_key, w_query, w_conv, w_next,
            starts, slots, num_seqs, num_tokens, hidden=hidden, eps=1e-6,
        )
        _assert_close_rel("norm", norm_got, norm_ref)
        _assert_close_rel("ple", ple_got, ple_ref)
        _assert_close_rel("res", res_got, res_ref)
        _assert_close_rel("next", next_got, next_ref)
        if nt_val == 0:
            assert torch.count_nonzero(norm_got) == 0


@CUDA
@torch.no_grad()
def test_qwen4_prepared_ple_fused_cuda():
    """Exercise PreparedPLE._run_fused, add_to_residual, __call__, and prepare_residual_norm at H=2048."""
    device = _require_sm12x()
    import triton
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm
    from hyperflare_recipes.recipes.qwen38.ple import (
        PLEMetadata,
        PLEScratch,
        PreparedPLE,
        _PLE_KERNEL_CONFIG,
        _ple_combine_output_512,
        _ple_gate_norm_512,
        _ple_norm_gains,
    )
    from ignition.preparation.triton import warmup_triton

    hidden, tokens, sequences = 2048, 77, 3
    res_w = 4 * hidden
    gen = torch.Generator(device=device).manual_seed(8001)

    embedding = torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16, device=device) * 0.2
    key_raw = torch.randn((tokens, res_w), generator=gen, dtype=torch.bfloat16, device=device) * 0.2
    value = torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16, device=device) * 0.2
    source = torch.randn((tokens, res_w), generator=gen, dtype=torch.bfloat16, device=device) * 0.2
    convolved = torch.randn((tokens, res_w), generator=gen, dtype=torch.bfloat16, device=device) * 0.2

    norm_key = Qwen4ExpTextRMSNorm(res_w, group_size=hidden, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    norm_query = Qwen4ExpTextRMSNorm(res_w, group_size=hidden, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    norm_conv = Qwen4ExpTextRMSNorm(res_w, group_size=hidden, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    next_norm_mod = Qwen4ExpTextRMSNorm(res_w, group_size=hidden, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    for mod in (norm_key, norm_query, norm_conv, next_norm_mod):
        mod.weight.normal_(0.0, 0.1, generator=gen)
    next_gain = (1.0 + next_norm_mod.weight.float()).contiguous()

    meta = PLEMetadata.allocate(tokens, sequences, device)
    meta.query_start_loc.copy_(torch.tensor([0, 25, 55, 70], dtype=torch.int32, device=device))
    meta.convolution_slots.copy_(torch.tensor([0, 1, -1], dtype=torch.int64, device=device))
    meta.num_seqs.fill_(3)
    meta.num_tokens.fill_(70)

    ple_mod = SimpleNamespace(norm_key=norm_key, norm_query=norm_query, norm_conv=norm_conv)
    scratch = PLEScratch.allocate(tokens, device, hidden_size=hidden)

    ple = object.__new__(PreparedPLE)
    ple.module = ple_mod
    ple.hidden_size = hidden
    ple.residual_width = res_w
    ple.tokens = tokens
    ple.device = device
    ple.source = source
    ple.scratch = scratch
    ple._fused_triton = True
    ple._evict_io = False
    ple._ple_grid = (tokens * 4, 1, 1)
    ple._w_key, ple._w_query, ple._w_conv = _ple_norm_gains(ple_mod)
    ple._gate_options = {
        "EPS_K": 1e-6,
        "EPS_Q": 1e-6,
        "EPS_C": 1e-6,
        "MAX_SEQS": sequences,
        "SEQ_BLOCK": triton.next_power_of_2(sequences),
        "EVICT_IO": False,
        "H": hidden,
        "enable_fp_fusion": False,
    }
    ple._next_norm_gain = None
    ple._next_norm_eps = 0.0
    ple.embedding_lookup = lambda _src, _meta: embedding
    ple.key_projection = lambda _emb: key_raw
    ple.value_projection = lambda _emb: value
    ple._run_convolve = lambda _norm, _meta, _parts: convolved

    sig_tmp = torch.empty((tokens, 4), dtype=torch.bfloat16, device=device)
    warmup_triton(
        _ple_gate_norm_512.fn,
        (
            scratch.key, scratch.value, source.view(tokens, res_w),
            ple._w_key, ple._w_query, ple._w_conv,
            meta.query_start_loc, meta.convolution_slots, meta.num_seqs, meta.num_tokens,
            sig_tmp, scratch.normalized,
        ),
        ple._ple_grid,
        num_warps=_PLE_KERNEL_CONFIG.num_warps,
        num_stages=_PLE_KERNEL_CONFIG.num_stages,
        **ple._gate_options,
    )
    for add_res in (False, True):
        warmup_triton(
            _ple_combine_output_512.fn,
            (source.view(tokens, res_w), scratch.convolved, scratch.value, sig_tmp, ple._w_conv, scratch.output, scratch.gated),
            ple._ple_grid,
            num_warps=_PLE_KERNEL_CONFIG.num_warps,
            num_stages=_PLE_KERNEL_CONFIG.num_stages,
            ADD_RESIDUAL=add_res,
            EMIT_NORM=False,
            NORM_EPS=0.0,
            EVICT_IO=False,
            H=hidden,
            enable_fp_fusion=False,
        )
    ple.prepare_residual_norm(next_gain, eps=1e-6)
    ple.scratch = ple.source = None

    before = source.clone()
    got_ple = ple(source, meta)
    got_res, got_next = ple.add_to_residual(source, meta)
    assert torch.equal(source, before)
    assert got_next is not None

    ple._fused_triton = False
    canon_ple = ple(source, meta)
    canon_res = source + canon_ple
    canon_next = next_norm_mod(canon_res)

    _assert_close_rel("ple", got_ple, canon_ple)
    _assert_close_rel("residual", got_res, canon_res)
    _assert_close_rel("next_norm", got_next, canon_next)


def test_sm121_triton_gate_options_and_mxfp8_rejection(monkeypatch):
    from hyperflare_recipes.components import hyperconnection_gate as gate_mod

    warmed = []

    def fake_warmup(fn, args, grid, **options):
        warmed.append((grid, dict(options)))

    monkeypatch.setattr(gate_mod, "warmup_triton", fake_warmup)

    class _FakeCudaTensor:
        def __init__(self, shape, dtype=torch.bfloat16):
            self.shape = tuple(shape)
            self.dtype = dtype
            self.device = torch.device("cuda:0")

        def is_contiguous(self):
            return True

    orig_ones = torch.ones
    orig_empty = torch.empty

    def _fake_alloc(orig_fn):
        def _wrapped(size, *args, dtype=None, device=None, **kwargs):
            if device is not None and torch.device(device).type == "cuda":
                return _FakeCudaTensor(size, dtype=dtype or torch.float32)
            return orig_fn(size, *args, dtype=dtype, device=device, **kwargs)
        return _wrapped

    monkeypatch.setattr(torch, "ones", _fake_alloc(orig_ones))
    monkeypatch.setattr(torch, "empty", _fake_alloc(orig_empty))

    # SM121 rank<=320 uses BM=64 and EVICT_NORM=True and supports emit_mxfp8.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    for hidden, rank in ((2048, 128), (2048, 256), (2560, 320)):
        for rows in (64, 128, 256, 512, 4096):
            warmed.clear()
            gate = gate_mod.PreparedHyperconnectionGate(
                _FakeCudaTensor((rows, rank)),
                _FakeCudaTensor((4 * hidden, rank)),
                _FakeCudaTensor((rows, 4 * hidden)),
                _FakeCudaTensor((rows, hidden)),
                workspace=None,
                session=None,
                name=f"sm121_r{rank}_{rows}",
                allow_triton_gate=True,
            )
            assert gate.implementation == "triton_bptr_4acc"
            assert gate._options["BM"] == 64
            assert gate._options["EVICT_NORM"] is True
            assert gate._grid == (((rows + 63) // 64) * (hidden // 32), 1, 1)
            expected_warmups = 2 if (rows >= 4096 and rank in (256, 320)) else 1
            assert len(warmed) == expected_warmups

    # SM121 rank > 320 (including first excluded aligned rank 352 and rank 384) falls back to b12x.
    declared = []
    monkeypatch.setattr(gate_mod, "declare", lambda session, reqs: declared.append(reqs))
    for hidden, rank in ((2560, 352), (3072, 384)):
        warmed.clear()
        before = len(declared)
        fallback_gate = gate_mod.PreparedHyperconnectionGate(
            _FakeCudaTensor((256, rank)),
            _FakeCudaTensor((4 * hidden, rank)),
            _FakeCudaTensor((256, 4 * hidden)),
            _FakeCudaTensor((256, hidden)),
            workspace=None,
            session=None,
            name=f"sm121_r{rank}_256",
            allow_triton_gate=True,
        )
        assert fallback_gate.implementation is None
        assert fallback_gate.plan is not None
        assert len(warmed) == 0
        assert len(declared) == before + 1

    # SM121 rank <= 320 enables emit_mxfp8 packed gate; rank > 320 and non-SM120/SM121 reject it.
    for hidden, rank in ((2048, 256), (2560, 320)):
        warmed.clear()
        packed_gate = gate_mod.PreparedHyperconnectionGate(
            _FakeCudaTensor((128, rank)),
            _FakeCudaTensor((4 * hidden, rank)),
            _FakeCudaTensor((128, 4 * hidden)),
            _FakeCudaTensor((128, hidden)),
            workspace=None,
            session=None,
            name=f"sm121_mxfp8_r{rank}",
            allow_triton_gate=True,
            emit_mxfp8=True,
            mxfp8_pack_bf16_cols=hidden,
        )
        assert packed_gate.implementation == "triton_bptr_4acc_mxfp8_packed"
        assert packed_gate.plan is None
        assert packed_gate._evict_mxfp8_norm is True
        assert len(warmed) == 1

    with pytest.raises(ValueError, match="SM120/SM121"):
        gate_mod.PreparedHyperconnectionGate(
            _FakeCudaTensor((128, 384)),
            _FakeCudaTensor((4 * 3072, 384)),
            _FakeCudaTensor((128, 4 * 3072)),
            _FakeCudaTensor((128, 3072)),
            workspace=None,
            session=None,
            name="sm121_mxfp8_reject_r384",
            allow_triton_gate=True,
            emit_mxfp8=True,
            mxfp8_pack_bf16_cols=3072,
        )

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 3))
    with pytest.raises(ValueError, match="SM120/SM121"):
        gate_mod.PreparedHyperconnectionGate(
            _FakeCudaTensor((128, 256)),
            _FakeCudaTensor((4 * 2048, 256)),
            _FakeCudaTensor((128, 4 * 2048)),
            _FakeCudaTensor((128, 2048)),
            workspace=None,
            session=None,
            name="sm103_mxfp8_reject",
            allow_triton_gate=True,
            emit_mxfp8=True,
            mxfp8_pack_bf16_cols=2048,
        )

    # SM120 retains BM=128 for rows>=512 and EVICT_NORM=(rows>=4096).
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    for rows, exp_bm, exp_evict in ((128, 64, False), (512, 128, False), (4096, 128, True)):
        warmed.clear()
        gate = gate_mod.PreparedHyperconnectionGate(
            _FakeCudaTensor((rows, 256)),
            _FakeCudaTensor((4 * 2048, 256)),
            _FakeCudaTensor((rows, 4 * 2048)),
            _FakeCudaTensor((rows, 2048)),
            workspace=None,
            session=None,
            name=f"sm120_r256_{rows}",
            allow_triton_gate=True,
        )
        assert gate.implementation == "triton_bptr_4acc"
        assert gate._options["BM"] == exp_bm
        assert gate._options["EVICT_NORM"] is exp_evict


def test_prepared_gdn_mixed_mxfp8_qkvz_bf16_ba_input_encoding(monkeypatch):
    """Real PreparedGDN enables partial input_encoded for MXFP8 in_proj_qkvz + BF16 in_proj_ba
    only when ba_shard_tokens is None, preserving row-shard DMA's all-or-nothing fallback."""
    from dataclasses import dataclass
    from types import SimpleNamespace
    import b12x.gemm.blockscaled as blockscaled_mod
    import hyperflare_recipes.components.gated_delta as gdn_mod

    class _FakeMXFP8Weight:
        pass

    class _FakeCudaTensor:
        def __init__(self, shape, dtype=torch.bfloat16):
            self.shape = tuple(shape)
            self.ndim = len(self.shape)
            self.dtype = dtype
            self.device = torch.device("cuda:0")
            s = []
            acc = 1
            for dim in reversed(self.shape):
                s.append(acc)
                acc *= dim
            self._stride = tuple(reversed(s))

        def stride(self, dim=None):
            return self._stride if dim is None else self._stride[dim]

        def is_contiguous(self):
            return True

        def numel(self):
            acc = 1
            for d in self.shape:
                acc *= d
            return acc

        def narrow(self, dim, start, length):
            sh = list(self.shape)
            sh[dim] = length
            return _FakeCudaTensor(sh, self.dtype)

        def view(self, *shape):
            return _FakeCudaTensor(shape, self.dtype)

        def item(self):
            return 0

        def split(self, sizes, dim=-1):
            return tuple(_FakeCudaTensor((*self.shape[:-1], s), self.dtype) for s in sizes)

        def chunk(self, n, dim=-1):
            return tuple(_FakeCudaTensor((*self.shape[:-1], self.shape[-1] // n), self.dtype) for _ in range(n))

    monkeypatch.setattr(blockscaled_mod, "MXFP8LinearWeight", _FakeMXFP8Weight)
    monkeypatch.setattr(gdn_mod.sm103, "is_sm103", lambda _dev: False)
    monkeypatch.setattr(gdn_mod, "declare", lambda *_a, **_kw: None)
    monkeypatch.setattr(gdn_mod, "register_finalizer", lambda *_a, **_kw: None)
    monkeypatch.setattr(gdn_mod, "prepare_sequence_binding", lambda *_a, **_kw: None)
    monkeypatch.setattr(gdn_mod, "PreparedGatedRMSNorm", lambda *_a, **_kw: SimpleNamespace(output=None))
    monkeypatch.setattr(gdn_mod.short_conv, "Caps", lambda **_kw: SimpleNamespace())
    monkeypatch.setattr(
        gdn_mod.short_conv,
        "plan",
        lambda *_a, **_kw: SimpleNamespace(request=lambda **_rkw: None, scratch_specs={}),
    )
    monkeypatch.setattr(gdn_mod.gdn_prefill, "Caps", lambda **_kw: SimpleNamespace())
    monkeypatch.setattr(
        gdn_mod.gdn_prefill,
        "plan",
        lambda *_a, **_kw: SimpleNamespace(request=lambda **_rkw: None, scratch_specs={}),
    )

    proj_calls = []

    class _RecordingQuantProj:
        def __init__(self, inputs, weight, output, *, encoded=None, name="", **_kw):
            self.name = name
            self.encoded = encoded
            self.output = output

        def __call__(self, source, *, encoded_bases=None):
            proj_calls.append((self.name, encoded_bases is not None))
            return self.output

    class _RecordingUnquantProj:
        def __init__(self, inputs, weight, output, *, name="", **_kw):
            self.name = name
            self.output = output

        def __call__(self, source):
            proj_calls.append((self.name, False))
            return self.output

    monkeypatch.setattr(gdn_mod, "QuantizedProjection", _RecordingQuantProj)
    monkeypatch.setattr(gdn_mod, "UnquantizedProjection", _RecordingUnquantProj)

    tokens, hidden = 64, 2560
    kh, vh = 8, 24
    conv_dim = (2 * kh + vh) * 128
    v_dim = vh * 128
    qkvz_dim = conv_dim + v_dim
    ba_dim = 2 * vh

    @dataclass
    class _FakeScratch:
        qkv: object
        conv_out: object
        z: object
        b: object
        a: object
        core_out: object
        gated: object
        output: object
        projected_qkvz: object
        projected_ba: object

        mxfp8_output = None

        def allocate_mxfp8_output(self, **_kw):
            return None

    module = SimpleNamespace(
        hidden_size=hidden,
        num_k_heads=kh,
        num_v_heads=vh,
        head_k_dim=128,
        head_v_dim=128,
        key_dim=kh * 128,
        value_dim=v_dim,
        conv_dim=conv_dim,
        conv_kernel_size=4,
        rms_norm_eps=1e-6,
        activation="silu",
        conv1d=SimpleNamespace(weight=_FakeCudaTensor((conv_dim, 1, 4), torch.bfloat16), bias=None),
        A_log=_FakeCudaTensor((vh,), torch.float32),
        dt_bias=_FakeCudaTensor((vh,), torch.float32),
        norm=SimpleNamespace(weight=_FakeCudaTensor((128,), torch.float32), eps=1e-6, activation="silu"),
    )

    def _make_gdn(weights, *, input_encoded, ba_shard_tokens=None, allow_partial_input_encoded=False):
        source = _FakeCudaTensor((tokens, hidden), torch.bfloat16)
        qkvz_buf = _FakeCudaTensor((tokens, qkvz_dim), torch.bfloat16)
        ba_buf = _FakeCudaTensor((tokens, ba_dim), torch.bfloat16)
        scratch = _FakeScratch(
            qkv=_FakeCudaTensor((tokens, conv_dim), torch.bfloat16),
            conv_out=_FakeCudaTensor((tokens, conv_dim), torch.bfloat16),
            z=_FakeCudaTensor((tokens, v_dim), torch.bfloat16),
            b=_FakeCudaTensor((tokens, vh), torch.bfloat16),
            a=_FakeCudaTensor((tokens, vh), torch.bfloat16),
            core_out=_FakeCudaTensor((tokens, v_dim), torch.bfloat16),
            gated=_FakeCudaTensor((tokens, v_dim), torch.bfloat16),
            output=_FakeCudaTensor((tokens, hidden), torch.bfloat16),
            projected_qkvz=qkvz_buf,
            projected_ba=ba_buf,
        )
        # Override qkv / z / b / a strides to match packed qkvz / ba row strides
        scratch.qkv._stride = (qkvz_dim, 1)
        scratch.z._stride = (qkvz_dim, 1)
        scratch.b._stride = (ba_dim, 1)
        scratch.a._stride = (ba_dim, 1)
        state = SimpleNamespace(
            convolution=_FakeCudaTensor((2, conv_dim, 3), torch.bfloat16),
            recurrent=_FakeCudaTensor((2, vh, 128, 128), torch.float32),
        )
        meta = SimpleNamespace(
            max_seqs=2,
            cu_seqlens=_FakeCudaTensor((3,), torch.int32),
            initial_state_indices=_FakeCudaTensor((2,), torch.int32),
            final_state_indices=_FakeCudaTensor((2,), torch.int32),
            checkpoint_state_indices=_FakeCudaTensor((0,), torch.int32),
            checkpoint_offsets=_FakeCudaTensor((0,), torch.int32),
            num_seqs=_FakeCudaTensor((1,), torch.int32),
            num_tokens=_FakeCudaTensor((1,), torch.int32),
            slot_indices=_FakeCudaTensor((tokens,), torch.int32),
            query_start_loc=_FakeCudaTensor((3,), torch.int32),
            cache_indices=_FakeCudaTensor((2,), torch.int32),
            has_initial_state=_FakeCudaTensor((2,), torch.bool),
            state_indices=_FakeCudaTensor((2, 1), torch.int32),
        )
        return gdn_mod.PreparedGDN(
            module,
            weights,
            source,
            scratch,
            state,
            meta,
            mode="prefill",
            session=None,
            name="gdn_test",
            input_encoded=input_encoded,
            ba_shard_tokens=ba_shard_tokens,
            allow_partial_input_encoded=allow_partial_input_encoded,
            partitions=SimpleNamespace(parts=()),
        )

    mixed_weights = {
        "in_proj_qkvz": _FakeMXFP8Weight(),
        "in_proj_ba": torch.empty((ba_dim, hidden), dtype=torch.bfloat16),
        "out_proj": _FakeMXFP8Weight(),
    }

    # 1. Explicit allow_partial_input_encoded=True (ba_shard_tokens=None): accepts partial encoded input for in_proj_qkvz only.
    gdn_mixed = _make_gdn(
        mixed_weights, input_encoded=("fake_enc",), ba_shard_tokens=None, allow_partial_input_encoded=True
    )
    assert gdn_mixed.accepts_input_encoded is True
    assert gdn_mixed.all_inputs_encoded is False
    assert gdn_mixed._input_encoded_keys == frozenset(("in_proj_qkvz",))
    assert gdn_mixed.projections["in_proj_qkvz"].encoded == ("fake_enc",)
    assert not hasattr(gdn_mixed.projections["in_proj_ba"], "encoded")
    gdn_mixed._functional_ready = True
    proj_calls.clear()
    gdn_mixed.project_input_runtime(
        _FakeCudaTensor((tokens, hidden), torch.bfloat16),
        input_encoded_bases=("v", "sr", "sm"),
    )
    assert ("gdn_test.in_proj_qkvz", True) in proj_calls
    assert ("gdn_test.in_proj_ba", False) in proj_calls

    # 2. Default allow_partial_input_encoded=False with ba_shard_tokens=None (row-shard DMA fallback
    # when att_mxfp8_ba_buffers is None): keeps in_proj_qkvz unencoded so BF16 fallback runs cleanly.
    gdn_default_fallback = _make_gdn(
        mixed_weights, input_encoded=("fake_enc",), ba_shard_tokens=None, allow_partial_input_encoded=False
    )
    assert gdn_default_fallback.accepts_input_encoded is False
    assert gdn_default_fallback.all_inputs_encoded is False
    assert gdn_default_fallback._input_encoded_keys == frozenset()
    assert gdn_default_fallback.projections["in_proj_qkvz"].encoded is None

    # 3. Row-sharded without in_proj_ba_replicated (ba_shard_tokens=32): preserves all-or-nothing fallback.
    gdn_sharded = _make_gdn(
        mixed_weights, input_encoded=("fake_enc",), ba_shard_tokens=32, allow_partial_input_encoded=True
    )
    assert gdn_sharded.accepts_input_encoded is False
    assert gdn_sharded.all_inputs_encoded is False
    assert gdn_sharded._input_encoded_keys == frozenset()

    # 4. Reversed partial mix (BF16 in_proj_qkvz + MXFP8 in_proj_ba): stays False even when allow_partial_input_encoded=True.
    reversed_weights = {
        **mixed_weights,
        "in_proj_qkvz": torch.empty((qkvz_dim, hidden), dtype=torch.bfloat16),
        "in_proj_ba": _FakeMXFP8Weight(),
    }
    gdn_rev = _make_gdn(
        reversed_weights, input_encoded=("fake_enc",), ba_shard_tokens=None, allow_partial_input_encoded=True
    )
    assert gdn_rev.accepts_input_encoded is False
    assert gdn_rev.all_inputs_encoded is False
