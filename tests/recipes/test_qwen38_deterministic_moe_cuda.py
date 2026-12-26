# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 CUDA verification of deterministic Qwen3.8/Qwen4 routed experts."""

from __future__ import annotations

import os

import pytest
import torch

from b12x.moe import fused_moe
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

from hyperflare_recipes.recipes.qwen38.moe import (
    PreparedQwenMoe,
    QwenMoeScratch,
    QwenMoeWeights,
    SharedExpertWeights,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an explicitly assigned CUDA_VISIBLE_DEVICES",
)


def _require_sm120_or_sm121() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    device = torch.device("cuda", 0)
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("requires SM120 or SM121 GPU")
    return device


def _make_synthetic_qwen4_moe_weights(
    device: torch.device,
    *,
    a16_decode: bool = False,
) -> QwenMoeWeights:
    """Build synthetic Qwen4-35B geometry NVFP4 MoE weights (E=256, H=2048, I=512, K=8)."""
    num_experts, hidden_size, intermediate_size = 256, 2048, 512
    gen = torch.Generator(device=device).manual_seed(45201)

    w13 = torch.randint(0, 256, (num_experts, 2 * intermediate_size, hidden_size // 2),
                        dtype=torch.uint8, device=device, generator=gen)
    w13_sf = torch.full((num_experts, 2 * intermediate_size, hidden_size // 16),
                        0x38, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    w2 = torch.randint(0, 256, (num_experts, hidden_size, intermediate_size // 2),
                       dtype=torch.uint8, device=device, generator=gen)
    w2_sf = torch.full((num_experts, hidden_size, intermediate_size // 16),
                       0x38, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    scales = torch.ones((num_experts,), dtype=torch.float32, device=device)

    packed = fused_moe.PackedWeights(
        w13=w13,
        w13_block_scales=w13_sf,
        w2=w2,
        w2_block_scales=w2_sf,
        w13_global_scales=scales,
        w2_global_scales=scales,
        input_scale=scales,
        intermediate_scale=scales,
    )
    activation = fused_moe.ActivationSpec(
        mode=fused_moe.ActivationMode.A16 if a16_decode else fused_moe.ActivationMode.A4,
        nonlinearity="silu",
        io_dtype=torch.bfloat16,
        **({"a4_prefill": True} if a16_decode else {}),
    )
    plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format=fused_moe.PackedSourceFormat.MODELOPT_NVFP4),
        activation=activation,
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
    )
    experts = fused_moe.prepare_weights(plan=plan, weights=packed)

    router = torch.randn((num_experts, hidden_size), dtype=torch.bfloat16, device=device, generator=gen) * 0.05
    shared = SharedExpertWeights(
        gate_up=torch.randn((2 * intermediate_size, hidden_size), dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        down=torch.randn((hidden_size, intermediate_size), dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        gate=torch.randn((1, hidden_size), dtype=torch.bfloat16, device=device, generator=gen) * 0.05,
    )
    return QwenMoeWeights(
        router=router,
        experts=experts,
        shared=shared,
        experts_a4_prefill=a16_decode,
    )


@pytest.mark.parametrize(
    "tokens,prefill,a16_decode",
    [
        (1, False, False),
        (8, False, False),
        (128, True, False),
        (8, False, True),
        (128, True, True),
    ],
)
def test_prepared_qwen_moe_deterministic_output_is_bit_exact(tokens: int, prefill: bool, a16_decode: bool):
    device = _require_sm120_or_sm121()
    weights = _make_synthetic_qwen4_moe_weights(device, a16_decode=a16_decode)

    gen = torch.Generator(device=device).manual_seed(45202 + tokens)
    source = (torch.randn((tokens, 2048), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
    scratch = QwenMoeScratch.allocate(
        tokens, device, intermediate=512, hidden_size=2048, num_experts=256, top_k=8
    )
    arena = ScratchArena(device, overlap=False)
    with RecordedPreparationSession(
        device=device,
        checkpoint=f"qwen4-det-test-m{tokens}-a16{int(a16_decode)}",
        autotune_effort="off",
        workload_schema="qwen38-det-test",
        numerical_policy="det-test",
    ) as session:
        session.register_scratch(arena)
        moe = PreparedQwenMoe(
            source,
            weights,
            session=session,
            name=f"qwen4_det_m{tokens}_a16{int(a16_decode)}",
            scratch=scratch,
            workspace=arena,
            projection_workspace=arena,
            prefill=prefill,
            deterministic_output=True,
        )
        moe.functional(session=session)
        session.tune(show_progress=False)
        arena.release_preparation()

    assert moe.experts.plan.query.deterministic_output is True

    outputs = []
    for _ in range(10):
        out = moe(source).clone()
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all()
        assert out.abs().max().item() > 0.0
        outputs.append(out)

    baseline = outputs[0]
    for run_idx, candidate in enumerate(outputs[1:], start=1):
        assert torch.equal(baseline, candidate), (
            f"deterministic PreparedQwenMoe diverged on repeat {run_idx} "
            f"(tokens={tokens}, prefill={prefill}, a16_decode={a16_decode})"
        )
