# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, zero-drift, and CUDA-graph tests for inline-steered CombineNormMlpPdl."""

from __future__ import annotations

import os
import pytest
import torch

from hyperflare_recipes.components.hyperconnection_decode_pdl import (
    DecodeCombineMixPdlBenchmarkInputs,
    decode_combine_mix_pdl_max_tokens,
    launch_decode_combine_mix_pdl,
    launch_decode_combine_mix_pdl_plan,
    make_decode_combine_mix_pdl_query,
    plan_decode_combine_mix_pdl,
    prepare_decode_combine_mix_pdl_call,
    warmup_decode_combine_mix_pdl,
)
from hyperflare_recipes.recipes.qwen38.steering import LayerSteering, steer_attention
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)


def _requires_sm120() -> None:
    if torch.cuda.get_device_capability(0)[0] < 12:
        pytest.skip("SM120+ required")


@pytest.mark.parametrize("hidden_size,lowrank", [(2048, 256), (2560, 320)])
@pytest.mark.parametrize("tokens", [1, 8, 32, 64])
@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("oblique", [False, True])
def test_decode_combine_mix_steer_pdl_parity_and_zero_bit_exact(
    hidden_size: int, lowrank: int, tokens: int, rank: int, oblique: bool
):
    _requires_sm120()
    dev = torch.device("cuda:0")
    if tokens > decode_combine_mix_pdl_max_tokens(dev):
        pytest.skip(f"tokens={tokens} exceeds decode PDL cap on {dev}")
    S, eps = 4, 1e-6
    gen = torch.Generator(device=dev).manual_seed(1000 + hidden_size + tokens * 17 + rank * 3 + int(oblique))
    state = (torch.randn((tokens, S * hidden_size), generator=gen, device=dev) * 0.3).bfloat16().contiguous()
    block = (torch.randn((tokens, hidden_size), generator=gen, device=dev) * 0.3).bfloat16().contiguous()
    inj = (torch.randn((tokens, S), generator=gen, device=dev) * 0.5).bfloat16().contiguous()
    gain = (1.0 + torch.randn((S * hidden_size,), generator=gen, device=dev) * 0.05).float().contiguous()
    w_down = (torch.randn((lowrank + 4, S * hidden_size), generator=gen, device=dev) * 0.02).bfloat16().contiguous()
    w_up = (torch.randn((S * hidden_size, lowrank), generator=gen, device=dev) * 0.02).bfloat16().contiguous()

    q, _ = torch.linalg.qr(torch.randn((hidden_size, rank), generator=gen, device=dev))
    basis = q.T.contiguous()
    rb = None
    if oblique:
        rb = torch.randn((rank, hidden_size), generator=gen, device=dev)
        rb = (rb / rb.norm(dim=1, keepdim=True)).contiguous()
    strength_vec = torch.linspace(0.6, 1.4, rank, dtype=torch.float32, device=dev).contiguous()

    spec_un = warmup_decode_combine_mix_pdl(
        tokens=tokens, hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=True, fuse_mlp=False, eps=eps, device=dev,
    )
    spec_st = warmup_decode_combine_mix_pdl(
        tokens=tokens, hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=True, fuse_mlp=False, eps=eps, device=dev,
        steer_rank=rank, steer_oblique=oblique,
    )

    c_un, b_un, i_un = launch_decode_combine_mix_pdl(state, block, inj, gain, w_down, w_up, spec=spec_un)

    # 1. scale == 0.0 must be bit-exact vs unsteered.
    ts_zero = torch.zeros((tokens, 1), dtype=torch.float32, device=dev)
    c0, b0, i0 = launch_decode_combine_mix_pdl(
        state, block, inj, gain, w_down, w_up, spec=spec_st,
        steer_basis=basis, steer_read_basis=rb, steer_strength=strength_vec, steer_token_scale=ts_zero,
    )
    assert torch.equal(c0, c_un)
    assert torch.equal(b0, b_un)
    assert torch.equal(i0, i_un)

    # 2. Mixed batch token_scale = [0.0, 1.0, 0.5, ...] matches unfused steer_attention + combine.
    ts_mix = torch.tensor(
        [0.0 if (i % 2 == 0 and tokens > 1) else (1.0 if i % 3 != 0 else 0.5) for i in range(tokens)],
        dtype=torch.float32, device=dev,
    ).unsqueeze(1)
    layer_st = LayerSteering(strength_vec, basis, rb)
    blk_ref = steer_attention(block, layer_st, ts_mix)
    c_ref, b_ref, i_ref = launch_decode_combine_mix_pdl(state, blk_ref, inj, gain, w_down, w_up, spec=spec_un)
    c_f, b_f, i_f = launch_decode_combine_mix_pdl(
        state, block, inj, gain, w_down, w_up, spec=spec_st,
        steer_basis=basis, steer_read_basis=rb, steer_strength=strength_vec, steer_token_scale=ts_mix,
    )
    assert (c_f.float() - c_ref.float()).abs().max().item() < 1e-3
    assert (b_f.float() - b_ref.float()).abs().max().item() < 1e-2
    assert (i_f.float() - i_ref.float()).abs().max().item() < 1e-2
    if tokens > 1:
        assert torch.equal(c_f[0::2], c_un[0::2])


@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("oblique", [False, True])
def test_decode_combine_mix_steered_plan_above_sm120_heuristic(rank, oblique):
    from dataclasses import replace

    _requires_sm120()
    device = torch.device("cuda:0")
    query = make_decode_combine_mix_pdl_query(
        tokens=40, hidden_size=2048, lowrank=256, device=device, autotune_effort="off",
        steer_rank=rank, steer_oblique=oblique,
    )
    inputs = DecodeCombineMixPdlBenchmarkInputs(query, device)
    residual, block, inj = inputs.residual, inputs.block_out, inputs.injection
    weights = (inputs.norm_gain, inputs.w_down, inputs.w_up)
    basis, strength, scale = inputs.steer_basis, inputs.steer_strength, inputs.steer_token_scale
    read = inputs.steer_read_basis if oblique else None

    def prepare(state):
        return prepare_decode_combine_mix_pdl_call(
            state, residual=residual, block_out=block, injection=inj,
            norm_gain=inputs.norm_gain, w_down=inputs.w_down, w_up=inputs.w_up,
        )

    with RecordedPreparationSession(
        device=device, checkpoint="qwen-hc-40", workload_schema="decode-steering",
        numerical_policy="bf16", autotune_effort="off",
    ) as session:
        plain = plan_decode_combine_mix_pdl(replace(query, steer_rank=0, steer_oblique=False), device=device)
        steered = plan_decode_combine_mix_pdl(query, device=device)
        session.declare((plain.request(name="plain", prepare_call=prepare),
                         steered.request(name="steered", prepare_call=prepare)))
        session.tune(show_progress=False)
        assert steered.prepared.selection.config.down_variant == "dsmem16"
        assert steered.prepared.owners == ()
        ref_block = steer_attention(block, LayerSteering(strength, basis, read), scale[:, None])
        reference = launch_decode_combine_mix_pdl_plan(residual, ref_block, inj, *weights, plan=plain)
        result = launch_decode_combine_mix_pdl_plan(
            residual, block, inj, *weights, plan=steered, steer_basis=basis, steer_read_basis=read,
            steer_strength=strength, steer_token_scale=scale,
        )
        inactive = scale == 0
        for actual, expected in zip(result, reference, strict=True):
            assert torch.equal(actual[inactive].view(torch.uint16), expected[inactive].view(torch.uint16))
            torch.testing.assert_close(actual, expected, rtol=2e-2, atol=1e-2)


@pytest.mark.parametrize("hidden_size,lowrank", [(2048, 256), (2560, 320)])
def test_decode_combine_mix_steer_pdl_cuda_graph_live_scale_switch(hidden_size: int, lowrank: int):
    _requires_sm120()
    dev = torch.device("cuda:0")
    tokens, S, eps = 8, 4, 1e-6
    gen = torch.Generator(device=dev).manual_seed(999 + hidden_size)
    state = (torch.randn((tokens, S * hidden_size), generator=gen, device=dev) * 0.3).bfloat16().contiguous()
    block = (torch.randn((tokens, hidden_size), generator=gen, device=dev) * 0.3).bfloat16().contiguous()
    inj = (torch.randn((tokens, S), generator=gen, device=dev) * 0.5).bfloat16().contiguous()
    gain = (1.0 + torch.randn((S * hidden_size,), generator=gen, device=dev) * 0.05).float().contiguous()
    w_down = (torch.randn((lowrank + 4, S * hidden_size), generator=gen, device=dev) * 0.02).bfloat16().contiguous()
    w_up = (torch.randn((S * hidden_size, lowrank), generator=gen, device=dev) * 0.02).bfloat16().contiguous()
    q, _ = torch.linalg.qr(torch.randn((hidden_size, 2), generator=gen, device=dev))
    basis = q.T.contiguous()
    rb = torch.randn((2, hidden_size), generator=gen, device=dev)
    rb = (rb / rb.norm(dim=1, keepdim=True)).contiguous()
    sv = torch.tensor([1.0, 0.85], dtype=torch.float32, device=dev)

    spec_un = warmup_decode_combine_mix_pdl(
        tokens=tokens, hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=True, fuse_mlp=False, eps=eps, device=dev,
    )
    spec_st = warmup_decode_combine_mix_pdl(
        tokens=tokens, hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=True, fuse_mlp=False, eps=eps, device=dev,
        steer_rank=2, steer_oblique=True,
    )
    ts_live = torch.zeros((tokens, 1), dtype=torch.float32, device=dev)
    out_c = torch.empty_like(state)
    out_b = torch.empty_like(block)

    def step():
        c, b, _ = launch_decode_combine_mix_pdl(
            state, block, inj, gain, w_down, w_up, spec=spec_st,
            steer_basis=basis, steer_read_basis=rb, steer_strength=sv, steer_token_scale=ts_live,
        )
        out_c.copy_(c)
        out_b.copy_(b)

    step()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    alloc_before = torch.cuda.memory_allocated()
    with torch.cuda.graph(g):
        step()
    torch.cuda.synchronize()

    c_un, b_un, _ = launch_decode_combine_mix_pdl(state, block, inj, gain, w_down, w_up, spec=spec_un)
    layer_st = LayerSteering(sv, basis, rb)

    try:
        for scale_val in (0.0, 1.0, 0.5, 0.0):
            ts_live.fill_(scale_val)
            alloc_replay = torch.cuda.memory_allocated()
            g.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == alloc_replay
            if scale_val == 0.0:
                assert torch.equal(out_c, c_un)
                assert torch.equal(out_b, b_un)
            else:
                blk_ref = steer_attention(block, layer_st, ts_live)
                c_ref, b_ref, _ = launch_decode_combine_mix_pdl(state, blk_ref, inj, gain, w_down, w_up, spec=spec_un)
                assert (out_c.float() - c_ref.float()).abs().max().item() < 1e-3
                assert (out_b.float() - b_ref.float()).abs().max().item() < 1e-2
    finally:
        g.reset()
        assert torch.cuda.memory_allocated() <= alloc_before + 1024 * 1024


@pytest.mark.parametrize("hidden_size,lowrank,cn_warps", [(2048, 256, 4), (2560, 320, 10)])
def test_decode_combine_mix_steer_pdl_nondefault_warps_and_unnormalized_read_basis(
    hidden_size: int, lowrank: int, cn_warps: int
):
    from hyperflare_recipes.components.hyperconnection_decode_pdl import DecodeCombineMixPdlConfig

    _requires_sm120()
    dev = torch.device("cuda:0")
    tokens, S, rank, eps = 8, 4, 3, 1e-6
    gen = torch.Generator(device=dev).manual_seed(4242 + hidden_size + cn_warps)
    state = (torch.randn((tokens, S * hidden_size), generator=gen, device=dev) * 0.3).bfloat16().contiguous()
    block = (torch.randn((tokens, hidden_size), generator=gen, device=dev) * 0.3).bfloat16().contiguous()
    inj = (torch.randn((tokens, S), generator=gen, device=dev) * 0.5).bfloat16().contiguous()
    gain = (1.0 + torch.randn((S * hidden_size,), generator=gen, device=dev) * 0.05).float().contiguous()
    w_down = (torch.randn((lowrank + 4, S * hidden_size), generator=gen, device=dev) * 0.02).bfloat16().contiguous()
    w_up = (torch.randn((S * hidden_size, lowrank), generator=gen, device=dev) * 0.02).bfloat16().contiguous()

    q, _ = torch.linalg.qr(torch.randn((hidden_size, rank), generator=gen, device=dev))
    basis = q.T.contiguous()
    # Explicitly unnormalized oblique read_basis (norm ~ 3.0 per row, matching Schema v2 contract).
    rb = torch.randn((rank, hidden_size), generator=gen, device=dev)
    rb = ((rb / rb.norm(dim=1, keepdim=True)) * 3.0).contiguous()
    sv = torch.tensor([0.7, 1.2, 0.9], dtype=torch.float32, device=dev)
    ts = torch.tensor([0.0, 1.0, 0.5, 1.0, 0.0, 0.25, 0.75, 1.0], dtype=torch.float32, device=dev).unsqueeze(1)

    cfg = DecodeCombineMixPdlConfig(
        cn_warps=cn_warps, down_variant="dsmem8", down_split_k=4, down_warps=8, gate_warps=4,
    )
    spec_un = warmup_decode_combine_mix_pdl(
        tokens=tokens, hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=True, fuse_mlp=False, eps=eps, device=dev, config=cfg,
    )
    spec_st = warmup_decode_combine_mix_pdl(
        tokens=tokens, hidden_size=hidden_size, lowrank=lowrank,
        has_next_injection=True, fuse_mlp=False, eps=eps, device=dev, config=cfg,
        steer_rank=rank, steer_oblique=True,
    )
    c_un, b_un, i_un = launch_decode_combine_mix_pdl(state, block, inj, gain, w_down, w_up, spec=spec_un)
    blk_ref = steer_attention(block, LayerSteering(sv, basis, rb), ts)
    c_ref, b_ref, i_ref = launch_decode_combine_mix_pdl(state, blk_ref, inj, gain, w_down, w_up, spec=spec_un)
    c_f, b_f, i_f = launch_decode_combine_mix_pdl(
        state, block, inj, gain, w_down, w_up, spec=spec_st,
        steer_basis=basis, steer_read_basis=rb, steer_strength=sv, steer_token_scale=ts,
    )
    assert (c_f.float() - c_ref.float()).abs().max().item() < 1e-3
    assert (b_f.float() - b_ref.float()).abs().max().item() < 1e-2
    assert (i_f.float() - i_ref.float()).abs().max().item() < 1e-2
    assert torch.equal(c_f[0], c_un[0]) and torch.equal(c_f[4], c_un[4])
