# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU dispatch and CUDA parity tests for batched FP8 row-scaled Markov projection."""

import os

import pytest
import torch

import hyperflare_recipes.components.markov_sampling as markov_mod


@pytest.mark.parametrize(
    "batch,in_features,expect_batched,expect_block_b",
    [
        (1, 256, False, None),
        (2, 256, True, 16),
        (8, 256, True, 16),
        (16, 256, True, 16),
        (17, 256, True, 32),
        (32, 256, True, 32),
    ],
)
def test_row_scaled_fp8_markov_projection_dispatch_cpu(
    monkeypatch, batch, in_features, expect_batched, expect_block_b
):
    recorded = []

    def _fake_prepare_triton(kernel, args, grid, **kwargs):
        recorded.append((kernel, grid, kwargs))
        return type("_Stub", (), {"args": args})()

    monkeypatch.setattr(markov_mod, "prepare_triton", _fake_prepare_triton)
    monkeypatch.setattr(markov_mod, "register_finalizer", lambda _s, _fn: None)

    vocab = 1024
    weight = markov_mod.RowScaledFP8MarkovWeight(
        values=torch.zeros((vocab, in_features), dtype=torch.float8_e4m3fn),
        scale=torch.ones((vocab,), dtype=torch.float32),
    )
    source = torch.zeros((batch, in_features), dtype=torch.bfloat16)
    output = torch.zeros((batch, vocab), dtype=torch.float32)

    proj = markov_mod.PreparedRowScaledFP8MarkovProjection(
        source, weight, output, session=None, name="test.markov"
    )
    proj.prepare()

    assert len(recorded) == 1
    kernel, _grid, kwargs = recorded[0]
    if expect_batched:
        assert kernel is markov_mod._row_scaled_projection_batched
        assert kwargs["BLOCK_B"] == expect_block_b
    else:
        assert kernel is markov_mod._row_scaled_projection


@pytest.mark.skipif(
    os.getenv("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)
@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16, 20])
@torch.no_grad()
def test_row_scaled_fp8_markov_projection_batched_parity_and_replay_cuda(batch):
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    vocab, rank = 3136, 256
    gen = torch.Generator(device="cpu").manual_seed(50256 + batch)
    raw_w = (torch.randn((vocab, rank), generator=gen) * 0.5).to(torch.float8_e4m3fn).to(device)
    scale = (torch.rand((vocab,), generator=gen) * 0.2 + 0.05).float().to(device)
    weight = markov_mod.RowScaledFP8MarkovWeight(values=raw_w, scale=scale)
    source = (torch.randn((batch, rank), generator=gen) * 0.25).bfloat16().to(device)
    output = torch.empty((batch, vocab), dtype=torch.float32, device=device)

    ref = (source.float() @ raw_w.float().T) * scale.unsqueeze(0)

    proj = markov_mod.PreparedRowScaledFP8MarkovProjection(
        source, weight, output, session=None, name=f"markov.b{batch}"
    ).functional(session=None)
    if proj.kernel is None:
        proj.prepare()
    eager = proj(source).clone()

    g_out = torch.empty_like(eager)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out.copy_(proj(source))
    g_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()

    assert torch.isfinite(g_out).all()
    assert torch.equal(g_out, eager)
    max_abs = (g_out - ref).abs().max().item()
    assert max_abs < 1e-4, f"batch={batch} max_abs={max_abs}"
