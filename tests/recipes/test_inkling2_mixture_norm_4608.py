# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU dispatch and CUDA parity tests for 4096+512 split H=4608 3-stream _mixture_norm."""

import os

import pytest
import torch

import hyperflare_recipes.recipes.inkling2.residual as residual_mod


@pytest.mark.parametrize(
    "tokens,hidden,streams,expected_split_4608",
    [
        # 3-stream prefill (tokens > 64) at H=4608 selects the 4096+512 split kernel.
        (128, 4608, 3, True),
        (4096, 4608, 3, True),
        # Decode / short batches (tokens <= 64) stay on _mixture_norm_split.
        (1, 4608, 3, False),
        (64, 4608, 3, False),
        # Non-3-stream and non-4608 hidden sizes stay on generic _mixture_norm.
        (128, 4608, 1, False),
        (128, 4608, 2, False),
        (128, 2304, 3, False),
        (128, 4096, 3, False),
    ],
)
def test_prepared_residual_mix_4608_dispatch_cpu(
    monkeypatch, tokens, hidden, streams, expected_split_4608
):
    prepared_kernels = []

    def _fake_prepare_triton(kernel, *args, **kwargs):
        prepared_kernels.append(kernel)
        return type("_Stub", (), {"compiled": kernel})()

    monkeypatch.setattr(residual_mod, "prepare_triton", _fake_prepare_triton)
    monkeypatch.setattr(residual_mod, "supports_vec_residual_mix", lambda *a, **kw: False)
    monkeypatch.setattr(residual_mod, "is_sm103", lambda _d: False)

    source = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    queries = torch.zeros((streams, hidden), dtype=torch.float32)
    norms = tuple(torch.ones((hidden,), dtype=torch.bfloat16) for _ in range(streams))

    mix = residual_mod.PreparedResidualMix(
        source, queries, norms, sources=9, eps=1e-6, session=None, name="test.mix"
    )
    assert mix.use_split_4608 is expected_split_4608
    if expected_split_4608:
        assert mix.fused_compiled is residual_mod._mixture_norm_4096_512
    elif tokens <= 64 and streams > 1:
        assert mix.fused_compiled is residual_mod._mixture_norm_split
    else:
        assert mix.fused_compiled is residual_mod._mixture_norm


def _reference_mixture_norm_fp32(sources, queries, norms, eps, addend=None):
    tensors = [s.float() for s in sources]
    if addend is not None:
        tensors[-1] = tensors[-1] + addend.float()
    normalized = [
        t * torch.rsqrt((t * t).mean(dim=-1, keepdim=True) + eps) for t in tensors
    ]
    stacked = torch.stack(normalized, dim=1)  # [M, S, H]
    outputs = []
    for k, norm in enumerate(norms):
        scores = (stacked * queries[k].float()).sum(dim=-1)  # [M, S]
        weights = torch.softmax(scores, dim=-1)
        mixed = (stacked * weights.unsqueeze(-1)).sum(dim=1)
        out_inv = torch.rsqrt((mixed * mixed).mean(dim=-1, keepdim=True) + eps)
        outputs.append((mixed * out_inv * norm.float()).to(torch.bfloat16))
    return tuple(outputs)


@pytest.mark.skipif(
    os.getenv("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)
@pytest.mark.parametrize("addend", [False, True])
@torch.no_grad()
def test_mixture_norm_4096_512_parity_and_graph_replay_cuda(addend):
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    tokens, hidden, n_sources, streams = 128, 4608, 9, 3
    eps = 1e-6
    gen = torch.Generator(device="cpu").manual_seed(4608 + int(addend))
    sources = tuple(
        (torch.randn((tokens, hidden), generator=gen) * 0.25).bfloat16().to(device)
        for _ in range(n_sources)
    )
    add_tensor = (
        (torch.randn((tokens, hidden), generator=gen) * 0.25).bfloat16().to(device)
        if addend
        else None
    )
    queries = (torch.randn((streams, hidden), generator=gen) * 0.05).float().to(device)
    norms = tuple(
        (1.0 + torch.randn((hidden,), generator=gen) * 0.1).bfloat16().to(device)
        for _ in range(streams)
    )

    mix = residual_mod.PreparedResidualMix(
        sources[0], queries, norms, sources=n_sources, eps=eps,
        session=None, name="test.mix4608", addend=addend,
    )
    assert mix.use_split_4608 is True

    outs = mix(sources, addend=add_tensor)
    torch.cuda.synchronize()
    refs = _reference_mixture_norm_fp32(sources, queries, norms, eps, addend=add_tensor)
    for out, ref in zip(outs, refs, strict=True):
        assert torch.isfinite(out).all()
        rel_l2 = (
            torch.linalg.vector_norm(out.float() - ref.float())
            / torch.linalg.vector_norm(ref.float())
        ).item()
        assert rel_l2 < 5e-3, f"rel_l2={rel_l2}"

    g_outs = tuple(torch.empty_like(o) for o in outs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        res = mix(sources, addend=add_tensor)
        for dst, src in zip(g_outs, res, strict=True):
            dst.copy_(src)
    for dst in g_outs:
        dst.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    for dst, eager in zip(g_outs, outs, strict=True):
        assert torch.equal(dst, eager)
