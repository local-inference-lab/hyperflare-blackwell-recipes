# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, spill, PTX, and CUDAGraph tests for head_exchange._pack and _merge."""

import os

import pytest
import torch

from hyperflare_recipes.components.head_exchange import _lse_view, _merge, _pack, merge, pack, pack_width

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available():
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 on a CUDA host to run GPU tests", allow_module_level=True)


def _reference_lse_combine(partials, lses, rank, world):
    rows, heads, dim = partials[0].shape
    local = heads // world
    start = rank * local
    end = start + local
    shard_p = torch.stack([p[:, start:end, :].float() for p in partials], dim=0)
    shard_l = torch.stack([lse_t[:, start:end].float() for lse_t in lses], dim=0)
    largest = shard_l.max(dim=0).values
    base = torch.where(largest > -float("inf"), largest, torch.zeros_like(largest))
    weights = torch.exp(shard_l - base.unsqueeze(0))
    total = weights.sum(dim=0)
    combined = (weights.unsqueeze(-1) * shard_p).sum(dim=0)
    result = torch.where(total.unsqueeze(-1) > 0, combined / total.unsqueeze(-1).clamp_min(1e-38), torch.zeros_like(combined))
    return result.to(partials[0].dtype)


@pytest.mark.parametrize(("rows", "world", "heads", "dim"), [(16, 2, 16, 512), (32, 4, 32, 512), (8, 8, 96, 512)])
def test_head_exchange_pack_merge_parity_and_ptx(rows, world, heads, dim):
    device = torch.device("cuda")
    torch.manual_seed(0)
    pw = pack_width(world, heads, dim)
    partials = [torch.randn((rows, heads, dim), dtype=torch.bfloat16, device=device) for _ in range(world)]
    lses = [torch.randn((rows, heads), dtype=torch.float32, device=device) for _ in range(world)]
    # Exercise -inf LSE on row 0 across all ranks (zero-output edge case).
    for r in range(world):
        lses[r][0].fill_(-float("inf"))

    received = torch.empty((rows, world, pw), dtype=torch.bfloat16, device=device)
    for r in range(world):
        send = torch.full((rows, pw), float("nan"), dtype=torch.bfloat16, device=device)
        rank_t = torch.tensor([r], dtype=torch.int32, device=device)
        pack(partials[r], lses[r], send, rank_t, world)
        received[:, r, :].copy_(send)
    torch.cuda.synchronize()

    for r in (0, world - 1):
        rank_t = torch.tensor([r], dtype=torch.int32, device=device)
        out = torch.full((rows, heads // world, dim), float("nan"), dtype=torch.bfloat16, device=device)
        merge(received.reshape(rows, world * pw), partials[r], lses[r], out, rank_t, world)
        torch.cuda.synchronize()
        ref = _reference_lse_combine(partials, lses, r, world)
        assert torch.allclose(out, ref, atol=2e-2, rtol=2e-2)
        assert torch.equal(out[0], torch.zeros_like(out[0]))

    # Direct PTX and spill audit for both kernels.
    local = heads // world
    rank_t = torch.zeros(1, dtype=torch.int32, device=device)
    send = torch.empty((rows, pw), dtype=torch.bfloat16, device=device)
    send_lse = _lse_view(send, world, heads, dim)
    c_pack = _pack[(rows, world - 1, local)](
        partials[0], lses[0], send, send_lse, rank_t, send.stride(0), send_lse.stride(0), world, local, dim
    )
    rec_flat = received.reshape(rows, world * pw)
    rec_lse = _lse_view(received.reshape(rows * world, pw), world, heads, dim).reshape(rows, -1)
    out = torch.empty((rows, local, dim), dtype=torch.bfloat16, device=device)
    c_merge = _merge[(rows, local)](
        rec_flat, rec_lse, partials[0], lses[0], out, rank_t,
        rec_flat.stride(0), rec_lse.stride(0), pw, rec_lse.shape[1] // world, world, local, dim,
    )
    torch.cuda.synchronize()
    assert c_pack.n_spills == 0
    assert c_merge.n_spills == 0
    assert any("ld.global" in line and "evict_first" in line for line in c_pack.asm["ptx"].splitlines())
    assert any("st.global" in line and "evict_first" in line for line in c_pack.asm["ptx"].splitlines())
    assert any("ld.global" in line and "evict_first" in line for line in c_merge.asm["ptx"].splitlines())
    assert not any("st.global" in line and "evict_first" in line for line in c_merge.asm["ptx"].splitlines())


def test_head_exchange_cudagraph_replay():
    device = torch.device("cuda")
    torch.manual_seed(5)
    rows, world, heads, dim = 16, 4, 32, 512
    pw = pack_width(world, heads, dim)
    partial = torch.randn((rows, heads, dim), dtype=torch.bfloat16, device=device)
    lse = torch.randn((rows, heads), dtype=torch.float32, device=device)
    received = torch.randn((rows, world * pw), dtype=torch.bfloat16, device=device)
    rank_t = torch.tensor([1], dtype=torch.int32, device=device)
    send = torch.empty((rows, pw), dtype=torch.bfloat16, device=device)
    out = torch.empty((rows, heads // world, dim), dtype=torch.bfloat16, device=device)

    eager_send = torch.empty_like(send)
    eager_out = torch.empty_like(out)
    pack(partial, lse, eager_send, rank_t, world)
    merge(received, partial, lse, eager_out, rank_t, world)
    pack(partial, lse, send, rank_t, world)
    merge(received, partial, lse, out, rank_t, world)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pack(partial, lse, send, rank_t, world)
        merge(received, partial, lse, out, rank_t, world)
    torch.cuda.synchronize()

    send.fill_(float("nan"))
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(send.view(torch.uint8), eager_send.view(torch.uint8))
    assert torch.equal(out.view(torch.uint8), eager_out.view(torch.uint8))
