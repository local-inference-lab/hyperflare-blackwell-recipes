# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Context-parallel head combination across hosts matches an exact log-sum-exp merge."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
CUDA_GATE = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="set FLARE_RUN_CUDA_TESTS=1 on a CUDA host to run GPU tests",
)


@pytest.mark.parametrize("world", [2, 4])
def test_each_rank_merges_its_head_shard_from_every_ranks_partial(world):
    from hyperflare_recipes.components.head_exchange import merge, pack, pack_width

    torch.manual_seed(world)
    rows, heads, dim = 5, 64, 512
    local = heads // world
    partials = [torch.randn(rows, heads, dim, device="cuda").bfloat16() for _ in range(world)]
    lses = [torch.randn(rows, heads, device="cuda") * 4 for _ in range(world)]
    # Some ranks attended nothing for some heads, and one head nothing anywhere.
    lses[0][1, 3] = -float("inf")
    lses[-1][2, 5:9] = -float("inf")
    for lse in lses:
        lse[4, local + 1] = -float("inf")
        lse[4, 1] = -float("inf")
    width = pack_width(world, heads, dim)
    sends = []
    for rank in range(world):
        send = torch.full((rows, width), float("nan"), dtype=torch.bfloat16, device="cuda")
        pack(partials[rank], lses[rank], send, torch.tensor([rank], device="cuda"), world)
        sends.append(send)
    gathered = torch.cat(sends, dim=1)
    stacked = torch.stack([p.float() for p in partials])
    total = torch.logsumexp(torch.stack(lses), dim=0)
    weights = torch.where(torch.isinf(total)[None], 0.0, torch.exp(torch.stack(lses) - total[None]))
    expected = (weights[..., None] * stacked).sum(0)
    for rank in range(world):
        output = torch.full((rows, local, dim), float("nan"), dtype=torch.bfloat16, device="cuda")
        merge(gathered, partials[rank], lses[rank], output, torch.tensor([rank], device="cuda"), world)
        shard = expected[:, rank * local:(rank + 1) * local]
        torch.testing.assert_close(output.float(), shard, rtol=1e-2, atol=1e-2)
        assert not output.isnan().any()
    # A head that no rank attended is zero.
    owner = 0
    output = torch.empty((rows, local, dim), dtype=torch.bfloat16, device="cuda")
    merge(gathered, partials[owner], lses[owner], output, torch.tensor([owner], device="cuda"), world)
    assert (output[4, 1] == 0).all()


@CUDA_GATE
@pytest.mark.parametrize(
    ("rows", "world", "heads", "dim"),
    [
        (16, 2, 16, 256),  # Mistral-5 Nano RoCE DCP
        (32, 4, 32, 256),  # Mistral-5 Flash RoCE DCP
        (16, 4, 64, 512),  # GLM-5.3 RoCE DCP
    ],
)
def test_head_exchange_evict_first_ptx_spills_and_cudagraph(rows, world, heads, dim):
    from hyperflare_recipes.components.head_exchange import _lse_view, _merge, _pack, merge, pack, pack_width

    device = torch.device("cuda")
    torch.manual_seed(rows + world + dim)
    local = heads // world
    pw = pack_width(world, heads, dim)
    partial = torch.randn((rows, heads, dim), dtype=torch.bfloat16, device=device)
    lse = torch.randn((rows, heads), dtype=torch.float32, device=device)
    received = torch.randn((rows, world * pw), dtype=torch.bfloat16, device=device)
    rank_t = torch.tensor([1 % world], dtype=torch.int64, device=device)

    send = torch.empty((rows, pw), dtype=torch.bfloat16, device=device)
    send_lse = _lse_view(send, world, heads, dim)
    c_pack = _pack[(rows, world - 1, local)](
        partial, lse, send, send_lse, rank_t, send.stride(0), send_lse.stride(0), world, local, dim
    )
    rec_lse = _lse_view(received, world, heads, dim)
    out = torch.empty((rows, local, dim), dtype=torch.bfloat16, device=device)
    c_merge = _merge[(rows, local)](
        received, rec_lse, partial, lse, out, rank_t,
        received.stride(0), received.stride(0) // 2, pw, pw // 2, world, local, dim,
    )
    torch.cuda.synchronize()
    assert c_pack.n_spills == 0
    assert c_merge.n_spills == 0
    assert any("ld.global" in line and "evict_first" in line for line in c_pack.asm["ptx"].splitlines())
    assert not any("st.global" in line and "evict_first" in line for line in c_pack.asm["ptx"].splitlines())
    assert any("ld.global" in line and "evict_first" in line for line in c_merge.asm["ptx"].splitlines())
    assert not any("st.global" in line and "evict_first" in line for line in c_merge.asm["ptx"].splitlines())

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
