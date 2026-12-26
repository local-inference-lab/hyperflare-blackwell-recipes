# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Context-parallel head combination across hosts matches an exact log-sum-exp merge."""

import os

import pytest
import torch
import triton

from tests.components._triton_test_support import assert_cuda_graph_zero_alloc_replay, traced_mutated_tensors

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
CUDA_GATE = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="set FLARE_RUN_CUDA_TESTS=1 on a CUDA host to run GPU tests",
)


@CUDA_GATE
@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("dim,pad", [(512, 0), (72, 4), (136, 4), (192, 4), (576, 4)])
def test_each_rank_merges_its_head_shard_from_every_ranks_partial(world, dim, pad):
    from hyperflare_recipes.components.head_exchange import merge, pack, pack_width

    torch.manual_seed(world)
    rows, heads = 5, 64
    local = heads // world
    width = pack_width(world, heads, dim)
    partials = [torch.randn(rows, heads + 1, dim + 2 * pad, device="cuda").bfloat16()[:, :heads, pad:pad + dim]
                if pad else torch.randn(rows, heads, dim, device="cuda").bfloat16() for _ in range(world)]
    lses = [(torch.randn(rows, heads + 2 * pad, device="cuda") * 4)[:, pad:pad + heads] for _ in range(world)]
    # Some ranks attended nothing for some heads, and one head nothing anywhere.
    lses[0][1, 3] = -float("inf")
    lses[-1][2, 5:9] = -float("inf")
    for lse in lses:
        lse[4, local + 1] = -float("inf")
        lse[4, 1] = -float("inf")
    sends = []
    for rank in range(world):
        backing = torch.full((rows, width + 2 * pad), -31, dtype=torch.bfloat16, device="cuda")
        send = backing[:, pad:pad + width]
        pack(partials[rank], lses[rank], send, torch.tensor([rank], device="cuda"), world)
        tail = send[:, (heads - local) * dim:].view(torch.float32)
        expected_lse = torch.cat((lses[rank][:, :rank * local], lses[rank][:, (rank + 1) * local:]), dim=1)
        assert torch.equal(tail, expected_lse)
        assert (backing[:, :pad] == -31).all() and (backing[:, pad + width:] == -31).all()
        sends.append(send)
    received = torch.empty((rows, world * width + 2 * pad), dtype=torch.bfloat16, device="cuda")
    gathered = received[:, pad:pad + world * width]
    gathered.copy_(torch.cat(sends, dim=1))
    stacked = torch.stack([p.float() for p in partials])
    total = torch.logsumexp(torch.stack(lses), dim=0)
    weights = torch.where(torch.isinf(total)[None], 0.0, torch.exp(torch.stack(lses) - total[None]))
    expected = (weights[..., None] * stacked).sum(0)
    for rank in range(world):
        backing = torch.full((rows, local, dim + 2 * pad), -31, dtype=torch.bfloat16, device="cuda")
        output = backing[:, :, pad:pad + dim]
        merge(gathered, partials[rank], lses[rank], output, torch.tensor([rank], device="cuda"), world)
        shard = expected[:, rank * local:(rank + 1) * local]
        torch.testing.assert_close(output.float(), shard, rtol=1e-2, atol=1e-2)
        assert not output.isnan().any()
        assert (backing[:, :, :pad] == -31).all() and (backing[:, :, pad + dim:] == -31).all()
        if rank in (0, 1):
            assert (output[4, 1] == 0).all()


@CUDA_GATE
def test_merge_propagates_nan_lse_and_zeroes_empty_heads():
    from hyperflare_recipes.components.head_exchange import merge, pack, pack_width

    world, heads, dim = 4, 16, 72
    partial = torch.ones((1, heads, dim), device="cuda", dtype=torch.bfloat16)
    lses = torch.zeros((world, 1, heads), device="cuda", dtype=torch.float32)
    lses[0, 0, 0] = lses[1, 0, 1] = float("nan")
    lses[:, 0, 2] = -float("inf")
    received = partial.new_empty((1, world * pack_width(world, heads, dim)))
    ranks = torch.arange(world, device="cuda")
    for rank, send in enumerate(received.chunk(world, dim=1)):
        pack(partial, lses[rank], send, ranks[rank], world)
    output = partial.new_full((1, heads // world, dim), -7)
    merge(received, partial, lses[0], output, ranks[0], world)
    assert output[0, :2].isnan().all()
    assert (output[0, 2] == 0).all()
    assert (output[0, 3] == 1).all()


@CUDA_GATE
@pytest.mark.parametrize(
    ("rows", "world", "heads", "dim"),
    [
        (16, 2, 16, 256),  # Mistral-5 Nano RoCE DCP
        (32, 4, 32, 256),  # Mistral-5 Flash RoCE DCP
        (16, 4, 64, 512),  # GLM-5.3 RoCE DCP
        (8, 4, 32, 72),
        (8, 4, 32, 136),
        (8, 4, 32, 576),
    ],
)
def test_head_exchange_evict_first_ptx_spills_and_cudagraph(rows, world, heads, dim):
    from hyperflare_recipes.components.head_exchange import _merge, _pack, merge, pack, pack_width

    device = torch.device("cuda")
    torch.manual_seed(rows + world + dim)
    local = heads // world
    pw = pack_width(world, heads, dim)
    partial = torch.randn((rows, heads, dim), dtype=torch.bfloat16, device=device)
    lse = torch.randn((rows, heads), dtype=torch.float32, device=device)
    received = torch.randn((rows, world * pw), dtype=torch.bfloat16, device=device)
    rank_t = torch.tensor([1 % world], dtype=torch.int64, device=device)

    send = torch.empty((rows, pw), dtype=torch.bfloat16, device=device)
    geometry = (world, local, dim, triton.next_power_of_2(dim))
    strides = (partial.stride(0), partial.stride(1), lse.stride(0))
    c_pack = _pack[(rows, world - 1, local)](
        partial, lse, send, rank_t, *strides, send.stride(0), *geometry,
    )
    out = torch.empty((rows, local, dim), dtype=torch.bfloat16, device=device)
    c_merge = _merge[(rows, local)](
        received, partial, lse, out, rank_t, received.stride(0), pw, *strides,
        out.stride(0), out.stride(1), *geometry,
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

    def run():
        pack(partial, lse, send, rank_t, world)
        merge(received, partial, lse, out, rank_t, world)

    def reset():
        send.fill_(float("nan"))
        out.fill_(float("nan"))

    assert_cuda_graph_zero_alloc_replay(run, reset=reset)
    assert torch.equal(send.view(torch.uint8), eager_send.view(torch.uint8))
    assert torch.equal(out.view(torch.uint8), eager_out.view(torch.uint8))


@CUDA_GATE
def test_empty_exchange_does_not_write_staging_or_output():
    from hyperflare_recipes.components.head_exchange import merge, pack, pack_width

    world, heads, dim = 2, 8, 72
    width = pack_width(world, heads, dim)
    partial = torch.empty((0, heads, dim), device="cuda", dtype=torch.bfloat16)
    lse = torch.empty((0, heads), device="cuda", dtype=torch.float32)
    rank = torch.tensor(0, device="cuda", dtype=torch.int32)
    send = partial.new_full((1, width), -23)
    output = partial.new_full((1, heads // world, dim), 17)
    pack(partial, lse, send, rank, world)
    merge(partial.new_empty((0, world * width)), partial, lse, output[:0], rank, world)
    torch.cuda.synchronize()
    assert (send == -23).all() and (output == 17).all()


@CUDA_GATE
@pytest.mark.parametrize("padding", [0, 8])
def test_inductor_fullgraph_writes_both_pack_regions_in_place(padding):
    from torch._inductor.utils import run_and_get_code

    from hyperflare_recipes.components.head_exchange import merge, pack, pack_width

    world, rows, heads, dim = 4, 3, 16, 136
    local = heads // world
    width = pack_width(world, heads, dim)
    torch.manual_seed(17)
    partial = torch.randn((rows, heads, dim), device="cuda", dtype=torch.bfloat16)
    lse = torch.randn((rows, heads), device="cuda", dtype=torch.float32)
    rank = torch.tensor([1], device="cuda", dtype=torch.int64)
    staging = partial.new_full((rows, width + padding), -31)
    send = staging[:, :width]
    output = partial.new_empty((rows, local, dim))
    received = partial.new_empty((rows, world * width))
    for source, peer in enumerate(received.chunk(world, 1)):
        pack(partial + source, lse - source, peer, rank.new_tensor([source]), world)

    def run(partial, lse, send, received, output, rank):
        pack(partial, lse, send, rank, world)
        merge(received, partial, lse, output, rank, world)
        return send, output

    def reset():
        send.fill_(float("nan"))
        output.fill_(float("nan"))

    expected_send, expected_output = run(partial, lse, torch.empty_like(send), received, torch.empty_like(output), rank)
    expected_tail = torch.cat((lse[:, :local], lse[:, 2 * local:]), dim=1)
    pointers = send.data_ptr(), output.data_ptr()
    args = (partial, lse, send, received, output, rank)
    assert traced_mutated_tensors(lambda: run(*args)) == [{"Send"}, {"Output"}]
    compiled = torch.compile(run, backend="inductor", fullgraph=True, dynamic=False)
    reset()
    (sent, merged), code = run_and_get_code(compiled, *args)
    assert (sent.data_ptr(), merged.data_ptr()) == pointers
    assert sent.stride() == (width + padding, 1)
    assert code and not any(op in text for text in code for op in (
        "empty_strided_cuda(", "aten.clone.", "clone_preserve_strides(", "aten.copy_.", ".copy_(", "triton_poi_fused_",
    ))

    def check_buffers():
        assert (send.data_ptr(), output.data_ptr()) == pointers
        assert torch.equal(send.view(torch.uint8), expected_send.view(torch.uint8))
        assert (staging[:, width:] == -31).all()
        assert torch.equal(send[:, (heads - local) * dim:].view(torch.float32), expected_tail)
        assert torch.equal(output.view(torch.uint8), expected_output.view(torch.uint8))

    check_buffers()
    reset()
    before = torch.cuda.memory_stats()["allocation.all.allocated"]
    compiled(*args)
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
    check_buffers()
    assert_cuda_graph_zero_alloc_replay(lambda: compiled(*args), reset=reset)
    check_buffers()


@CUDA_GATE
def test_cuda_head_major_output_fx_rebind_and_roce_pre_gather_guards(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from torch.fx.experimental.proxy_tensor import make_fx

    from hyperflare_recipes.components import collectives, head_exchange as exchange

    # 1. Head-major BF16 output (2, 4, 8) with strides (8, 16, 1) matches exact LSE merge on CUDA.
    world, rows, heads, dim = 2, 2, 8, 8
    width = exchange.pack_width(world, heads, dim)
    partials = [torch.randn((rows, heads, dim), dtype=torch.bfloat16, device="cuda") for _ in range(world)]
    lses = [torch.zeros((rows, heads), dtype=torch.float32, device="cuda") for _ in range(world)]
    sends = [torch.empty((rows, width), dtype=torch.bfloat16, device="cuda") for _ in range(world)]
    for r in range(world):
        exchange.pack(partials[r], lses[r], sends[r], torch.tensor([r], device="cuda"), world)
    received = torch.cat(sends, dim=1).contiguous()
    raw_out = torch.full((rows * (heads // world) * dim,), -7, dtype=torch.bfloat16, device="cuda")
    head_major_out = raw_out.as_strided((rows, heads // world, dim), (dim, rows * dim, 1))
    exchange.merge(received, partials[0], lses[0], head_major_out, torch.tensor([0], device="cuda"), world)
    expected = ((partials[0].float() + partials[1].float()) / 2).bfloat16()[:, : heads // world, :]
    torch.testing.assert_close(head_major_out, expected, rtol=1e-2, atol=1e-2)

    # 2. Direct make_fx trace rejects odd-offset BF16 rebound staging on CUDA before Triton writes.
    def run_fx(p, lse_t, s, rcv, o, rk):
        exchange.pack(p, lse_t, s, rk, world)
        exchange.merge(rcv, p, lse_t, o, rk, world)
        return s, o

    rk0 = torch.tensor([0], device="cuda")
    gm = make_fx(run_fx, tracing_mode="fake")(partials[0], lses[0], sends[0], received, head_major_out, rk0)
    odd_send_backing = torch.full((sends[0].numel() + 1,), -13, dtype=torch.bfloat16, device="cuda")
    odd_send = odd_send_backing[1:].view_as(sends[0])
    out_sentinel = torch.full_like(head_major_out, 19)
    with pytest.raises(ValueError, match="alignment"):
        gm(partials[0], lses[0], odd_send, received, out_sentinel, rk0)
    torch.cuda.synchronize()
    assert (odd_send == -13).all() and (out_sentinel == 19).all()

    odd_recv_backing = torch.full((received.numel() + 1,), -17, dtype=torch.bfloat16, device="cuda")
    odd_recv = odd_recv_backing[1:].view_as(received)
    with pytest.raises(ValueError, match="alignment"):
        gm(partials[0], lses[0], sends[0], odd_recv, out_sentinel, rk0)
    torch.cuda.synchronize()
    assert (out_sentinel == 19).all()

    # 3. Bound RoCE PreparedLseReduceScatter rejects aliased partial/lse and short rows before pack/gather,
    #    keeping gather_calls == 0 and destination sentinels untouched on CUDA.
    gather_mock = Mock(return_value=received)
    monkeypatch.setattr(collectives, "_roce", lambda rt: True)
    monkeypatch.setattr(collectives, "PreparedAllGather", lambda *a, **kw: gather_mock)
    send_backing = torch.full((partials[0].numel(),), -11, dtype=torch.bfloat16, device="cuda")
    send_buf = send_backing[: rows * width].view(rows, width)
    recv_buf = torch.full((rows, world * width), -15, dtype=torch.bfloat16, device="cuda")
    out_backing = torch.full((partials[0].numel(),), -19, dtype=torch.bfloat16, device="cuda")
    out_buf = out_backing[: rows * (heads // world) * dim].view(rows, heads // world, dim)
    prepared = exchange.PreparedLseReduceScatter(
        partials[0], lses[0], out_buf,
        runtime=SimpleNamespace(world_size=world), session=None, coordinator=None,
        name="roce", staging=(send_buf, recv_buf), rank=rk0,
    )
    aliased_partial_send = send_backing.view_as(partials[0])
    aliased_partial_recv = recv_buf.view(-1)[: partials[0].numel()].view_as(partials[0])
    aliased_partial_out = out_backing.view_as(partials[0])
    aliased_lse_recv = recv_buf.view(torch.float32).flatten()[: lses[0].numel()].view_as(lses[0])
    aliased_lse_out = out_buf.view(torch.float32).flatten()[: lses[0].numel()].view_as(lses[0])
    aliased_lse_send = send_buf.view(torch.float32).flatten()[: lses[0].numel()].view_as(lses[0])
    for bad_partial, bad_lse in (
        (aliased_partial_send, lses[0]),
        (aliased_partial_recv, lses[0]),
        (aliased_partial_out, lses[0]),
        (partials[0], aliased_lse_recv),
        (partials[0], aliased_lse_out),
        (partials[0], aliased_lse_send),
    ):
        with pytest.raises(ValueError, match="overlap"):
            prepared(bad_partial, bad_lse)
    with pytest.raises(ValueError, match="prepared geometry"):
        prepared(partials[0][:1], lses[0][:1])
    torch.cuda.synchronize()
    assert gather_mock.call_count == 0
    assert (send_buf == -11).all() and (recv_buf == -15).all() and (out_buf == -19).all()
