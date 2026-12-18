# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for SM103 hardware-cluster radix top-2048, wide-residual post fast path, and BF16 dispatch."""

from __future__ import annotations

import pytest
import torch

from hyperflare_recipes.components.sm103_nemochonk_megakernels import (
    launch_sm103_cluster_radix_topk_2048,
    radix_topk_workspace_bytes,
)
from hyperflare_recipes.components.sparse_mqa_sm103 import (
    INDEX_RECORD_BYTES,
    Sm103NemochonkIndexer,
)
from hyperflare_recipes.components.wide_residual import PreparedWideResidualStep
from hyperflare_recipes.recipes.nemochonk.linear_dispatch import (
    _BF16_BACKEND_CACHE,
    clear_dispatch_caches,
    run_bf16_linear_into,
)


def _is_sm100_or_newer() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


def _assert_exact_topk_2048(logits_row: torch.Tensor, row_len: int, out_indices: torch.Tensor) -> None:
    if row_len <= 2048:
        expected = list(range(row_len)) + [-1] * (2048 - row_len)
        assert out_indices.tolist() == expected
        return
    got = out_indices.tolist()
    assert len(got) == 2048
    assert len(set(got)) == 2048
    assert min(got) >= 0 and max(got) < row_len
    vals = logits_row[:row_len]
    ref_vals, _ = torch.topk(vals, 2048)
    kth = ref_vals[-1].item()
    got_vals = vals[out_indices.long()]
    assert bool((got_vals >= kth).all())
    assert int((got_vals > kth).sum().item()) == int((vals > kth).sum().item())


@pytest.mark.skipif(not _is_sm100_or_newer(), reason="Requires SM100/SM103 GPU")
@pytest.mark.parametrize("cluster_ctas", [0, 8])
@pytest.mark.parametrize("dist", ["gauss", "tied_small", "all_equal", "negative", "mixed_lens"])
def test_cluster_radix_topk_2048_exact_parity(cluster_ctas: int, dist: str) -> None:
    rows, stride = 6, 131072
    torch.manual_seed(17)
    if dist == "gauss":
        logits = torch.randn(rows, stride, dtype=torch.float32, device="cuda")
        lens = torch.tensor([65536, 65537, 65539, 131072, 2049, 4096], dtype=torch.int32, device="cuda")
    elif dist == "tied_small":
        logits = torch.randint(-8, 8, (rows, stride), dtype=torch.int32, device="cuda").float()
        lens = torch.tensor([65536, 65537, 65538, 65539, 16384, 131072], dtype=torch.int32, device="cuda")
    elif dist == "all_equal":
        logits = torch.full((rows, stride), -2.5, dtype=torch.float32, device="cuda")
        lens = torch.tensor([65536, 131072, 2049, 4096, 65537, 3000], dtype=torch.int32, device="cuda")
    elif dist == "negative":
        logits = -torch.rand(rows, stride, dtype=torch.float32, device="cuda") * 50.0 - 0.1
        lens = torch.tensor([16385, 32769, 65536, 65539, 131072, 2050], dtype=torch.int32, device="cuda")
    else:
        logits = torch.randn(rows, stride, dtype=torch.float32, device="cuda")
        lens = torch.tensor([0, 1, 512, 2048, 2049, 131072], dtype=torch.int32, device="cuda")

    ws = torch.empty(radix_topk_workspace_bytes(16), dtype=torch.uint8, device="cuda")
    out = torch.full((rows, 2048), -999, dtype=torch.int32, device="cuda")
    launch_sm103_cluster_radix_topk_2048(logits, lens, out, ws, cluster_ctas=cluster_ctas)
    torch.cuda.synchronize()
    for r in range(rows):
        _assert_exact_topk_2048(logits[r], int(lens[r].item()), out[r])


@pytest.mark.skipif(not _is_sm100_or_newer(), reason="Requires SM100/SM103 GPU")
def test_cluster_radix_topk_2048_cuda_graph_and_side_stream_overlap() -> None:
    """Verify CUDA-graph replay and concurrent side-stream execution never deadlock."""
    rows, stride = 6, 131072
    logits = torch.randint(-4, 4, (rows, stride), dtype=torch.int32, device="cuda").float()
    lens = torch.tensor([65536, 86016, 131072, 2048, 4096, 65537], dtype=torch.int32, device="cuda")
    ws = torch.empty(radix_topk_workspace_bytes(16), dtype=torch.uint8, device="cuda")
    out = torch.empty((rows, 2048), dtype=torch.int32, device="cuda")

    a = torch.randn(256, 2048, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda")
    c = torch.empty(256, 2048, dtype=torch.bfloat16, device="cuda")
    side = torch.cuda.Stream()
    fork_ev = torch.cuda.Event()
    join_ev = torch.cuda.Event()

    # Warmup on both main and side stream (cuBLAS handles initialize per-stream)
    launch_sm103_cluster_radix_topk_2048(logits, lens, out, ws)
    with torch.cuda.stream(side):
        torch.matmul(a, b, out=c)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        main = torch.cuda.current_stream()
        fork_ev.record(main)
        side.wait_event(fork_ev)
        with torch.cuda.stream(side):
            torch.matmul(a, b, out=c)
            torch.matmul(a, b, out=c)
        join_ev.record(side)
        launch_sm103_cluster_radix_topk_2048(logits, lens, out, ws)
        main.wait_event(join_ev)

    for _ in range(5):
        out.fill_(-999)
        graph.replay()
    torch.cuda.synchronize()
    for r in range(rows):
        _assert_exact_topk_2048(logits[r], int(lens[r].item()), out[r])


@pytest.mark.skipif(not _is_sm100_or_newer(), reason="Requires SM100/SM103 GPU")
def test_indexer_shared_schedule_and_cluster_radix_backend() -> None:
    rows, ctx, page_size = 6, 8192, 64
    n_pages = (ctx + page_size - 1) // page_size + 4
    seq_lens = torch.tensor([ctx], dtype=torch.int32, device="cuda")
    block_table = torch.arange(n_pages, dtype=torch.int32, device="cuda").unsqueeze(0).contiguous()
    requests = torch.zeros(rows, dtype=torch.int32, device="cuda")
    positions = torch.arange(ctx - rows, ctx, dtype=torch.int32, device="cuda")
    slot_mapping = torch.arange(rows, dtype=torch.int32, device="cuda")
    q_idx = torch.randn(rows, 8, 128, dtype=torch.bfloat16, device="cuda")
    k_idx = torch.randn(rows, 128, dtype=torch.bfloat16, device="cuda")
    w_idx = torch.randn(rows, 8, dtype=torch.bfloat16, device="cuda")
    kv_idx = torch.randint(1, 100, (n_pages, page_size * INDEX_RECORD_BYTES), dtype=torch.uint8, device="cuda")
    out1 = torch.empty(rows, 2048, dtype=torch.int32, device="cuda")
    out2 = torch.empty(rows, 2048, dtype=torch.int32, device="cuda")

    idx1 = Sm103NemochonkIndexer(
        q_idx,
        w_idx,
        k_idx,
        kv_idx,
        slot_mapping,
        block_table,
        seq_lens,
        out1,
        next_n=rows,
        max_seq_len=1048576,
        positions=positions,
        requests=requests,
    )
    assert idx1._decode_topk_backend == "sm103_cluster_radix"

    idx2 = Sm103NemochonkIndexer(
        q_idx,
        w_idx,
        k_idx,
        kv_idx,
        slot_mapping,
        block_table,
        seq_lens,
        out2,
        next_n=rows,
        max_seq_len=1048576,
        positions=positions,
        requests=requests,
        shared_schedule=idx1.schedule,
        compute_shared_schedule=False,
    )
    assert idx2._decode_topk_backend == "sm103_cluster_radix"
    assert idx2.schedule.data_ptr() == idx1.schedule.data_ptr()

    idx1()
    idx2()
    torch.cuda.synchronize()
    for r in range(rows):
        _assert_exact_topk_2048(idx1.logits[r], int(idx1.row_lengths[r].item()), out1[r])
        _assert_exact_topk_2048(idx2.logits[r], int(idx2.row_lengths[r].item()), out2[r])


@pytest.mark.skipif(not _is_sm100_or_newer(), reason="Requires SM100/SM103 GPU")
@pytest.mark.parametrize("hidden_size", [3072, 5632])
@pytest.mark.parametrize("rows", [4, 64])
@pytest.mark.parametrize("has_read2", [False, True])
def test_wide_residual_post_fast_path_parity(hidden_size: int, rows: int, has_read2: bool) -> None:
    torch.manual_seed(99 + rows + hidden_size)
    streams = torch.randn(rows, 3 * hidden_size, dtype=torch.bfloat16, device="cuda") * 0.5
    update = torch.randn(rows, hidden_size, dtype=torch.bfloat16, device="cuda") * 0.3
    extra = torch.randn(rows, hidden_size, dtype=torch.bfloat16, device="cuda") * 0.3
    wl = torch.randn(3, dtype=torch.bfloat16, device="cuda")
    rl = torch.randn(3, dtype=torch.bfloat16, device="cuda")
    r1 = torch.randn(3, dtype=torch.bfloat16, device="cuda")
    w1 = torch.randn(hidden_size, dtype=torch.bfloat16, device="cuda") + 1.0
    r2 = torch.randn(3, dtype=torch.bfloat16, device="cuda") if has_read2 else None
    w2 = (torch.randn(hidden_size, dtype=torch.bfloat16, device="cuda") + 1.0) if has_read2 else None

    new_s = torch.empty_like(streams)
    out1 = torch.empty(rows, hidden_size, dtype=torch.bfloat16, device="cuda")
    out2 = torch.empty(rows, hidden_size, dtype=torch.bfloat16, device="cuda") if has_read2 else None

    step = PreparedWideResidualStep(
        streams,
        num_streams=3,
        hidden_size=hidden_size,
        max_forget=0.1,
        new_streams=new_s,
        update=update,
        extra_update=extra,
        write_logit=wl,
        retention_logit=rl,
        read_logit1=r1,
        weight1=w1,
        out1=out1,
        eps1=1e-5,
        read_logit2=r2,
        weight2=w2,
        out2=out2,
        eps2=1e-5,
    )
    step()
    torch.cuda.synchronize()

    # Exact PyTorch reference for 3-stream wide-residual write + read + RMSNorm
    upd = (update + extra).float()
    ws_s = (torch.sigmoid(wl.float()) * 2.0).view(1, 3, 1)
    ret_s = (1.0 - 0.1 * torch.sigmoid(-rl.float())).view(1, 3, 1)
    ref_s = (streams.view(rows, 3, hidden_size).float() * ret_s + upd.unsqueeze(1) * ws_s).to(torch.bfloat16)

    def _ref_read(s_t: torch.Tensor, logit: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        f = torch.sigmoid(logit.float()).to(torch.bfloat16).float().view(1, 3, 1)
        mix = (s_t.float() * f).sum(dim=1).to(torch.bfloat16).float()
        inv = torch.rsqrt((mix * mix).mean(dim=-1, keepdim=True) + 1e-5)
        return (mix * inv * weight.float()).to(torch.bfloat16)

    ref_o1 = _ref_read(ref_s, r1, w1)
    assert torch.allclose(new_s.float(), ref_s.view(rows, 3 * hidden_size).float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(out1.float(), ref_o1.float(), atol=5e-2, rtol=2e-2)
    if has_read2:
        assert r2 is not None and w2 is not None and out2 is not None
        ref_o2 = _ref_read(ref_s, r2, w2)
        assert torch.allclose(out2.float(), ref_o2.float(), atol=5e-2, rtol=2e-2)


@pytest.mark.skipif(not _is_sm100_or_newer(), reason="Requires SM100/SM103 GPU")
def test_bf16_linear_dispatch_selects_pdl_on_sm103() -> None:
    from flashinfer.gemm import gemm_base
    from hyperflare_recipes.recipes.nemochonk.linear_dispatch import _BF16_SM103_PLAN_CACHE

    clear_dispatch_caches()
    ws = torch.empty(gemm_base.DEFAULT_WORKSPACE_SIZE, dtype=torch.uint8, device="cuda")
    x = torch.randn(4, 5632, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(7168, 5632, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(4, 7168, dtype=torch.bfloat16, device="cuda")
    run_bf16_linear_into(x, w, out, workspace=ws)
    torch.cuda.synchronize()
    plan = _BF16_SM103_PLAN_CACHE[(4, 7168, 5632, 0)]
    assert plan is not None
    runner_kind, tactic = plan
    assert runner_kind == "warp_splitk"
    assert isinstance(tactic, tuple) and tactic[0] == 16

    ref = torch.matmul(x, w.T)
    assert torch.allclose(out.float(), ref.float(), atol=0.2, rtol=2e-2)
