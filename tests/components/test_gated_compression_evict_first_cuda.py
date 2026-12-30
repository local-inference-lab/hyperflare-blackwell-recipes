# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, spill, PTX, and CUDAGraph tests for gated_compression._commit."""

import os
from types import SimpleNamespace

import pytest
import torch
import triton

from hyperflare_recipes.components.gated_compression import _commit, commit_gated

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available():
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 on a CUDA host to run GPU tests", allow_module_level=True)


def _reference_commit(values, scores, state_values, state_scores, starts, begins, counts, state_rows):
    ref_v = state_values.clone()
    ref_s = state_scores.clone()
    extent = state_values.shape[1]
    for req in range(counts.numel()):
        state = int(state_rows[req].item())
        count = int(counts[req].item())
        if state <= 0 or count <= 0:
            continue
        start = int(starts[req].item())
        begin = int(begins[req].item())
        end = start + count
        keep = min(count, extent)
        for dist in range(keep):
            absolute = end - 1 - dist
            ring_row = absolute % extent
            src_row = begin + absolute - start
            ref_v[state, ring_row].copy_(values[src_row])
            ref_s[state, ring_row].copy_(scores[src_row])
    return ref_v, ref_s


@pytest.mark.parametrize(
    ("rows", "lengths", "extent", "width", "dtype"),
    [
        (4, [0, 37, 1024, 1500], 1024, 1536, torch.bfloat16),
        (4, [5, 130, 0, 12], 128, 512, torch.bfloat16),
        (3, [3, 9, 11], 8, 1024, torch.float16),
    ],
)
def test_commit_gated_cuda_parity_and_ptx(rows, lengths, extent, width, dtype):
    device = torch.device("cuda")
    torch.manual_seed(0)
    begins_list = [0]
    for ln in lengths:
        begins_list.append(begins_list[-1] + ln)
    total = max(begins_list[-1], 1)

    values = torch.randn((total, width), dtype=dtype, device=device)
    scores = torch.randn((total, width), dtype=dtype, device=device)
    state_values = torch.full((rows + 2, extent, width), float("nan"), dtype=dtype, device=device)
    state_scores = torch.full((rows + 2, extent, width), float("nan"), dtype=dtype, device=device)
    state_values.uniform_(-2.0, 2.0)
    state_scores.uniform_(-2.0, 2.0)

    starts = torch.tensor([i * 97 + 13 for i in range(rows)], dtype=torch.int32, device=device)
    begins = torch.tensor(begins_list, dtype=torch.int32, device=device)
    counts = torch.tensor(lengths, dtype=torch.int32, device=device)
    # Row 0 exercises inactive state==0 preservation; remaining rows map to distinct slots.
    state_rows = torch.tensor([0] + list(range(1, rows)), dtype=torch.int32, device=device)
    metadata = SimpleNamespace(starts=starts, query_start_loc=begins, state_rows=state_rows)

    ref_v, ref_s = _reference_commit(values, scores, state_values, state_scores, starts, begins, counts, state_rows)
    out_v, out_s = state_values.clone(), state_scores.clone()
    commit_gated(values, scores, out_v, out_s, metadata, counts)
    torch.cuda.synchronize()

    assert torch.equal(out_v, ref_v)
    assert torch.equal(out_s, ref_s)

    compiled = _commit[(rows, min(extent, total), triton.cdiv(width, 256))](
        values, scores, out_v, out_s, starts, begins, counts, state_rows,
        out_v.stride(0), values.stride(0), width, extent, 256,
    )
    torch.cuda.synchronize()
    assert compiled.n_spills == 0
    ptx = compiled.asm["ptx"]
    assert any("ld.global" in line and "evict_first" in line for line in ptx.splitlines())
    assert any("st.global" in line and "evict_first" in line for line in ptx.splitlines())


def test_commit_gated_cudagraph_replay():
    device = torch.device("cuda")
    torch.manual_seed(7)
    rows, extent, width = 4, 128, 1536
    lengths = [64, 150, 0, 96]
    begins_list = [0]
    for ln in lengths:
        begins_list.append(begins_list[-1] + ln)
    total = begins_list[-1]

    values = torch.randn((total, width), dtype=torch.bfloat16, device=device)
    scores = torch.randn((total, width), dtype=torch.bfloat16, device=device)
    init_v = torch.randn((rows + 1, extent, width), dtype=torch.bfloat16, device=device)
    init_s = torch.randn((rows + 1, extent, width), dtype=torch.bfloat16, device=device)
    out_v, out_s = init_v.clone(), init_s.clone()
    starts = torch.tensor([11, 200, 5, 125], dtype=torch.int32, device=device)
    begins = torch.tensor(begins_list, dtype=torch.int32, device=device)
    counts = torch.tensor(lengths, dtype=torch.int32, device=device)
    state_rows = torch.tensor([1, 2, 0, 4], dtype=torch.int32, device=device)
    metadata = SimpleNamespace(starts=starts, query_start_loc=begins, state_rows=state_rows)

    ref_v, ref_s = _reference_commit(values, scores, init_v, init_s, starts, begins, counts, state_rows)

    # Warmup then capture.
    commit_gated(values, scores, out_v, out_s, metadata, counts)
    torch.cuda.synchronize()
    out_v.copy_(init_v)
    out_s.copy_(init_s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        commit_gated(values, scores, out_v, out_s, metadata, counts)
    torch.cuda.synchronize()

    out_v.copy_(init_v)
    out_s.copy_(init_s)
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(out_v, ref_v)
    assert torch.equal(out_s, ref_s)
