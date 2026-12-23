# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, spill, PTX, and CUDAGraph tests for window_attention._commit_circular_kv."""

import os
from types import SimpleNamespace

import pytest
import torch
import triton

from hyperflare_recipes.components.window_attention import _commit_circular_kv, commit_circular_kv

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available():
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 on a CUDA host to run GPU tests", allow_module_level=True)


def _reference_commit_circular(key, value, hist_k, hist_v, starts, begins, counts, state_rows):
    ref_k = hist_k.clone()
    ref_v = hist_v.clone()
    window = hist_k.shape[1]
    clamp_fp8 = hist_k.dtype == torch.float8_e4m3fn
    for req in range(counts.numel()):
        state = int(state_rows[req].item())
        count = int(counts[req].item())
        if state <= 0 or count <= 0:
            continue
        start = int(starts[req].item())
        begin = int(begins[req].item())
        end = start + count
        keep = min(count, window)
        for dist in range(keep):
            absolute = end - 1 - dist
            ring_slot = absolute % window
            src_row = begin + absolute - start
            kv_k = key[src_row]
            kv_v = value[src_row]
            if clamp_fp8:
                kv_k = kv_k.float().clamp(-448.0, 448.0).to(hist_k.dtype)
                kv_v = kv_v.float().clamp(-448.0, 448.0).to(hist_v.dtype)
            ref_k[state, ring_slot].copy_(kv_k)
            ref_v[state, ring_slot].copy_(kv_v)
    return ref_k, ref_v


@pytest.mark.parametrize(
    ("hist_dtype", "kv_heads", "head_dim", "window", "lengths"),
    [
        (torch.bfloat16, 8, 256, 1024, [0, 37, 1024, 1500]),
        (torch.float8_e4m3fn, 8, 256, 1024, [15, 1100, 0, 64]),
        (torch.float8_e4m3fn, 4, 256, 512, [1, 513, 128, 7]),
    ],
)
def test_commit_circular_kv_cuda_parity_and_ptx(hist_dtype, kv_heads, head_dim, window, lengths):
    device = torch.device("cuda")
    torch.manual_seed(0)
    rows = len(lengths)
    begins_list = [0]
    for ln in lengths:
        begins_list.append(begins_list[-1] + ln)
    total = max(begins_list[-1], 1)

    # Include out-of-range values when testing FP8 clamping.
    scale = 600.0 if hist_dtype == torch.float8_e4m3fn else 1.0
    key = (torch.randn((total, kv_heads, head_dim), dtype=torch.bfloat16, device=device) * scale).contiguous()
    value = (torch.randn((total, kv_heads, head_dim), dtype=torch.bfloat16, device=device) * scale).contiguous()
    init_k = torch.randn((rows + 2, window, kv_heads, head_dim), dtype=torch.bfloat16, device=device).clamp(-448.0, 448.0).to(hist_dtype)
    init_v = torch.randn((rows + 2, window, kv_heads, head_dim), dtype=torch.bfloat16, device=device).clamp(-448.0, 448.0).to(hist_dtype)

    starts = torch.tensor([i * 113 + 7 for i in range(rows)], dtype=torch.int32, device=device)
    begins = torch.tensor(begins_list, dtype=torch.int32, device=device)
    counts = torch.tensor(lengths, dtype=torch.int32, device=device)
    state_rows = torch.tensor([0] + list(range(1, rows)), dtype=torch.int32, device=device)
    metadata = SimpleNamespace(starts=starts, query_start_loc=begins, lengths=counts, state_rows=state_rows)

    ref_k, ref_v = _reference_commit_circular(key, value, init_k, init_v, starts, begins, counts, state_rows)
    out_k, out_v = init_k.clone(), init_v.clone()
    commit_circular_kv(key, value, out_k, out_v, metadata, counts)
    torch.cuda.synchronize()

    assert torch.equal(out_k.view(torch.uint8), ref_k.view(torch.uint8))
    assert torch.equal(out_v.view(torch.uint8), ref_v.view(torch.uint8))

    width = kv_heads * head_dim
    flat_k, flat_v = key.reshape(total, width), value.reshape(total, width)
    compiled = _commit_circular_kv[(rows, min(window, total), triton.cdiv(width, 256))](
        flat_k, flat_v, out_k, out_v, starts, begins, counts, state_rows,
        out_k.stride(0), out_v.stride(0), flat_k.stride(0), flat_v.stride(0),
        width, window, hist_dtype == torch.float8_e4m3fn, 256,
    )
    torch.cuda.synchronize()
    assert compiled.n_spills == 0
    ptx = compiled.asm["ptx"]
    assert any("ld.global" in line and "evict_first" in line for line in ptx.splitlines())
    assert any("st.global" in line and "evict_first" in line for line in ptx.splitlines())


def test_commit_circular_kv_cudagraph_replay():
    device = torch.device("cuda")
    torch.manual_seed(11)
    rows, kv_heads, head_dim, window = 4, 8, 256, 256
    lengths = [64, 300, 0, 96]
    begins_list = [0]
    for ln in lengths:
        begins_list.append(begins_list[-1] + ln)
    total = begins_list[-1]

    key = (torch.randn((total, kv_heads, head_dim), dtype=torch.bfloat16, device=device) * 500.0).contiguous()
    value = (torch.randn((total, kv_heads, head_dim), dtype=torch.bfloat16, device=device) * 500.0).contiguous()
    init_k = torch.randn((rows + 1, window, kv_heads, head_dim), dtype=torch.bfloat16, device=device).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    init_v = torch.randn((rows + 1, window, kv_heads, head_dim), dtype=torch.bfloat16, device=device).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    out_k, out_v = init_k.clone(), init_v.clone()
    starts = torch.tensor([11, 200, 5, 125], dtype=torch.int32, device=device)
    begins = torch.tensor(begins_list, dtype=torch.int32, device=device)
    counts = torch.tensor(lengths, dtype=torch.int32, device=device)
    state_rows = torch.tensor([1, 2, 0, 4], dtype=torch.int32, device=device)
    metadata = SimpleNamespace(starts=starts, query_start_loc=begins, lengths=counts, state_rows=state_rows)

    ref_k, ref_v = _reference_commit_circular(key, value, init_k, init_v, starts, begins, counts, state_rows)

    commit_circular_kv(key, value, out_k, out_v, metadata, counts)
    torch.cuda.synchronize()
    out_k.copy_(init_k)
    out_v.copy_(init_v)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        commit_circular_kv(key, value, out_k, out_v, metadata, counts)
    torch.cuda.synchronize()

    out_k.copy_(init_k)
    out_v.copy_(init_v)
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(out_k.view(torch.uint8), ref_k.view(torch.uint8))
    assert torch.equal(out_v.view(torch.uint8), ref_v.view(torch.uint8))
