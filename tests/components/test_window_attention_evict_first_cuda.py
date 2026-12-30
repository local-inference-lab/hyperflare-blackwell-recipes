# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, chunked-prefill 4096-token, L2-gate, spill, PTX, and CUDAGraph tests for _commit_circular_kv."""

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


@pytest.mark.parametrize("hist_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_commit_circular_kv_chunked_prefill_4096_parity_and_ptx(hist_dtype):
    device = torch.device("cuda")
    torch.manual_seed(0)
    kv_heads, head_dim, window, chunk = 8, 256, 1024, 1024
    scale = 600.0 if hist_dtype == torch.float8_e4m3fn else 1.0
    out_k = torch.randn((3, window, kv_heads, head_dim), dtype=torch.bfloat16, device=device).clamp(-448.0, 448.0).to(hist_dtype)
    out_v = torch.randn((3, window, kv_heads, head_dim), dtype=torch.bfloat16, device=device).clamp(-448.0, 448.0).to(hist_dtype)
    ref_k, ref_v = out_k.clone(), out_v.clone()

    begins = torch.tensor([0, chunk], dtype=torch.int32, device=device)
    counts = torch.tensor([chunk], dtype=torch.int32, device=device)
    state_rows = torch.tensor([1], dtype=torch.int32, device=device)

    # Four 1,024-token chunks spanning 4,096 tokens with full circular wrap-around.
    for step in range(4):
        key = (torch.randn((chunk, kv_heads, head_dim), dtype=torch.bfloat16, device=device) * scale).contiguous()
        value = (torch.randn((chunk, kv_heads, head_dim), dtype=torch.bfloat16, device=device) * scale).contiguous()
        starts = torch.tensor([step * chunk], dtype=torch.int32, device=device)
        metadata = SimpleNamespace(starts=starts, query_start_loc=begins, lengths=counts, state_rows=state_rows)
        ref_k, ref_v = _reference_commit_circular(key, value, ref_k, ref_v, starts, begins, counts, state_rows)
        commit_circular_kv(key, value, out_k, out_v, metadata, counts)

    torch.cuda.synchronize()
    assert torch.equal(out_k.view(torch.uint8), ref_k.view(torch.uint8))
    assert torch.equal(out_v.view(torch.uint8), ref_v.view(torch.uint8))

    width = kv_heads * head_dim
    flat_k, flat_v = key.reshape(chunk, width), value.reshape(chunk, width)
    compiled = _commit_circular_kv[(1, window, triton.cdiv(width, 256))](
        flat_k, flat_v, out_k, out_v, starts, begins, counts, state_rows,
        out_k.stride(0), out_v.stride(0), flat_k.stride(0), flat_v.stride(0),
        width, window, hist_dtype == torch.float8_e4m3fn, 256, True,
    )
    torch.cuda.synchronize()
    assert compiled.n_spills == 0
    ptx = compiled.asm["ptx"]
    assert any("ld.global" in line and "evict_first" in line for line in ptx.splitlines())
    assert not any("st.global" in line and "evict_first" in line for line in ptx.splitlines())


def test_commit_circular_kv_decode_stays_default_policy_and_cudagraph_replay():
    device = torch.device("cuda")
    torch.manual_seed(11)
    # Decode R=16, T=1 (read_bytes=128 KiB): L2 gate keeps EVICT_LOADS=False so donor K/V stay resident.
    rows, kv_heads, head_dim, window = 16, 8, 256, 1024
    width = kv_heads * head_dim
    read_bytes = rows * 1 * width * 2 * 2
    assert read_bytes * 8 < torch.cuda.get_device_properties(device).L2_cache_size

    key = (torch.randn((rows, kv_heads, head_dim), dtype=torch.bfloat16, device=device) * 500.0).contiguous()
    value = (torch.randn((rows, kv_heads, head_dim), dtype=torch.bfloat16, device=device) * 500.0).contiguous()
    init_k = torch.randn((rows + 1, window, kv_heads, head_dim), dtype=torch.bfloat16, device=device).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    init_v = torch.randn((rows + 1, window, kv_heads, head_dim), dtype=torch.bfloat16, device=device).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    out_k, out_v = init_k.clone(), init_v.clone()
    starts = torch.arange(rows, dtype=torch.int32, device=device) * 37 + 11
    begins = torch.arange(rows + 1, dtype=torch.int32, device=device)
    counts = torch.ones(rows, dtype=torch.int32, device=device)
    counts[0] = 0
    state_rows = torch.arange(rows, dtype=torch.int32, device=device)
    metadata = SimpleNamespace(starts=starts, query_start_loc=begins, lengths=counts, state_rows=state_rows, max_query_tokens=1)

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
