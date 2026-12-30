# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, CUDAGraph replay, and SASS audit tests for kimi3.dspark._draft_stage_kv_windows."""

import os
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import torch
import triton

from hyperflare_recipes.recipes.kimi3.dspark import _draft_stage_kv_windows, stage_windows

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available():
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 on a CUDA host to run GPU tests", allow_module_level=True)


def _find_cuobjdump() -> str | None:
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is not None:
        return cuobjdump
    for base in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if base:
            candidate = os.path.join(base, "bin", "cuobjdump")
            if os.path.exists(candidate):
                return candidate
    return None


def _launch_stage(
    key_hist,
    val_hist,
    cur_key,
    qkv,
    metadata,
    staged_k,
    staged_v,
    lengths_out,
    *,
    qkv_v_offset: int,
    window: int,
    capacity: int,
    kv_heads: int,
    head_dim: int,
    padded_head_dim: int,
    pos_block: int = 16,
):
    rows = metadata.starts.numel()
    tokens = cur_key.shape[0]
    return _draft_stage_kv_windows[(rows, triton.cdiv(capacity, pos_block))](
        key_hist,
        val_hist,
        cur_key,
        qkv,
        metadata.starts,
        metadata.lengths,
        metadata.state_rows,
        metadata.query_start_loc,
        staged_k,
        staged_v,
        lengths_out,
        key_hist.stride(0),
        key_hist.stride(1),
        key_hist.stride(2),
        val_hist.stride(0),
        val_hist.stride(1),
        val_hist.stride(2),
        cur_key.stride(0),
        qkv.stride(0),
        qkv_v_offset,
        TOKENS=tokens,
        WINDOW=window,
        CAPACITY=capacity,
        KV_HEADS=kv_heads,
        HEAD_DIM=head_dim,
        PADDED_HEAD_DIM=padded_head_dim,
        POS_BLOCK=pos_block,
        num_warps=2,
    )


def _build_fixture(device, *, kv_heads: int, padded_head_dim: int, seed: int = 0):
    torch.manual_seed(seed)
    rows = 5
    window = 256
    block = 8
    pages_per_row = (window + block + 127) // 128
    capacity = pages_per_row * 128
    head_dim = 64
    q_heads = kv_heads * 6
    tokens = rows * block
    qkv_v_offset = (q_heads + kv_heads) * head_dim

    # Non-contiguous row-0 canary plus mixed history lengths, ring wrap, and inactive row.
    key_hist = torch.randn((rows + 2, window, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    val_hist = torch.randn((rows + 2, window, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    cur_key = torch.randn((tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    qkv = torch.randn((tokens, (q_heads + 2 * kv_heads) * head_dim), dtype=torch.bfloat16, device=device)

    starts = torch.tensor([0, 37, window, window + 91, window + 19], dtype=torch.int64, device=device)
    lengths = torch.tensor([block, 5, block, block, 0], dtype=torch.int32, device=device)
    state_rows = torch.tensor([1, 4, 2, 6, 3], dtype=torch.int64, device=device)
    query_start_loc = torch.tensor([0, block, block + 5, 2 * block + 5, 3 * block + 5, 3 * block + 5],
                                   dtype=torch.int32, device=device)
    metadata = SimpleNamespace(
        starts=starts,
        lengths=lengths,
        state_rows=state_rows,
        query_start_loc=query_start_loc,
    )

    window_shape = (rows * pages_per_row, 128, kv_heads, padded_head_dim)
    staged_k = torch.full(window_shape, 7.5, dtype=torch.bfloat16, device=device)
    staged_v = torch.full(window_shape, -3.25, dtype=torch.bfloat16, device=device)
    lengths_out = torch.full((rows,), -99, dtype=torch.int32, device=device)
    return (
        key_hist,
        val_hist,
        cur_key,
        qkv,
        metadata,
        staged_k,
        staged_v,
        lengths_out,
        qkv_v_offset,
        window,
        capacity,
        head_dim,
    )


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
@pytest.mark.parametrize("padded_head_dim", [64, 128])
def test_draft_stage_kv_windows_cuda_parity_and_sass(tmp_path, kv_heads, padded_head_dim):
    device = torch.device("cuda")
    (
        key_hist,
        val_hist,
        cur_key,
        qkv,
        metadata,
        staged_k,
        staged_v,
        lengths_out,
        qkv_v_offset,
        window,
        capacity,
        head_dim,
    ) = _build_fixture(device, kv_heads=kv_heads, padded_head_dim=padded_head_dim, seed=kv_heads * 100 + padded_head_dim)

    compiled = _launch_stage(
        key_hist,
        val_hist,
        cur_key,
        qkv,
        metadata,
        staged_k,
        staged_v,
        lengths_out,
        qkv_v_offset=qkv_v_offset,
        window=window,
        capacity=capacity,
        kv_heads=kv_heads,
        head_dim=head_dim,
        padded_head_dim=padded_head_dim,
    )
    torch.cuda.synchronize(device)

    ref_k = torch.zeros_like(staged_k)
    ref_v = torch.zeros_like(staged_v)
    cur_val = qkv[:, qkv_v_offset : qkv_v_offset + kv_heads * head_dim].view(-1, kv_heads, head_dim)
    stage_windows(key_hist, cur_key, ref_k[..., :head_dim], metadata)
    stage_windows(val_hist, cur_val, ref_v[..., :head_dim], metadata)
    ref_lengths = metadata.starts.clamp(max=window).int() + metadata.lengths

    assert torch.equal(lengths_out, ref_lengths)
    assert torch.equal(staged_k.view(torch.uint16), ref_k.view(torch.uint16))
    assert torch.equal(staged_v.view(torch.uint16), ref_v.view(torch.uint16))
    assert compiled.n_spills == 0

    cuobjdump = _find_cuobjdump()
    if cuobjdump is not None and "cubin" in compiled.asm:
        cubin_path = tmp_path / f"stage_kv{kv_heads}_pad{padded_head_dim}.cubin"
        cubin_path.write_bytes(compiled.asm["cubin"])
        res = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True)
        assert "STACK:0" in res, f"unexpected stack spill in _draft_stage_kv_windows:\n{res}"
        sass = subprocess.check_output([cuobjdump, "--dump-sass", str(cubin_path)], text=True)
        ldg_ef = len(re.findall(r"\bLDG\.E(?:\.[A-Z0-9]+)*\.EF\b", sass))
        stg_ef = len(re.findall(r"\bSTG\.E(?:\.[A-Z0-9]+)*\.EF\b", sass))
        stg_all = len(re.findall(r"\bSTG\.E\b|\bSTG\.E\.[A-Z0-9.]+\b", sass))
        assert ldg_ef > 0, "expected LDG.E*.EF in _draft_stage_kv_windows SASS"
        assert stg_ef > 0, "expected STG.E*.EF for dead zero-pad tail stores in SASS"
        assert stg_all > stg_ef, "expected unhinted write-back STG instructions for live StagedK/StagedV outputs"


def test_draft_stage_kv_windows_cudagraph_replay():
    device = torch.device("cuda")
    kv_heads, padded_head_dim = 4, 64
    (
        key_hist,
        val_hist,
        cur_key,
        qkv,
        metadata,
        staged_k,
        staged_v,
        lengths_out,
        qkv_v_offset,
        window,
        capacity,
        head_dim,
    ) = _build_fixture(device, kv_heads=kv_heads, padded_head_dim=padded_head_dim, seed=17)

    # Warmup compile before graph capture.
    _launch_stage(
        key_hist,
        val_hist,
        cur_key,
        qkv,
        metadata,
        staged_k,
        staged_v,
        lengths_out,
        qkv_v_offset=qkv_v_offset,
        window=window,
        capacity=capacity,
        kv_heads=kv_heads,
        head_dim=head_dim,
        padded_head_dim=padded_head_dim,
    )
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch_stage(
            key_hist,
            val_hist,
            cur_key,
            qkv,
            metadata,
            staged_k,
            staged_v,
            lengths_out,
            qkv_v_offset=qkv_v_offset,
            window=window,
            capacity=capacity,
            kv_heads=kv_heads,
            head_dim=head_dim,
            padded_head_dim=padded_head_dim,
        )
    torch.cuda.synchronize(device)

    # Mutate all dynamic inputs and pre-poison outputs before replay.
    torch.manual_seed(99)
    key_hist.normal_()
    val_hist.normal_()
    cur_key.normal_()
    qkv.normal_()
    metadata.starts.copy_(torch.tensor([window + 123, 0, 12, window + 5, 64], dtype=torch.int64, device=device))
    metadata.lengths.copy_(torch.tensor([6, 0, 8, 3, 8], dtype=torch.int32, device=device))
    metadata.state_rows.copy_(torch.tensor([5, 1, 6, 2, 4], dtype=torch.int64, device=device))
    metadata.query_start_loc.copy_(torch.tensor([0, 6, 6, 14, 17, 25], dtype=torch.int32, device=device))
    staged_k.fill_(9.0)
    staged_v.fill_(-9.0)
    lengths_out.fill_(-1)

    graph.replay()
    torch.cuda.synchronize(device)

    ref_k = torch.zeros_like(staged_k)
    ref_v = torch.zeros_like(staged_v)
    cur_val = qkv[:, qkv_v_offset : qkv_v_offset + kv_heads * head_dim].view(-1, kv_heads, head_dim)
    stage_windows(key_hist, cur_key, ref_k[..., :head_dim], metadata)
    stage_windows(val_hist, cur_val, ref_v[..., :head_dim], metadata)
    ref_lengths = metadata.starts.clamp(max=window).int() + metadata.lengths

    assert torch.equal(lengths_out, ref_lengths)
    assert torch.equal(staged_k.view(torch.uint16), ref_k.view(torch.uint16))
    assert torch.equal(staged_v.view(torch.uint16), ref_v.view(torch.uint16))
