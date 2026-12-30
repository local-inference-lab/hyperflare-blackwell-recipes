# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity and CUDA-graph replay tests for PreparedPagedKVWriter."""

from __future__ import annotations

import os

import pytest
import torch

from ignition.preparation.tuning import RecordedPreparationSession
from hyperflare_recipes.components.paged_attention import PreparedPagedKVWriter


def _require_cuda() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA tests")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is required")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.mark.parametrize("cache_dtype", [torch.float8_e4m3fn, torch.bfloat16], ids=["fp8", "bf16"])
@pytest.mark.parametrize("caller_owned_placeholders", [False, True], ids=["plan_owned", "caller_owned"])
@pytest.mark.parametrize("functional_mode", [False, True], ids=["bound", "functional"])
def test_prepared_paged_kv_writer_cuda_parity_and_graph_replay(
    cache_dtype: torch.dtype,
    caller_owned_placeholders: bool,
    functional_mode: bool,
):
    device = _require_cuda()
    torch.manual_seed(17)

    tokens, num_kv_heads, head_dim, page_size, num_pages = 8, 2, 128, 16, 3
    key = (torch.randn((tokens, num_kv_heads, head_dim), device=device, dtype=torch.bfloat16) * 2.5).contiguous()
    value = (torch.randn((tokens, num_kv_heads, head_dim), device=device, dtype=torch.bfloat16) * 2.5).contiguous()
    slots = torch.tensor([0, 5, -1, 17, 31, -1, 2, 20], device=device, dtype=torch.int64)

    k_scale = torch.tensor([1.25], device=device, dtype=torch.float32) if cache_dtype == torch.float8_e4m3fn else None
    v_scale = torch.tensor([0.75], device=device, dtype=torch.float32) if cache_dtype == torch.float8_e4m3fn else None

    if cache_dtype == torch.float8_e4m3fn:
        sentinel_byte = 0x7F  # E4M3 NaN bit pattern
        k_cache = torch.full((num_pages, page_size, num_kv_heads, head_dim), sentinel_byte, device=device, dtype=torch.uint8).view(torch.float8_e4m3fn)
        v_cache = torch.full((num_pages, page_size, num_kv_heads, head_dim), sentinel_byte, device=device, dtype=torch.uint8).view(torch.float8_e4m3fn)
    else:
        k_cache = torch.full((num_pages, page_size, num_kv_heads, head_dim), float("nan"), device=device, dtype=torch.bfloat16)
        v_cache = torch.full((num_pages, page_size, num_kv_heads, head_dim), float("nan"), device=device, dtype=torch.bfloat16)

    with RecordedPreparationSession(
        device=device,
        checkpoint=f"paged-kv-write-{cache_dtype}-{caller_owned_placeholders}-{functional_mode}",
        workload_schema="paged-kv-write-test",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        writer = PreparedPagedKVWriter(
            key,
            value,
            k_cache,
            v_cache,
            slots,
            k_scale=k_scale,
            v_scale=v_scale,
            session=session,
            name="paged_kv_writer_cuda_test",
            caller_owned_placeholders=caller_owned_placeholders,
        )
        invoke = writer.functional() if functional_mode else writer
        session.tune()
        session.freeze()

        # Re-poison destination caches after prepare_call priming before graph capture.
        if cache_dtype == torch.float8_e4m3fn:
            k_cache.view(torch.uint8).fill_(sentinel_byte)
            v_cache.view(torch.uint8).fill_(sentinel_byte)
        else:
            k_cache.fill_(float("nan"))
            v_cache.fill_(float("nan"))

        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            if functional_mode:
                invoke(key, value, slots)
            else:
                invoke()

        # Re-poison and verify captured replay writes only active slots.
        if cache_dtype == torch.float8_e4m3fn:
            k_cache.view(torch.uint8).fill_(sentinel_byte)
            v_cache.view(torch.uint8).fill_(sentinel_byte)
        else:
            k_cache.fill_(float("nan"))
            v_cache.fill_(float("nan"))

        graph.replay()
        torch.cuda.synchronize()

    k_flat = k_cache.reshape(-1, num_kv_heads, head_dim)
    v_flat = v_cache.reshape(-1, num_kv_heads, head_dim)
    active = [int(s) for s in slots.tolist() if s >= 0]

    for row, slot in enumerate(slots.tolist()):
        if slot < 0:
            continue
        if cache_dtype == torch.float8_e4m3fn:
            expected_k = (key[row].float() / k_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            expected_v = (value[row].float() / v_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            torch.testing.assert_close(k_flat[slot].float(), expected_k.float(), rtol=0.0, atol=0.0)
            torch.testing.assert_close(v_flat[slot].float(), expected_v.float(), rtol=0.0, atol=0.0)
        else:
            assert torch.equal(k_flat[slot], key[row])
            assert torch.equal(v_flat[slot], value[row])

    # Sentinel page (page 2, slots 32..47) and all inactive slots remain poisoned.
    inactive_mask = torch.ones((num_pages * page_size,), device=device, dtype=torch.bool)
    inactive_mask[active] = False
    if cache_dtype == torch.float8_e4m3fn:
        assert torch.all(k_flat.view(torch.uint8)[inactive_mask] == sentinel_byte)
        assert torch.all(v_flat.view(torch.uint8)[inactive_mask] == sentinel_byte)
    else:
        assert torch.all(torch.isnan(k_flat[inactive_mask]))
        assert torch.all(torch.isnan(v_flat[inactive_mask]))
