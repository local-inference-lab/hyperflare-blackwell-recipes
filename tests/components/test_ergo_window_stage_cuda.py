# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 Inductor mutation and CUDA graph replay for Ergo KV storage."""

import os

import pytest
import torch

from hyperflare_recipes.components import ergo_window_stage as stage
from tests.components.test_ergo_window_stage import assert_staged, commit_case, stage_case


pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an explicitly assigned CUDA device"
)


@pytest.fixture(scope="module")
def cuda_device():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) < (8, 9):
        pytest.skip("requires FP8-capable CUDA device (compute capability >= 8.9)")
    return torch.device("cuda:0")


def _compiled_call(fn, args, output_count, **kwargs):
    from torch._inductor.utils import run_and_get_code

    with torch.compiler.config.patch(force_disable_caches=True):
        compiled = torch.compile(fn, fullgraph=True, dynamic=False)
        result, codes = run_and_get_code(compiled, *args, **kwargs)
    assert len(codes) == 1
    code = codes[0]
    assert "clone" not in code and "aten.copy_" not in code and ".copy_(" not in code
    # The staging outputs are the only allowed allocations. Commit owns no outputs.
    assert code.count("empty_strided_cuda(") <= output_count
    return result


@pytest.mark.parametrize("flat", [False, True])
def test_compiled_commit_mutates_only_selected_pool_bytes(cuda_device, flat):
    args, geometry, pool, expected = commit_case(cuda_device, flat=flat)
    _compiled_call(stage.commit_local_kv_batched, args, 0, **geometry)
    assert torch.equal(pool, expected)


@pytest.mark.parametrize("paged", [False, True])
def test_compiled_stage_writes_results_without_copy_back(cuda_device, paged):
    args, expected = stage_case(paged, cuda_device)
    fn = stage.stage_paged_tail_kv if paged else stage.stage_local_kv_verify
    assert_staged(_compiled_call(fn, args, 2), expected)


def test_graph_replay_reads_live_metadata_without_allocations(cuda_device):
    with torch.cuda.device(cuda_device), torch.cuda.stream(torch.cuda.Stream(device=cuda_device)):
        commit, geometry, pool, expected_pool = commit_case(cuda_device)
        verify, expected_verify = stage_case(False, cuda_device)
        paged, expected_paged = stage_case(True, cuda_device)

        def forward():
            stage.commit_local_kv_batched(*commit, **geometry)
            return (*stage.stage_local_kv_verify(*verify), *stage.stage_paged_tail_kv(*paged))

        expected = (*expected_verify, *expected_paged)
        inactive = tuple(torch.zeros_like(output) for output in expected)
        untouched = pool.clone()
        slots, verify_lengths, paged_lengths = commit[3], verify[4].lengths, paged[4].lengths
        live = slots.clone(), verify_lengths.clone(), paged_lengths.clone()
        assert_staged(forward(), expected)
        assert torch.equal(pool, expected_pool)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                outputs = forward()
            for active in (True, False, True):
                if active:
                    slots.copy_(live[0])
                    verify_lengths.copy_(live[1])
                    paged_lengths.copy_(live[2])
                else:
                    slots.fill_(-1)
                    verify_lengths.zero_()
                    paged_lengths.zero_()
                pool.copy_(untouched)
                for output in outputs:
                    output.view(torch.uint8).fill_(0xA5)
                before = torch.cuda.memory_stats(cuda_device)["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize(cuda_device)
                assert torch.cuda.memory_stats(cuda_device)["allocation.all.allocated"] == before
                assert torch.equal(pool, expected_pool if active else untouched)
                assert_staged(outputs, expected if active else inactive)
        finally:
            graph.reset()
