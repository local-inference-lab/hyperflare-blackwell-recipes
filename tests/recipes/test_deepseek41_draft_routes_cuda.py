# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Graph replay with new sequence boundaries, experts and proposal probabilities."""

import os

import numpy as np
import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA draft tests", allow_module_level=True)

from hyperflare_recipes.components.causal_prefix import PreparedCausalPrefixAllocation
from hyperflare_recipes.components.packed_speculation import cap_proposal_lengths
from hyperflare_recipes.components.tiered_moe.ops import restrict_draft_routes
from tests.components import test_tiered_moe_offload_cuda as harness
from tests.recipes.test_deepseek41_draft_routes import draft_case, reference

kernel_cache_dir = harness.kernel_cache_dir
kernel_mod = harness.kernel_mod


def test_replay_routes(kernel_cache_dir, kernel_mod):
    depth = 2
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        logits = torch.empty(16, 128, device="cuda")
        bias = torch.empty(128, device="cuda")
        offsets = torch.empty(5, dtype=torch.int32, device="cuda")
        ids = torch.empty(16, 3, dtype=torch.int32, device="cuda")
        selected = torch.empty(16, 3, device="cuda")
        weights = torch.empty_like(selected)

        def reset(lengths, sparse):
            inputs = draft_case(lengths, depth, sparse)
            expected = reference(*inputs, depth)
            for dst, src in zip((offsets, logits, ids, bias), inputs, strict=True):
                dst.copy_(torch.from_numpy(src))
            selected.copy_(torch.from_numpy(expected[1]))
            weights.copy_(torch.from_numpy(expected[2]))
            for start, end in zip(inputs[0][:-1], inputs[0][1:], strict=True):
                selected[start + depth:end].fill_(float("nan"))
                weights[start + depth:end].fill_(float("nan"))
            ids[-3:].fill_(127)
            weights[-3:].fill_(float("nan"))
            return expected

        def route():
            restrict_draft_routes(logits, bias, offsets, selected, ids, weights,
                                  depth, 1.5, True, str(kernel_cache_dir))

        reset([4, 0, 2, 7], False)
        route()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            route()
        for lengths, sparse in (([4, 0, 2, 7], False), ([0, 4, 8, 1], True), ([1, 3, 4, 5], False)):
            expected = reset(lengths, sparse)
            graph.replay()
            for dst, src in zip((ids, selected, weights), expected, strict=True):
                np.testing.assert_allclose(dst.cpu().numpy(), src, rtol=0, atol=5e-7 if dst is weights else 0)


def test_replay_prefix_lengths():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        confidence = torch.full((3, 4), 0.75, device="cuda")
        slots = torch.arange(3, device="cuda")
        active = slots < 2
        valid = active[:, None].expand(-1, 4)
        limits = torch.tensor([5, 3, 0], dtype=torch.int32, device="cuda")
        lengths = torch.empty_like(limits)
        drafts = torch.zeros_like(valid, dtype=torch.int64)
        q = torch.tensor([0.75, 0.25], device="cuda").expand(3, 4, 2).contiguous()
        allocate = PreparedCausalPrefixAllocation(
            confidence, slots, active, active, limits, lengths, torch.empty_like(active),
            token_capacity=15, request_capacity=3,
        ).functional()

        def run():
            cap = cap_proposal_lengths(q, drafts, valid, limits, 0.75)
            allocate(confidence, slots, active, active, cap, lengths)

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
        for token, expected in ((0, [3, 3, 0]), (1, [2, 2, 0])):
            drafts[:, 0].fill_(token)
            graph.replay()
            assert lengths.tolist() == expected
            assert limits.tolist() == [5, 3, 0]
        limits[0] = 6
        graph.replay()
        assert lengths.tolist() == [0, 0, 0]
