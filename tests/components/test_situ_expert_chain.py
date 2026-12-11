# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""The SiTU expert projection grid is the task-table bound.

The preparation compacts the task table, so the number of entries a routing can
produce is bounded by the routed rows and by the per-expert row tiles, not by the
expert count. The projection grid uses that bound; these tests pin it and show it
covers the routings that fill it.
"""

import math
import os

import pytest
import torch

needs_cuda = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                                reason="requires an explicitly assigned CUDA device")


@pytest.mark.parametrize("tokens,top_k,experts,expected", [
    (1, 8, 128, 8),      # the served decode geometry: one task per routed row
    (1, 8, 8, 8),
    (4, 8, 8, 10),       # 32 routed rows: one expert slot plus two row tiles
    (32, 8, 128, 144),   # 256 routed rows: one expert slot plus sixteen row tiles
])
def test_the_expert_grid_is_the_task_table_bound(tokens, top_k, experts, expected):
    from hyperflare_recipes.components.situ_experts import task_grid

    rows, bm = tokens * top_k, 16
    loose = math.ceil(rows / bm) + experts
    tight = min(loose, rows, experts * math.ceil(rows / bm))
    assert task_grid(rows, bm, experts) == tight == expected


@pytest.mark.parametrize("routing", ["distinct", "single", "padding", "random"])
def test_the_task_table_bound_covers_every_routing(routing):
    """No routing produces more task-table entries than the grid dispatches."""
    from hyperflare_recipes.components.situ_experts import task_grid

    experts, tokens, top_k, bm = 8, 2, 8, 16
    rows = tokens * top_k
    if routing == "distinct":
        ids = [[0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0]]
    elif routing == "single":
        ids = [[3] * top_k] * tokens
    elif routing == "padding":
        ids = [[0, 1, -1, -1, -1, -1, -1, -1], [-1] * top_k]
    else:
        generator = torch.Generator().manual_seed(7)
        ids = torch.randint(0, experts, (tokens, top_k), generator=generator).tolist()
    counts = [0] * experts
    for row in ids:
        for expert in row:
            if expert >= 0:
                counts[expert] += 1
    produced = sum(math.ceil(count / bm) for count in counts)
    assert produced <= task_grid(rows, bm, experts)


def _experts(experts=8, hidden=256, intermediate=128):
    from hyperflare_recipes.recipes.inkling2.mini_experts import MiniExperts

    generator = torch.Generator(device="cuda").manual_seed(11)
    def random(shape, dtype):
        return torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda", generator=generator).to(dtype)
    two = (experts, 2)
    return MiniExperts(
        w13=random((experts, 2 * intermediate, hidden // 2), torch.uint8),
        s13=torch.ones((experts, 2 * intermediate, hidden // 16), device="cuda").to(torch.float8_e4m3fn),
        g13=torch.ones(two, device="cuda"),
        w2=random((experts, hidden, intermediate // 2), torch.uint8),
        s2=torch.ones((experts, hidden, intermediate // 16), device="cuda").to(torch.float8_e4m3fn),
        g2=torch.ones(two, device="cuda"),
        nvfp4=True)


@needs_cuda
@torch.no_grad()
def test_the_task_table_grid_produces_the_slot_per_expert_output():
    """A grid of the task-table bound computes the expert rows of one slot per expert."""
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts

    weights = _experts(experts=8)
    tokens, top_k = 2, 8
    generator = torch.Generator(device="cuda").manual_seed(7)
    ids = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, -1]],
                       dtype=torch.int32, device="cuda")
    routes = torch.rand((tokens, top_k), device="cuda", generator=generator) * 0.5
    source = torch.randn((tokens, 256), dtype=torch.bfloat16, device="cuda", generator=generator)
    tight = PreparedSiTUExperts(weights, tokens=tokens, top_k=top_k)
    expected = tight(source, ids, routes)

    loose = PreparedSiTUExperts(weights, tokens=tokens, top_k=top_k)
    loose.tasks = math.ceil(loose.rows / loose.bm) + loose.experts
    loose.programs.clear()
    loose._declare()
    actual = loose(source, ids, routes)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
