# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Time the expert-chain plans of one layer visit on one assigned device.

Every arm is a captured graph of the SiTU expert component replayed over
disjoint expert sets of the same synthetic weight pool, alternating within one
session with the production service idle. The arms isolate the mechanisms of the
expert chain: the projection grid, the one-launch preparation and reduction, and
the fused epilogue quantizer.

The arms are component measurements of the plan. They do not prepare a model
catalog or export a core, and they do not measure a served token; the plan uses
synthetic weights and one prepared token count.
"""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

EXPERTS, HIDDEN, INTERMEDIATE, TOP_K = 128, 2304, 1152, 8


def weights(device, experts, hidden, intermediate):
    from hyperflare_recipes.recipes.inkling2.mini_experts import MiniExperts

    generator = torch.Generator(device=device).manual_seed(11)
    def random(shape, dtype):
        return torch.randint(0, 256, shape, dtype=torch.uint8, device=device,
                             generator=generator).to(dtype)
    two = (experts, 2)
    return MiniExperts(
        w13=random((experts, 2 * intermediate, hidden // 2), torch.uint8),
        s13=torch.ones((experts, 2 * intermediate, hidden // 16), device=device).to(torch.float8_e4m3fn),
        g13=torch.ones(two, device=device),
        w2=random((experts, hidden, intermediate // 2), torch.uint8),
        s2=torch.ones((experts, hidden, intermediate // 16), device=device).to(torch.float8_e4m3fn),
        g2=torch.ones(two, device=device),
        nvfp4=True)


def timed(call, replays):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = call()
    torch.cuda.synchronize()
    for _ in range(20):
        graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / replays, out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--replays", type=int, default=200)
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    container = weights(device, EXPERTS, HIDDEN, INTERMEDIATE)
    generator = torch.Generator(device=device).manual_seed(5)
    sets = 16
    ids = torch.stack([torch.randperm(EXPERTS, generator=generator, device=device)[:TOP_K]
                       for _ in range(sets)]).int()
    routes = torch.rand((sets, TOP_K), device=device, generator=generator) * 0.5
    source = torch.randn((1, HIDDEN), dtype=torch.bfloat16, device=device, generator=generator)

    unfused = dict(fuse_glue=False, fuse_activate=False)
    shipped = PreparedSiTUExperts(container, tokens=1, top_k=TOP_K, **unfused)
    per_expert = PreparedSiTUExperts(container, tokens=1, top_k=TOP_K, **unfused)
    per_expert.tasks = per_expert.rows // per_expert.bm + 1 + EXPERTS
    per_expert.programs.clear()
    per_expert._declare()
    glue = PreparedSiTUExperts(container, tokens=1, top_k=TOP_K, fuse_glue=True, fuse_activate=False)
    fused = PreparedSiTUExperts(container, tokens=1, top_k=TOP_K)

    reference = shipped(source, ids[0:1], routes[0:1])
    for name, plan in (("per-expert grid", per_expert), ("preparation", glue), ("fused plan", fused)):
        if not torch.equal(plan(source, ids[0:1], routes[0:1]), reference):
            raise SystemExit(f"{name} does not reproduce the shipped expert output")
    torch.cuda.synchronize()

    def visit(index):
        return source, ids[index:index + 1], routes[index:index + 1]

    arms = (
        ("per-expert grid", lambda k: timed(lambda: per_expert(source, *visit(k)[1:]), args.replays)),
        ("task-table grid", lambda k: timed(lambda: shipped(source, *visit(k)[1:]), args.replays)),
        ("one-launch preparation", lambda k: timed(lambda: glue(source, *visit(k)[1:]), args.replays)),
        ("fused quantizer", lambda k: timed(lambda: fused(source, *visit(k)[1:]), args.replays)),
    )
    totals = {name: 0.0 for name, _ in arms}
    for round_index in range(args.rounds):
        for name, measure in arms:
            totals[name] += measure(round_index)[0]
        print(f"round {round_index + 1}: " + ", ".join(
            f"{name} {totals[name] / (round_index + 1):.2f} us" for name, _ in arms))
    print()
    for name, _ in arms:
        print(f"{name}: {totals[name] / args.rounds:.2f} us per layer visit")


if __name__ == "__main__":
    main()
