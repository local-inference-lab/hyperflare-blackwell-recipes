# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Matched-baseline SM120 CUDA-graph benchmark for fused non-lagged mHC AllReduce.

Compares standalone single-channel PCIe ``PreparedAllReduce`` + ``PreparedMHC``
against ``PreparedFusedNonLaggedMhcAllReduce`` across token counts and addend
modes under identical CUDA-graph replay conditions (multi-step captured graphs
that exercise both Lamport double-buffer slots per replay).

Example:
    CUDA_VISIBLE_DEVICES=0,1 .venv/bin/python scripts/benchmark_glm53_nonlagged_mhc_allreduce.py \\
        --world-size 2 --tokens 1,2,4,8,16,32,64,128
    CUDA_VISIBLE_DEVICES=0,1,2,3 .venv/bin/python scripts/benchmark_glm53_nonlagged_mhc_allreduce.py \\
        --world-size 4 --tokens 1,2,4,8,16,32,64,128
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(
    rank: int,
    world_size: int,
    rendezvous: str,
    tokens_list: list[int],
    hidden: int,
    warmup: int,
    iters: int,
    steps_per_graph: int,
    out_path: str,
) -> None:
    from b12x.norm import mhc as b12x_mhc
    from hyperflare_recipes.components.collectives import (
        PreparedAllReduce,
        create_all_reduce_runtime,
    )
    from hyperflare_recipes.components.mhc import MHCScratch, MHCWeights, PreparedMHC
    from hyperflare_recipes.components.mhc_overlap import (
        PreparedFusedNonLaggedMhcAllReduce,
        fused_nonlagged_mhc_allreduce_fits,
    )
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(minutes=5),
    )
    group = dist.group.WORLD
    coordinator = CollectivePreparation(group)
    max_tokens = max(tokens_list)
    runtime = create_all_reduce_runtime(
        group, device, max_tokens=max_tokens, hidden_size=hidden
    )
    results = []
    try:
        for tokens in tokens_list:
            for has_addend in (False, True):
                in_policy_range = fused_nonlagged_mhc_allreduce_fits(
                    runtime,
                    tokens,
                    hidden,
                    torch.bfloat16,
                    device=device,
                    sinkhorn_iters=20,
                )
                gen_shared = torch.Generator(device="cpu").manual_seed(1770 + tokens)
                weights = MHCWeights(
                    fn=(
                        torch.randn(
                            (24, 4 * hidden), generator=gen_shared, dtype=torch.float32
                        )
                        * 0.02
                    ).to(device),
                    scale=torch.tensor(
                        [0.1, 0.1, 0.1], dtype=torch.float32, device=device
                    ),
                    base=(
                        torch.randn((24,), generator=gen_shared, dtype=torch.float32)
                        * 0.05
                    ).to(device),
                    norm=(
                        torch.randn(
                            (hidden,), generator=gen_shared, dtype=torch.bfloat16
                        )
                        * 0.1
                        + 1.0
                    )
                    .to(device)
                    .contiguous(),
                )
                residual = (
                    torch.randn(
                        (tokens, 4, hidden), generator=gen_shared, dtype=torch.bfloat16
                    )
                    * 0.25
                ).to(device)
                prev_post = torch.softmax(
                    torch.randn((tokens, 4), generator=gen_shared, dtype=torch.float32),
                    dim=-1,
                ).to(device)
                prev_comb = torch.softmax(
                    torch.randn(
                        (tokens, 4, 4), generator=gen_shared, dtype=torch.float32
                    ),
                    dim=-1,
                ).to(device)
                gen_rank = torch.Generator(device="cpu").manual_seed(
                    2000 + tokens * 10 + rank
                )
                x_part = (
                    torch.randn(
                        (tokens, hidden), generator=gen_rank, dtype=torch.bfloat16
                    )
                    * 0.2
                ).to(device)
                addend = (
                    (
                        torch.randn(
                            (tokens, hidden), generator=gen_rank, dtype=torch.bfloat16
                        )
                        * 0.15
                    ).to(device)
                    if has_addend
                    else None
                )

                mhc_scratch = MHCScratch.allocate(tokens, hidden, device)
                ar_out = torch.empty_like(x_part)
                arena = ScratchArena(device)

                # Measure both in-range and out-of-range shapes when b12x supports them.
                supports_fn = getattr(
                    b12x_mhc, "supports_nonlagged_allreduce_mhc", None
                )
                kernel_supported = bool(
                    supports_fn is not None
                    and supports_fn(device, tokens, hidden, torch.bfloat16, world_size)
                )
                if not kernel_supported:
                    if rank == 0:
                        results.append(
                            {
                                "world_size": world_size,
                                "tokens": tokens,
                                "has_addend": has_addend,
                                "in_policy_range": in_policy_range,
                                "supported": False,
                            }
                        )
                    continue

                with RecordedPreparationSession(
                    device=device,
                    checkpoint="glm53-nonlagged-mhc-bench",
                    workload_schema="glm53-nonlagged-mhc-bench-v1",
                    numerical_policy="default",
                    coordinator=coordinator,
                ) as session:
                    session.register_scratch(arena)
                    fused = PreparedFusedNonLaggedMhcAllReduce(
                        (x_part, residual, prev_post, prev_comb),
                        weights,
                        runtime=runtime,
                        session=session,
                        rms_eps=1e-6,
                        hc_eps=1e-6,
                        sinkhorn_iters=20,
                        norm_eps=1e-5,
                        has_addend=has_addend,
                        release_dependents=True,
                        _ignore_token_bounds=not in_policy_range,
                    )
                    fused.functional(session=session)
                    unfused_ar = PreparedAllReduce(
                        x_part,
                        ar_out,
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name="bench.ar",
                        has_addend=has_addend,
                    )
                    unfused_mhc = PreparedMHC(
                        (ar_out, residual, prev_post, prev_comb),
                        weights,
                        mhc_scratch,
                        session=session,
                        name="bench.mhc",
                        workspace=arena,
                        rms_eps=1e-6,
                        hc_eps=1e-6,
                        sinkhorn_iters=20,
                        norm_eps=1e-5,
                    )
                    unfused_ar.functional(session=session)
                    unfused_mhc.functional()
                    session.tune()
                    arena.release_preparation()

                    out_f = (
                        torch.empty_like(residual),
                        torch.empty_like(prev_post),
                        torch.empty_like(prev_comb),
                        torch.empty_like(x_part),
                    )
                    out_u = (
                        torch.empty_like(residual),
                        torch.empty_like(prev_post),
                        torch.empty_like(prev_comb),
                        torch.empty_like(x_part),
                    )

                    def step_fused():
                        r, p, c, y = fused(
                            x_part, residual, prev_post, prev_comb, input_addend=addend
                        )
                        out_f[0].copy_(r)
                        out_f[1].copy_(p)
                        out_f[2].copy_(c)
                        out_f[3].copy_(y)

                    def step_unfused():
                        reduced = (
                            unfused_ar(x_part, addend=addend)
                            if has_addend
                            else unfused_ar(x_part)
                        )
                        r, p, c, y = unfused_mhc(
                            reduced, residual, prev_post, prev_comb
                        )
                        out_u[0].copy_(r)
                        out_u[1].copy_(p)
                        out_u[2].copy_(c)
                        out_u[3].copy_(y)

                    def multi_fused():
                        r_cur, p_cur, c_cur, x_cur = (
                            residual,
                            prev_post,
                            prev_comb,
                            x_part,
                        )
                        for _ in range(steps_per_graph):
                            r_cur, p_cur, c_cur, x_cur = fused(
                                x_cur, r_cur, p_cur, c_cur, input_addend=addend
                            )
                        out_f[0].copy_(r_cur)
                        out_f[1].copy_(p_cur)
                        out_f[2].copy_(c_cur)
                        out_f[3].copy_(x_cur)

                    def multi_unfused():
                        r_cur, p_cur, c_cur, x_cur = (
                            residual,
                            prev_post,
                            prev_comb,
                            x_part,
                        )
                        for _ in range(steps_per_graph):
                            reduced = (
                                unfused_ar(x_cur, addend=addend)
                                if has_addend
                                else unfused_ar(x_cur)
                            )
                            r_cur, p_cur, c_cur, x_cur = unfused_mhc(
                                reduced, r_cur, p_cur, c_cur
                            )
                        out_u[0].copy_(r_cur)
                        out_u[1].copy_(p_cur)
                        out_u[2].copy_(c_cur)
                        out_u[3].copy_(x_cur)

                    # Eager parity check before capture.
                    step_unfused()
                    step_fused()
                    torch.cuda.synchronize(device)
                    max_diff_res = float(
                        (out_f[0].float() - out_u[0].float()).abs().max().item()
                    )
                    max_diff_post = float((out_f[1] - out_u[1]).abs().max().item())
                    max_diff_comb = float((out_f[2] - out_u[2]).abs().max().item())
                    max_diff_y = float(
                        (out_f[3].float() - out_u[3].float()).abs().max().item()
                    )

                    compiled_fused = compile_forward(multi_fused)
                    compiled_unfused = compile_forward(multi_unfused)
                    compiled_fused()
                    compiled_unfused()
                    torch.cuda.synchronize(device)

                    g_fused = torch.cuda.CUDAGraph()
                    g_unfused = torch.cuda.CUDAGraph()
                    stream = torch.cuda.Stream(device=device)
                    stream.wait_stream(torch.cuda.current_stream(device))
                    with (
                        runtime.capture(stream=stream),
                        session.capture(),
                        torch.cuda.graph(g_fused, stream=stream),
                    ):
                        compiled_fused()
                    with (
                        runtime.capture(stream=stream),
                        session.capture(),
                        torch.cuda.graph(g_unfused, stream=stream),
                    ):
                        compiled_unfused()
                    torch.cuda.synchronize(device)
                    session.freeze()

                    def time_graph(graph: torch.cuda.CUDAGraph) -> float:
                        dist.barrier(group=group)
                        for _ in range(warmup):
                            graph.replay()
                        torch.cuda.synchronize(device)
                        dist.barrier(group=group)
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record()
                        for _ in range(iters):
                            graph.replay()
                        end.record()
                        torch.cuda.synchronize(device)
                        return (
                            float(start.elapsed_time(end))
                            * 1000.0
                            / (iters * steps_per_graph)
                        )

                    unfused_us = time_graph(g_unfused)
                    fused_us = time_graph(g_fused)
                    graph_max_diff_res = float(
                        (out_f[0].float() - out_u[0].float()).abs().max().item()
                    )
                    graph_max_diff_y = float(
                        (out_f[3].float() - out_u[3].float()).abs().max().item()
                    )
                    gathered_res = [None] * world_size
                    gathered_y = [None] * world_size
                    dist.all_gather_object(gathered_res, out_f[0].cpu(), group=group)
                    dist.all_gather_object(gathered_y, out_f[3].cpu(), group=group)
                    for other_res, other_y in zip(
                        gathered_res, gathered_y, strict=True
                    ):
                        torch.testing.assert_close(
                            other_res, out_f[0].cpu(), rtol=0, atol=0
                        )
                        torch.testing.assert_close(
                            other_y, out_f[3].cpu(), rtol=0, atol=0
                        )
                    g_fused.reset()
                    g_unfused.reset()

                    gathered_u = [None] * world_size
                    gathered_f = [None] * world_size
                    dist.all_gather_object(gathered_u, unfused_us, group=group)
                    dist.all_gather_object(gathered_f, fused_us, group=group)
                    if rank == 0:
                        mean_u = sum(gathered_u) / world_size
                        mean_f = sum(gathered_f) / world_size
                        results.append(
                            {
                                "world_size": world_size,
                                "tokens": tokens,
                                "has_addend": has_addend,
                                "in_policy_range": in_policy_range,
                                "supported": True,
                                "unfused_us": round(mean_u, 3),
                                "fused_us": round(mean_f, 3),
                                "speedup": round(mean_u / mean_f, 4),
                                "delta_us": round(mean_u - mean_f, 3),
                                "max_diff_res": max_diff_res,
                                "max_diff_post": max_diff_post,
                                "max_diff_comb": max_diff_comb,
                                "max_diff_y": max_diff_y,
                                "graph_max_diff_res": graph_max_diff_res,
                                "graph_max_diff_y": graph_max_diff_y,
                            }
                        )
        if rank == 0:
            Path(out_path).write_text(json.dumps(results, indent=2))
    finally:
        runtime.close()
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-size", type=int, default=2, choices=(2, 4))
    parser.add_argument("--tokens", type=str, default="1,2,4,8,16,32,64,128")
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=400)
    parser.add_argument("--steps-per-graph", type=int, default=8)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    tokens_list = [int(part.strip()) for part in args.tokens.split(",") if part.strip()]
    if torch.cuda.device_count() < args.world_size:
        raise SystemExit(
            f"requires at least {args.world_size} CUDA devices, found {torch.cuda.device_count()}"
        )
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise SystemExit(
            "set CUDA_VISIBLE_DEVICES explicitly before running this benchmark"
        )

    with tempfile.TemporaryDirectory() as tmp:
        rdv = (Path(tmp) / "rdv").as_uri()
        out_file = args.json_out or str(Path(tmp) / "results.json")
        mp.spawn(
            _worker,
            args=(
                args.world_size,
                rdv,
                tokens_list,
                args.hidden,
                args.warmup,
                args.iters,
                args.steps_per_graph,
                out_file,
            ),
            nprocs=args.world_size,
            join=True,
        )
        rows = json.loads(Path(out_file).read_text())

    print(
        f"SM120 TP{args.world_size} hidden={args.hidden} steps_per_graph={args.steps_per_graph} "
        f"iters={args.iters}"
    )
    print(
        f"{'tokens':>6} {'addend':>6} {'policy':>6} {'unfused_us':>11} {'fused_us':>10} "
        f"{'speedup':>8} {'delta_us':>9} {'max_diff_y':>11} {'graph_diff_y':>13}"
    )
    for row in rows:
        if not row.get("supported"):
            print(
                f"{row['tokens']:>6} {str(row['has_addend']):>6} {str(row['in_policy_range']):>6}  UNSUPPORTED"
            )
            continue
        print(
            f"{row['tokens']:>6} {str(row['has_addend']):>6} {str(row['in_policy_range']):>6} "
            f"{row['unfused_us']:>11.3f} {row['fused_us']:>10.3f} "
            f"{row['speedup']:>7.3f}x {row['delta_us']:>+9.3f} "
            f"{row['max_diff_y']:>11.3e} {row['graph_max_diff_y']:>13.3e}"
        )


if __name__ == "__main__":
    main()
