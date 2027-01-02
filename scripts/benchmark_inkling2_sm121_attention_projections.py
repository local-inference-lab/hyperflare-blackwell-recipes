# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark Inkling 2 MXFP8 attention prefill projections via CUDA graph replay.

Measures synthetic BF16 activations multiplied against MXFP8-quantized weights
across the eight Inkling 2 Small (TP4) and Inkling 2 Mini (TP1) attention
projection shapes. Each shape is prepared through ``prepare_projection`` and
timed as the median CUDA-event duration across repeated ``CUDAGraph.replay()``
calls, comparing ``activation_mode="a16"`` against the mode selected by
``attention_projection_activation_mode`` (``"quantized"`` where routing selects
native MXFP8 W8A8, and ``"a16"`` on narrow ``kv_lags`` projections or
non-SM121 devices). This microbenchmark measures isolated projection replay
latency and does not measure exported-core end-to-end serving throughput.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@dataclass(frozen=True)
class ProjectionShape:
    label: str
    in_features: int
    out_features: int


INKLING2_ATTENTION_SHAPES: tuple[ProjectionShape, ...] = (
    # Inkling 2 Small TP4 (hidden=4608, heads/rank=12, kv_heads/rank=2, head_dim=128)
    ProjectionShape("small_local_qkv", 4608, 3792),
    ProjectionShape("small_global_proj0", 4608, 3280),
    ProjectionShape("small_output_proj", 1536, 4608),
    ProjectionShape("small_global_kv_lags", 4608, 264),
    # Inkling 2 Mini TP1 (hidden=2304, heads=24, kv_heads=8, head_dim=128)
    ProjectionShape("mini_local_qkv", 2304, 8600),
    ProjectionShape("mini_global_proj0", 2304, 6552),
    ProjectionShape("mini_output_proj", 3072, 2304),
    ProjectionShape("mini_global_kv_lags", 2304, 1056),
)


def _benchmark_projection_replay_ms(
    source,
    weight_mx,
    *,
    label: str,
    activation_mode: str,
    autotune_effort: str,
    warmup: int,
    replays: int,
) -> tuple[str, float]:
    import torch
    from hyperflare_recipes.components.linear import prepare_projection
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = source.device
    tokens = source.shape[0]
    out_features = weight_mx.out_features
    output = torch.empty((tokens, out_features), dtype=torch.bfloat16, device=device)

    with RecordedPreparationSession(
        device=device,
        checkpoint=f"inkling2-attn-bench-{label}-{activation_mode}",
        workload_schema="inkling2-attn-proj-bench",
        numerical_policy="default",
        autotune_effort=autotune_effort,
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        proj = prepare_projection(
            source,
            weight_mx,
            output,
            session=session,
            name=f"attn.{label}.{activation_mode}",
            workspace=arena,
            activation_mode=activation_mode,
        )
        fn = proj.functional(session=session)
        session.tune()
        selected_mode = proj.plan.selection.config.mode

        # Warm the prepared projection eagerly so cuBLAS handles and allocator
        # state are initialized before CUDA graph capture.
        _ = fn(source)
        torch.cuda.synchronize(device)

        g_out = torch.empty_like(output)
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            g_out.copy_(fn(source))
        session.freeze()

        for _ in range(warmup):
            graph.replay()
        torch.cuda.synchronize(device)

        samples_ms: list[float] = []
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for _ in range(replays):
            start.record()
            graph.replay()
            end.record()
            torch.cuda.synchronize(device)
            samples_ms.append(start.elapsed_time(end))

    return selected_mode, statistics.median(samples_ms)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    parser.add_argument("--tokens", type=int, default=4096, help="Prepared prefill graph token capacity (M)")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup CUDA graph replays per mode")
    parser.add_argument("--replays", type=int, default=50, help="Timed CUDA graph replays per mode")
    parser.add_argument("--seed", type=int, default=17, help="Base CPU RNG seed for synthetic inputs")
    parser.add_argument(
        "--autotune-effort",
        choices=("off", "low", "medium", "high"),
        default="off",
        help="RecordedPreparationSession autotune effort",
    )
    parser.add_argument(
        "--also-time-unrouted-quantized",
        action="store_true",
        help="Also time forced activation_mode='quantized' on shapes where routing keeps 'a16'",
    )
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("--gpu must be non-negative")
    if min(args.tokens, args.warmup, args.replays) < 1:
        parser.error("--tokens, --warmup, and --replays must be positive")

    import torch
    from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8
    from hyperflare_recipes.recipes.inkling2.attention import attention_projection_activation_mode

    if not torch.cuda.is_available():
        parser.error("CUDA device is required")
    device = torch.device("cuda", args.gpu)
    torch.cuda.set_device(device)
    capability = tuple(torch.cuda.get_device_capability(device))

    print(
        f"device={torch.cuda.get_device_name(device)} sm={capability[0]}{capability[1]} "
        f"torch={torch.__version__} tokens={args.tokens} warmup={args.warmup} "
        f"replays={args.replays} autotune_effort={args.autotune_effort}"
    )

    if args.also_time_unrouted_quantized:
        print("| Shape | (M, K, N) | Routed mode | a16 median (ms) | Routed median (ms) | Speedup | Forced quantized (ms) |")
        print("| --- | --- | --- | ---: | ---: | ---: | ---: |")
    else:
        print("| Shape | (M, K, N) | Routed mode | a16 median (ms) | Routed median (ms) | Speedup |")
        print("| --- | --- | --- | ---: | ---: | ---: |")

    with torch.no_grad():
        for shape in INKLING2_ATTENTION_SHAPES:
            gen = torch.Generator(device="cpu").manual_seed(args.seed + shape.out_features)
            source = (torch.randn(args.tokens, shape.in_features, generator=gen) * 0.125).bfloat16().to(device)
            weight_bf16 = (
                torch.randn(shape.out_features, shape.in_features, generator=gen)
                * (shape.in_features ** -0.5)
            ).bfloat16().to(device)
            weight_mx = quantize_bf16_linear_as_mxfp8(weight_bf16)

            routed_mode = attention_projection_activation_mode(
                weight=weight_mx,
                mode="prefill",
                tokens=args.tokens,
                out_features=shape.out_features,
                device=device,
            )

            a16_selected, a16_ms = _benchmark_projection_replay_ms(
                source,
                weight_mx,
                label=shape.label,
                activation_mode="a16",
                autotune_effort=args.autotune_effort,
                warmup=args.warmup,
                replays=args.replays,
            )
            if a16_selected != "a16":
                raise RuntimeError(f"{shape.label}: expected 'a16' plan mode, got {a16_selected!r}")

            if routed_mode == "a16":
                routed_ms = a16_ms
                forced_q_str = "-"
                if args.also_time_unrouted_quantized:
                    q_selected, q_ms = _benchmark_projection_replay_ms(
                        source,
                        weight_mx,
                        label=shape.label,
                        activation_mode="quantized",
                        autotune_effort=args.autotune_effort,
                        warmup=args.warmup,
                        replays=args.replays,
                    )
                    if q_selected != "quantized":
                        raise RuntimeError(f"{shape.label}: expected 'quantized' plan mode, got {q_selected!r}")
                    forced_q_str = f"{q_ms:.3f}"
            else:
                routed_selected, routed_ms = _benchmark_projection_replay_ms(
                    source,
                    weight_mx,
                    label=shape.label,
                    activation_mode=routed_mode,
                    autotune_effort=args.autotune_effort,
                    warmup=args.warmup,
                    replays=args.replays,
                )
                if routed_selected != routed_mode:
                    raise RuntimeError(
                        f"{shape.label}: expected {routed_mode!r} plan mode, got {routed_selected!r}"
                    )
                forced_q_str = f"{routed_ms:.3f}"

            speedup = a16_ms / routed_ms
            dims = f"({args.tokens}, {shape.in_features}, {shape.out_features})"
            if args.also_time_unrouted_quantized:
                print(
                    f"| `{shape.label}` | `{dims}` | `{routed_mode}` | "
                    f"{a16_ms:.3f} | {routed_ms:.3f} | {speedup:.2f}x | {forced_q_str} |"
                )
            else:
                print(
                    f"| `{shape.label}` | `{dims}` | `{routed_mode}` | "
                    f"{a16_ms:.3f} | {routed_ms:.3f} | {speedup:.2f}x |"
                )


if __name__ == "__main__":
    main()
