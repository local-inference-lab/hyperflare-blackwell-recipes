# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Layer 2 multi-GPU replay and numerical parity qualification for DeepSeek V4.1 DP-EP.

Exercises two qualification scopes for Data-Parallel Attention plus Expert-Parallel
MoE (``--dp-ep``) using the recipe's ``--max-concurrency-per-rank`` parameter contract:

- ``ep-ops``: checkpoint-free multi-GPU CUDA graph replay of ``PreparedEpAllToAll``,
  ``PreparedLayer._run_dp_ep_ffn`` (single-strip and uneven padded-tail multi-strip
  using both pre-allocated ``ep_tail_live`` and dynamic per-rank ``live_local``),
  post-capture ``EpAllToAll.reset_state()`` storage-pointer preservation across
  multiple bank cycles, CUDA allocator counter stability, numerical parity against an
  exact FP32 routed-expert reference, and bitwise zero-fill of inactive rows
  ``[live_local, max_local_tokens)`` on NaN-initialized ``flare::ep_combine`` outputs.
- ``model``: isolated multi-GPU DP-EP and tensor-parallel reference replay of prepared
  DeepSeek V4.1 graphs through the native diagnostic ``GraphExecutor`` (requires
  ``flare_heliopause`` built with its ``qualification`` feature and a local checkpoint
  snapshot). Records post-final-RMSNorm ``last_hidden`` vectors and top-1 sampled
  tokens on standard prompts and an extended chunked-prefill prompt exceeding one
  4,096-token chunk, plus inactive-row state invariance, disposable ``ScratchArena``
  poisoning invariance, per-rank positive GPU intervals, and CUDA allocator stability.

Diagnostic only: ``GraphExecutor`` submits identical per-rank diagnostic steps and
does not measure production HTTP serving throughput.

Run both scopes across four GPUs with one command:
python -m qualify.deepseek41_dp_ep --gpus 0,1,2,3 --dp-ep --max-concurrency-per-rank 64 --max-hidden-rel-l2 <bound> --min-hidden-cosine <bound> --output /tmp/deepseek41-dp-ep.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass, replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType, SimpleNamespace
from typing import Any

ALLOCATOR_STAT_KEYS: tuple[str, ...] = (
    "allocation.all.allocated",
    "allocation.all.freed",
    "segment.all.allocated",
    "segment.all.freed",
)

# Minimum cosine similarity and maximum relative L2 against exact FP32 routed-expert
# plus optional shared-MLP reference math for each (dispatch_codec, combine_codec) pair.
CODEC_PARITY_TOLERANCES: MappingProxyType[tuple[str, str], tuple[float, float]] = MappingProxyType({
    ("bf16", "bf16"): (0.9999, 0.015),
    ("mxfp8", "bf16"): (0.998, 0.06),
    ("bf16", "mxfp8"): (0.998, 0.06),
    ("mxfp8", "mxfp8"): (0.996, 0.09),
})

_SHARED_SCALE = 0.25
_INACTIVE_INPUT_FILL = 64.0
_INACTIVE_ADDEND_FILL = 7.5
DEEPSEEK41_CHAT_TEMPLATE_PATH = Path(__file__).resolve().parent / "assets" / "deepseek41_chat_template.jinja"
_WRAPPER_VALUE_FLAGS = frozenset({
    "--gpus",
    "--output",
    "--mode",
    "--reference-gpus",
    "--reference-artifact",
    "--save-reference",
    "--internal-role",
    "--trace-out",
    "--max-hidden-rel-l2",
    "--min-hidden-cosine",
})
_WRAPPER_BOOL_FLAGS = frozenset({"--record-only"})
_DP_EP_VALUE_FLAGS = frozenset({
    "--ep-dispatch-codec",
    "--ep-combine-codec",
    "--ep-expert-layout",
    "--ep-hetero-recv-tokens",
    "--dp-ep-narrow-max-fleet-concurrency",
})
_DEFAULT_EP_HIDDEN_SIZE = 5120
_DEFAULT_EP_EXPERTS = 384
_DEFAULT_EP_TOPK = 6
_TP_SUPPORTED_WORLD_SIZES = (3, 4, 6)


@dataclass(frozen=True)
class EpOpsSpec:
    """Validated geometry and codec settings for the multi-GPU ``ep-ops`` phase."""

    world_size: int
    strip_cap: int
    total_tokens: int
    hidden_size: int
    total_experts: int
    topk: int
    dispatch_codec: str
    combine_codec: str
    expert_layout: str
    hetero_recv_tokens: int
    stream_overlap: bool
    seed: int

    @property
    def local_experts(self) -> int:
        return self.total_experts // self.world_size


def parse_gpu_list(raw: str) -> tuple[str, ...]:
    """Parse a comma-separated GPU ordinal or UUID string without blanks or duplicates."""
    items = tuple(part.strip() for part in raw.split(","))
    if not raw.strip() or any(not item for item in items):
        raise ValueError("--gpus must be a non-empty comma-separated list of GPU ordinals or UUIDs")
    if len(set(items)) != len(items):
        raise ValueError(f"--gpus entries must be unique, got {raw!r}")
    return items


def gpu_descriptors(gpus: tuple[str, ...] | list[str]) -> list[SimpleNamespace]:
    """Build GPU descriptors accepted by ``ignition.cli.environment.apply`` for ordinals and UUIDs."""
    return [SimpleNamespace(uuid=entry, index=entry) for entry in gpus]


def _apply_cli_environment(argv: list[str]) -> None:
    """Apply GPU visibility and cache paths before importing ``torch``."""
    from ignition.cli.config import Configuration
    from ignition.cli.environment import apply

    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument("--gpus")
    selection.add_argument("--config", type=Path, default=None)
    selected, _ = selection.parse_known_args(argv)
    if selected.gpus:
        gpus = parse_gpu_list(selected.gpus)
        apply(Configuration.load(selected.config), gpu_descriptors(gpus))


def build_parser(*, world_size: int | None = None) -> tuple[argparse.ArgumentParser, Any]:
    """Construct the CLI parser reusing DeepSeek V4.1's production ``RecipeParameters`` flags."""
    from ignition.parameters import ParameterContext

    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE

    context = ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        root=RECIPE.parameters,
        defaults=RECIPE.parameters,
        world_size=world_size,
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", required=True, help="comma-separated GPU ordinals or UUIDs (2, 4, or 8 GPUs)")
    parser.add_argument("--output", type=Path, required=True, help="fresh JSON path for the qualification report")
    parser.add_argument(
        "--mode",
        choices=("all", "ep-ops", "model"),
        default="all",
        help="run checkpoint-free EP graph ops, full-checkpoint DP-EP vs. TP replay, or both",
    )
    parser.add_argument("--config", type=Path, default=None, help="optional Flare TOML configuration file")
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=None,
        help="local DeepSeek V4.1 checkpoint snapshot directory (defaults to the hub cache pinned revision)",
    )
    parser.add_argument("--requests", type=Path, default=None, help="JSON object mapping workload names to requests")
    parser.add_argument(
        "--long-prompt-tokens",
        type=int,
        default=4224,
        help="token length for the extended chunked-prefill workload (default exceeds one 4,096-token chunk)",
    )
    parser.add_argument("--decode-tokens", type=int, default=32, help="output token limit per full-model workload")
    parser.add_argument("--seed", type=int, default=1086000, help="deterministic base seed for synthetic and model runs")
    parser.add_argument("--ep-strip-cap", type=int, default=64, help="per-rank token capacity for ep-ops mode")
    parser.add_argument(
        "--ep-total-tokens",
        type=int,
        default=95,
        help="total per-rank token count for uneven multi-strip ep-ops replay",
    )
    parser.add_argument("--ep-hidden-size", type=int, default=_DEFAULT_EP_HIDDEN_SIZE)
    parser.add_argument("--ep-experts", type=int, default=_DEFAULT_EP_EXPERTS)
    parser.add_argument("--ep-topk", type=int, default=_DEFAULT_EP_TOPK)
    parser.add_argument(
        "--reference-gpus",
        default=None,
        help="GPU list for the sequential TP reference run in model mode (defaults to --gpus)",
    )
    parser.add_argument(
        "--reference-artifact",
        type=Path,
        default=None,
        help="existing .pt trace saved by --save-reference to compare against without re-running TP",
    )
    parser.add_argument(
        "--save-reference",
        type=Path,
        default=None,
        help="optional fresh .pt path to save the TP reference trace from model mode",
    )
    parser.add_argument(
        "--max-hidden-rel-l2",
        type=float,
        default=None,
        help="upper bound on full-model hidden rel-L2 (required with --min-hidden-cosine in model/all mode unless --record-only)",
    )
    parser.add_argument(
        "--min-hidden-cosine",
        type=float,
        default=None,
        help="lower bound on full-model hidden cosine (required with --max-hidden-rel-l2 in model/all mode unless --record-only)",
    )
    parser.add_argument(
        "--record-only",
        action="store_true",
        help="record full-model hidden-state and token parity metrics without asserting hidden bounds (reports passed=null)",
    )
    parser.add_argument("--internal-role", choices=("candidate", "reference"), default=None, help=argparse.SUPPRESS)
    parser.add_argument("--trace-out", type=Path, default=None, help=argparse.SUPPRESS)
    RECIPE.parameters.add_arguments(parser, context, include_multi_host=False)
    return parser, context


def resolve_parameters(
    args: argparse.Namespace,
    configuration: Any,
    *,
    world_size: int,
    require_dp_ep: bool = True,
    gpus: tuple[Any, ...] = (),
) -> Any:
    """Resolve and validate DeepSeek V4.1 CLI parameters through the recipe contract."""
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, explicit_flags_from_args

    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE

    alias = RECIPE.checkpoints[0].alias
    base_context = ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        root=RECIPE.parameters,
        defaults=RECIPE.parameters,
        world_size=world_size,
        gpus=tuple(gpus),
    )
    resolved = RECIPE.parameters.resolve(args, configuration, alias, base_context)
    if require_dp_ep and not resolved.dp_ep:
        raise UsageError("--dp-ep is required for DeepSeek V4.1 DP-EP qualification")
    if not require_dp_ep and resolved.dp_ep:
        raise UsageError("tensor-parallel reference run must not enable --dp-ep")
    explicit = explicit_flags_from_args(args)
    resolved.validate(replace(base_context, root=resolved, explicit_flags=explicit))
    return resolved


def validate_reference_plan(
    world_size: int,
    reference_gpus: tuple[str, ...] | None,
    reference_artifact: Path | None,
) -> tuple[str, ...] | None:
    """Validate that full-model qualification has either a saved reference or a supported TP topology."""
    from ignition.errors import UsageError

    if reference_artifact is not None:
        if reference_gpus is not None:
            raise UsageError("pass either --reference-artifact or --reference-gpus, not both")
        if not reference_artifact.is_file():
            raise UsageError(f"reference artifact does not exist: {reference_artifact}")
        return None
    ref_world = world_size if reference_gpus is None else len(reference_gpus)
    if ref_world not in _TP_SUPPORTED_WORLD_SIZES:
        supported = ", ".join(map(str, _TP_SUPPORTED_WORLD_SIZES))
        raise UsageError(
            f"tensor-parallel reference is unsupported for world size {ref_world} (supported: {supported}); "
            "pass --reference-gpus (for example, 4 GPUs) or --reference-artifact"
        )
    return reference_gpus


def build_preparation_config(
    params: Any,
    *,
    world_size: int,
    kernel_cache: Path | None,
    headroom_bytes: int = 1 << 30,
    snapshot_count: int = 8,
) -> Any:
    """Construct ``PreparationConfig`` matching DeepSeek V4.1's current parameter-backed layout."""
    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE

    if snapshot_count < 1:
        raise ValueError(f"snapshot_count must be positive, got {snapshot_count}")
    method = None if params.speculation is None else params.speculation.method
    if method is not None:
        state_row_bytes = RECIPE.speculative_methods[method].ranks[world_size].state_row_bytes
    else:
        state_row_bytes = RECIPE.ranks[world_size].state_row_bytes
    return PreparationConfig(
        parameters=params,
        devices=tuple(range(world_size)),
        kernel_cache=kernel_cache,
        snapshot_budget_bytes=snapshot_count * state_row_bytes,
        headroom_bytes=headroom_bytes,
    )


def build_model_subprocess_argv(
    raw_argv: list[str],
    *,
    role: str,
    gpus: tuple[str, ...],
    output_path: Path,
    trace_path: Path,
) -> list[str]:
    """Translate user CLI arguments into an isolated candidate or TP-reference invocation."""
    if role not in ("candidate", "reference"):
        raise ValueError(f"unknown internal role {role!r}")
    forwarded: list[str] = []
    index = 0
    while index < len(raw_argv):
        token = raw_argv[index]
        flag, has_eq, eq_value = token.partition("=")
        if flag in _WRAPPER_VALUE_FLAGS:
            index += 1 if has_eq else 2
            continue
        if flag in _WRAPPER_BOOL_FLAGS:
            index += 1
            continue
        if role == "reference":
            if flag == "--dp-ep":
                index += 1
                continue
            if flag in _DP_EP_VALUE_FLAGS:
                index += 1 if has_eq else 2
                continue
            if flag == "--max-concurrency-per-rank":
                if has_eq:
                    forwarded.extend(["--max-concurrency", eq_value])
                    index += 1
                else:
                    if index + 1 >= len(raw_argv):
                        raise ValueError("--max-concurrency-per-rank requires a value")
                    forwarded.extend(["--max-concurrency", raw_argv[index + 1]])
                    index += 2
                continue
        forwarded.append(token)
        index += 1
    return [
        sys.executable,
        "-m",
        "qualify.deepseek41_dp_ep",
        *forwarded,
        "--gpus",
        ",".join(gpus),
        "--mode",
        "model",
        "--internal-role",
        role,
        "--output",
        str(output_path),
        "--trace-out",
        str(trace_path),
    ]


def validate_strip_geometry(strip_cap: int, total_tokens: int) -> tuple[int, int, int]:
    """Validate that ``total_tokens`` splits across at least two strips with a strictly padded tail."""
    from hyperflare_recipes.recipes.deepseek41.decoder import _choose_ep_strip_tokens
    from hyperflare_recipes.recipes.deepseek41.recipe import EP_MAX_LOCAL_TOKENS

    if type(strip_cap) is not int or not 1 <= strip_cap <= EP_MAX_LOCAL_TOKENS:
        raise ValueError(f"--ep-strip-cap must be an integer in 1..{EP_MAX_LOCAL_TOKENS}, got {strip_cap}")
    if type(total_tokens) is not int or total_tokens <= strip_cap:
        raise ValueError(f"--ep-total-tokens ({total_tokens}) must exceed --ep-strip-cap ({strip_cap})")
    strip_tokens = _choose_ep_strip_tokens(total_tokens, strip_cap)
    num_strips = (total_tokens + strip_tokens - 1) // strip_tokens
    tail_tokens = total_tokens - (num_strips - 1) * strip_tokens
    if num_strips < 2 or not 0 < tail_tokens < strip_tokens:
        raise ValueError(
            f"--ep-total-tokens ({total_tokens}) divides evenly into {num_strips} strips of {strip_tokens} "
            f"(cap {strip_cap}); choose a count that produces a strictly uneven padded tail strip"
        )
    return strip_tokens, num_strips, tail_tokens


def validate_ep_ops_spec(args: argparse.Namespace, params: Any, *, world_size: int) -> EpOpsSpec:
    """Validate geometry arguments for ``ep-ops`` mode."""
    validate_strip_geometry(args.ep_strip_cap, args.ep_total_tokens)
    if type(args.ep_hidden_size) is not int or args.ep_hidden_size <= 0 or args.ep_hidden_size % 32 != 0:
        raise ValueError(f"--ep-hidden-size must be a positive multiple of 32, got {args.ep_hidden_size}")
    if type(args.ep_experts) is not int or args.ep_experts <= 0 or args.ep_experts % world_size != 0:
        raise ValueError(f"--ep-experts ({args.ep_experts}) must be a positive multiple of world_size ({world_size})")
    if type(args.ep_topk) is not int or not 1 <= args.ep_topk <= args.ep_experts:
        raise ValueError(f"--ep-topk must be in 1..{args.ep_experts}, got {args.ep_topk}")
    return EpOpsSpec(
        world_size=world_size,
        strip_cap=args.ep_strip_cap,
        total_tokens=args.ep_total_tokens,
        hidden_size=args.ep_hidden_size,
        total_experts=args.ep_experts,
        topk=args.ep_topk,
        dispatch_codec=params.ep_dispatch_codec,
        combine_codec=params.ep_combine_codec,
        expert_layout=params.ep_expert_layout,
        hetero_recv_tokens=params.ep_hetero_recv_tokens,
        stream_overlap=bool(params.stream_overlap.enabled),
        seed=int(args.seed),
    )


def heterogeneous_live_schedule(
    world_size: int,
    capacity: int,
    *,
    epochs: int,
    strip_tokens: int | None = None,
) -> list[list[int]]:
    """Build deterministic per-epoch, per-rank live token counts spanning idle, partial, and full rows."""
    if world_size < 1 or capacity < 1 or epochs < 1:
        raise ValueError("world_size, capacity, and epochs must be positive")
    if strip_tokens is not None and 0 < strip_tokens < capacity:
        tail_mid = strip_tokens + max(1, (capacity - strip_tokens) // 2)
        first_mid = max(1, strip_tokens // 2)
        anchors = [0, 1, first_mid, strip_tokens, tail_mid, capacity - 1, capacity]
    else:
        anchors = [0, 1, max(1, capacity // 3), max(1, (2 * capacity) // 3), capacity - 1, capacity]
    unique_anchors = list(dict.fromkeys(min(max(value, 0), capacity) for value in anchors))
    total_slots = epochs * world_size
    flat = [unique_anchors[index % len(unique_anchors)] for index in range(total_slots)]
    return [flat[epoch * world_size : (epoch + 1) * world_size] for epoch in range(epochs)]


def allocator_stable(before: dict[str, int], after: dict[str, int]) -> bool:
    """Return True when all four CUDA caching-allocator lifetime counters are unchanged."""
    return all(before[key] == after[key] for key in ALLOCATOR_STAT_KEYS)


def build_expert_gains(total_experts: int, *, device: Any = "cpu"):
    """Deterministic distinct positive gain per global expert so owner/layout mismatches diverge."""
    import torch

    if total_experts < 1:
        raise ValueError(f"total_experts must be positive, got {total_experts}")
    return 0.5 + (torch.arange(1, total_experts + 1, dtype=torch.float32, device=device) / float(total_experts))


def make_local_expert_fn(
    total_experts: int,
    *,
    rank: int,
    world_size: int,
    expert_layout: str,
    device: Any,
):
    """Build a graph-capturable deterministic local routed-expert operator for ``rank``."""
    import torch

    from hyperflare_recipes.recipes.deepseek41.weights import ep_expert_indices

    global_ids = ep_expert_indices(total_experts, rank, world_size, layout=expert_layout)
    local_experts = len(global_ids)
    gains = build_expert_gains(total_experts, device=device)
    index_tensor = torch.tensor(global_ids, dtype=torch.long, device=device)
    local_gains = gains.index_select(0, index_tensor).contiguous()

    def _run(vals, ids, weights, a_scales=None, live_tokens=None):
        # PreparedLayer._run_dp_ep_ffn forwards live_tokens=ep_valid_tokens when MXFP8 scales
        # are active so production MoE skips padded rows. This deterministic stub evaluates
        # every row (inactive rows have ids == -1 and zero scale) without host synchronization
        # inside CUDA graph capture.
        del live_tokens
        if a_scales is not None:
            # EpAllToAll unpacks row-major block-32 UE8M0 scale bytes alongside float8_e4m3fn values.
            scales = (a_scales.to(torch.int32) << 23).view(torch.float32)
            activations = (vals.float().view(vals.shape[0], -1, 32) * scales.unsqueeze(-1)).view(vals.shape[0], -1)
        else:
            activations = vals.float()
        valid = (ids >= 0) & (ids < local_experts)
        safe_ids = ids.clamp(0, local_experts - 1).long()
        weighted = torch.where(valid, local_gains[safe_ids] * weights.float(), 0.0)
        row_scale = weighted.sum(dim=-1, keepdim=True)
        return (activations * row_scale).to(torch.bfloat16)

    return _run


def make_rank_step_inputs(
    rank: int,
    world_size: int,
    capacity: int,
    hidden_size: int,
    total_experts: int,
    topk: int,
    *,
    live_tokens: int,
    epoch: int,
    seed: int,
    device: Any = "cpu",
    inactive_fill: float = _INACTIVE_INPUT_FILL,
):
    """Generate deterministic per-rank inputs that route each active row across distinct global experts."""
    import torch

    if not 0 <= live_tokens <= capacity:
        raise ValueError(f"live_tokens ({live_tokens}) must lie in 0..{capacity}")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) + epoch * 1009 + rank * 131)
    hidden = torch.full((capacity, hidden_size), inactive_fill, dtype=torch.bfloat16)
    topk_ids = torch.full((capacity, topk), -1, dtype=torch.int32)
    topk_weights = torch.zeros((capacity, topk), dtype=torch.float32)
    if live_tokens > 0:
        # Keep magnitudes away from zero/subnormal UE8M0 boundaries while spanning multiple blocks.
        values = torch.empty((live_tokens, hidden_size), dtype=torch.float32).uniform_(-1.5, 1.5, generator=generator)
        hidden[:live_tokens] = values.to(torch.bfloat16)
        local_stride = max(1, total_experts // world_size)
        base = torch.randint(0, total_experts, (live_tokens, 1), generator=generator, dtype=torch.int64)
        # Step by (local_stride + 1) so each row hits multiple ranks under both interleaved and contiguous layouts.
        offsets = torch.arange(topk, dtype=torch.int64).unsqueeze(0) * (local_stride + 1)
        candidates = (base + offsets) % total_experts
        if topk <= total_experts:
            for row in range(live_tokens):
                seen: set[int] = set()
                for col in range(topk):
                    expert = int(candidates[row, col])
                    while expert in seen:
                        expert = (expert + 1) % total_experts
                    seen.add(expert)
                    candidates[row, col] = expert
        topk_ids[:live_tokens] = candidates.to(torch.int32)
        raw_weights = torch.empty((live_tokens, topk), dtype=torch.float32).uniform_(0.2, 1.0, generator=generator)
        topk_weights[:live_tokens] = raw_weights / raw_weights.sum(dim=-1, keepdim=True)
    return hidden.to(device), topk_ids.to(device), topk_weights.to(device)


def reference_dp_ep_ffn(
    rank_x,
    rank_ids,
    rank_weights,
    *,
    live_tokens: int,
    total_experts: int,
    shared_scale: float = _SHARED_SCALE,
    include_addend: bool = True,
):
    """Exact FP32 single-rank equivalent of the distributed routed-expert plus optional shared-MLP output."""
    import torch

    capacity, hidden_size = rank_x.shape
    out = torch.zeros((capacity, hidden_size), dtype=torch.bfloat16, device=rank_x.device)
    if live_tokens == 0:
        return out
    gains = build_expert_gains(total_experts, device=rank_x.device)
    x_live = rank_x[:live_tokens].float()
    ids_live = rank_ids[:live_tokens]
    weights_live = rank_weights[:live_tokens].float()
    valid = (ids_live >= 0) & (ids_live < total_experts)
    safe_ids = ids_live.clamp(0, total_experts - 1).long()
    row_scale = torch.where(valid, gains[safe_ids] * weights_live, 0.0).sum(dim=-1, keepdim=True)
    combined = x_live * row_scale
    if include_addend:
        combined = combined + (rank_x[:live_tokens] * shared_scale).to(rank_x.dtype).float()
    out[:live_tokens] = combined.to(torch.bfloat16)
    return out


def snapshot_ep_dispatch_buffers(
    ep_op: Any,
    *,
    runtime: Any = None,
) -> dict[str, tuple[int, int, int, tuple[int, ...]]]:
    """Capture address and backing-storage geometry for bound (and runtime-owned) EP dispatch buffers."""
    from hyperflare_recipes.components.collectives import _resolve_ep_dispatch_buffers

    def _entry(tensor: Any) -> tuple[int, int, int, tuple[int, ...]]:
        storage = tensor.untyped_storage()
        return (
            int(tensor.data_ptr()),
            int(storage.data_ptr()),
            int(storage.nbytes()),
            tuple(int(dim) for dim in tensor.shape),
        )

    snapshot: dict[str, tuple[int, int, int, tuple[int, ...]]] = {}
    for name in ("ep_values", "ep_scales", "ep_topk_ids", "ep_topk_weights"):
        tensor = getattr(ep_op, name, None)
        if tensor is not None:
            snapshot[name] = _entry(tensor)
    if runtime is not None:
        vals, scales, ids, weights = _resolve_ep_dispatch_buffers(
            runtime, max_ep_tokens=ep_op.max_ep_tokens, dispatch_codec=ep_op.dispatch_codec
        )
        for name, tensor in (("ep_values", vals), ("ep_scales", scales), ("ep_topk_ids", ids), ("ep_topk_weights", weights)):
            if tensor is not None:
                snapshot[f"runtime.{name}"] = _entry(tensor)
        if hasattr(runtime, "zero_ranges"):
            for idx, (addr, nbytes) in enumerate(runtime.zero_ranges()):
                snapshot[f"runtime.zero_range.{idx}"] = (int(addr), int(addr), int(nbytes), (int(nbytes),))
    if not snapshot:
        raise AssertionError("PreparedEpAllToAll exposed no persistent dispatch buffers")
    return snapshot


def assert_dispatch_buffers_preserved(
    before: dict[str, tuple[int, int, int, tuple[int, ...]]],
    after: dict[str, tuple[int, int, int, tuple[int, ...]]],
    *,
    label: str,
) -> None:
    """Assert post-capture ``reset_state()`` keeps captured dispatch buffer storage identities fixed."""
    if before != after:
        changed = sorted(set(before) ^ set(after) | {k for k in before if after.get(k) != before[k]})
        raise AssertionError(f"{label}: EP dispatch buffer storage changed after reset_state(): {changed}")


def vector_parity_metrics(actual, reference) -> dict[str, float | int]:
    """Compute finite FP32 cosine similarity, relative L2, and max absolute error."""
    import torch

    if actual.shape != reference.shape:
        raise ValueError(f"shape mismatch: actual {tuple(actual.shape)} vs. reference {tuple(reference.shape)}")
    actual_f = actual.detach().cpu().float()
    ref_f = reference.detach().cpu().float()
    if not torch.isfinite(actual_f).all() or not torch.isfinite(ref_f).all():
        raise ValueError("parity comparison encountered non-finite values")
    cols = int(actual_f.shape[-1]) if actual_f.ndim >= 1 else 1
    rows = int(actual_f.numel() // cols) if cols else 0
    if actual_f.numel() == 0:
        return {
            "rows": 0,
            "cols": cols,
            "cosine_similarity": 1.0,
            "relative_l2": 0.0,
            "reference_l2_norm": 0.0,
            "difference_l2_norm": 0.0,
            "max_absolute_error": 0.0,
        }
    flat_actual = actual_f.reshape(-1)
    flat_ref = ref_f.reshape(-1)
    diff = flat_actual - flat_ref
    actual_norm = float(flat_actual.norm().item())
    ref_norm = float(flat_ref.norm().item())
    diff_norm = float(diff.norm().item())
    if ref_norm == 0.0 and actual_norm == 0.0:
        cosine = 1.0
        rel_l2 = 0.0
    elif ref_norm == 0.0 or actual_norm == 0.0:
        cosine = 0.0
        rel_l2 = float("inf")
    else:
        cosine = float(torch.dot(flat_actual, flat_ref).item() / (actual_norm * ref_norm))
        rel_l2 = diff_norm / ref_norm
    result: dict[str, float | int] = {
        "rows": rows,
        "cols": cols,
        "cosine_similarity": cosine,
        "relative_l2": rel_l2,
        "reference_l2_norm": ref_norm,
        "difference_l2_norm": diff_norm,
        "max_absolute_error": float(diff.abs().max().item()),
    }
    json.dumps(result, allow_nan=False)
    return result


def assert_inactive_rows_bitwise_zero(output, live_tokens: int, *, label: str) -> None:
    """Assert rows ``[live_tokens, capacity)`` contain exact zero bits (rejecting NaN, Inf, and -0.0)."""
    import torch

    tail = output[live_tokens:].detach().cpu().contiguous()
    if tail.numel() == 0:
        return
    raw_bytes = tail.reshape(-1).view(torch.uint8)
    nonzero = int(raw_bytes.count_nonzero().item())
    if nonzero != 0:
        raise AssertionError(f"{label}: {nonzero} non-zero raw byte(s) in inactive rows [{live_tokens}, {output.shape[0]})")


def check_ep_step_output(
    actual,
    reference,
    *,
    live_tokens: int,
    dispatch_codec: str,
    combine_codec: str,
    label: str,
) -> dict[str, float | int]:
    """Validate active-row numerical parity and inactive-row bitwise zero-fill for one EP step."""
    import torch

    if actual.shape != reference.shape:
        raise AssertionError(f"{label}: output shape {tuple(actual.shape)} != expected {tuple(reference.shape)}")
    actual_cpu = actual.detach().cpu()
    if not torch.isfinite(actual_cpu.float()).all():
        raise AssertionError(f"{label}: output contains non-finite values")
    assert_inactive_rows_bitwise_zero(actual_cpu, live_tokens, label=label)
    metrics = vector_parity_metrics(actual_cpu[:live_tokens], reference[:live_tokens].detach().cpu())
    min_cosine, max_rel_l2 = CODEC_PARITY_TOLERANCES[(dispatch_codec, combine_codec)]
    if metrics["cosine_similarity"] < min_cosine or metrics["relative_l2"] > max_rel_l2:
        raise AssertionError(
            f"{label}: parity out of bounds for ({dispatch_codec}, {combine_codec}): "
            f"cosine={metrics['cosine_similarity']:.6f} (min {min_cosine}), "
            f"relative_l2={metrics['relative_l2']:.6f} (max {max_rel_l2})"
        )
    return metrics


def _reset_ep_runtime(runtime: Any, *, device: Any, group: Any) -> None:
    """Reset EP runtime IPC state on the default stream and join all ranks before non-blocking replay."""
    import torch
    import torch.distributed as dist

    runtime.reset_state()
    torch.cuda.synchronize(device)
    dist.barrier(group=group)


def _capture_on_stream(fn, *, device, stream, group):
    import torch
    import torch.distributed as dist

    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    with torch.cuda.stream(stream):
        fn()
    stream.synchronize()
    dist.barrier(group=group)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            fn()
        stream.synchronize()
    except BaseException:
        graph.reset()
        raise
    dist.barrier(group=group)
    return graph


def _load_combine_inputs(
    x_single,
    ids_single,
    w_single,
    add_buf,
    live_buf,
    nan_out,
    x_cpu,
    ids_cpu,
    w_cpu,
    live_r: int,
) -> None:
    """Populate pre-allocated combine replay buffers in place without temporary allocations."""
    import torch

    x_single.copy_(x_cpu)
    ids_single.copy_(ids_cpu)
    w_single.copy_(w_cpu)
    add_buf.fill_(_INACTIVE_ADDEND_FILL)
    if live_r > 0:
        # In place: a temporary `(x_single[:live_r] * _SHARED_SCALE).to(...)` bumps CUDA
        # allocator counters inside `_replay_and_reset`'s allocator-stability window.
        torch.mul(x_single[:live_r], _SHARED_SCALE, out=add_buf[:live_r])
    live_buf.fill_(live_r)
    nan_out.fill_(float("nan"))


def load_deepseek41_chat_template(metadata_path: Path | None = None) -> str:
    """Load the DeepSeek V4.1 qualification chat template from checkpoint metadata or vendored asset."""
    if metadata_path is not None:
        checkpoint_template = Path(metadata_path) / "chat_template.jinja"
        if checkpoint_template.is_file():
            return checkpoint_template.read_text(encoding="utf-8")
    return DEEPSEEK41_CHAT_TEMPLATE_PATH.read_text(encoding="utf-8")


def _run_ep_ops_worker(rank: int, rendezvous: str, spec: EpOpsSpec, result_queue: Any) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    import torch
    import torch.distributed as dist

    from hyperflare_recipes.components.collectives import (
        PreparedEpAllToAll,
        create_ep_all_to_all_runtime,
    )
    from hyperflare_recipes.recipes.deepseek41.config import EP_NUM_BANKS
    from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=spec.world_size,
        timeout=timedelta(minutes=10),
    )
    group = dist.group.WORLD
    runtime = None
    graphs: list[Any] = []
    try:
        runtime = create_ep_all_to_all_runtime(
            group,
            device,
            max_local_tokens=spec.strip_cap,
            hidden_size=spec.hidden_size,
            local_experts=spec.local_experts,
            topk=spec.topk,
            dispatch_codec=spec.dispatch_codec,
            combine_codec=spec.combine_codec,
            expert_layout=spec.expert_layout,
            num_banks=EP_NUM_BANKS,
        )
        aux_stream = torch.cuda.Stream(device=device) if spec.stream_overlap else None
        workspace = SimpleNamespace(auxiliary_stream=aux_stream, overlap=True) if aux_stream is not None else None
        ep_op = PreparedEpAllToAll(
            runtime,
            max_local_tokens=spec.strip_cap,
            hidden_size=spec.hidden_size,
            topk=spec.topk,
            dispatch_codec=spec.dispatch_codec,
            has_addend=True,
            max_ep_tokens=spec.hetero_recv_tokens if spec.hetero_recv_tokens > 0 else None,
            workspace=workspace,
        )
        if hasattr(runtime, "prime"):
            runtime.prime(has_addend=False)
        dist.barrier(group=group)

        local_experts = make_local_expert_fn(
            spec.total_experts,
            rank=rank,
            world_size=spec.world_size,
            expert_layout=spec.expert_layout,
            device=device,
        )
        capture_stream = torch.cuda.Stream(device=device)
        epochs = EP_NUM_BANKS * 2 + 1

        def _replay_and_reset(graph, label: str, load_fn, read_fn, schedule: list[list[int]], *, epoch_base: int, capacity: int, include_addend: bool) -> dict[str, Any]:
            before_reset = snapshot_ep_dispatch_buffers(ep_op, runtime=runtime)
            _reset_ep_runtime(runtime, device=device, group=group)
            after_reset = snapshot_ep_dispatch_buffers(ep_op, runtime=runtime)
            assert_dispatch_buffers_preserved(before_reset, after_reset, label=label)
            worst_cosine = 1.0
            worst_rel_l2 = 0.0
            worst_max_abs = 0.0
            records: list[dict[str, Any]] = []
            before_stats = torch.cuda.memory_stats(device)
            for offset, counts in enumerate(schedule):
                live_r = counts[rank]
                x_cpu, ids_cpu, w_cpu = make_rank_step_inputs(
                    rank,
                    spec.world_size,
                    capacity,
                    spec.hidden_size,
                    spec.total_experts,
                    spec.topk,
                    live_tokens=live_r,
                    epoch=epoch_base + offset,
                    seed=spec.seed,
                    device="cpu",
                )
                with torch.cuda.stream(capture_stream):
                    load_fn(x_cpu, ids_cpu, w_cpu, live_r)
                capture_stream.synchronize()
                dist.barrier(group=group)
                with torch.cuda.stream(capture_stream):
                    graph.replay()
                capture_stream.synchronize()
                dist.barrier(group=group)
                expected = reference_dp_ep_ffn(
                    x_cpu,
                    ids_cpu,
                    w_cpu,
                    live_tokens=live_r,
                    total_experts=spec.total_experts,
                    shared_scale=_SHARED_SCALE,
                    include_addend=include_addend,
                )
                step_metrics = check_ep_step_output(
                    read_fn(),
                    expected,
                    live_tokens=live_r,
                    dispatch_codec=spec.dispatch_codec,
                    combine_codec=spec.combine_codec,
                    label=f"{label}[rank={rank}, epoch={offset}, live={live_r}]",
                )
                worst_cosine = min(worst_cosine, float(step_metrics["cosine_similarity"]))
                worst_rel_l2 = max(worst_rel_l2, float(step_metrics["relative_l2"]))
                worst_max_abs = max(worst_max_abs, float(step_metrics["max_absolute_error"]))
                records.append({"epoch": offset, "live_tokens": live_r, **step_metrics})
            after_stats = torch.cuda.memory_stats(device)
            if not allocator_stable(before_stats, after_stats):
                raise AssertionError(f"{label}[rank={rank}]: CUDA allocator counters changed during graph replay")
            return {
                "passed": True,
                "epochs": len(schedule),
                "reset_state_storage_preserved": True,
                "allocator_stable": True,
                "min_cosine_similarity": worst_cosine,
                "max_relative_l2": worst_rel_l2,
                "max_absolute_error": worst_max_abs,
                "steps": records,
            }

        # 1. Single-strip PreparedLayer._run_dp_ep_ffn replay across multiple bank cycles + reset_state().
        x_single, ids_single, w_single = (
            tensor.to(device)
            for tensor in make_rank_step_inputs(
                rank, spec.world_size, spec.strip_cap, spec.hidden_size, spec.total_experts, spec.topk,
                live_tokens=spec.strip_cap, epoch=0, seed=spec.seed,
            )
        )
        live_buf = torch.tensor([spec.strip_cap], dtype=torch.int32, device=device)
        out_single = torch.empty((spec.strip_cap, spec.hidden_size), dtype=torch.bfloat16, device=device)
        single_layer = object.__new__(PreparedLayer)
        single_layer.ep_num_strips = 1
        single_layer.ep_strip_tokens = spec.strip_cap
        single_layer.ep_tail_live = None
        single_layer.ep_a2a = ep_op
        single_layer.shared = lambda norm: (norm * _SHARED_SCALE).to(norm.dtype)
        single_layer.experts = local_experts

        single_graph = _capture_on_stream(
            lambda: out_single.copy_(single_layer._run_dp_ep_ffn(x_single, ids_single, w_single, live_local=live_buf)),
            device=device,
            stream=capture_stream,
            group=group,
        )
        graphs.append(single_graph)

        def _load_single(x_cpu, ids_cpu, w_cpu, live_r):
            x_single.copy_(x_cpu)
            ids_single.copy_(ids_cpu)
            w_single.copy_(w_cpu)
            live_buf.fill_(live_r)
            out_single.fill_(float("nan"))

        single_schedule = heterogeneous_live_schedule(spec.world_size, spec.strip_cap, epochs=epochs)
        single_report = _replay_and_reset(
            single_graph, "single_strip", _load_single, lambda: out_single, single_schedule,
            epoch_base=10, capacity=spec.strip_cap, include_addend=True,
        )

        # 2. Multi-strip uneven padded-tail replay (static ep_tail_live and dynamic per-rank live_local).
        strip_tokens, num_strips, tail_tokens = validate_strip_geometry(spec.strip_cap, spec.total_tokens)
        x_multi, ids_multi, w_multi = (
            tensor.to(device)
            for tensor in make_rank_step_inputs(
                rank, spec.world_size, spec.total_tokens, spec.hidden_size, spec.total_experts, spec.topk,
                live_tokens=spec.total_tokens, epoch=1, seed=spec.seed,
            )
        )
        live_multi = torch.tensor([spec.total_tokens], dtype=torch.int32, device=device)
        out_multi = torch.empty((spec.total_tokens, spec.hidden_size), dtype=torch.bfloat16, device=device)
        multi_layer = object.__new__(PreparedLayer)
        multi_layer.ep_num_strips = num_strips
        multi_layer.ep_strip_tokens = strip_tokens
        multi_layer.ep_tail_live = ep_op.live_count_tensor(tail_tokens)
        multi_layer.ep_a2a = ep_op
        multi_layer.shared = lambda norm: (norm * _SHARED_SCALE).to(norm.dtype)
        multi_layer.experts = local_experts

        static_multi_graph = _capture_on_stream(
            lambda: out_multi.copy_(multi_layer._run_dp_ep_ffn(x_multi, ids_multi, w_multi, live_local=None)),
            device=device,
            stream=capture_stream,
            group=group,
        )
        graphs.append(static_multi_graph)
        dynamic_multi_graph = _capture_on_stream(
            lambda: out_multi.copy_(multi_layer._run_dp_ep_ffn(x_multi, ids_multi, w_multi, live_local=live_multi)),
            device=device,
            stream=capture_stream,
            group=group,
        )
        graphs.append(dynamic_multi_graph)

        def _load_multi(x_cpu, ids_cpu, w_cpu, live_r):
            x_multi.copy_(x_cpu)
            ids_multi.copy_(ids_cpu)
            w_multi.copy_(w_cpu)
            live_multi.fill_(live_r)
            out_multi.fill_(float("nan"))

        static_schedule = [[spec.total_tokens] * spec.world_size for _ in range(EP_NUM_BANKS + 1)]
        multi_static_report = _replay_and_reset(
            static_multi_graph, "multi_strip_static_tail_live", _load_multi, lambda: out_multi, static_schedule,
            epoch_base=30, capacity=spec.total_tokens, include_addend=True,
        )
        dynamic_schedule = heterogeneous_live_schedule(
            spec.world_size, spec.total_tokens, epochs=epochs, strip_tokens=strip_tokens,
        )
        multi_dynamic_report = _replay_and_reset(
            dynamic_multi_graph, "multi_strip_dynamic_live", _load_multi, lambda: out_multi, dynamic_schedule,
            epoch_base=50, capacity=spec.total_tokens, include_addend=True,
        )

        # 3. Direct flare::ep_combine replay onto NaN-initialized output storage (with and without addend).
        add_buf = torch.zeros((spec.strip_cap, spec.hidden_size), dtype=torch.bfloat16, device=device)
        nan_out = torch.zeros((spec.strip_cap, spec.hidden_size), dtype=torch.bfloat16, device=device)
        combine_reports: dict[str, Any] = {}
        for variant, has_addend, epoch_base in (("no_addend", False, 70), ("with_addend", True, 90)):
            live_buf.fill_(spec.strip_cap)
            torch.mul(x_single, _SHARED_SCALE, out=add_buf)
            nan_out.zero_()
            add_arg = add_buf if has_addend else None

            def _combine_body(add_tensor=add_arg, use_addend=has_addend):
                pending = ep_op.start_dispatch(x_single, ids_single, w_single, live_local=live_buf)
                ep_vals, ep_scales, ep_ids, ep_weights = ep_op.finish_dispatch(
                    pending, dependencies=(add_tensor,) if use_addend else (),
                )
                ep_out = local_experts(ep_vals, ep_ids, ep_weights, a_scales=ep_scales)
                torch.ops.flare.ep_combine(ep_out, add_tensor, live_buf, ep_op._token, nan_out, ep_op.handle)

            combine_graph = _capture_on_stream(_combine_body, device=device, stream=capture_stream, group=group)
            graphs.append(combine_graph)

            def _load_combine(x_cpu, ids_cpu, w_cpu, live_r):
                _load_combine_inputs(
                    x_single,
                    ids_single,
                    w_single,
                    add_buf,
                    live_buf,
                    nan_out,
                    x_cpu,
                    ids_cpu,
                    w_cpu,
                    live_r,
                )

            combine_reports[variant] = _replay_and_reset(
                combine_graph, f"combine_nan_prefill_{variant}", _load_combine, lambda: nan_out, single_schedule,
                epoch_base=epoch_base, capacity=spec.strip_cap, include_addend=has_addend,
            )

        result_queue.put({
            "rank": rank,
            "ok": True,
            "stream_overlap_active": ep_op.stream_handle >= 0,
            "effective_max_ep_tokens": ep_op.max_ep_tokens,
            "slab_bytes": int(getattr(runtime, "slab_bytes", 0)),
            "zero_range_count": len(runtime.zero_ranges()) if hasattr(runtime, "zero_ranges") else 0,
            "strip_geometry": {
                "strip_tokens": strip_tokens,
                "num_strips": num_strips,
                "tail_tokens": tail_tokens,
            },
            "checks": {
                "single_strip": single_report,
                "multi_strip_static_tail_live": multi_static_report,
                "multi_strip_dynamic_live": multi_dynamic_report,
                "combine_nan_prefill_no_addend": combine_reports["no_addend"],
                "combine_nan_prefill_with_addend": combine_reports["with_addend"],
            },
        })
    except BaseException:
        result_queue.put({"rank": rank, "ok": False, "traceback": traceback.format_exc()})
        raise
    finally:
        def _teardown(step: str, fn) -> None:
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 - Preserve primary worker exception during rank cleanup.
                print(f"[ep-ops rank {rank}] cleanup {step} failed: {exc}", file=sys.stderr, flush=True)

        _teardown("cuda.synchronize", lambda: torch.cuda.synchronize(device))
        for idx, graph in enumerate(graphs):
            _teardown(f"graph[{idx}].reset", graph.reset)
        if runtime is not None and hasattr(runtime, "close"):
            _teardown("runtime.close", runtime.close)
        if dist.is_initialized():
            _teardown("dist.destroy_process_group", dist.destroy_process_group)


def run_ep_ops_suite(spec: EpOpsSpec) -> dict[str, Any]:
    """Spawn ``spec.world_size`` CUDA workers and verify captured ``PreparedEpAllToAll`` graph replay."""
    context = mp.get_context("spawn")
    with TemporaryDirectory(prefix="flare-dp-ep-ops-") as temp_dir:
        rendezvous = Path(temp_dir, "gloo").as_uri()
        result_queue = context.Queue()
        processes = [
            context.Process(target=_run_ep_ops_worker, args=(rank, rendezvous, spec, result_queue))
            for rank in range(spec.world_size)
        ]
        results: dict[int, dict[str, Any]] = {}
        for process in processes:
            process.start()
        try:
            while any(process.is_alive() for process in processes):
                while True:
                    try:
                        item = result_queue.get_nowait()
                    except queue.Empty:
                        break
                    results[item["rank"]] = item
                failed = [p for p in processes if p.exitcode not in (None, 0)]
                if failed:
                    break
                time.sleep(0.05)
            for process in processes:
                if process.is_alive():
                    process.terminate()
            for process in processes:
                process.join(timeout=15)
            while True:
                try:
                    item = result_queue.get_nowait()
                except queue.Empty:
                    break
                results[item["rank"]] = item
        finally:
            result_queue.close()
        errors = []
        for rank, process in enumerate(processes):
            payload = results.get(rank)
            if payload is not None and not payload.get("ok"):
                errors.append(f"rank {rank}:\n{payload['traceback']}")
            elif process.exitcode != 0:
                errors.append(f"rank {rank}: exited with code {process.exitcode}")
            elif payload is None:
                errors.append(f"rank {rank}: returned no qualification payload")
        if errors:
            raise RuntimeError("ep-ops multi-GPU replay failed:\n" + "\n".join(errors))
    ordered = [results[rank] for rank in range(spec.world_size)]
    return {
        "spec": asdict(spec),
        "tolerances": {"min_cosine": CODEC_PARITY_TOLERANCES[(spec.dispatch_codec, spec.combine_codec)][0],
                       "max_relative_l2": CODEC_PARITY_TOLERANCES[(spec.dispatch_codec, spec.combine_codec)][1]},
        "passed": True,
        "ranks": ordered,
    }


def extend_prompt_tokens(tokens: list[int] | tuple[int, ...], target_length: int) -> list[int]:
    """Deterministically extend a non-empty prompt token sequence to at least ``target_length``."""
    if not tokens:
        raise ValueError("base prompt token sequence must not be empty")
    if type(target_length) is not int or target_length < 1:
        raise ValueError(f"target_length must be a positive integer, got {target_length}")
    base = list(tokens)
    if len(base) >= target_length:
        return base
    repeats = (target_length + len(base) - 1) // len(base)
    return (base * repeats)[:target_length]


def find_ep_runtimes(resources: tuple[Any, ...] | list[Any]) -> tuple[Any, ...]:
    """Return unique EP All-to-All runtime instances retained in ``PreparedModel.resources``."""
    found = []
    seen: set[int] = set()
    for resource in resources:
        if resource is None or id(resource) in seen:
            continue
        if all(callable(getattr(resource, attr, None)) for attr in ("reset_state", "dispatch_start", "combine")):
            seen.add(id(resource))
            found.append(resource)
    return tuple(found)


def validate_dp_ep_memory_reports(ranks: list[dict[str, Any]], params: Any) -> dict[str, Any]:
    """Assert every rank's preparation ``memory_report`` matches the resolved DP-EP contract."""
    world_size = len(ranks)
    if world_size not in params.dp_ep_world_sizes:
        raise AssertionError(f"unexpected DP-EP rank report count: {world_size}")
    expected_max_local = params.effective_ep_max_local_tokens(world_size)
    expected_narrow = int(params.dp_ep_narrow_max_fleet_concurrency)
    slab_bytes: list[int] = []
    narrow_slab_bytes: list[int] = []
    narrow_graphs: list[int] = []
    for index, report in enumerate(ranks):
        if report.get("world_size") != world_size:
            raise AssertionError(f"rank {index}: world_size {report.get('world_size')} != {world_size}")
        if report.get("dp_ep") is not True:
            raise AssertionError(f"rank {index}: expected dp_ep=True, got {report.get('dp_ep')!r}")
        for key, expected in (
            ("ep_dispatch_codec", params.ep_dispatch_codec),
            ("ep_combine_codec", params.ep_combine_codec),
            ("ep_expert_layout", params.ep_expert_layout),
            ("ep_max_local_tokens", expected_max_local),
            ("ep_hetero_recv_tokens", params.ep_hetero_recv_tokens),
            ("dp_ep_narrow_max_fleet_concurrency", expected_narrow),
        ):
            if report.get(key) != expected:
                raise AssertionError(f"rank {index}: {key}={report.get(key)!r} != expected {expected!r}")
        rank_slab = int(report.get("ep_slab_bytes", 0))
        if rank_slab <= 0:
            raise AssertionError(f"rank {index}: expected positive ep_slab_bytes, got {rank_slab}")
        slab_bytes.append(rank_slab)
        rank_narrow_slab = int(report.get("narrow_collective_slab_bytes", 0))
        if expected_narrow > 0:
            if rank_narrow_slab <= 0:
                raise AssertionError(
                    f"rank {index}: expected positive narrow_collective_slab_bytes, got {rank_narrow_slab}"
                )
            rank_narrow_graphs = int(report.get("narrow_graphs", 0))
            if rank_narrow_graphs <= 0:
                raise AssertionError(f"rank {index}: expected positive narrow_graphs, got {rank_narrow_graphs}")
            narrow_slab_bytes.append(rank_narrow_slab)
            narrow_graphs.append(rank_narrow_graphs)
        else:
            if rank_narrow_slab != 0:
                raise AssertionError(
                    f"rank {index}: expected narrow_collective_slab_bytes=0 when narrow disabled, got {rank_narrow_slab}"
                )
            if "narrow_graphs" in report:
                raise AssertionError(
                    f"rank {index}: unexpected narrow_graphs={report.get('narrow_graphs')!r} when narrow disabled"
                )
    audit: dict[str, Any] = {
        "world_size": world_size,
        "ep_max_local_tokens": expected_max_local,
        "ep_slab_bytes_per_rank": slab_bytes,
        "dp_ep_narrow_max_fleet_concurrency": expected_narrow,
    }
    if expected_narrow > 0:
        audit["narrow_collective_slab_bytes_per_rank"] = narrow_slab_bytes
        audit["narrow_graphs_per_rank"] = narrow_graphs
    return audit


def assert_same_tensors(left: dict[str, Any], right: dict[str, Any], label: str) -> None:
    """Assert two CPU tensor snapshot dictionaries share keys and match bitwise."""
    import torch

    if set(left) != set(right):
        raise AssertionError(f"{label}: snapshot keys differ: {sorted(set(left) ^ set(right))}")
    different = [name for name in sorted(left) if not torch.equal(left[name], right[name])]
    if different:
        raise AssertionError(f"{label}: state differs in {different}")


class ReplayDriver:
    """Native ``GraphExecutor`` replay wrapper for DeepSeek V4.1 diagnostic parity checks."""

    def __init__(self, group: Any, *, world_size: int):
        from ignition.components.sampling import DeviceRequestState
        from ignition.direct.scheduler import Layout

        from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool

        self.group = group
        self.model = group.model
        self.world_size = int(world_size)
        self.pool = next(r for r in self.model.resources if isinstance(r, ContinuationPool))
        self.requests = next(r for r in self.model.resources if isinstance(r, DeviceRequestState))
        self.arena = getattr(self.model.session, "_scratch_arena", None)
        self.speculation = next(
            (r for r in self.model.resources if hasattr(r, "offset") and hasattr(getattr(r, "rng", None), "target_offset")),
            None,
        )
        self.layout = Layout.of(self.model)
        self.indices = {graph["name"]: index for index, graph in enumerate(self.model.manifest()["graphs"])}
        self.executor = group.start_executor()
        self.generation = 0
        self.last_fence = 0
        self._reuse_scheduler = None

    def _synchronize_device(self) -> None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize(self.model.device)

    def execute(self, graph: str, uploads: list[tuple[str, int, bytes]]) -> tuple[SimpleNamespace, int]:
        started = time.perf_counter_ns()
        fence = self.executor.submit(self.indices[graph], uploads)
        if fence is None:
            raise AssertionError(f"native executor rejected submission for graph {graph!r}")
        while (result := self.executor.poll()) is None:
            time.sleep(0.00001)
        if result.fence != fence or result.graph_index != self.indices[graph]:
            raise AssertionError(
                f"unexpected completion for graph {graph!r}: fence {result.fence} != {fence} "
                f"or index {result.graph_index} != {self.indices[graph]}"
            )
        self._synchronize_device()
        self.last_fence = fence
        ranks = list(result.gpu_ns)
        active = [value for value in ranks if value is not None]
        if len(active) != self.world_size or any(value <= 0 for value in active):
            raise AssertionError(f"expected {self.world_size} positive GPU intervals, got {ranks}")
        completion = SimpleNamespace(
            fence=result.fence,
            graph_index=result.graph_index,
            records=result.records,
            gpu_ns=max(active),
            rank_gpu_ns=ranks,
            wall_ns=result.wall_ns,
            queued=result.queued,
        )
        return completion, time.perf_counter_ns() - started

    def snapshot(self, pages: int) -> dict[str, Any]:
        import torch

        self._synchronize_device()
        values = {
            f"request.{name}": value.detach().cpu().clone()
            for name, value in vars(self.requests).items()
            if isinstance(value, torch.Tensor) and name != "generation"
        }
        values["continuation"] = self.pool.backing[self.layout.state_row(0)].detach().cpu().clone()
        for name, value in self.pool.pages.items():
            values[f"page.{name}"] = value[:pages].detach().cpu().clone()
        if self.speculation is not None:
            values["draft_rng"] = self.speculation.offset.detach().cpu().clone()
            values["target_rng"] = self.speculation.rng.target_offset.detach().cpu().clone()
        return values

    def _read_last_hidden(self):
        self._synchronize_device()
        return self.pool.last_hidden[self.layout.state_row(0)].detach().cpu().clone()

    def _poison_scratch(self) -> None:
        if self.arena is None:
            raise AssertionError("model session exposes no ScratchArena tensor for scratch poisoning")
        self.arena.tensor.fill_(255)
        self._synchronize_device()

    def _make_scheduler(self, *, reuse_prefix: bool):
        from ignition.direct.scheduler import Scheduler

        if reuse_prefix:
            if self._reuse_scheduler is None:
                self._reuse_scheduler = Scheduler(self.layout, prefix_cache=True)
            if not self._reuse_scheduler.idle:
                raise AssertionError("prefix-reuse scheduler must be idle before admitting a request")
            return self._reuse_scheduler
        return Scheduler(self.layout, prefix_cache=False)

    def _initialize(self, tokens: list[int], *, seed: int, output_tokens: int, reuse_prefix: bool):
        from ignition.direct.scheduler import Request, SamplingParameters

        scheduler = self._make_scheduler(reuse_prefix=reuse_prefix)
        scheduler.advance_to(time.monotonic_ns())
        scheduler.sequence = self.last_fence
        scheduler.generations[0] = self.generation
        request = Request(
            1,
            list(tokens),
            output_tokens,
            SamplingParameters(seed=seed, temperature=1.0, top_p=1.0, top_k=1),
            ignore_eos=True,
        )
        scheduler.submit(request)
        prefill_graphs: list[str] = []
        while request.phase != "decode" and not request.done:
            scheduler.advance_to(time.monotonic_ns())
            step = scheduler.plan()
            if step is None:
                raise AssertionError("scheduler returned no step before decode initialization finished")
            prefill_graphs.append(step.graph)
            completion, _ = self.execute(step.graph, scheduler.pack(step))
            step.sequence = scheduler.sequence = completion.fence
            scheduler.advance_to(time.monotonic_ns())
            scheduler.complete(step, completion.records, completion.gpu_ns)
            if request.error is not None:
                raise AssertionError(f"initialization failed on {step.graph}: {request.error}")
        self.generation = request.generation
        return scheduler, request, prefill_graphs

    def run_workload(
        self,
        tokens: list[int],
        *,
        seed: int,
        output_tokens: int,
        reuse_prefix: bool = False,
        poison: bool = False,
        capture_state: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
        import torch

        if type(output_tokens) is not int or output_tokens < 2:
            raise ValueError(f"output_tokens must be an integer >= 2, got {output_tokens}")
        scheduler, request, prefill_graphs = self._initialize(
            tokens, seed=seed, output_tokens=output_tokens, reuse_prefix=reuse_prefix,
        )
        prefill_hidden = self._read_last_hidden()
        step_hidden: list[dict[str, Any]] = []
        rounds: list[dict[str, Any]] = []
        before_stats = torch.cuda.memory_stats(self.model.device)
        while not request.done:
            scheduler.advance_to(time.monotonic_ns())
            step = scheduler.plan()
            if step is None:
                raise AssertionError("scheduler returned no step for an active decode request")
            if poison and step.kind in ("decode", "speculative"):
                self._poison_scratch()
            completion, wall_ns = self.execute(step.graph, scheduler.pack(step))
            step.sequence = scheduler.sequence = completion.fence
            scheduler.advance_to(time.monotonic_ns())
            scheduler.complete(step, completion.records, completion.gpu_ns)
            if request.error is not None:
                raise AssertionError(f"step {step.graph} failed: device error {request.error}")
            if step.kind in ("decode", "speculative"):
                step_hidden.append({"consumed_tokens": int(request.consumed), "hidden": self._read_last_hidden()})
            record = completion.records[0]
            rounds.append({
                "kind": step.kind,
                "graph": step.graph,
                "gpu_ns": completion.gpu_ns,
                "rank_gpu_ns": completion.rank_gpu_ns,
                "wall_ns": wall_ns,
                "emitted": int(record[8]),
                "offered": int(record[9]),
                "accepted": int(record[10]),
            })
        after_stats = torch.cuda.memory_stats(self.model.device)
        if not allocator_stable(before_stats, after_stats):
            raise AssertionError("CUDA allocator counters changed during native graph replay")
        page_tokens = self.layout.page_tokens
        pages = (len(tokens) + output_tokens + page_tokens - 1) // page_tokens
        state = self.snapshot(pages) if capture_state else None
        summary = {
            "prompt_token_ids": list(tokens),
            "prompt_tokens": len(tokens),
            "prefill_graphs": prefill_graphs,
            "seed": seed,
            "poison": poison,
            "reuse_prefix": reuse_prefix,
            "reused_prompt_tokens": int(request.reused),
            "tokens": list(request.generated),
            "allocator_stable": True,
            "rounds": rounds,
        }
        trace = {
            "prompt_token_ids": list(tokens),
            "tokens": list(request.generated),
            "prefill_last_hidden": prefill_hidden,
            "step_hidden": step_hidden,
        }
        return summary, trace, state

    def inactive_row_check(self, tokens: list[int], *, seed: int) -> dict[str, Any]:
        import numpy as np

        scheduler, _, _ = self._initialize(tokens, seed=seed, output_tokens=8, reuse_prefix=False)
        scheduler.advance_to(time.monotonic_ns())
        step = scheduler.plan()
        if step is None:
            raise AssertionError("inactive_row_check expected a scheduled decode or speculative step")
        raw_uploads = scheduler.pack(step)
        replaced = False
        uploads: list[tuple[str, int, bytes]] = []
        for name, offset, data in raw_uploads:
            if name == "live_rows":
                uploads.append((name, offset, np.array([0], dtype=np.int32).tobytes()))
                replaced = True
            else:
                uploads.append((name, offset, data))
        if not replaced:
            raise AssertionError(f"graph {step.graph!r} uploads did not include 'live_rows'")
        page_tokens = self.layout.page_tokens
        pages = (len(tokens) + 8 + page_tokens - 1) // page_tokens
        before = self.snapshot(pages)
        completion, _ = self.execute(step.graph, uploads)
        if int(completion.records[0][5]) != 0:
            raise AssertionError(f"inactive row on {step.graph!r} reported status {completion.records[0][5]} != 0")
        assert_same_tensors(before, self.snapshot(pages), f"inactive row on {step.graph}")
        return {"graph": step.graph, "status": 0, "state_unchanged": True}


def compare_model_traces(
    candidate: dict[str, Any],
    reference: dict[str, Any],
    *,
    max_hidden_rel_l2: float | None = None,
    min_hidden_cosine: float | None = None,
) -> dict[str, Any]:
    """Compare DP-EP candidate and TP reference ``last_hidden`` traces and sampled token sequences."""
    if candidate.get("checkpoint_revision") != reference.get("checkpoint_revision"):
        raise AssertionError(
            f"checkpoint revision mismatch: candidate {candidate.get('checkpoint_revision')!r} "
            f"vs. reference {reference.get('checkpoint_revision')!r}"
        )
    cand_workloads = candidate["workloads"]
    ref_workloads = reference["workloads"]
    if set(cand_workloads) != set(ref_workloads):
        raise AssertionError(f"workload set mismatch: {sorted(set(cand_workloads) ^ set(ref_workloads))}")
    report: dict[str, Any] = {}
    for name in sorted(cand_workloads):
        cand = cand_workloads[name]
        ref = ref_workloads[name]
        if list(cand["prompt_token_ids"]) != list(ref["prompt_token_ids"]):
            raise AssertionError(f"workload {name!r}: prompt_token_ids differ from reference")
        prefill_metrics = vector_parity_metrics(cand["prefill_last_hidden"], ref["prefill_last_hidden"])
        _check_optional_hidden_gate(prefill_metrics, label=f"{name}.prefill_last_hidden",
                                    max_rel_l2=max_hidden_rel_l2, min_cosine=min_hidden_cosine)
        ref_by_consumed = {int(item["consumed_tokens"]): item["hidden"] for item in ref["step_hidden"]}
        aligned_steps: list[dict[str, Any]] = []
        for item in cand["step_hidden"]:
            consumed = int(item["consumed_tokens"])
            if consumed not in ref_by_consumed:
                continue
            metrics = vector_parity_metrics(item["hidden"], ref_by_consumed[consumed])
            _check_optional_hidden_gate(metrics, label=f"{name}.consumed_{consumed}",
                                        max_rel_l2=max_hidden_rel_l2, min_cosine=min_hidden_cosine)
            aligned_steps.append({"consumed_tokens": consumed, **metrics})
        cand_tokens = list(cand["tokens"])
        ref_tokens = list(ref["tokens"])
        first_diff = next((i for i, (a, b) in enumerate(zip(cand_tokens, ref_tokens)) if a != b), None)
        if first_diff is None and len(cand_tokens) != len(ref_tokens):
            first_diff = min(len(cand_tokens), len(ref_tokens))
        matching_prefix = min(len(cand_tokens), len(ref_tokens)) if first_diff is None else first_diff
        report[name] = {
            "prompt_tokens": len(cand["prompt_token_ids"]),
            "prefill_last_hidden": prefill_metrics,
            "aligned_decode_steps": aligned_steps,
            "first_token_difference": first_diff,
            "matching_prefix_tokens": matching_prefix,
            "candidate_token_count": len(cand_tokens),
            "reference_token_count": len(ref_tokens),
            "tokens_equal": cand_tokens == ref_tokens,
        }
    return report


@dataclass(frozen=True)
class ModelParityGate:
    """Resolved hidden-state parity enforcement contract for ``--mode model`` / ``--mode all``."""

    enforced: bool
    record_only: bool
    max_hidden_rel_l2: float | None
    min_hidden_cosine: float | None


def resolve_model_parity_gate(
    *,
    mode: str,
    max_hidden_rel_l2: float | None,
    min_hidden_cosine: float | None,
    record_only: bool,
) -> ModelParityGate | None:
    """Require explicit hidden-vector bounds for model parity unless ``--record-only`` is requested."""
    if record_only and (max_hidden_rel_l2 is not None or min_hidden_cosine is not None):
        raise ValueError("--record-only cannot accompany --max-hidden-rel-l2 or --min-hidden-cosine")
    if mode == "ep-ops":
        if record_only:
            raise ValueError("--record-only applies only to --mode model or --mode all")
        return None
    if record_only:
        return ModelParityGate(
            enforced=False,
            record_only=True,
            max_hidden_rel_l2=None,
            min_hidden_cosine=None,
        )
    if max_hidden_rel_l2 is None or min_hidden_cosine is None:
        raise ValueError(
            f"--mode {mode} requires explicit --max-hidden-rel-l2 and --min-hidden-cosine "
            "(or pass --record-only to record metrics without asserting hidden parity bounds)"
        )
    return ModelParityGate(
        enforced=True,
        record_only=False,
        max_hidden_rel_l2=max_hidden_rel_l2,
        min_hidden_cosine=min_hidden_cosine,
    )


def _hidden_gate_violations(
    metrics: dict[str, float | int],
    *,
    label: str,
    max_rel_l2: float | None,
    min_cosine: float | None,
) -> list[str]:
    violations: list[str] = []
    if max_rel_l2 is not None and float(metrics["relative_l2"]) > max_rel_l2:
        violations.append(f"{label}: relative_l2 {metrics['relative_l2']:.6f} exceeds --max-hidden-rel-l2 {max_rel_l2}")
    if min_cosine is not None and float(metrics["cosine_similarity"]) < min_cosine:
        violations.append(f"{label}: cosine_similarity {metrics['cosine_similarity']:.6f} below --min-hidden-cosine {min_cosine}")
    return violations


def collect_model_parity_failures(
    parity: dict[str, Any],
    *,
    max_hidden_rel_l2: float | None,
    min_hidden_cosine: float | None,
) -> list[str]:
    """Return every hidden-state parity bound violation across a ``compare_model_traces`` report."""
    if not parity:
        return ["model trace contains zero workloads"]
    failures: list[str] = []
    for name in sorted(parity):
        entry = parity[name]
        failures.extend(
            _hidden_gate_violations(
                entry["prefill_last_hidden"],
                label=f"{name}.prefill_last_hidden",
                max_rel_l2=max_hidden_rel_l2,
                min_cosine=min_hidden_cosine,
            )
        )
        for step in entry["aligned_decode_steps"]:
            failures.extend(
                _hidden_gate_violations(
                    step,
                    label=f"{name}.consumed_{int(step['consumed_tokens'])}",
                    max_rel_l2=max_hidden_rel_l2,
                    min_cosine=min_hidden_cosine,
                )
            )
    return failures


def _check_optional_hidden_gate(
    metrics: dict[str, float | int],
    *,
    label: str,
    max_rel_l2: float | None,
    min_cosine: float | None,
) -> None:
    violations = _hidden_gate_violations(metrics, label=label, max_rel_l2=max_rel_l2, min_cosine=min_cosine)
    if violations:
        raise AssertionError(violations[0])


def _load_prompts(snapshot: Path, requests_path: Path | None, *, long_prompt_tokens: int) -> tuple[dict[str, Any], dict[str, list[int]]]:
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from tokenizers import Tokenizer
    from transformers.utils.chat_template_utils import _compile_jinja_template

    from qualify.deepseek41_split import PROMPTS

    metadata_path = inspect_indexed_checkpoint(snapshot).metadata_path
    tokenizer = Tokenizer.from_file(str(metadata_path / "tokenizer.json"))
    template = load_deepseek41_chat_template(metadata_path)
    render = _compile_jinja_template(template)
    if requests_path is not None:
        requests = json.loads(requests_path.read_text())
    else:
        requests = {
            name: {
                "messages": [{"role": "user", "content": prompt}],
                "chat_template_kwargs": {
                    "thinking": True,
                    "enable_thinking": True,
                    "thinking_mode": "thinking",
                    "reasoning_effort": "high",
                },
            }
            for name, prompt in PROMPTS.items()
        }
    prompts: dict[str, list[int]] = {}
    for workload, request in requests.items():
        rendered = render.render(
            messages=request["messages"],
            add_generation_prompt=True,
            **request.get("chat_template_kwargs", {}),
        )
        prompts[workload] = list(tokenizer.encode(rendered, add_special_tokens=False).ids)
    base_name = "essay" if "essay" in prompts else next(iter(prompts))
    prompts["long_prefill"] = extend_prompt_tokens(prompts[base_name], long_prompt_tokens)
    return requests, prompts


def _run_model_role(args: argparse.Namespace, configuration: Any, gpus: tuple[str, ...], *, role: str) -> None:
    import torch
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.rank_group import prepare_group

    from hyperflare_recipes.recipes.deepseek41.bootstrap import prepare_rank
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
    from qualify.provenance import utc, write_json

    if args.trace_out is None:
        raise ValueError("--trace-out is required for internal model role runs")
    world_size = len(gpus)
    capabilities = tuple(
        SimpleNamespace(capability=torch.cuda.get_device_capability(index)) for index in range(world_size)
    )
    params = resolve_parameters(
        args,
        configuration,
        world_size=world_size,
        require_dp_ep=(role == "candidate"),
        gpus=capabilities,
    )
    checkpoint = RECIPE.checkpoints[0]
    snapshot = (
        args.snapshot.resolve()
        if args.snapshot is not None
        else configuration.directory("hub_cache")
        / ("models--" + checkpoint.repository.replace("/", "--"))
        / "snapshots"
        / checkpoint.revision
    )
    requests, prompts = _load_prompts(snapshot, args.requests, long_prompt_tokens=args.long_prompt_tokens)
    prep_config = build_preparation_config(
        params,
        world_size=world_size,
        kernel_cache=configuration.directory("kernel_cache"),
    )
    torch.cuda.set_device(0)
    storage = CoreStorage(world=world_size)
    with storage:
        group = prepare_group(
            snapshot,
            prep_config,
            prepare_rank,
            core_storage=storage,
            progress=lambda message: print(f"[{role}] {message}", flush=True),
        )
    try:
        with group:
            dp_ep_audit = None
            if role == "candidate":
                dp_ep_audit = validate_dp_ep_memory_reports(group.memory_report["ranks"], params)
                runtimes = find_ep_runtimes(group.model.resources)
                expected_runtimes = 2 if params.speculation is not None else 1
                if len(runtimes) < expected_runtimes:
                    raise AssertionError(
                        f"expected at least {expected_runtimes} EP runtime(s) in model.resources, found {len(runtimes)}"
                    )
                dp_ep_audit["ep_runtime_count"] = len(runtimes)
                dp_ep_audit["ep_zero_range_counts"] = [
                    len(rt.zero_ranges()) if hasattr(rt, "zero_ranges") else 0 for rt in runtimes
                ]
            driver = ReplayDriver(group, world_size=world_size)
            workload_summaries: dict[str, Any] = {}
            workload_traces: dict[str, Any] = {}
            for offset, (name, token_ids) in enumerate(prompts.items()):
                summary, trace, _ = driver.run_workload(
                    token_ids,
                    seed=args.seed + offset,
                    output_tokens=args.decode_tokens,
                    reuse_prefix=False,
                    poison=False,
                    capture_state=False,
                )
                workload_summaries[name] = summary
                workload_traces[name] = trace
            if len(prompts["long_prefill"]) > driver.layout.prefill_chunk:
                prefill_graphs = workload_summaries["long_prefill"]["prefill_graphs"]
                if not any(graph.startswith("prefill") for graph in prefill_graphs):
                    raise AssertionError(f"long_prefill did not invoke a non-terminal prefill chunk: {prefill_graphs}")
            poison_report = None
            inactive_report = None
            if role == "candidate":
                probe_name = "math" if "math" in prompts else next(iter(prompts))
                probe_tokens = prompts[probe_name]
                inactive_report = driver.inactive_row_check(probe_tokens, seed=args.seed + 500)
                driver.run_workload(probe_tokens, seed=args.seed + 501, output_tokens=2, reuse_prefix=True)
                clean_summary, _, clean_state = driver.run_workload(
                    probe_tokens, seed=args.seed + 502, output_tokens=args.decode_tokens,
                    reuse_prefix=True, poison=False, capture_state=True,
                )
                poison_summary, _, poison_state = driver.run_workload(
                    probe_tokens, seed=args.seed + 502, output_tokens=args.decode_tokens,
                    reuse_prefix=True, poison=True, capture_state=True,
                )
                if clean_summary["tokens"] != poison_summary["tokens"]:
                    raise AssertionError("scratch arena poisoning changed DP-EP sampled tokens")
                assert_same_tensors(clean_state, poison_state, "DP-EP scratch arena poisoning")
                poison_report = {"workload": probe_name, "tokens_equal": True, "state_equal": True}
    finally:
        for region in storage.host_regions:
            region.close()
    args.trace_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "role": role,
            "checkpoint_revision": checkpoint.revision,
            "snapshot": str(snapshot),
            "gpus": list(gpus),
            "dp_ep": bool(params.dp_ep),
            "max_concurrency": int(params.max_concurrency),
            "workloads": workload_traces,
        },
        args.trace_out,
    )
    write_json(
        args.output,
        {
            "timestamp_utc": utc(),
            "role": role,
            "gpus": list(gpus),
            "snapshot": str(snapshot),
            "checkpoint_revision": checkpoint.revision,
            "preparation": asdict(prep_config),
            "dp_ep_audit": dp_ep_audit,
            "inactive_row_check": inactive_report,
            "scratch_poison_check": poison_report,
            "requests": requests,
            "workloads": workload_summaries,
        },
    )


def main(raw_argv: list[str] | None = None) -> None:
    """Entry point coordinating isolated ``ep-ops`` and full-checkpoint DP-EP replay phases."""
    argv = list(sys.argv[1:] if raw_argv is None else raw_argv)
    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument("--gpus")
    known, _ = selection.parse_known_args(argv)
    gpus = parse_gpu_list(known.gpus) if known.gpus else None
    parser, _ = build_parser(world_size=None if gpus is None else len(gpus))
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"output path already exists: {args.output}")
    if args.save_reference is not None and args.reference_artifact is not None:
        parser.error("--save-reference cannot accompany --reference-artifact")
    if args.save_reference is not None and args.save_reference.exists():
        parser.error(f"reference output path already exists: {args.save_reference}")
    if args.max_hidden_rel_l2 is not None and (not (args.max_hidden_rel_l2 >= 0.0) or args.max_hidden_rel_l2 == float("inf")):
        parser.error("--max-hidden-rel-l2 must be a finite non-negative float")
    if args.min_hidden_cosine is not None and not (-1.0 <= args.min_hidden_cosine <= 1.0):
        parser.error("--min-hidden-cosine must lie in [-1.0, 1.0]")
    parity_gate: ModelParityGate | None = None
    if args.internal_role is None:
        try:
            parity_gate = resolve_model_parity_gate(
                mode=args.mode,
                max_hidden_rel_l2=args.max_hidden_rel_l2,
                min_hidden_cosine=args.min_hidden_cosine,
                record_only=args.record_only,
            )
        except ValueError as exc:
            parser.error(str(exc))
    if args.decode_tokens < 2:
        parser.error("--decode-tokens must be at least 2")
    if args.long_prompt_tokens < 1:
        parser.error("--long-prompt-tokens must be positive")
    from ignition.cli.config import Configuration

    from qualify.provenance import utc, write_json

    configuration = Configuration.load(args.config)
    selected_gpus = parse_gpu_list(args.gpus)
    if args.internal_role is not None:
        _run_model_role(args, configuration, selected_gpus, role=args.internal_role)
        return

    import torch

    capabilities = (
        tuple(SimpleNamespace(capability=torch.cuda.get_device_capability(i)) for i in range(len(selected_gpus)))
        if torch.cuda.is_available() and torch.cuda.device_count() >= len(selected_gpus)
        else ()
    )
    params = resolve_parameters(args, configuration, world_size=len(selected_gpus), require_dp_ep=True, gpus=capabilities)
    if not torch.cuda.is_available() or torch.cuda.device_count() < len(selected_gpus):
        raise RuntimeError(f"requested {len(selected_gpus)} GPU(s), found {torch.cuda.device_count()} visible CUDA device(s)")
    ep_spec = validate_ep_ops_spec(args, params, world_size=len(selected_gpus)) if args.mode in ("all", "ep-ops") else None
    ref_gpus = None
    if args.mode in ("all", "model"):
        parsed_ref = None if args.reference_gpus is None else parse_gpu_list(args.reference_gpus)
        validated_ref = validate_reference_plan(len(selected_gpus), parsed_ref, args.reference_artifact)
        ref_gpus = selected_gpus if (args.reference_artifact is None and validated_ref is None) else validated_ref

    report: dict[str, Any] = {
        "timestamp_utc": utc(),
        "mode": args.mode,
        "gpus": list(selected_gpus),
        "world_size": len(selected_gpus),
        "max_concurrency_per_rank": int(params.max_concurrency),
        "fleet_concurrency": int(params.max_concurrency) * len(selected_gpus),
        "ep_dispatch_codec": params.ep_dispatch_codec,
        "ep_combine_codec": params.ep_combine_codec,
        "ep_expert_layout": params.ep_expert_layout,
        "ep_hetero_recv_tokens": int(params.ep_hetero_recv_tokens),
        "ep_max_local_tokens": int(params.effective_ep_max_local_tokens(len(selected_gpus))),
        "dp_ep_narrow_max_fleet_concurrency": int(params.dp_ep_narrow_max_fleet_concurrency),
        "stream_overlap": bool(params.stream_overlap.enabled),
        "scope": "diagnostic Layer 2 replay and parity; not production HTTP serving throughput",
    }
    if ep_spec is not None:
        report["ep_ops"] = run_ep_ops_suite(ep_spec)
    if args.mode in ("all", "model"):
        with TemporaryDirectory(prefix="flare-dp-ep-model-") as temp_dir:
            scratch = Path(temp_dir)
            cand_json = scratch / "candidate.json"
            cand_trace_path = scratch / "candidate.pt"
            subprocess.run(
                build_model_subprocess_argv(
                    argv, role="candidate", gpus=selected_gpus, output_path=cand_json, trace_path=cand_trace_path,
                ),
                check=True,
            )
            if args.reference_artifact is not None:
                ref_summary = {"artifact": str(args.reference_artifact.resolve())}
                ref_trace_path = args.reference_artifact.resolve()
            else:
                ref_json = scratch / "reference.json"
                ref_trace_path = args.save_reference.resolve() if args.save_reference is not None else scratch / "reference.pt"
                assert ref_gpus is not None
                subprocess.run(
                    build_model_subprocess_argv(
                        argv, role="reference", gpus=ref_gpus, output_path=ref_json, trace_path=ref_trace_path,
                    ),
                    check=True,
                )
                ref_summary = json.loads(ref_json.read_text())
            cand_trace = torch.load(cand_trace_path, map_location="cpu", weights_only=True)
            ref_trace = torch.load(ref_trace_path, map_location="cpu", weights_only=True)
            parity = compare_model_traces(cand_trace, ref_trace)
            assert parity_gate is not None
            failures = (
                collect_model_parity_failures(
                    parity,
                    max_hidden_rel_l2=parity_gate.max_hidden_rel_l2,
                    min_hidden_cosine=parity_gate.min_hidden_cosine,
                )
                if parity_gate.enforced
                else []
            )
            model_passed: bool | None = (len(failures) == 0) if parity_gate.enforced else None
            report["model"] = {
                "candidate": json.loads(cand_json.read_text()),
                "reference": ref_summary,
                "parity": parity,
                "parity_gate": {
                    "enforced": parity_gate.enforced,
                    "record_only": parity_gate.record_only,
                    "max_hidden_rel_l2": parity_gate.max_hidden_rel_l2,
                    "min_hidden_cosine": parity_gate.min_hidden_cosine,
                    "all_tokens_equal": all(bool(entry["tokens_equal"]) for entry in parity.values()),
                    "passed": model_passed,
                    "failures": failures,
                },
                "reference_trace": str(ref_trace_path) if (args.reference_artifact or args.save_reference) else None,
            }
    if parity_gate is None:
        overall_passed: bool | None = True
        status = "passed"
        gate_enforced = True
        failure_count = 0
    elif parity_gate.record_only:
        overall_passed = None
        status = "recorded_only"
        gate_enforced = False
        failure_count = 0
    else:
        failure_count = len(report["model"]["parity_gate"]["failures"])
        overall_passed = failure_count == 0
        status = "passed" if overall_passed else "failed"
        gate_enforced = True
    report["passed"] = overall_passed
    report["status"] = status
    report["parity_gate_enforced"] = gate_enforced
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    summary = {
        "output": str(args.output),
        "mode": args.mode,
        "world_size": len(selected_gpus),
        "status": status,
        "parity_gate_enforced": gate_enforced,
        "passed": overall_passed,
    }
    if failure_count:
        summary["failure_count"] = failure_count
    print(json.dumps(summary), flush=True)
    if overall_passed is False:
        raise SystemExit(1)


if __name__ == "__main__":
    def _interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _interrupt)
    _apply_cli_environment(sys.argv[1:])
    main()
