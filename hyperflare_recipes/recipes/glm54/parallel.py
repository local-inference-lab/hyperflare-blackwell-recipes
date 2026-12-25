# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PyTorch-free TP geometry helpers for GLM-5.4, including uniform zero-padded TP9."""

from __future__ import annotations

from hyperflare_recipes.components.parallel import TensorParallelShard

SUPPORTED_WORLD_SIZES = (1, 2, 4, 8, 9)
NUM_ATTENTION_HEADS = 64
DENSE_INTERMEDIATE_SIZE = 12288
MOE_INTERMEDIATE_SIZE = 2048


def _require_world_size(world_size: int) -> None:
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"GLM-5.4 requires world_size in {SUPPORTED_WORLD_SIZES}, got {world_size!r}"
        )


def local_attention_heads(world_size: int, num_heads: int = NUM_ATTENTION_HEADS) -> int:
    """Uniform per-rank MLA head count (8 for TP8 and zero-padded TP9)."""
    _require_world_size(world_size)
    if num_heads % world_size == 0:
        return num_heads // world_size
    if world_size == 9 and num_heads == 64:
        return 8
    raise ValueError(f"unsupported attention head count {num_heads} for world_size={world_size}")


def attention_head_partition(
    shard: TensorParallelShard,
    num_heads: int = NUM_ATTENTION_HEADS,
) -> tuple[int, int, int]:
    """Return ``(first_head, last_head, padded_local_heads)`` for this TP rank.

    For TP9 on 64 heads: Rank 0 owns real heads ``[0, 8)`` and Ranks 1..8 own
    7 real heads each ``[8 + 7*(r-1), 8 + 7*r)`` with slot 7 zero-padded so
    every rank executes uniform ``H=8`` MLA kernels with exact 0-ULP parity.
    """
    _require_world_size(shard.world_size)
    if num_heads % shard.world_size == 0:
        first, last = shard.partition(num_heads)
        return first, last, last - first
    if shard.world_size == 9 and num_heads == 64:
        if shard.rank == 0:
            return 0, 8, 8
        first = 8 + 7 * (shard.rank - 1)
        return first, first + 7, 8
    raise ValueError(f"unsupported attention head count {num_heads} for world_size={shard.world_size}")


def local_dense_intermediate(
    world_size: int,
    intermediate_size: int = DENSE_INTERMEDIATE_SIZE,
) -> int:
    """Uniform per-rank dense MLP intermediate width (128-aligned 1408 for TP9)."""
    _require_world_size(world_size)
    if intermediate_size <= 0:
        raise ValueError(f"dense intermediate_size must be positive, got {intermediate_size}")
    if intermediate_size % (world_size * 32) == 0:
        return intermediate_size // world_size
    if world_size == 9:
        return -(-intermediate_size // (world_size * 128)) * 128
    raise ValueError(
        f"GLM-5.4 dense intermediate_size ({intermediate_size}) must divide by world_size*32 ({world_size * 32})"
    )


def dense_intermediate_partition(
    shard: TensorParallelShard,
    intermediate_size: int = DENSE_INTERMEDIATE_SIZE,
) -> tuple[int, int, int]:
    """Return ``(first, last, padded_width)`` for dense MLP layers 0..2.

    For TP9 on 12,288 channels: Ranks 0..7 own 1,408 real channels each and
    Rank 8 owns ``[11264, 12288)`` (1,024 real + 384 zero-padded).
    """
    padded = local_dense_intermediate(shard.world_size, intermediate_size)
    if intermediate_size % (shard.world_size * 32) == 0:
        first, last = shard.partition(intermediate_size, alignment=32)
        return first, last, padded
    first = min(shard.rank * padded, intermediate_size)
    last = min((shard.rank + 1) * padded, intermediate_size)
    if last <= first:
        raise ValueError(f"empty dense intermediate partition on rank {shard.rank}")
    return first, last, padded


def local_moe_intermediate(
    world_size: int,
    intermediate_size: int = MOE_INTERMEDIATE_SIZE,
) -> int:
    """Uniform per-rank MoE/shared intermediate width (256 for TP8 and zero-padded TP9)."""
    _require_world_size(world_size)
    if intermediate_size <= 0 or intermediate_size % 32 != 0:
        raise ValueError(f"MoE intermediate_size must be a positive multiple of 32, got {intermediate_size}")
    if intermediate_size % (world_size * 32) == 0:
        return intermediate_size // world_size
    if world_size == 9:
        groups = intermediate_size // 32
        base, extra = divmod(groups, world_size)
        return (base + (1 if extra else 0)) * 32
    raise ValueError(
        f"GLM-5.4 MoE intermediate_size ({intermediate_size}) must divide by world_size*32 ({world_size * 32})"
    )


def moe_intermediate_partition(
    shard: TensorParallelShard,
    intermediate_size: int = MOE_INTERMEDIATE_SIZE,
) -> tuple[int, int, int]:
    """Return ``(first, last, padded_width)`` for routed, shared, and MTP MoE layers.

    For TP9 on 2,048 channels (64 groups of 32): Rank 0 owns ``[0, 256)``
    (256 real) and Ranks 1..8 own ``[256 + 224*(r-1), 256 + 224*r)``
    (224 real + 32 zero-padded) so every boundary is 32-aligned for NVFP4/CSF
    and every rank executes identical ``I=256`` kernels with exact 0-ULP parity.
    """
    padded = local_moe_intermediate(shard.world_size, intermediate_size)
    if intermediate_size % (shard.world_size * 32) == 0:
        first, last = shard.partition(intermediate_size, alignment=32)
        return first, last, padded
    groups = intermediate_size // 32
    base, extra = divmod(groups, shard.world_size)
    if base <= 0:
        raise ValueError(f"MoE intermediate_size ({intermediate_size}) too small for world_size={shard.world_size}")
    if shard.rank < extra:
        g0 = shard.rank * (base + 1)
        g1 = g0 + base + 1
    else:
        g0 = extra * (base + 1) + (shard.rank - extra) * base
        g1 = g0 + base
    return g0 * 32, g1 * 32, padded


def glm54_prefill_capacities(chunk_size: int, world_size: int) -> tuple[int, ...]:
    """Prefill graph capacity ladder; 192- and 3840-wave-aligned for TP9 multi-wave DMA."""
    if world_size != 9:
        from ignition.components.capacity import prefill_capacities

        return prefill_capacities(chunk_size)
    ladder = (192, 384, 768, 1536, 3840, 7680, 15360, 30720)
    capacities = [cap for cap in ladder if cap < chunk_size]
    return (*capacities, chunk_size)


def glm54_scored_prefill_capacities(chunk_size: int, world_size: int) -> tuple[int, ...]:
    """Scored-prefill graph capacity ladder aligned to 192 and 3840-wave boundaries for TP9."""
    if world_size != 9:
        from hyperflare_recipes.components.prompt_logprobs import scored_prefill_capacities

        return scored_prefill_capacities(chunk_size)
    ladder = (192, 768, 3840, 7680, 15360, 30720)
    capacities = [cap for cap in ladder if cap < chunk_size]
    return (*capacities, chunk_size)
