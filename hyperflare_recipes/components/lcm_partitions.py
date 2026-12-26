# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Generic Heliopause LCM weight-partition annotation helpers shared across recipes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass

import torch

from ignition.preparation.rebuild_manifest import (
    CONTAINER_FIELDS,
    Opaque,
    PartitionPart,
    Partitioned,
    Replicated,
    annotate_partition,
    partition_dim0,
    partition_dim1,
)


def annotate_tree(
    value: object,
    spec: Replicated | Partitioned | Opaque,
    *,
    seen: set[int] | None = None,
) -> None:
    """Attach ``spec`` to every ``torch.Tensor`` reachable through declared weight containers."""
    if isinstance(value, torch.Tensor):
        annotate_partition(value, spec)
        return
    if value is None:
        return
    if seen is None:
        seen = set()
    obj_id = id(value)
    if obj_id in seen:
        return
    seen.add(obj_id)
    type_key = f"{type(value).__module__}.{type(value).__qualname__}"
    if type_key in CONTAINER_FIELDS:
        children = (getattr(value, name) for name in CONTAINER_FIELDS[type_key])
    elif isinstance(value, Mapping):
        children = (child for key, child in value.items() if isinstance(key, (str, int)))
    elif isinstance(value, (tuple, list)):
        children = iter(value)
    elif isinstance(value, torch.nn.Module):
        children = (
            *(value._parameters.values()),
            *(value._buffers.values()),
            *(value._modules.values()),
        )
    elif is_dataclass(value) and not isinstance(value, type):
        children = (getattr(value, f.name) for f in fields(value))
    else:
        return
    for child in children:
        annotate_tree(child, spec, seen=seen)


def partition_contiguous_bytes(
    tensor: torch.Tensor,
    lcm_shards: int,
    shard_indices: tuple[int, ...],
) -> Partitioned:
    """Build a contiguous physical-byte partition across ``shard_indices``."""
    count = len(shard_indices)
    total_bytes = tensor.numel() * tensor.element_size()
    if count <= 0 or total_bytes % count != 0:
        raise ValueError(f"tensor byte size {total_bytes} is not divisible by {count} shard indices")
    part_bytes = total_bytes // count
    return Partitioned(
        lcm_shards=lcm_shards,
        parts=tuple(
            PartitionPart(
                shard_index=shard_index,
                byte_offset=pos * part_bytes,
                outer_rows=1,
                outer_stride_bytes=part_bytes,
                atom_row_bytes=part_bytes,
            )
            for pos, shard_index in enumerate(shard_indices)
        ),
    )


def partition_2d(
    tensor: torch.Tensor,
    lcm_shards: int,
    shard_indices: tuple[int, ...],
    *,
    outer_rows: int,
) -> Partitioned:
    """Build a 2D physical-byte partition splitting each of ``outer_rows`` across ``shard_indices``."""
    count = len(shard_indices)
    total_bytes = tensor.numel() * tensor.element_size()
    if outer_rows <= 0 or total_bytes % outer_rows != 0:
        raise ValueError(f"tensor byte size {total_bytes} is not divisible by outer_rows={outer_rows}")
    outer_stride_bytes = total_bytes // outer_rows
    if count <= 0 or outer_stride_bytes % count != 0:
        raise ValueError(
            f"outer_stride_bytes {outer_stride_bytes} is not divisible by {count} shard indices"
        )
    atom_row_bytes = outer_stride_bytes // count
    return Partitioned(
        lcm_shards=lcm_shards,
        parts=tuple(
            PartitionPart(
                shard_index=shard_index,
                byte_offset=pos * atom_row_bytes,
                outer_rows=outer_rows,
                outer_stride_bytes=outer_stride_bytes,
                atom_row_bytes=atom_row_bytes,
            )
            for pos, shard_index in enumerate(shard_indices)
        ),
    )


def partition_segments_contiguous_bytes(
    tensor: torch.Tensor,
    lcm_shards: int,
    shard_indices: tuple[int, ...],
    *,
    segment_units: tuple[int, ...],
) -> Partitioned:
    """Partition concatenated leading-axis segments where each segment splits evenly across ``shard_indices``.

    Each segment emits one contiguous ``PartitionPart`` per shard index in increasing byte order so
    Heliopause pairs segment atoms across deployments by ``(view_name, shard_index, ordinal)``.
    """
    count = len(shard_indices)
    total_units = sum(segment_units)
    total_bytes = tensor.numel() * tensor.element_size()
    if count <= 0 or total_units <= 0 or total_bytes % total_units != 0:
        raise ValueError(
            f"tensor byte size {total_bytes} is incompatible with segment_units={segment_units}"
        )
    unit_bytes = total_bytes // total_units
    parts: list[PartitionPart] = []
    offset = 0
    for seg in segment_units:
        if seg <= 0 or seg % count != 0:
            raise ValueError(f"segment extent {seg} is not divisible by {count} shard indices")
        part_bytes = (seg // count) * unit_bytes
        for pos, shard_index in enumerate(shard_indices):
            parts.append(
                PartitionPart(
                    shard_index=shard_index,
                    byte_offset=offset + pos * part_bytes,
                    outer_rows=1,
                    outer_stride_bytes=part_bytes,
                    atom_row_bytes=part_bytes,
                )
            )
        offset += seg * unit_bytes
    return Partitioned(lcm_shards=lcm_shards, parts=tuple(parts))


def partition_prefix_with_replicated_tail(
    tensor: torch.Tensor,
    lcm_shards: int,
    shard_indices: tuple[int, ...],
    *,
    sharded_units: int,
    tail_units: int,
) -> Partitioned:
    """Partition a tensor with ``sharded_units`` split across ``shard_indices`` followed by ``tail_units`` replicated rows.

    The sharded prefix occupies ``shard_indices`` in ``0..lcm_shards - 1``; the replicated tail is
    emitted under the dedicated shared tail shard index ``lcm_shards`` (with
    ``Partitioned.lcm_shards = lcm_shards + 1``) on every deployment and rank. Every rank therefore
    compares the replicated tail under the exact same ``(view_name, Some(lcm_shards), 0)`` key in
    Heliopause divergence verification while deduplicating the tail into a single stored atom.
    """
    count = len(shard_indices)
    total_units = sharded_units + tail_units
    total_bytes = tensor.numel() * tensor.element_size()
    if count <= 0 or sharded_units <= 0 or tail_units <= 0 or sharded_units % count != 0:
        raise ValueError(
            f"invalid prefix/tail split ({sharded_units}, {tail_units}) for {count} shard indices"
        )
    if total_bytes % total_units != 0:
        raise ValueError(f"tensor byte size {total_bytes} is not divisible by {total_units} units")
    unit_bytes = total_bytes // total_units
    prefix_part_bytes = (sharded_units // count) * unit_bytes
    parts = [
        PartitionPart(
            shard_index=shard_index,
            byte_offset=pos * prefix_part_bytes,
            outer_rows=1,
            outer_stride_bytes=prefix_part_bytes,
            atom_row_bytes=prefix_part_bytes,
        )
        for pos, shard_index in enumerate(shard_indices)
    ]
    tail_bytes = tail_units * unit_bytes
    parts.append(
        PartitionPart(
            shard_index=lcm_shards,
            byte_offset=sharded_units * unit_bytes,
            outer_rows=1,
            outer_stride_bytes=tail_bytes,
            atom_row_bytes=tail_bytes,
        )
    )
    return Partitioned(lcm_shards=lcm_shards + 1, parts=tuple(parts))


def is_mxfp8_linear(linear: object) -> bool:
    """Return whether ``linear`` exposes an MXFP8 weight wrapper with ``values`` and ``scale_mma``."""
    rows = getattr(linear, "weight", None)
    return (
        rows is not None
        and isinstance(getattr(rows, "values", None), torch.Tensor)
        and isinstance(getattr(rows, "scale_mma", None), torch.Tensor)
    )


def is_valid_scale_mma(
    scale_mma: torch.Tensor,
    *,
    expected_m_tiles: int,
    expected_k_tiles: int,
) -> bool:
    """Verify ``scale_mma`` is the canonical ``[32, 4, m_tiles, 4, k_tiles, 1]`` view over ``[1, m_tiles, k_tiles, 32, 4, 4]``."""
    if scale_mma.ndim != 6:
        return False
    expected_shape = (32, 4, expected_m_tiles, 4, expected_k_tiles, 1)
    if tuple(scale_mma.shape) != expected_shape:
        return False
    expected_strides = (16, 4, expected_k_tiles * 512, 1, 512, expected_m_tiles * expected_k_tiles * 512)
    for size, actual, expected in zip(expected_shape, scale_mma.stride(), expected_strides, strict=True):
        if size > 1 and actual != expected:
            return False
    return scale_mma.element_size() == 1


def annotate_mxfp8_dim0(
    linear: object,
    lcm_shards: int,
    shard_indices: tuple[int, ...],
    *,
    unpadded: bool,
    full_m: int | None = None,
    validate_scale_mma: bool = False,
) -> None:
    """Attach row-sharded (dim 0) LCM partition descriptors to an MXFP8 linear weight."""
    rows = getattr(linear, "weight", linear)
    count = len(shard_indices)
    values = rows.values
    scale_rows = rows.scale_rows
    scale_mma = rows.scale_mma
    values_tiled = getattr(rows, "values_tiled", None)
    m_local = int(values.shape[0])
    k_local = int(values.shape[1])
    full_m_div = full_m is None or full_m % lcm_shards == 0
    if unpadded and values.is_contiguous() and full_m_div and m_local % count == 0:
        annotate_partition(values, partition_dim0(values, lcm_shards, shard_indices))
    else:
        annotate_partition(values, Opaque())
    if scale_rows is not None:
        if (
            unpadded
            and scale_rows.is_contiguous()
            and full_m_div
            and (scale_rows.numel() * scale_rows.element_size()) % count == 0
        ):
            annotate_partition(
                scale_rows,
                partition_contiguous_bytes(scale_rows, lcm_shards, shard_indices),
            )
        else:
            annotate_partition(scale_rows, Opaque())
    # Physical scale_mma storage is [1, m_tiles, k_tiles, 32, 4, 4] viewed as
    # [32, 4, m_tiles, 4, k_tiles, 1].
    if validate_scale_mma:
        m_tiles = m_local // 128
        k_tiles = (k_local + 127) // 128
        scale_mma_ok = (
            unpadded
            and (full_m is None or full_m % (lcm_shards * 128) == 0)
            and m_local % (128 * count) == 0
            and is_valid_scale_mma(scale_mma, expected_m_tiles=m_tiles, expected_k_tiles=k_tiles)
        )
    else:
        m_tiles = int(scale_mma.shape[2])
        scale_mma_ok = (
            unpadded
            and (full_m is None or full_m % (lcm_shards * 128) == 0)
            and m_local % 128 == 0
            and m_tiles % count == 0
        )
    if scale_mma_ok:
        annotate_partition(
            scale_mma,
            partition_contiguous_bytes(scale_mma, lcm_shards, shard_indices),
        )
    else:
        annotate_partition(scale_mma, Opaque())
    if values_tiled is not None:
        annotate_partition(values_tiled, Opaque())


def annotate_mxfp8_dim1(
    linear: object,
    lcm_shards: int,
    shard_indices: tuple[int, ...],
    *,
    unpadded: bool,
    full_k: int | None = None,
    expected_k: int | None = None,
    k_alignment: int = 128,
    validate_scale_mma: bool = False,
) -> None:
    """Attach column-sharded (dim 1) LCM partition descriptors to an MXFP8 linear weight.

    When ``full_k`` is supplied, ``full_k % (lcm_shards * k_alignment) == 0`` is enforced
    globally so narrower and wider TP ranks agree on ``Partitioned`` vs ``Opaque`` even
    when only the widest rank triggers ``k_alignment`` padding during MXFP8 packing.
    """
    if k_alignment <= 0:
        raise ValueError(f"k_alignment must be positive, got {k_alignment}")
    rows = getattr(linear, "weight", linear)
    count = len(shard_indices)
    values = rows.values
    scale_rows = rows.scale_rows
    scale_mma = rows.scale_mma
    values_tiled = getattr(rows, "values_tiled", None)
    m_rows, k_local = int(values.shape[0]), int(values.shape[1])
    in_features = int(getattr(linear, "in_features", k_local))
    padded_in_features = int(getattr(linear, "padded_in_features", k_local))
    is_unpadded = (
        unpadded
        and padded_in_features == in_features
        and k_local == in_features
        and (expected_k is None or k_local == expected_k)
        and (full_k is None or full_k % (lcm_shards * k_alignment) == 0)
    )
    if (
        is_unpadded
        and values.is_contiguous()
        and (full_k is None or full_k % lcm_shards == 0)
        and k_local % count == 0
    ):
        annotate_partition(values, partition_dim1(values, lcm_shards, shard_indices))
    else:
        annotate_partition(values, Opaque())
    if scale_rows is not None:
        # scale_rows has shape [1, m_rows, k_local // 32], row-major across m_rows rows.
        if (
            is_unpadded
            and scale_rows.is_contiguous()
            and (full_k is None or full_k % (lcm_shards * 32) == 0)
            and (scale_rows.numel() * scale_rows.element_size()) % (m_rows * count) == 0
        ):
            annotate_partition(
                scale_rows,
                partition_2d(scale_rows, lcm_shards, shard_indices, outer_rows=m_rows),
            )
        else:
            annotate_partition(scale_rows, Opaque())
    # Physical scale_mma storage is [1, m_tiles, k_tiles, 32, 4, 4] viewed as
    # [32, 4, m_tiles, 4, k_tiles, 1]. Splitting across ``count`` LCM shards along K must land
    # on whole 128-element MMA k_tiles so shards never bisect swizzled [32, 4, 4] scale tiles.
    if validate_scale_mma:
        m_tiles = (m_rows + 127) // 128
        k_tiles = k_local // 128
        scale_mma_ok = (
            is_unpadded
            and (full_k is None or full_k % (lcm_shards * 128) == 0)
            and k_local % (128 * count) == 0
            and is_valid_scale_mma(scale_mma, expected_m_tiles=m_tiles, expected_k_tiles=k_tiles)
        )
    else:
        m_tiles = int(scale_mma.shape[2])
        scale_mma_ok = (
            is_unpadded
            and (full_k is None or full_k % (lcm_shards * 128) == 0)
            and k_local % (128 * count) == 0
            and (scale_mma.numel() * scale_mma.element_size()) % (m_tiles * count) == 0
        )
    if scale_mma_ok:
        annotate_partition(
            scale_mma,
            partition_2d(scale_mma, lcm_shards, shard_indices, outer_rows=m_tiles),
        )
    else:
        annotate_partition(scale_mma, Opaque())
    if values_tiled is not None:
        annotate_partition(values_tiled, Opaque())


__all__ = [
    "annotate_mxfp8_dim0",
    "annotate_mxfp8_dim1",
    "annotate_tree",
    "is_mxfp8_linear",
    "is_valid_scale_mma",
    "partition_2d",
    "partition_contiguous_bytes",
    "partition_prefix_with_replicated_tail",
    "partition_segments_contiguous_bytes",
]
