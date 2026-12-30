# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct encoder MXFP8 operands from the resident decode partitions."""

from dataclasses import replace

import torch
from ignition.preparation.examples import declaration_tensor

from hyperflare_recipes.components.collectives import PreparedChunkedGatherShards

WEIGHT_GATHER_BUDGET_BYTES = 10 << 20
WEIGHT_GATHER_ROW_BYTES = 16
_DMA_FLAG_STRIDE = 128
_DMA_FLAG_SLOTS = 272
_DMA_SCRATCH_ALIGN = 256


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def weight_gather_transport_rows(world_size: int) -> int:
    """Derive 16-byte BF16 transport rows fitting inside the 10 MiB gather payload budget."""
    if type(world_size) is not int or world_size < 2:
        raise ValueError("weight_gather_transport_rows requires tensor-parallel world_size >= 2")
    rows = (WEIGHT_GATHER_BUDGET_BYTES // (WEIGHT_GATHER_ROW_BYTES * world_size)) * world_size
    if rows <= 0:
        raise ValueError(f"weight gather budget too small for world_size={world_size}")
    return rows


def weight_gather_slab_bytes(world_size: int) -> int:
    """Exact per-rank persistent IPC slab bytes for the explicit zero-rep DMA weight ring."""
    if type(world_size) is not int or world_size < 2:
        return 0
    rows = weight_gather_transport_rows(world_size)
    payload_bytes = rows * WEIGHT_GATHER_ROW_BYTES
    shard_capacity = _align_up((payload_bytes + world_size - 1) // world_size, _DMA_SCRATCH_ALIGN)
    flags_bytes = _DMA_FLAG_SLOTS * _DMA_FLAG_STRIDE
    counters_bytes = _align_up(3 * _DMA_FLAG_SLOTS * 4, _DMA_SCRATCH_ALIGN)
    header_bytes = _align_up(flags_bytes + counters_bytes, _DMA_SCRATCH_ALIGN)
    return header_bytes + 2 * (world_size - 1) * shard_capacity


def prefill_capacity_uses_dma(capacity: int, world_size: int, *, stream_overlap: bool) -> bool:
    """Return whether a prefill capacity satisfies DmaAllReduce shard alignment."""
    if capacity < 512 or world_size <= 1:
        return False
    align = world_size * 8
    if (capacity * 5120) % align != 0:
        return False
    if stream_overlap and capacity >= 1024 and capacity % 2 == 0:
        if ((capacity // 2) * 5120) % align != 0:
            return False
    return True


def has_zero_rep_attention_capacity(
    capacities,
    world_size: int,
    *,
    stream_overlap: bool = True,
) -> bool:
    """Return whether any capacity can run ordinary single-host DMA row-sharded prefill."""
    if world_size <= 1 or not stream_overlap:
        return False
    align = 2 * world_size * 128
    return any(
        cap >= 768
        and cap % align == 0
        and prefill_capacity_uses_dma(cap, world_size, stream_overlap=stream_overlap)
        for cap in capacities
    )


def _physical_planes(attention):
    # Flatten only after restoring the physical group and scale-tile order.
    for rows in (attention["q_b"].weight, attention["output"].wo_a, attention["output"].wo_b):
        values = rows.values
        yield values.permute(2, 0, 1) if values.ndim == 3 else values
        if rows.scale_rows is not None:
            yield rows.scale_rows
        yield rows.scale_mma.permute(5, 2, 4, 0, 1, 3)
    yield attention["sink"]


def _assemble(attention, planes, groups):
    """Join rank-major physical planes, excluding whole padded groups from the last rank."""
    q, out = attention["q_b"], attention["output"]
    local = out.groups
    if not local or out.rank % 128 or q.out_features % local or attention["sink"].numel() % local:
        raise ValueError("attention gather requires whole output groups and 128-column scale tiles")
    q_rows = q.out_features // local * groups
    k = out.rank * groups
    # The loader omits compact scales when the projection consumes only MMA tiles.
    planes = iter(planes)

    def unpack(rows):
        return next(planes), next(planes) if rows.scale_rows is not None else None, next(planes)

    qv, qr, qm = unpack(q.weight)
    av, ar, am = unpack(out.wo_a)
    bv, br, bm = unpack(out.wo_b)
    sink = next(planes)

    def columns(plane, width):
        # WO-B partitions K, not M. Interleave rank slices within each row (or MMA tile row).
        return plane.view(torch.uint8).transpose(0, 1).flatten(1, 2)[:, :width].contiguous().view(plane.dtype)

    def operand(rows, values, scales, mma):
        return replace(rows, values=values, scale_rows=scales,
                       scale_mma=mma.permute(3, 4, 1, 5, 2, 0), values_tiled=None)

    query = operand(q.weight, qv.flatten(0, 1)[:q_rows],
                    None if qr is None else qr.flatten(0, 2)[:q_rows].unsqueeze(0),
                    qm.flatten(0, 2)[:q_rows // 128].unsqueeze(0))
    a = operand(out.wo_a, av.flatten(0, 1)[:groups].permute(1, 2, 0),
                None if ar is None else ar.flatten(0, 1)[:groups], am.flatten(0, 1)[:groups])
    b = operand(out.wo_b, columns(bv, k),
                None if br is None else columns(br.squeeze(1), k // 32).unsqueeze(0),
                columns(bm.squeeze(1), k // 128).unsqueeze(0))
    return {
        "q_b_full": replace(q, weight=query, out_features=q_rows),
        "output_full": replace(out, wo_a=a, wo_b=b, groups=groups),
        "sink_full": sink.flatten()[:attention["sink"].numel() // local * groups],
    }


class PreparedAttentionGather:
    """One ordered set of byte-preserving gathers per layer, shared by both prefill halves."""

    def __init__(self, attention, groups, *, runtime, session, coordinator, name, examples):
        self.attention, self.groups, self.world = attention, groups, runtime.world_size
        local = attention["output"].groups
        if local != -(-groups // self.world):
            raise ValueError("local attention groups must match the padded tensor-parallel partition")
        self.parts = []
        for i, plane in enumerate(_physical_planes(attention)):
            if not plane.is_contiguous() or plane.nbytes % 16:
                raise ValueError("attention gather requires complete contiguous 16-byte weight planes")
            # BF16 is only the transport word. No FP8 values or scale bytes are converted.
            source = plane.view(torch.bfloat16).view(-1, 8)
            target = declaration_tensor(examples, "attention.gather", (self.world * source.shape[0], 8),
                                        source.dtype, source.device)
            gather = PreparedChunkedGatherShards(
                source, target, runtime=runtime, session=session, coordinator=coordinator,
                name=f"{name}.plane{i}", examples=examples).functional(session=session)
            self.parts.append((source, gather, plane.dtype, (self.world, *plane.shape)))
        self.layout = tuple((shape, dtype, tuple(gather.bounds)) for _, gather, dtype, shape in self.parts)

    def plans(self):
        return (part.plan for _, gather, _, _ in self.parts for part in gather.parts)

    def template(self, examples):
        # Share tuning storage only across identical plane layouts.
        key = ("attention.gather.template", self.layout, self.groups, self.parts[0][0].device)
        if examples is not None and key in examples:
            return examples[key]
        planes = [torch.zeros(shape, dtype=dtype, device=src.device) for src, _, dtype, shape in self.parts]
        template = _assemble(self.attention, planes, self.groups)
        if examples is not None:
            examples[key] = template
        return template

    def __call__(self, *, dependencies=()):
        planes = []
        for source, gather, dtype, shape in self.parts:
            result = gather(source, dependencies=dependencies)
            dependencies = (result,)
            planes.append(result.view(dtype).view(shape))
        return _assemble(self.attention, planes, self.groups)
