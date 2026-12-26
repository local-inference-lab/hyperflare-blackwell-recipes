# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Lossless target scales for the hybrid TrellisMX external pool."""

from dataclasses import replace

import torch

from ..trellis_moe_kernel import initialize
from .trellis import validate_layout


def _sections(rates, slots, rate_set):
    """Map every physical slot back to exactly one expert before copying any banks."""
    names = ("k2", "p25", "k3", "k4")
    if len(rates) != 384 or len(slots) != 384 or any(
        r not in range(len(names)) or names[r] not in rate_set for r in rates
    ):
        raise ValueError("Expected 384 hybrid TrellisMX rate and slot codes")
    for rate, name in enumerate(names):
        ordered = sorted((slots[e], e) for e, r in enumerate(rates) if r == rate)
        if any(s != i for i, (s, _) in enumerate(ordered)):
            raise ValueError(f"Non-contiguous or duplicate TrellisMX slots for {name}")
        if ordered:
            yield rate, name, [e for _, e in ordered]


def _derive(module, down, source, banks, layout, width, capacity):
    rows, cols, sections = (5120, width // 32, 384) if down else (width, 160, 768)
    device = source.device
    samples = torch.empty(rows * cols * sections, device=device, dtype=torch.int16)
    for rate, name, experts in layout:
        bank = banks[name]
        count = len(experts)
        tile = 2 * (16, 20, 24, 32)[rate]
        shape = (count, width // 16, 320, tile) if down else (2, count, 320, width // 16, tile)
        if tuple(bank.shape) != shape or bank.dtype != torch.int16:
            raise ValueError(f"Invalid {name} TrellisMX bank for {rows} by {cols} blocks")
        for part in range(1 if down else 2):
            weights = bank if down else bank[part]
            # The extent stores gate before up; CSF stores up before gate.
            ids = experts if down else [2 * e + 1 - part for e in experts]
            for start in range(0, count, 16):
                section = torch.tensor(ids[start:start + 16], dtype=torch.int32, device=device)
                batch = weights[start:start + 16].contiguous().view(torch.int32).to(device)
                module.read_bank(down, rate, batch, section, source, samples)

    pairs, exceptions, counts, used, entries, pos = module.fit(down, samples)
    ends = torch.cumsum(counts, 0, dtype=torch.int32)
    n = int(ends[-1].item())
    if (pos + 3 * n + 15) // 16 * 16 > capacity:
        raise ValueError(f"Derived TrellisMX prompt scales need {pos + 3 * n} bytes, capacity {capacity}")
    dictionary = torch.nonzero(used).flatten()
    if dictionary.numel() > 128:
        raise ValueError("Derived TrellisMX residuals exceed the seven-bit dictionary")
    codes = torch.full_like(used, -1)
    codes[dictionary] = torch.arange(dictionary.numel(), dtype=torch.int32, device=device)
    data = torch.zeros((entries + 2 * n + 15) // 16 * 16, device=device, dtype=torch.uint8)
    data[:8].view(torch.int64).fill_(n)
    data[16:16 + dictionary.numel()].copy_(dictionary)
    data[1024:1024 + pairs.nbytes].view(torch.int16).copy_(pairs)
    errors = module.store(down, samples, exceptions, ends, codes, data)
    if errors:
        raise ValueError(f"Derived TrellisMX table failed verification at {errors} blocks")
    return data.view(torch.int32), pos


def prepare_scales(p8, cache, buffers, banks, rates, slots, group):
    """Encode shard-local weights and share two private buffers across sequential prompt waves."""
    from ignition.preparation.persistent import persistent_copy
    from ignition.preparation.tensor_metadata import record_numeric_tensor

    from .packer import _tp_pad_1d

    validate_layout(p8)
    if cache is None:
        raise ValueError("Derived TrellisMX scales require a kernel cache")
    layout = list(_sections(rates.tolist(), slots.tolist(), p8.rate_set))
    module = initialize(str(cache.resolve()), p8.w13_stream.device.index, p8.world_size, True)
    sizes = (70, 42) if p8.world_size == 1 else (38, 24)
    for i, prefix in enumerate(("w13", "w2")):
        capacity = sizes[i] << 20
        source = getattr(p8, f"{prefix}_sfb")
        payload = getattr(p8, f"{prefix}_csf_payload")
        table, pos = _derive(module, bool(i), source, banks[i], layout, p8.intermediate, capacity)
        stored = persistent_copy(_tp_pad_1d(table, group))
        record_numeric_tensor(stored)
        setattr(p8, f"{prefix}_derived", stored)
        setattr(p8, f"{prefix}_pos", pos)
        if prefix not in buffers:
            empty = torch.zeros(capacity, device=source.device, dtype=torch.uint8)
            empty[:8].view(torch.int64).fill_(pos)
            buffers[prefix] = persistent_copy(empty)
        storage = buffers[prefix]
        scales = storage.view(torch.int32)
        setattr(p8, f"{prefix}_csf_payload", replace(payload, storage=storage))
        setattr(p8, f"{prefix}_sfb", scales)
        setattr(p8, f"{prefix}_scale_mx", scales)


@torch.library.custom_op("flare::trellis_expand_scales", mutates_args=("ids", "up", "down"))
def _expand(
    ids: torch.Tensor, rates: torch.Tensor, base13: torch.Tensor, base2: torch.Tensor,
    pool: torch.Tensor, limit: torch.Tensor | None, table13: torch.Tensor, table2: torch.Tensor,
    up: torch.Tensor, down: torch.Tensor, cache: str, world: int,
) -> None:
    initialize(cache, pool.device.index, world, True).expand(
        ids, rates, base13, base2, pool, limit, table13, table2, up, down,
    )


@_expand.register_fake
def _fake_expand(ids, rates, base13, base2, pool, limit, table13, table2, up, down, cache, world):
    pass


@torch.library.custom_op("flare::trellis_clear_scales", mutates_args=("up", "down"))
def _clear(
    after: torch.Tensor, up: torch.Tensor, down: torch.Tensor, pos13: int, pos2: int,
) -> None:
    # Preserve the external P8 attachment's exact idle payload, including its content digest.
    for buf, pos in ((up, pos13), (down, pos2)):
        buf.zero_()
        buf[:2].view(torch.int64).fill_(pos)


@_clear.register_fake
def _fake_clear(after, up, down, pos13, pos2):
    pass


def expand(rt, p8, ids):
    _expand(
        ids, p8.expert_rate, p8.w13_expert_base_upload, p8.w2_expert_base, p8.w13_stream,
        rt.trellis_pool_bytes, p8.w13_derived, p8.w2_derived, p8.w13_sfb, p8.w2_sfb, rt.cache_dir, p8.world_size,
    )
    return ids


def clear(p8, after):
    _clear(after, p8.w13_sfb, p8.w2_sfb, p8.w13_pos, p8.w2_pos)
