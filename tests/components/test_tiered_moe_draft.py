# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Directory, resident scale, and wave contracts for shared W4A8 draft experts."""

from dataclasses import replace
import struct

import pytest
import torch

from b12x.moe import fused_moe
from hyperflare_recipes.components.tiered_moe import macro
from hyperflare_recipes.components.tiered_moe.draft import (
    _write_segment,
    append_draft_directory,
    draft_inputs,
    draft_route_ids,
    draft_staging,
    draft_wave_rows,
)
from hyperflare_recipes.components.tiered_moe.packer import TrellisSlabLayout


def test_draft_directory_interleaves_planes_and_preserves_target(tmp_path):
    # Byte addresses make a misplaced plane or wrong layer observable without a model.
    offsets = torch.arange(6 * 2048, dtype=torch.int32).reshape(3, 2, 2048)
    drafts = tuple(_write_segment(tmp_path, layer[:, :1280].contiguous(), layer[:, 1280:].contiguous())
                   for layer in offsets)
    base = tmp_path / "directory.bin"
    target = b"".join(struct.pack("<IIQQ", 0, 0, 4096 * i, 4096) for i in range(6))
    base.write_bytes(target)
    segment = tmp_path / "target.bin"
    segment.write_bytes(bytes(6 * 4096))
    layout = TrellisSlabLayout(rate_set=("k2", "k4"), rate_bytes=(4096, 8192),
                                max_slab_bytes=8192, total_model_bytes=6 * 4096)

    def publish(paths=drafts, spec=layout):
        return append_draft_directory(base, (segment,), spec, paths, 1, 6)

    directory, paths, combined = publish()
    assert publish() == (directory, paths, combined)
    assert base.read_bytes() == target and directory.read_bytes().startswith(target)
    assert combined.total_model_bytes == 6 * (4096 + 8192)
    entries = list(struct.iter_unpack("<IIQQ", directory.read_bytes()))
    assert len(entries) == 12
    for e, (seg, reserved, start, size) in enumerate(entries[6:]):
        assert (seg, reserved, start, size) == (1 + e // 2, 0, (e % 2) * 8192, 8192)
        assert paths[seg].read_bytes()[start:start + size] == offsets[e // 2, e % 2].numpy().tobytes()
    with pytest.raises(ValueError, match="one directory row"):
        publish(paths=drafts[:2])
    with pytest.raises(ValueError, match="single-slab"):
        publish(spec=replace(layout, atoms_per_expert=2))
    with pytest.raises(ValueError, match="shared K4"):
        publish(paths=(*drafts[:2], segment))
    base.write_bytes(target[:-1])
    with pytest.raises(ValueError, match="directory size"):
        publish()


@pytest.mark.parametrize("classes", range(1, 9))
def test_draft_directory_uses_largest_extent(tmp_path, classes):
    sizes = tuple(4096 * n for n in range(1, classes + 1))
    names = tuple(str(size) for size in sizes[:-1]) + ("k4",)
    target = tmp_path / "target.bin"
    directory = tmp_path / "directory.bin"
    data = bytearray()
    entries = bytearray()
    for i in range(12):
        size = sizes[i % classes]
        entries.extend(struct.pack("<IIQQ", 0, 0, len(data), size))
        data.extend(bytes([i]) * size)
    target.write_bytes(data)
    directory.write_bytes(entries)
    layout = TrellisSlabLayout(sizes, max(sizes), len(data), rate_set=names)
    drafts = tuple(tmp_path / f"draft-{i}.bin" for i in range(3))
    for i, path in enumerate(drafts):
        path.write_bytes(bytes([i + 12]) * (4 * max(sizes)))
    combined, paths, plan = append_draft_directory(directory, (target,), layout, drafts, 1, 12)
    assert plan.total_model_bytes == sum(p.stat().st_size for p in paths)
    assert combined.read_bytes()[:len(entries)] == entries
    for i, record in enumerate(struct.iter_unpack("<IIQQ", combined.read_bytes()[len(entries):])):
        assert record == (1 + i // 4, 0, i % 4 * max(sizes), max(sizes))
    with pytest.raises(ValueError, match="K4"):
        append_draft_directory(directory, (target,), replace(layout, rate_set=names[:-1]), drafts, 1, 12)


def test_draft_route_translation_fullgraph():
    route = torch.compile(draft_route_ids, backend="eager", fullgraph=True)
    ids = torch.arange(-3, 387, dtype=torch.int32).reshape(-1, 3)
    counts = torch.tensor([ids.shape[0]], dtype=torch.int32)
    for layer in range(3):
        for rows in (len(ids), 8, 0):
            counts.fill_(rows)
            observed = route(ids, layer, 128, counts)
            reference = torch.tensor([
                [layer * 128 + e if i < rows and 0 <= e < 128 else -1 for e in row]
                for i, row in enumerate(ids.tolist())
            ], dtype=torch.int32)
            torch.testing.assert_close(observed, reference, atol=0, rtol=0)


def test_fullgraph_draft_inputs_keep_inactive_rows_out_of_demand():
    prepare = torch.compile(draft_inputs, backend="eager", fullgraph=True)
    ids = torch.arange(64 * 3, dtype=torch.int32).reshape(64, 3) % 128
    scores = torch.arange(ids.numel(), dtype=torch.float32).view_as(ids)
    source = torch.arange(64, dtype=torch.bfloat16).view(-1, 1)
    valid = torch.tensor([64], dtype=torch.int32)
    for active in (64, 13, 0):
        valid.fill_(active)
        x, mapped, w, pad = prepare(source, ids, scores, valid, layer=2, experts=128, rows=13)
        assert pad == 1 and x.shape[0] == mapped.shape[0] == w.shape[0] == 65
        assert torch.equal(mapped[:active], ids[:active] + 256)
        assert (mapped[active:] == -1).all()
        assert torch.equal(x[:-1], source) and torch.equal(w[:-1], scores)
        assert not x[-1].any() and not w[-1].any()


def test_draft_staging_and_both_prefill_banks_stay_outside_encoder_lease():
    slab = 17_694_720
    bypass = 96 * slab
    size = sum(macro.layout(131072))
    shadow = torch.empty(size, dtype=torch.uint8, device="meta")
    lease = macro.Lease(shadow, bypass_bytes=bypass)
    pool = shadow.new_empty(bypass + size)
    assert lease.view(pool).storage_offset() == bypass
    assert lease.view(pool).numel() == size
    with pytest.raises(ValueError, match="too small"):
        lease.view(pool[:-1])
    assert macro.Lease(shadow).view(pool).storage_offset() == macro.GUARD


@pytest.mark.parametrize("slots", [48, 96, 128, 256])
def test_draft_wave_bounds(slots):
    from math import prod

    sizes = tuple(
        4 * prod(shape(m, n))
        for shape in (fused_moe.w4a8_rp_shape, fused_moe.w4a8_sfb_shape)
        for m, n in ((4608, 5120), (5120, 2304))
    )
    assert sizes == (11_796_480, 5_898_240, 737_280, 368_640)
    slab = sum(sizes[:2])
    pool = torch.empty((slots, slab), dtype=torch.uint8, device="meta")
    capacity, views = draft_staging(pool, slots, sizes)
    end = 0
    for size, view in zip((*sizes, 4, 4, 4, 4), views, strict=True):
        assert view.storage_offset() * view.element_size() == end
        assert view.nbytes == capacity * size
        end += view.nbytes
    assert end <= (slots // 2) * slab < end + sum(sizes) + 16
    for rows in range(1, 113):
        step = draft_wave_rows(rows, capacity, 3)
        assert 1 <= step <= rows
        assert step * 3 <= capacity <= slots - slots // 2
        assert sum(min(step, rows - start) for start in range(0, rows, step)) == rows
    if slots == 96:
        assert capacity == 45
        assert [draft_wave_rows(n, capacity, 3) for n in (7, 14, 28, 64, 112)] == [7, 14, 14, 13, 14]
    with pytest.raises(ValueError, match="staging space"):
        draft_staging(pool[:1], slots, sizes)
    with pytest.raises(ValueError, match="wave geometry"):
        draft_wave_rows(7, 2, 3)
