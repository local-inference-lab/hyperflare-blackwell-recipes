# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Check how projection instances choose short rows and own mutable counters."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import packed_output, packed_shared
from hyperflare_recipes.components.packed_dense import LAYOUTS, PackedMXFP8


def _operand(kind):
    return PackedMXFP8(torch.empty(LAYOUTS[kind].size, device="meta", dtype=torch.uint8), kind)


@pytest.fixture
def counters(monkeypatch):
    from ignition.preparation import persistent

    buffers = []

    def allocate(shape, dtype, device):
        buffers.append(torch.zeros(shape, dtype=dtype))
        return buffers[-1]

    monkeypatch.setattr(persistent, "persistent_zeros", allocate)
    return buffers


@pytest.mark.parametrize("groups,rows,short", [(8, 1, False), (8, 16, False), (4, 8, True), (4, 16, False),
                                               (8, 1, True), (8, 16, True), (8, 17, False)])
def test_output_gate_and_rotation(monkeypatch, counters, groups, rows, short):
    down, up = (2, 3) if groups == 8 else (6, 7)
    weights = SimpleNamespace(wo_a=_operand(down), wo_b=_operand(up), groups=groups, rank=1024, group_width=4096)
    direct = short and groups == 8
    first, second = SimpleNamespace(), SimpleNamespace()
    for projection in (first, second):
        packed_output.bind(projection, weights, split_angles=True, short_rows=short)
    assert len(counters) == (4 if direct else 0)
    if direct:
        assert len({x.data_ptr() for x in counters}) == 4
        assert all(x.dtype == torch.int32 and x.count_nonzero() == 0 for x in counters)
    inputs = torch.empty(rows, groups, 4096, device="meta", dtype=torch.bfloat16)
    scratch = torch.empty(rows * groups * 1024 * 2, device="meta", dtype=torch.uint8)
    output = torch.empty(rows, 5120, device="meta", dtype=torch.bfloat16)
    angles = torch.arange(32 * 64, dtype=torch.float32).view(32, 64)
    positions = torch.arange(rows).flip(0) % 3
    calls = []

    def record(x, weight, angle=None, **kwargs):
        calls.append((weight.kind, angle, kwargs))

    monkeypatch.setattr(packed_output, "project_bf16", record)
    packed_output.run_bf16(first, inputs, weights, positions, angles, output, scratch)
    assert [kind for kind, _, _ in calls] == [down, up]
    for i, (_, _, options) in enumerate(calls):
        assert options["short_rows"] == direct
        assert options["counts"] is (counters[i] if direct else None)
    if direct:
        assert calls[0][1] is angles
        assert torch.equal(calls[0][2]["positions"], positions)
    else:
        assert torch.equal(calls[0][1], angles.index_select(0, positions))
        assert calls[0][2]["positions"] is None


@pytest.mark.parametrize("kind,short", [(4, False), (4, True), (8, False), (8, True)])
def test_shared_default_keeps_existing_owner(monkeypatch, counters, kind, short):
    from b12x.preparation import types

    state = SimpleNamespace(config=SimpleNamespace(mode="a16"))
    monkeypatch.setattr(types, "require_prepared", lambda *args: state)
    width = LAYOUTS[kind].outputs
    original = torch.zeros(1, dtype=torch.int32)
    projection = SimpleNamespace(
        packed_shared=_operand(kind), plan=None, output_layout=((16, width), (width, 1), torch.bfloat16),
        encoded_layout=None, bias=None, activation_scale=None, short_rows=short, persistent_flags=original,
    )
    packed_shared.finalize(projection)
    selected = short and kind == 4
    assert len(counters) == int(selected)
    assert projection.persistent_flags is (counters[0] if selected else original)
    assert projection.shared_kind == (packed_shared.SHORT_DIRECT if selected else packed_shared.DIRECT)
    calls = []
    monkeypatch.setattr(torch.ops.flare, "packed_bf16_out", lambda *args: calls.append(args), raising=False)
    output = torch.empty((16, width), dtype=torch.bfloat16, device="meta")
    packed_shared.project(None, None, output, torch.empty(16), projection.shared_kind, 0, projection.persistent_flags)
    assert len(calls) == 1 and calls[0][-1] is (counters[0] if selected else None)
