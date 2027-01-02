# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from hyperflare_recipes.components.tiered_moe import (
    SizeClassLayout,
    TrellisSlabLayout,
    ops,
    trellismx_lcm_atom_bytes,
)
from hyperflare_recipes.components.tiered_moe.ops import _validate_size_classes


def _layout(sizes):
    ids = tuple(reversed(range(len(sizes))))
    return SizeClassLayout(
        sizes, max(sizes, default=0), sum(sizes),
        format_id="bvt33_pair8k",
        class_ids=ids,
        part_offsets=((0,) * len(ids), (1024,) * len(ids)),
        part_bytes=((1024,) * len(ids), (512,) * len(ids)),
    )


@pytest.mark.parametrize("count", (1, 4, 8))
def test_size_classes(count):
    sizes = tuple(4096 * (i + 1) for i in range(count))
    layout = _layout(sizes)
    assert layout.num_classes == count
    assert tuple(layout.rate_bytes[c] for c in layout.class_ids) == sizes[::-1]
    assert layout.max_slab_bytes == sizes[-1]


@pytest.mark.parametrize("sizes", [
    (), (0,), (-4096,), (4097,), (4096, 4096), (8192, 4096), tuple(range(4096, 40961, 4096)),
])
def test_invalid_slot_sizes(sizes):
    with pytest.raises(ValueError):
        _layout(sizes)


@pytest.mark.parametrize("changes", [
    dict(class_ids=(-1,)), dict(class_ids=(1,)), dict(class_ids=(False,)),
    dict(max_slab_bytes=8192), dict(total_model_bytes=4095), dict(format_id=""),
    dict(part_offsets=((-1,), (1024,))), dict(part_offsets=((0,), (512,))),
    dict(part_offsets=((0,), (4096,))), dict(part_offsets=((0,), ())),
    dict(part_bytes=((0,), (512,))), dict(part_bytes=((1024,),)),
])
def test_invalid_expert_descriptor(changes):
    with pytest.raises(ValueError):
        replace(_layout((4096,)), **changes)


@pytest.mark.parametrize("tp", (1, 2, 3, 4, 6))
def test_trellismx_gate_up_and_down_offsets(tp):
    rates = ("k2", "p25", "k3", "k4")
    sizes = tuple(
        trellismx_lcm_atom_bytes(rate, hidden=5120, global_intermediate=2304, lcm_shards=tp)[1]
        for rate in rates
    )
    layout = TrellisSlabLayout(sizes, max(sizes), sum(sizes), rate_set=rates, class_ids=(3, 0, 2, 1))
    assert layout.format_id == "trellismx"
    widths = tuple(sizes[c] // 3 for c in (3, 0, 2, 1))
    if tp == 1:
        assert widths == (5898240, 2949120, 4423680, 3686400)
    assert layout.part_offsets == ((0, 0, 0, 0), widths, tuple(2 * w for w in widths))
    assert layout.part_bytes == (widths,) * 3


def test_equal_slot_sizes_do_not_select_a_codec():
    sizes = (12288,)
    trellis = TrellisSlabLayout(sizes, 12288, 12288, class_ids=(0,))
    pair = _layout(sizes)
    assert trellis.rate_bytes == pair.rate_bytes
    assert trellis.part_offsets == ((0,), (4096,), (8192,))
    assert pair.part_offsets == ((0,), (1024,))
    assert trellis.format_id != pair.format_id
    assert not isinstance(pair, TrellisSlabLayout)


def test_validate_size_classes_rejects_strided_short_and_wrong_dtype():
    valid_ids = torch.tensor([0, 1, 0, 1], dtype=torch.int32)
    valid_bytes = torch.tensor([4096, 8192], dtype=torch.int64)
    _validate_size_classes(valid_ids, valid_bytes, 2, expected_experts=4)
    # Strided view [0, 3, 0, 0][::2] looks like [0, 0] in Python but linear CUDA indexing reads 0 and 3.
    strided = torch.tensor([0, 3, 0, 0], dtype=torch.int32)[::2]
    with pytest.raises(ValueError, match="contiguous"):
        _validate_size_classes(strided, valid_bytes, 2, expected_experts=2)
    # Short expert class table.
    with pytest.raises(ValueError, match="contiguous"):
        _validate_size_classes(valid_ids[:2], valid_bytes, 2, expected_experts=4)
    # Wrong dtypes and non-contiguous class_bytes.
    with pytest.raises(ValueError, match="contiguous"):
        _validate_size_classes(valid_ids.long(), valid_bytes, 2, expected_experts=4)
    with pytest.raises(ValueError, match="contiguous"):
        _validate_size_classes(valid_ids, valid_bytes.int(), 2, expected_experts=4)
    with pytest.raises(ValueError, match="contiguous"):
        _validate_size_classes(valid_ids, torch.tensor([4096, 0, 8192, 0], dtype=torch.int64)[::2], 2)


@pytest.fixture(params=["wait_and_bind_p8", "trellis_tiled_plan", "trellis_tiled_wave_prepare"])
def p8_dispatch(request, monkeypatch):
    lookup = Mock()
    monkeypatch.setattr(ops, "_kernel_mod", lookup)
    name = f"tiered_moe_{request.param}"
    op = getattr(torch.ops.flare, name)
    # Two layers of two experts. Only the class tables and slot count matter before dispatch.
    stub = torch.zeros(1)
    state = [stub] * 21
    state[2] = torch.zeros(4, dtype=torch.int32)
    args = dict(
        dir_meta=stub, state_reads=state, vram_slot_byte_off=stub,
        layer_w13_base_upload=stub, layer_w2_base=stub, layer=1, num_experts=2, cache_dir="unused",
    )
    if request.param != "trellis_tiled_plan":
        args.update(active_count=stub, active_reads=[stub] * 4)
    if request.param == "wait_and_bind_p8":
        args.update(local_ids_dep=stub, pred_order_dep=stub)
    else:
        args.update(
            route_ids=stub, route_weights=stub, num_valid_tokens=None, cold_experts=stub, cold_count=stub,
            wave_slots=stub, wave_comp=stub, wave_cookies=stub, wave_rslots=stub, ram_slot_byte_off=stub, wave_cap=2,
        )
        if request.param == "trellis_tiled_plan":
            args.update(out_pass0_ids=stub, out_pass0_weights=stub)
        else:
            args.update(order_dep=stub, out_wave_ids=stub, out_wave_weights=stub, active_flag=stub, wave_idx=0)
    return op, args, lookup, getattr(lookup.return_value, name)


@pytest.mark.parametrize("table", ["expert_rate_all", "rate_bytes"])
@pytest.mark.parametrize("defect", ["dtype", "ndim", "stride", "short"])
def test_p8_rejects_bad_size_tables_before_kernel_lookup(p8_dispatch, table, defect):
    op, args, lookup, _ = p8_dispatch
    args.update(
        expert_rate_all=torch.tensor([0, 1, 0, 1], dtype=torch.int32),
        rate_bytes=torch.tensor([12288, 24576], dtype=torch.int64),
    )
    valid = args[table]
    if defect == "dtype":
        args[table] = valid.float()
    elif defect == "ndim":
        args[table] = valid.unsqueeze(0)
    elif defect == "stride":
        args[table] = valid.repeat_interleave(2)[::2]
    else:
        args[table] = valid[:2] if table == "expert_rate_all" else valid[:0]
    with pytest.raises(ValueError, match="1 to 8" if not args[table].numel() else "contiguous") as exc:
        op(**args)
    lookup.assert_not_called()
    if defect == "stride":
        assert "stride (2,)" in str(exc.value)
        assert str(valid.dtype) in str(exc.value)


@pytest.mark.parametrize("count", [1, 2, 8])
def test_p8_accepts_valid_size_tables(p8_dispatch, count):
    op, args, lookup, kernel = p8_dispatch
    ids = torch.arange(4, dtype=torch.int32) % count
    sizes = torch.arange(1, count + 1, dtype=torch.int64) * 12288
    op(**args, expert_rate_all=ids, rate_bytes=sizes)
    lookup.assert_called_once_with("unused")
    kernel.assert_called_once()


def test_trellis_layout_revalidation_rejects_invalid_fallback():
    bad_slot = TrellisSlabLayout((4096,), 4096, 4096)
    with pytest.raises(ValueError, match="three equal streams"):
        replace(bad_slot, class_ids=(0,))
    bad_total = TrellisSlabLayout((12288,), 12288, 1)
    with pytest.raises(ValueError, match="total_model_bytes"):
        replace(bad_total, class_ids=(0,))
