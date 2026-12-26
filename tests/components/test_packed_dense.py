# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Check geometry and rejection before a model can publish packed weights."""

import pytest
import torch

from hyperflare_recipes.components.packed_dense import LAYOUTS, PackedMXFP8, accepts, pack_mxfp8


def test_weight_packing_requires_a_distinct_export():
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters, ParameterScope

    assert DeepSeek41Parameters().pack_dense_weights is None
    spec = DeepSeek41Parameters.__dataclass_fields__["pack_dense_weights"].metadata["ignition_param_spec"]
    assert spec.scope == ParameterScope.TARGET_WEIGHT
    assert spec.flag == "--pack-dense-mxfp8"
    assert spec.status_label(None) is None and spec.status_label("q-up")
    assert DeepSeek41Parameters(pack_dense_weights="q-up").pack_dense_weights == "q-up"
    for value in ("qkv-down", "output-down", "output-up", "shared-up", "qkv-down,q-up,output-up,output-down,shared-up"):
        assert DeepSeek41Parameters(pack_dense_weights=value).pack_dense_weights == value
    for invalid in (True, "", "q-up,", "q-up,q-up", "q-up,unknown", "unknown"):
        with pytest.raises(ValueError, match="pack-dense-mxfp8"):
            DeepSeek41Parameters(pack_dense_weights=invalid)


def test_storage_size():
    assert sum(layout.size for layout in LAYOUTS[:5]) * 40 == 5_480_120_320
    assert all(layout.size % 512 == 0 for layout in LAYOUTS)
    assert sum(x.inputs * x.outputs * 33 // 32 - x.size for x in LAYOUTS[:5]) * 40 == 715_980_800
    for full, shard in zip(LAYOUTS[1:5], LAYOUTS[5:], strict=True):
        assert full.outputs * full.inputs == 2 * shard.outputs * shard.inputs
        assert shard.inputs % shard.segment == 0


def test_compilation_namespace_uses_actual_packed_layers():
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.deepseek41.bootstrap import build_forward_namespace

    original = SimpleNamespace(attention={"q_b": object()})
    data = torch.empty(LAYOUTS[1].size, dtype=torch.uint8, device="meta")
    packed = SimpleNamespace(attention={"q_b": PackedMXFP8(data, 1)})
    weights = SimpleNamespace(layers=(original, original))
    assert "packed_query_layers" not in build_forward_namespace(weights, None)
    weights.layers = (original, packed)
    assert build_forward_namespace(weights, None)["packed_query_layers"] == (1,)
    weights.layers = (packed, original)
    assert build_forward_namespace(weights, None)["packed_query_layers"] == (0,)
    gate = PackedMXFP8(torch.empty(LAYOUTS[4].size, dtype=torch.uint8, device="meta"), 4)
    original.experts = SimpleNamespace(shared=SimpleNamespace(gate_up=gate))
    assert build_forward_namespace(weights, None)["packed_shared_layers"] == (1,)


@pytest.mark.parametrize("kind", range(len(LAYOUTS)))
def test_reject_partial_or_faulty_pack(kind):
    layout = LAYOUTS[kind]
    limit, count = layout.capacity, layout.blocks
    exact = [0, 0, 0, limit, limit * count, count, count]
    assert accepts(kind, exact)
    for index, replacement in enumerate([1, 1, 1, limit + 1, limit * count + 1, count - 1, count - 1]):
        planted = exact.copy()
        planted[index] = replacement
        assert not accepts(kind, planted)


@pytest.mark.parametrize("kind", range(len(LAYOUTS)))
def test_malformed_storage(kind):
    data = torch.empty(LAYOUTS[kind].size + 1, dtype=torch.uint8, device="meta")
    PackedMXFP8(data[:-1], kind)
    for malformed in (data, data[1:], data[:-1].view(2, -1), data[:-1].view(torch.int8)):
        with pytest.raises(ValueError, match="storage"):
            PackedMXFP8(malformed, kind)


def test_wrong_shape_or_type():
    values = torch.empty((128, 128), dtype=torch.float8_e4m3fn)
    scales = torch.empty(512, dtype=torch.uint8)
    assert pack_mxfp8(values, scales) is None
    for v, s in ((values.T, scales), (values, scales[1:]), (values.byte(), scales)):
        with pytest.raises(ValueError, match="contiguous"):
            pack_mxfp8(v, s)


def test_restored_guard_may_omit_the_packed_storage():
    """Ignition replaces unguarded fields by placeholders when it restores a guard."""
    packed = object.__new__(PackedMXFP8)
    placeholder = object()
    packed.__setstate__({"stored": placeholder, "kind": 1})
    assert packed.stored is placeholder and packed.kind == 1
