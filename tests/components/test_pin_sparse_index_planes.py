# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Sparse KV residency through the recipe allocators and Ignition's dynamic regions."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.paged_state import PagedStateStorage
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.components.state import StateLayout
from ignition.preparation import core_storage, persistent, storage_views, virtual_storage


@pytest.fixture(params=[core_storage.CoreStorage, virtual_storage.VirtualStorage])
def storage(request, monkeypatch):
    """Run device_allocate unchanged, using a CPU arena for CUDA reservations and views."""
    arena = torch.empty(16 << 20, dtype=torch.uint8, device="cpu")
    cursor = arena.data_ptr()

    def reserve(operation, address, extent, *args):
        nonlocal cursor
        assert operation == "cuMemAddressReserve"
        address._obj.value = cursor
        cursor += extent.value

    def region(cuda, address, nbytes, device):
        return SimpleNamespace(address=address, nbytes=nbytes)

    def tensor_from_pointer(address, *, shape, dtype, device, nbytes):
        return arena.narrow(0, address - arena.data_ptr(), nbytes).view(dtype).view(shape)

    def device_scope(ordinal):
        assert ordinal == store.device
        return nullcontext()

    monkeypatch.setattr(core_storage, "DeviceRegion", region)
    monkeypatch.setattr(virtual_storage, "DeviceRegion", region)
    monkeypatch.setattr(persistent, "tensor_from_pointer", tensor_from_pointer)
    monkeypatch.setattr(storage_views, "tensor_from_pointer", tensor_from_pointer)
    store = request.param.__new__(request.param)
    store.device = 0
    store.cuda = SimpleNamespace(call=reserve)
    store.granularity = 256
    store.dynamic_regions = []
    if isinstance(store, core_storage.CoreStorage):
        store.DEVICE_BASE = store._device_cursor = cursor
        store.RESERVATION_BYTES = arena.nbytes
    else:
        monkeypatch.setattr(torch.cuda, "device", device_scope)
    return store


def _pool_args(storage):
    return dict(slots=2, pages=2, device="cpu", storage=storage, maximum_pages=5, maximum_rows=3)


def _assert_planes(storage, *, pinned, spillable):
    pages = [r for r in storage.dynamic_regions if r.group == "KV_PAGES"]
    assert {r.name for r in pages if r.pin_in_device is True} == pinned
    assert {r.name for r in pages if r.pin_in_device is False} == spillable
    assert len(pages) == len(pinned) + len(spillable)
    for region in storage.dynamic_regions:
        if region.group == "STATE_ROWS":
            assert region.pin_in_device is False
        else:
            assert region.group == "KV_PAGES"
            assert region.maximum == 5
            # Pinning changes serving residency, not the two-page preparation working set.
            granule = storage.granularity
            assert region.nbytes == -(-2 * region.unit_bytes // granule) * granule


def _shared_planes(pool, storage):
    names = []

    def share_regions(group, regions):
        names.extend(r.name for r in regions)
        return [(r.address, r.address) for r in regions]

    storage.peer_storage = SimpleNamespace(share_regions=share_regions)
    pool.share_pages(storage, group=None)
    return names


_SPECS = (("scores", (256,)), ("payload", (512,)), ("other.index", (256,)))


def _layout(specs):
    regions = [(name, shape, torch.uint8) for name, shape in specs]
    regions.append(("consumed_tokens", (1,), torch.int64))
    return StateLayout.from_specs(regions)


def test_explicit_page_names_control_residency_for_one_shot_specs(storage):
    pool = PagedStateStorage.allocate(_layout(_SPECS), iter(_SPECS), pinned_pages=("scores",), **_pool_args(storage))
    _assert_planes(storage, pinned={"scores"}, spillable={"payload", "other.index"})
    assert pool.memory_capacity.tolist() == [2, 2]
    assert pool.reserved_backing.data_ptr() == pool.backing.data_ptr()
    assert pool.reserved_backing.shape == (3, pool.layout.row_bytes)
    for name, shape in _SPECS:
        assert pool.pages[name].shape == (5, *shape)
        assert pool.pages[name][0].nbytes == pool.layout.region(name).nbytes


@pytest.mark.parametrize("names", [
    ("scores", "missing"), ("consumed_tokens",), ("scores", "scores"), ("",), (1,), ([],),
    "scores", b"scores", {"scores": True}, None, False,
])
def test_invalid_pins_fail_before_allocating_continuations_or_pages(storage, names):
    with pytest.raises(ValueError, match="pinned_pages"):
        PagedStateStorage.allocate(_layout(_SPECS), iter(_SPECS), pinned_pages=names, **_pool_args(storage))
    assert storage.dynamic_regions == []


def test_legacy_allocator_accepts_unpinned_pages_but_cannot_discard_pins(storage):
    def allocate(name, shape, dtype, *, group, maximum, units):
        return storage.device_allocate(name, shape, dtype, group=group, maximum=maximum, units=units)

    legacy = SimpleNamespace(device_allocate=allocate, dynamic_regions=storage.dynamic_regions)
    PagedStateStorage.allocate(_layout(_SPECS), _SPECS, **_pool_args(legacy))
    _assert_planes(storage, pinned=set(), spillable={"scores", "payload", "other.index"})
    with pytest.raises(TypeError, match="pin_in_device"):
        PagedStateStorage.allocate(_layout(_SPECS), _SPECS, pinned_pages=["scores"], **_pool_args(legacy))


@pytest.mark.parametrize("recipe,pinned,spillable", [
    ("deepseek41", {f"layer{i}.index_page" for i in (2, 8, 14, 20)},
     {f"layer{i}.latent_page" for i in (2, 8, 14, 20)}),
    ("deepseek4", {"layer2.index_page", "layer4.index_page"},
     {"layer2.latent_page", "layer3.latent_page", "layer4.latent_page"}),
    ("step5", {"layer0.index"}, {"layer0.key", "layer0.value"}),
    ("qwen38_dense", set(), {"layer1.key", "layer1.value"}),
])
def test_paged_pools_pin_only_physical_index_planes(storage, recipe, pinned, spillable):
    from tests.recipes.test_preparation_state_backing_cuda import pool_factory

    allocate, _ = pool_factory(recipe)
    pool = allocate(**_pool_args(storage))
    _assert_planes(storage, pinned=pinned, spillable=spillable)
    assert set(pool.pages) == pinned | spillable


def test_deepseek41_reference_cache_pins_shared_index_once(storage):
    from hyperflare_recipes.recipes.deepseek41.reference_cache import (
        ReferenceCacheLayout, ReferenceCacheStorage, ReferenceLayerCache,
    )

    specs = (("layer0.latent_page", (128 * 288,)), ("layer0.index_page", (128 * 68,)))
    layer = ReferenceLayerCache(None, "layer0.latent_page", None, "layer0.index_page", None, 1, 288, 68)
    geometry = ReferenceCacheLayout(_layout(specs), specs, (layer, layer), 128, 1, 128)
    ReferenceCacheStorage.allocate(geometry, **_pool_args(storage))
    _assert_planes(storage, pinned={"layer0.index_page"}, spillable={"layer0.latent_page"})


@pytest.mark.parametrize("mtp", [False, True])
def test_glm_index_residency_and_latent_peer_sharing(storage, monkeypatch, mtp):
    from hyperflare_recipes.recipes.glm53.pool import ContinuationPool

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (8 << 20, 8 << 20))
    placement = {"virtual": storage} if isinstance(storage, virtual_storage.VirtualStorage) else {"storage": storage}
    pool = ContinuationPool.allocate(("linear_attention", "indexed_attention"), 4, 2, 2, "cpu",
                                     mtp=mtp, maximum_pages=5, context_ranks=2, **placement)
    pinned, spillable = {"kv-1-index"}, {"kv-1-latent"}
    if mtp:
        pinned.add("kv-draft-index")
        spillable.add("kv-draft-latent")
    _assert_planes(storage, pinned=pinned, spillable=spillable)
    assert _shared_planes(pool, storage) == ["kv-1-latent"]


@pytest.mark.parametrize("dsa", [False, True])
def test_kimi_target_and_full_context_draft_pages(storage, dsa):
    from hyperflare_recipes.recipes.kimi3.config import DSAConfig, ModelConfig
    from hyperflare_recipes.recipes.kimi3.pool import ContinuationPool
    from hyperflare_recipes.recipes.kimi31.dspark_config import DSparkConfig

    config = ModelConfig(dict(hidden_size=128, num_hidden_layers=2, linear_attn_config=dict(num_heads=16, kda_layers=[1])),
                         {}, dsa=DSAConfig(32, 128, 2048, (2,)) if dsa else None,
                         draft=DSparkConfig({"num_hidden_layers": 2}) if dsa else None)
    pool = ContinuationPool.for_model(config, 16, **_pool_args(storage))
    _assert_planes(storage, pinned={"layer1.indexer"} if dsa else set(),
                   spillable={"layer1.latent", "draft0.latent", "draft1.latent"} if dsa else {"layer1.latent"})
    assert _shared_planes(pool, storage) == ["layer1.latent"]


def test_qsa_target_and_mtp_pin_only_compressed_selector_keys(storage):
    from hyperflare_recipes.recipes.qwen38.attention import QSAState

    for prefix in ("kv-3-", "kv-48-"):
        state = QSAState.allocate(pages=1, slots=2, device=torch.device("cpu"), draft_tokens=5)
        resized = state.resize_pages_for_preparation(5, storage=storage, prefix=prefix, backed_pages=2)
        assert resized.raw_k_ring is state.raw_k_ring
        assert resized.compressed_k_cache.shape == (5, 16, 128)
        assert resized.compressed_k_cache.dtype == torch.bfloat16
    _assert_planes(storage, pinned={"kv-3-selector", "kv-48-selector"},
                   spillable={"kv-3-key", "kv-3-value", "kv-48-key", "kv-48-value"})


@pytest.mark.parametrize("first_sparse", [0, 1])
def test_minimax_only_sparse_target_layers_have_pinned_indexes(storage, first_sparse):
    from hyperflare_recipes.recipes.minimax_m3.config import ModelConfig
    from hyperflare_recipes.recipes.minimax_m3.draft import DraftConfig
    from hyperflare_recipes.recipes.minimax_m3.pool import ContinuationPool
    from tests.recipes.test_minimax_m3 import configuration

    # The checkpoint loader requires all-sparse targets. Exercise the pool's dense branch independently.
    text = configuration()["text_config"]
    text["sparse_attention_config"]["sparse_attention_freq"] = [first_sparse, 1]
    draft = DraftConfig(dict(num_hidden_layers=1, sliding_window=128, num_key_value_heads=4, head_dim=128), {}, (0,))
    config = ModelConfig(text, {}, {}, target_layers=(0,), draft=draft)
    pool = ContinuationPool.for_model(config, TensorParallelShard(0, 4), **_pool_args(storage))
    _assert_planes(storage, pinned={"layer0.index", "layer1.index"} if first_sparse else {"layer1.index"},
                   spillable={"layer0.key", "layer0.value", "layer1.key", "layer1.value"})
    assert pool.region("draft0.key").shape == pool.region("draft0.value").shape == (2, 128, 1, 128)
