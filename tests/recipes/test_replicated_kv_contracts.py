# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for HistoryRegion.replicated declarations across MLA and MQA/GQA recipes."""

from types import SimpleNamespace

from google.protobuf.json_format import ParseDict
import pytest
import torch

from ignition.components.state import StateLayout
from ignition.preparation import runtime_core_pb2 as wire

from hyperflare_recipes.recipes.deepseek4 import contract as deepseek4_contract
from hyperflare_recipes.recipes.deepseek41 import contract as deepseek41_contract
from hyperflare_recipes.recipes.gemma4 import contract as gemma4_contract
from hyperflare_recipes.recipes.glm53 import contract as glm53_contract
from hyperflare_recipes.recipes.glm53.mla import MLAState
from hyperflare_recipes.recipes.glm54 import contract as glm54_contract
from hyperflare_recipes.recipes.glm54.state import LoopMLAState as Glm54LoopMLAState, MLAState as Glm54MLAState
from hyperflare_recipes.recipes.kimi3 import contract as kimi3_contract
from hyperflare_recipes.recipes.minimax_m3 import contract as minimax_m3_contract
from hyperflare_recipes.recipes.mistral5 import contract as mistral5_contract
from hyperflare_recipes.recipes.step5 import contract as step5_contract


def _roundtrip_regions(contract_dict):
    parsed = ParseDict(contract_dict, wire.ModelContract())
    reloaded = wire.ModelContract()
    reloaded.ParseFromString(parsed.SerializeToString())
    return {region.storage.buffer: region for region in reloaded.cache.regions}


def test_deepseek4_and_deepseek41_mark_paged_latent_regions_replicated():
    layout4 = StateLayout.from_specs([
        ("layer0.latent_page", (((64 * 584 + 575) // 576) * 576,), torch.uint8),
        ("layer0.index_page", (64 * 132,), torch.uint8),
        ("last_hidden", (4096,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    pool4 = SimpleNamespace(
        layout=layout4,
        pages={
            "layer0.latent_page": torch.zeros((2, ((64 * 584 + 575) // 576) * 576), dtype=torch.uint8),
            "layer0.index_page": torch.zeros((2, 64 * 132), dtype=torch.uint8),
        },
        config=SimpleNamespace(text={"compress_ratios": [4]}),
    )
    regions4 = _roundtrip_regions(
        deepseek4_contract.prepare({}, {}, pool4, page_tokens=256, draft_lag=0)
    )
    assert regions4["state_pool"].replicated is False
    assert regions4["cache.layer0.latent_page"].replicated is True
    assert regions4["cache.layer0.index_page"].replicated is True

    layout41 = StateLayout.from_specs([
        ("layer2.latent_page", (64 * 288,), torch.uint8),
        ("layer2.index_page", (64 * 68,), torch.uint8),
        ("last_hidden", (5120,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    pool41 = SimpleNamespace(
        layout=layout41,
        pages={
            "layer2.latent_page": torch.zeros((2, 64 * 288), dtype=torch.uint8),
            "layer2.index_page": torch.zeros((2, 64 * 68), dtype=torch.uint8),
        },
        config=SimpleNamespace(text={"compress_ratios": [0, 0, 2]}),
    )
    regions41 = _roundtrip_regions(
        deepseek41_contract.prepare({}, {}, pool41, page_tokens=128, draft_lag=0)
    )
    assert regions41["state_pool"].replicated is False
    assert regions41["cache.layer2.latent_page"].replicated is True
    assert regions41["cache.layer2.index_page"].replicated is True


def test_glm53_mla_regions_track_context_parallel_replication():
    layout = StateLayout.from_specs([
        ("layer1.latent_page", (4, 64, 528), torch.uint8),
        ("layer1.index_page", (64, 132), torch.uint8),
        ("last_hidden", (4096,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    mla_state = MLAState(
        cache=torch.zeros((2, 4, 64, 528), dtype=torch.uint8),
        index=SimpleNamespace(cache=torch.zeros((2, 64, 132), dtype=torch.uint8)),
    )
    layers = (SimpleNamespace(), mla_state)
    pool = SimpleNamespace(layout=layout)

    rep_buffers = {}
    rep_regions = glm53_contract.mla_history_regions(rep_buffers, layers, page_tokens=256, replicated=True)
    rep_wire = _roundtrip_regions(
        glm53_contract.prepare({}, rep_buffers, pool, page_tokens=256, draft_lag=1, regions=rep_regions)
    )
    assert rep_wire["state_pool"].replicated is False
    assert rep_wire["cache.1.latent"].replicated is True
    assert rep_wire["cache.1.index"].replicated is True

    dcp_buffers = {}
    dcp_regions = glm53_contract.mla_history_regions(dcp_buffers, layers, page_tokens=1024, replicated=False)
    dcp_wire = _roundtrip_regions(
        glm53_contract.prepare({}, dcp_buffers, pool, page_tokens=1024, draft_lag=1, regions=dcp_regions)
    )
    assert dcp_wire["cache.1.latent"].replicated is False
    assert dcp_wire["cache.1.index"].replicated is False

    with pytest.raises(ValueError, match="bool"):
        glm53_contract.mla_history_regions({}, layers, page_tokens=256, replicated=1)


def test_glm54_mla_regions_are_replicated_and_ring_swa_lives_in_state_pool():
    ring_layout = StateLayout.from_specs([
        ("layer0.latent_page", (64, 656), torch.uint8),
        ("layer0.index_page", (64, 132), torch.uint8),
        ("layer0.loop1.latent", (128, 656), torch.uint8),
        ("last_hidden", (6144,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    ring_layer = Glm54MLAState(
        cache=torch.zeros((2, 64, 656), dtype=torch.uint8),
        index=SimpleNamespace(cache=torch.zeros((2, 64, 132), dtype=torch.uint8)),
        loop=Glm54LoopMLAState(cache=torch.zeros((4, 128, 656), dtype=torch.uint8), ring_capacity=128),
    )
    ring_buffers = {}
    ring_regions = glm54_contract.mla_history_regions(
        ring_buffers, (ring_layer,), page_tokens=64, replicated=True, paged_swa=False
    )
    ring_wire = _roundtrip_regions(
        glm54_contract.prepare(
            {}, ring_buffers, SimpleNamespace(layout=ring_layout), page_tokens=64, draft_lag=1, regions=ring_regions
        )
    )
    assert ring_wire["state_pool"].replicated is False
    assert ring_wire["cache.0.latent"].replicated is True
    assert ring_wire["cache.0.index"].replicated is True
    assert "cache.0.loop1.latent" not in ring_wire

    paged_layer = Glm54MLAState(
        cache=torch.zeros((2, 64, 656), dtype=torch.uint8),
        index=SimpleNamespace(cache=torch.zeros((2, 64, 132), dtype=torch.uint8)),
        loop=Glm54LoopMLAState(cache=torch.zeros((2, 64, 656), dtype=torch.uint8), ring_capacity=0),
    )
    paged_buffers = {}
    paged_regions = glm54_contract.mla_history_regions(
        paged_buffers, (paged_layer,), page_tokens=64, replicated=True, paged_swa=True
    )
    paged_wire = _roundtrip_regions(
        glm54_contract.prepare(
            {}, paged_buffers, SimpleNamespace(layout=ring_layout), page_tokens=64, draft_lag=1, regions=paged_regions
        )
    )
    assert paged_wire["cache.0.loop1.latent"].replicated is True
    assert paged_wire["cache.0.loop1.latent"].kind == wire.PAGED_LATENT

    with pytest.raises(ValueError, match="bool"):
        glm54_contract.mla_history_regions({}, (ring_layer,), page_tokens=64, replicated=1)


def test_kimi3_regions_replicate_only_without_context_parallel():
    layout = StateLayout.from_specs([
        ("layer3.latent", (128 * 576,), torch.uint8),
        ("layer3.indexer", (128 * 132,), torch.uint8),
        ("draft0.latent", (128 * 576,), torch.uint8),
        ("last_hidden", (4096,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    pages = {
        "layer3.latent": torch.zeros((2, 128 * 576), dtype=torch.uint8),
        "layer3.indexer": torch.zeros((2, 128 * 132), dtype=torch.uint8),
        "draft0.latent": torch.zeros((2, 128 * 576), dtype=torch.uint8),
    }
    pool = SimpleNamespace(layout=layout, pages=pages)

    non_dcp = _roundtrip_regions(
        kimi3_contract.prepare({}, {}, pool, vocabulary=163840, page_tokens=128, vision=False)
    )
    assert non_dcp["state_pool"].replicated is False
    assert non_dcp["cache.layer3.latent"].replicated is True
    assert non_dcp["cache.layer3.indexer"].replicated is True
    assert non_dcp["cache.draft0.latent"].replicated is True

    dcp_by_page_tokens = _roundtrip_regions(
        kimi3_contract.prepare({}, {}, pool, vocabulary=163840, page_tokens=512, vision=False)
    )
    assert dcp_by_page_tokens["cache.layer3.latent"].replicated is False
    assert dcp_by_page_tokens["cache.layer3.indexer"].replicated is False
    assert dcp_by_page_tokens["cache.draft0.latent"].replicated is False

    explicit_false = _roundtrip_regions(
        kimi3_contract.prepare({}, {}, pool, vocabulary=163840, page_tokens=128, vision=False, replicated=False)
    )
    assert explicit_false["cache.layer3.latent"].replicated is False

    with pytest.raises(ValueError, match="bool"):
        kimi3_contract.prepare({}, {}, pool, vocabulary=163840, vision=False, replicated=1)


def test_mistral5_mqa_and_dsa_planes_are_replicated():
    layout = StateLayout.from_specs([
        ("block0.key", (64 * 256,), torch.uint8),
        ("block0.value", (64 * 256,), torch.uint8),
        ("block0.index_k", (64 * 132,), torch.uint8),
        ("mtp.key", (64 * 256 * 2,), torch.uint8),
        ("last_hidden", (4096,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    pool = SimpleNamespace(
        layout=layout,
        pages={
            "block0.key": torch.zeros((2, 64 * 256), dtype=torch.uint8),
            "block0.value": torch.zeros((2, 64 * 256), dtype=torch.uint8),
            "block0.index_k": torch.zeros((2, 64 * 132), dtype=torch.uint8),
            "mtp.key": torch.zeros((2, 64 * 256 * 2), dtype=torch.uint8),
        },
    )
    regions = _roundtrip_regions(mistral5_contract.prepare({}, {}, pool, include_vision=False))
    assert regions["state_pool"].replicated is False
    for name in ("cache.block0.key", "cache.block0.value", "cache.block0.index_k", "cache.mtp.key"):
        assert regions[name].replicated is True

    gqa_pool = SimpleNamespace(
        layout=layout,
        pages=pool.pages,
        config=SimpleNamespace(n_kv_heads=2),
    )
    gqa_regions = _roundtrip_regions(mistral5_contract.prepare({}, {}, gqa_pool, include_vision=False))
    assert gqa_regions["cache.block0.index_k"].replicated is True
    for name in ("cache.block0.key", "cache.block0.value", "cache.mtp.key"):
        assert gqa_regions[name].replicated is False

    # DCP shards every KV, indexer, and MTP plane per rank (page_tokens > 64 or replicated=False).
    dcp_regions = _roundtrip_regions(
        mistral5_contract.prepare({}, {}, pool, include_vision=False, page_tokens=128)
    )
    for name in ("cache.block0.key", "cache.block0.value", "cache.block0.index_k", "cache.mtp.key"):
        assert dcp_regions[name].replicated is False

    explicit_false = _roundtrip_regions(
        mistral5_contract.prepare({}, {}, pool, include_vision=False, replicated=False)
    )
    for name in ("cache.block0.key", "cache.block0.value", "cache.block0.index_k", "cache.mtp.key"):
        assert explicit_false[name].replicated is False

    with pytest.raises(ValueError, match="bool"):
        mistral5_contract.prepare({}, {}, pool, include_vision=False, replicated=1)


def test_gemma4_step5_and_minimax_m3_replicated_planes():
    g4_layout = StateLayout.from_specs([
        ("layer0.key", (128 * 512,), torch.uint8),
        ("layer1.key", (128 * 512,), torch.uint8),
        ("last_hidden", (3840,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    g4_pool = SimpleNamespace(
        layout=g4_layout,
        pages={
            "layer0.key": torch.zeros((2, 128 * 512), dtype=torch.uint8),
            "layer1.key": torch.zeros((2, 128 * 512), dtype=torch.uint8),
        },
    )
    g4_cfg = SimpleNamespace(layer_kv_heads=lambda layer: 1 if layer == 0 else 2)
    g4_regions = _roundtrip_regions(
        gemma4_contract.prepare({}, {}, g4_pool, vocabulary=262144, config=g4_cfg)
    )
    assert g4_regions["cache.layer0.key"].replicated is True
    assert g4_regions["cache.layer1.key"].replicated is False
    g4_default = _roundtrip_regions(gemma4_contract.prepare({}, {}, g4_pool, vocabulary=262144))
    assert g4_default["cache.layer0.key"].replicated is False

    s5_layout = StateLayout.from_specs([
        ("layer0.key", (128 * 192,), torch.uint8),
        ("layer0.index", (16 * 128,), torch.uint8),
        ("layer1.key", (128 * 2 * 192,), torch.uint8),
        ("last_hidden", (4096,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    s5_pool = SimpleNamespace(
        layout=s5_layout,
        pages={
            "layer0.key": torch.zeros((2, 128 * 192), dtype=torch.uint8),
            "layer0.index": torch.zeros((2, 16 * 128), dtype=torch.uint8),
            "layer1.key": torch.zeros((2, 128 * 2 * 192), dtype=torch.uint8),
        },
        config=SimpleNamespace(attention=lambda layer: SimpleNamespace(kv_heads=1 if layer == 0 else 2)),
    )
    s5_regions = _roundtrip_regions(step5_contract.prepare({}, {}, s5_pool, vocabulary=128000, mtp=False))
    assert s5_regions["cache.layer0.key"].replicated is True
    assert s5_regions["cache.layer0.index"].replicated is True
    assert s5_regions["cache.layer1.key"].replicated is False

    m3_layout = StateLayout.from_specs([
        ("layer0.key", (128 * 512,), torch.uint8),
        ("layer0.index", (128 * 64,), torch.uint8),
        ("last_hidden", (4096,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    m3_pool = SimpleNamespace(
        layout=m3_layout,
        pages={
            "layer0.key": torch.zeros((2, 128 * 512), dtype=torch.uint8),
            "layer0.index": torch.zeros((2, 128 * 64), dtype=torch.uint8),
        },
    )
    m3_regions = _roundtrip_regions(
        minimax_m3_contract.prepare({}, {}, m3_pool, vocabulary=200000, frontend=glm53_contract.FRONTEND)
    )
    assert m3_regions["cache.layer0.key"].replicated is False
    assert m3_regions["cache.layer0.index"].replicated is True


def test_glm54_dcp4_replicated_planes():
    from hyperflare_recipes.recipes.glm54 import contract as glm54_contract
    from hyperflare_recipes.recipes.glm54.state import IndexState, LoopMLAState, MLAState

    layer0 = MLAState(
        cache=torch.zeros((2, 64, glm54_contract.LATENT_RECORD_BYTES), dtype=torch.uint8),
        index=IndexState(
            cache=torch.zeros((2, 64, glm54_contract.INDEX_RECORD_BYTES), dtype=torch.uint8)
        ),
        loop=LoopMLAState(
            cache=torch.zeros((2, 128, glm54_contract.LATENT_RECORD_BYTES), dtype=torch.uint8),
            window_tokens=128,
            pages_per_slot=1,
            ring_capacity=128,
        ),
    )
    buffers: dict[str, torch.Tensor] = {}
    regions = glm54_contract.mla_history_regions(
        buffers,
        (layer0,),
        page_tokens=256,
        replicated=False,
        dcp_size=4,
    )
    by_buf = {region["storage"]["buffer"]: region for region in regions}
    assert by_buf["cache.0.latent"]["replicated"] is False
    assert by_buf["cache.0.latent"]["tokens_per_record"] == 4
    assert by_buf["cache.0.index"]["replicated"] is False
    assert by_buf["cache.0.index"]["tokens_per_record"] == 4

    with pytest.raises(ValueError, match="replicated=False"):
        glm54_contract.mla_history_regions(
            {},
            (layer0,),
            page_tokens=256,
            replicated=True,
            dcp_size=4,
        )


def test_ling33_replicated_kv_contract_tracks_dcp_sharding():
    from hyperflare_recipes.recipes.ling33 import contract as ling33_contract
    from hyperflare_recipes.recipes.ling33.pool import Ling33Pool

    pool = Ling33Pool.allocate(("kda", "csa_mla"), world_size=4, slots=2, pages=2, device="cpu")
    rep_regions = _roundtrip_regions(
        ling33_contract.prepare({}, {}, pool, page_tokens=256, replicated=True)
    )
    assert rep_regions["cache.1.latent"].replicated is True
    assert rep_regions["cache.1.index"].replicated is True
    dcp_regions = _roundtrip_regions(
        ling33_contract.prepare({}, {}, pool, page_tokens=1024, replicated=False)
    )
    assert dcp_regions["cache.1.latent"].replicated is False
    assert dcp_regions["cache.1.index"].replicated is False
