# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Heterogeneous physical records behind a shared logical page identity."""

from dataclasses import replace

import pytest
import torch

from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation import contract as c
from hyperflare_recipes.recipes.deepseek41.config import ModelConfig
from hyperflare_recipes.recipes.deepseek41.pool import (
    ContinuationPool,
    INTERLEAVED_KV_PLANE_ALIGNMENT,
    INTERLEAVED_KV_SLAB_NAME,
    PAGE_TOKENS,
    continuation_layout,
    interleaved_page_layout,
    page_bytes,
    page_specs,
)
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE


def config():
    return ModelConfig({
        "num_hidden_layers": 40, "hidden_size": 5120, "sliding_window": 128,
        "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
        "kv_source_layer_ids": [2, 8, 14, 20],
        "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
    }, {})


def test_shared_sources_preserve_compression_geometry():
    model = config()
    assert model.source(0) is None and model.source(1) is None
    assert model.source(7) == model.source(2)
    assert model.source(19) == model.source(14)
    assert model.source(39) == model.source(20)
    assert model.index_source(27) == 24
    assert model.index_source(39) == 36
    assert page_bytes(model) == (3 * 64 + 128) * (288 + 68)
    assert PAGE_TOKENS == 128


def test_contract_registers_compressed_planes_from_their_storage_owner():
    from hyperflare_recipes.recipes.deepseek41.contract import prepare

    pool = ContinuationPool.allocate(config(), 2, 3, "cpu")
    buffers = {}
    contract = prepare({}, buffers, pool, page_tokens=PAGE_TOKENS, draft_lag=None)
    regions = {r["storage"]["buffer"]: r for r in contract["cache"]["regions"]}
    assert len(regions) == 1 + len(pool.pages)
    for name, tensor in pool.pages.items():
        region = regions["cache." + name]
        assert buffers["cache." + name] is tensor
        assert region["storage"]["nbytes"] == tensor.shape[1]
        assert region["tokens_per_record"] == (1 if name.startswith("layer20.") else 2)


def test_continuation_copies_window_compressor_and_hidden_state():
    pool = ContinuationPool.allocate(config(), 3, 2, "cpu")
    for name in ("layer39.window", "layer2.pending_values", "layer14.pending_gates",
                 "layer8.pending_position", "last_hidden", "consumed_tokens"):
        region = pool.region(name)
        assert region.stride(0) * region.element_size() == pool.layout.row_bytes
        region[1].fill_(17)
    pool.backing[2].copy_(pool.backing[1])
    pool.backing[1].zero_()
    assert (pool.region("layer39.window")[2] == 17).all()
    assert (pool.region("layer2.pending_values")[2] == 17).all()
    assert (pool.region("last_hidden")[2] == 17).all()
    for name, pages in pool.partial_pages():
        assert pages.shape == (2, pool.layout.region(name).nbytes)
        assert pages.dtype == torch.uint8 and pages.is_contiguous()
        pages.fill_(23)
    assert pool.pages["layer2.latent_page"].shape[1] * 2 == pool.pages["layer20.latent_page"].shape[1]
    pool.clear_for_preparation()
    assert not pool.backing.count_nonzero()
    assert all(not value.count_nonzero() for value in pool.pages.values())


def test_interleaved_kv_slab_layout_views_and_zero_padding():
    model = config()
    planes, slab_bytes = interleaved_page_layout(model)
    assert slab_bytes == 113_920
    assert slab_bytes == page_bytes(model) == page_bytes(model, interleaved_kv_pages=True)
    assert slab_bytes % INTERLEAVED_KV_PLANE_ALIGNMENT == 0
    assert [(p.name, p.offset, p.nbytes) for p in planes] == [
        ("layer2.latent_page", 0, 18_432),
        ("layer2.index_page", 18_432, 4_352),
        ("layer8.latent_page", 22_784, 18_432),
        ("layer8.index_page", 41_216, 4_352),
        ("layer14.latent_page", 45_568, 18_432),
        ("layer14.index_page", 64_000, 4_352),
        ("layer20.latent_page", 68_352, 36_864),
        ("layer20.index_page", 105_216, 8_704),
    ]
    assert all(p.offset % INTERLEAVED_KV_PLANE_ALIGNMENT == 0 for p in planes)

    # Continuation row_bytes is identical for plain, DSpark, and DFly2 (exact RECIPE costs).
    from hyperflare_recipes.recipes.deepseek41.config import DFly2Config

    dspark_model = ModelConfig({
        **model.text,
        "vocab_size": 129_280,
        "compress_ratios": list(model.text["compress_ratios"]) + [0, 0, 0],
        "num_nextn_predict_layers": 3,
        "dspark_block_size": 8,
        "dspark_noise_token_id": 129279,
        "dspark_target_layer_ids": [14, 24, 38],
        "dspark_markov_rank": 256,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3,
    }, {})
    dfly2_model = ModelConfig(
        model.text,
        {},
        draft_override=DFly2Config(
            layers=3, block_size=6, noise_token=129279,
            target_kv_layers=(28, 32, 36), target_index_layers=(28, 32, 36),
            index_topk=512, experts=64, top_k=4, correction_intermediate=2048,
            mtp_fusion="gate", max_block_slots=6,
        ),
    )
    for m, kwargs, expected_row_bytes in (
        (model, {}, 2_841_088),
        (dspark_model, {"dspark": True}, 3_043_840),
        (dfly2_model, {"dfly2": True}, 2_847_232),
    ):
        baseline = continuation_layout(m, **kwargs)
        interleaved = continuation_layout(m, interleaved_kv_pages=True, **kwargs)
        assert baseline.row_bytes == expected_row_bytes
        assert interleaved.row_bytes == baseline.row_bytes
        assert interleaved.region(INTERLEAVED_KV_SLAB_NAME).nbytes == slab_bytes

    pool = ContinuationPool.allocate(model, 3, 4, "cpu", interleaved_kv_pages=True)
    assert pool.kv_slab is not None
    assert pool.kv_slab.shape == (4, slab_bytes)
    assert pool.kv_slab.dtype == torch.uint8 and pool.kv_slab.is_contiguous()
    assert pool.page_planes == planes
    assert list(pool.pages.keys()) == [name for name, _ in page_specs(model)]

    # Every plane is a disjoint strided view into the single slab.
    base_ptr = pool.kv_slab.data_ptr()
    for idx, plane in enumerate(planes, start=1):
        view = pool.pages[plane.name]
        assert view.shape == (4, plane.nbytes)
        assert view.stride() == (slab_bytes, 1)
        assert view.data_ptr() == base_ptr + plane.offset
        assert view.untyped_storage().data_ptr() == base_ptr
        view.fill_(idx)
    for idx, plane in enumerate(planes, start=1):
        assert (pool.pages[plane.name] == idx).all()
        assert (pool.kv_slab[:, plane.offset : plane.offset + plane.nbytes] == idx).all()

    partial = tuple(pool.partial_pages())
    assert len(partial) == 1
    assert partial[0][0] == INTERLEAVED_KV_SLAB_NAME
    assert partial[0][1] is pool.kv_slab
    assert partial[0][1].shape == (4, pool.layout.region(INTERLEAVED_KV_SLAB_NAME).nbytes)
    # In interleaved mode pool.pages stays keyed by logical plane names while
    # pool.layout tracks only the physical slab region ("kv_pages").
    with pytest.raises(KeyError):
        pool.layout.region("layer2.latent_page")

    pool.clear_for_preparation()
    assert not pool.backing.count_nonzero()
    assert not pool.kv_slab.count_nonzero()
    assert all(not value.count_nonzero() for value in pool.pages.values())


def test_interleaved_contract_registers_single_plane_and_preserves_selene_codec_layout():
    from hyperflare_recipes.recipes.deepseek41.contract import prepare

    model = config()
    baseline_pool = ContinuationPool.allocate(model, 2, 3, "cpu")
    interleaved_pool = ContinuationPool.allocate(model, 2, 3, "cpu", interleaved_kv_pages=True)

    base_buffers, inter_buffers = {}, {}
    base_contract = prepare({}, base_buffers, baseline_pool, page_tokens=PAGE_TOKENS, draft_lag=None)
    inter_contract = prepare({}, inter_buffers, interleaved_pool, page_tokens=PAGE_TOKENS, draft_lag=None)

    # Single paged history region ("cache.kv_pages") instead of 8 separate regions.
    inter_regions = {r["storage"]["buffer"]: r for r in inter_contract["cache"]["regions"]}
    assert set(inter_regions.keys()) == {"state_pool", "cache." + INTERLEAVED_KV_SLAB_NAME}
    slab_region = inter_regions["cache." + INTERLEAVED_KV_SLAB_NAME]
    assert inter_buffers["cache." + INTERLEAVED_KV_SLAB_NAME] is interleaved_pool.kv_slab
    assert slab_region["storage"]["offset"] == 0
    assert slab_region["storage"]["stride"] == 113_920
    assert slab_region["storage"]["nbytes"] == 113_920
    assert slab_region["tokens_per_record"] == PAGE_TOKENS

    # State-pool codec fields are bit-for-bit identical between 8-plane and interleaved layouts.
    base_state_fields = [f for f in base_contract["cache"]["codec_layout"]["fields"] if f["buffer"] == "state_pool"]
    inter_state_fields = [f for f in inter_contract["cache"]["codec_layout"]["fields"] if f["buffer"] == "state_pool"]
    assert inter_state_fields == base_state_fields

    # Cache-slab codec fields preserve LATENT_FP4 on all 4 latent planes and BYTES on all 4 index planes.
    slab_fields = [
        f for f in inter_contract["cache"]["codec_layout"]["fields"]
        if f["buffer"] == "cache." + INTERLEAVED_KV_SLAB_NAME
    ]
    assert len(slab_fields) == 8
    assert [(f["offset"], f["length"], f["encoding"]) for f in slab_fields] == [
        (0, 18_432, int(c.CodecEncoding.LATENT_FP4)),
        (18_432, 4_352, int(c.CodecEncoding.BYTES)),
        (22_784, 18_432, int(c.CodecEncoding.LATENT_FP4)),
        (41_216, 4_352, int(c.CodecEncoding.BYTES)),
        (45_568, 18_432, int(c.CodecEncoding.LATENT_FP4)),
        (64_000, 4_352, int(c.CodecEncoding.BYTES)),
        (68_352, 36_864, int(c.CodecEncoding.LATENT_FP4)),
        (105_216, 8_704, int(c.CodecEncoding.BYTES)),
    ]

    # Protobuf ModelContract round-trip and Selene offset/length/alignment invariants.
    from google.protobuf.json_format import ParseDict
    from ignition.preparation import runtime_core_pb2 as wire

    parsed = ParseDict(inter_contract, wire.ModelContract())
    assert parsed.cache.HasField("codec_layout")
    prev_end = 0
    for field in (f for f in parsed.cache.codec_layout.fields if f.buffer == "cache." + INTERLEAVED_KV_SLAB_NAME):
        enc = c.CodecEncoding(field.encoding)
        assert field.length > 0
        assert field.offset >= prev_end
        assert field.offset + field.length <= slab_region["storage"]["nbytes"]
        assert field.length % enc.block_bytes == 0
        assert field.offset % enc.offset_alignment == 0
        prev_end = field.offset + field.length


def test_supports_strided_kv_pages_requires_explicit_public_mla_and_dsa_probes(monkeypatch):
    from b12x.attention import dsa_indexer as dsa
    from hyperflare_recipes.components import compressed_mla as comp_mla

    for mla_val, dsa_val, expected in (
        (True, True, True),
        (True, False, False),
        (False, True, False),
        (False, None, False),
        (None, False, False),
        (True, None, False),
        (None, True, False),
        (None, None, False),
    ):
        if mla_val is None:
            monkeypatch.delattr(comp_mla.mla, "supports_interleaved_kv_pages", raising=False)
        else:
            monkeypatch.setattr(
                comp_mla.mla, "supports_interleaved_kv_pages", (lambda v=mla_val: v), raising=False
            )
        if dsa_val is None:
            monkeypatch.delattr(dsa, "supports_interleaved_kv_pages", raising=False)
        else:
            monkeypatch.setattr(
                dsa, "supports_interleaved_kv_pages", (lambda v=dsa_val: v), raising=False
            )
        assert comp_mla.supports_strided_kv_pages() is expected


def test_interleaved_kv_pages_parameter_manifest_and_validation(monkeypatch):
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.deepseek41 import pool as ds_pool
    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig, _default_parameters
    from hyperflare_recipes.recipes.deepseek41.sm103 import ExpertPlacement, SM103Config

    monkeypatch.setattr(ds_pool, "supports_interleaved_kv_pages", lambda: True)
    base = RECIPE.parameters
    ctx = ParameterContext(recipe=RECIPE, world_size=4)
    assert base.interleaved_kv_pages is False
    assert "interleaved_kv_pages" not in base.to_dict(ctx)
    assert "interleaved_kv_pages" not in {k for k, _, _ in base.manifest_parameters(ctx)}

    enabled = replace(base, interleaved_kv_pages=True)
    assert enabled.to_dict(ctx)["interleaved_kv_pages"] is True
    manifest = {k: (scope, val) for k, scope, val in enabled.manifest_parameters(ctx)}
    assert manifest["interleaved_kv_pages"] == (ParameterScope.COMBINE, True)
    assert "interleaved KV slab" in enabled.status_parts(ctx)
    enabled.validate(ctx)

    with pytest.raises(TypeError, match="interleaved_kv_pages"):
        replace(base, interleaved_kv_pages=1)
    with pytest.raises(TypeError, match="interleaved_kv_pages"):
        continuation_layout(config(), interleaved_kv_pages=1)
    with pytest.raises(TypeError, match="interleaved_kv_pages"):
        ContinuationPool.allocate(config(), 2, 2, "cpu", interleaved_kv_pages=1)

    sm103_gpu = SimpleNamespace(capability=(10, 3), total_bytes=96 << 30, integrated=False)
    sm103_ctx = ParameterContext(recipe=RECIPE, world_size=1, gpus=(sm103_gpu,))
    with pytest.raises(UsageError, match="SM103"):
        enabled.validate(sm103_ctx)
    sm103_tp4_ctx = ParameterContext(recipe=RECIPE, world_size=4, gpus=(sm103_gpu,) * 4)
    with pytest.raises(UsageError, match="SM103"):
        enabled.validate(sm103_tp4_ctx)

    sm103_cfg = SM103Config(placements=(("layer0", ExpertPlacement(experts=1, host=(), hbm=(0,))),))
    with pytest.raises(ValueError, match="SM103"):
        PreparationConfig(
            parameters=replace(_default_parameters(), interleaved_kv_pages=True),
            devices=(0,),
            kernel_cache="/tmp/sm103-cache",
            sm103=sm103_cfg,
        )


def test_prepare_rank_and_components_reject_interleaved_when_b12x_unsupported(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from hyperflare_recipes.components import compressed_mla as comp_mla
    from hyperflare_recipes.components import mxfp4_indexer as comp_idx
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap
    from hyperflare_recipes.recipes.deepseek41 import pool as ds_pool

    monkeypatch.setattr(comp_mla, "supports_strided_kv_pages", lambda: False)
    monkeypatch.setattr(ds_pool, "supports_interleaved_kv_pages", lambda: False)

    # Programmatic component constructors reject strided indexed/index_k_cache views when unsupported.
    strided_latent = torch.empty_strided((2, 18_432), (113_920, 1), dtype=torch.uint8)
    strided_index = torch.empty_strided((2, 4_352), (113_920, 1), dtype=torch.uint8)
    with pytest.raises(ValueError, match="strided interleaved KV slab support"):
        comp_mla.PreparedCompressedCacheWriter(
            torch.zeros((4, 512), dtype=torch.bfloat16),
            strided_latent,
            torch.zeros((4,), dtype=torch.int64),
            page_size=64,
            kind="indexed",
            session=object(),
            name="writer",
        )
    with pytest.raises(ValueError, match="strided interleaved KV slab support"):
        comp_mla.PreparedCompressedMLA(
            torch.zeros((4, 16, 512), dtype=torch.bfloat16),
            torch.zeros((2, 128 * 528), dtype=torch.uint8),
            torch.zeros((4, 128), dtype=torch.int32),
            torch.zeros((4,), dtype=torch.int32),
            torch.zeros((16,), dtype=torch.float32),
            torch.zeros((4, 16, 512), dtype=torch.bfloat16),
            indexed=strided_latent,
            session=object(),
            name="mla",
            workspace=None,
        )
    with pytest.raises(ValueError, match="strided interleaved KV slab support"):
        comp_idx.PreparedMXFP4Indexer(
            torch.zeros((4, 32, 128), dtype=torch.bfloat16),
            torch.zeros((4, 32), dtype=torch.float32),
            strided_index,
            torch.zeros((4, 2), dtype=torch.int32),
            torch.zeros((4,), dtype=torch.int32),
            torch.zeros((1,), dtype=torch.int32),
            torch.zeros((4, 512), dtype=torch.int32),
            page_size=64,
            session=object(),
            name="idx",
            workspace=None,
        )

    # prepare_rank enforces the b12x guard fail-closed before touching checkpoint/weights/pool.
    cfg = ds_bootstrap.PreparationConfig(
        parameters=replace(RECIPE.parameters, interleaved_kv_pages=True),
        devices=(0, 1, 2, 3),
    )
    with pytest.raises(RuntimeError, match="strided interleaved KV slab support"):
        ds_bootstrap.prepare_rank(tmp_path, cfg, rank=0, group=None, core_storage=SimpleNamespace())


def test_mxfp4_indexer_fixture_wraps_interleaved_non_distinct_page_table():
    from types import SimpleNamespace
    from hyperflare_recipes.fixtures import mxfp4_indexer as fix

    pages, page_size = 8192, 64  # 1M context logical pages with interleaved 113,920B slab stride
    slab_stride = 113_920
    page_bytes = page_size * 68
    state = SimpleNamespace(
        caps=SimpleNamespace(max_page_table_width=pages, page_size=page_size),
        quantize_query=lambda q, q_mxfp4, q_scales: None,
        write_index_keys=lambda keys, index_k_cache, slot_mapping: None,
    )
    original_cache = torch.empty_strided((2, page_bytes), (slab_stride, 1), dtype=torch.uint8)
    original = {
        "q_mxfp4": torch.zeros((4, 32, 64), dtype=torch.uint8),
        "q_scales": torch.zeros((4, 32, 4), dtype=torch.uint8),
        "query_weights": torch.zeros((4, 32), dtype=torch.float32),
        "index_k_cache": original_cache,
        "page_table": torch.zeros((1, pages), dtype=torch.int32),
        "cache_lengths": torch.zeros((4,), dtype=torch.int32),
        "active_width": torch.zeros((1,), dtype=torch.int32),
        "output_indices": torch.zeros((4, 128), dtype=torch.int32),
        "candidate_indices": None,
        "candidate_lengths": None,
        "candidate_output": None,
        "candidate_output_lengths": None,
        "request_ids": None,
    }
    inputs = fix.Inputs(state, original)
    pool_pages = inputs.arguments["index_k_cache"].shape[0]
    expected_budget = fix._MAX_BENCHMARK_CACHE_BYTES // slab_stride
    assert pool_pages == expected_budget < pages
    assert inputs.arguments["index_k_cache"].stride() == (slab_stride, 1)
    pt = inputs.arguments["page_table"]
    assert int(pt.min().item()) == 0
    assert int(pt.max().item()) < pool_pages
    assert pt[0, :pool_pages + 3].tolist() == [i % pool_pages for i in range(pool_pages + 3)]


def test_interleaved_kv_pages_requires_b12x_support(monkeypatch):
    from dataclasses import replace
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    from hyperflare_recipes.recipes.deepseek41 import pool as ds_pool
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE

    monkeypatch.setattr(ds_pool, "supports_interleaved_kv_pages", lambda: False)
    ctx = ParameterContext(world_size=4, recipe=RECIPE)
    params = replace(RECIPE.parameters, interleaved_kv_pages=True)
    with pytest.raises(UsageError, match="strided interleaved KV slab support"):
        params.validate(ctx)

    # Default off does not require interleaved b12x support.
    RECIPE.parameters.validate(ctx)
