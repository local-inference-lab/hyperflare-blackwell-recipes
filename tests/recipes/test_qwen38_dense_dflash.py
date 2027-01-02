# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.8-27B DFlash2 geometry, precision, and complete continuation storage."""

import copy
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.recipes import resolve

DRAFT_REPOSITORY = "incoai/Qwen3.8-27B-DFlash2"
DRAFT_REVISION = "015e795645c74b1a0eeef3b570031fb62e769bc5"
DRAFT_CONFIG = {'architectures': ['DFlash2DraftModel'],
 'attention_bias': False,
 'attention_dropout': 0.0,
 'bos_token_id': None,
 'is_causal': False,
 'dflash_config': {'block_size': 8,
                   'conv_group_size': 16,
                   'conv_kernel_size': 2,
                   'mask_token_id': 248070,
                   'selector_rank': 256,
                   'selector_top_k': 16,
                   'target_layer_ids': [5, 19, 33, 47, 61]},
 'dtype': 'bfloat16',
 'eos_token_id': 248044,
 'head_dim': 128,
 'hidden_act': 'silu',
 'hidden_size': 5120,
 'initializer_range': 0.02,
 'intermediate_size': 17408,
 'layer_types': ['sliding_attention',
                 'sliding_attention',
                 'sliding_attention',
                 'sliding_attention',
                 'sliding_attention'],
 'max_position_embeddings': 262144,
 'max_window_layers': 5,
 'model_type': 'qwen3',
 'num_attention_heads': 32,
 'num_hidden_layers': 5,
 'num_key_value_heads': 8,
 'num_target_layers': 64,
 'pad_token_id': 248044,
 'rms_norm_eps': 1e-06,
 'rope_parameters': {'rope_theta': 10000000, 'rope_type': 'default'},
 'sliding_window': 2048,
 'tie_word_embeddings': False,
 'transformers_version': '5.15.0',
 'use_cache': True,
 'use_sliding_window': True,
 'vocab_size': 248320}


@pytest.fixture
def target():
    from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig
    text = dict(hidden_size=5120, vocab_size=248320, num_hidden_layers=64,
        num_key_value_heads=4, head_dim=256,
        layer_types=["full_attention" if i % 4 == 3 else "linear_attention" for i in range(64)])
    return ModelConfig(text, {})


@pytest.fixture
def config(target):
    from hyperflare_recipes.recipes.qwen38_dense import draft_config
    return replace(target, draft=draft_config.from_dict(copy.deepcopy(DRAFT_CONFIG), target))


def test_pinned_draft_geometry_and_raw_logits(config):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38_dense.draft_config import REPOSITORY, REVISION
    assert (REPOSITORY, REVISION) == (DRAFT_REPOSITORY, DRAFT_REVISION)
    draft = config.draft
    assert (draft.layers, draft.block_size, draft.noise_token) == (5, 8, 248070)
    assert draft.target_layers == (5, 19, 33, 47, 61)
    assert (draft.attention.heads, draft.attention.kv_heads, draft.attention.key_dim) == (32, 8, 128)
    assert (draft.attention.window, draft.attention.theta, draft.attention.rotary_dim) == (2048, 10000000, 128)
    assert not {"output_multiplier", "final_logit_softcapping"} & draft.text["dflash_config"].keys()
    draft.validate_shard(TensorParallelShard(0, 1))


@pytest.mark.parametrize("key,value", [
    ("hidden_size", 4096), ("num_attention_heads", 40), ("num_key_value_heads", 4),
    ("head_dim", 256), ("intermediate_size", 16384), ("vocab_size", 248321),
    ("dtype", "float32"), ("is_causal", True), ("sliding_window", 4096),
    ("num_target_layers", 63), ("rope_parameters", {"rope_type": "default", "rope_theta": 500000}),
])
def test_incompatible_draft_decoder_rejected(target, key, value):
    from hyperflare_recipes.recipes.qwen38_dense import draft_config
    raw = copy.deepcopy(DRAFT_CONFIG)
    raw[key] = value
    with pytest.raises(ValueError):
        draft_config.from_dict(raw, target)


@pytest.mark.parametrize("key,value", [
    ("target_layer_ids", [5, 19, 33, 47, 62]), ("mask_token_id", 0),
    ("selector_top_k", 8), ("selector_rank", 128), ("conv_group_size", 32),
    ("conv_kernel_size", 3), ("block_size", 16),
])
def test_incompatible_draft_projector_rejected(target, key, value):
    from hyperflare_recipes.recipes.qwen38_dense import draft_config
    raw = copy.deepcopy(DRAFT_CONFIG)
    raw["dflash_config"][key] = value
    with pytest.raises(ValueError):
        draft_config.from_dict(raw, target)


def test_complete_ring_and_target_page_geometry(config):
    from hyperflare_recipes.recipes.qwen38_dense.pool import ContinuationPool, continuation_layout, page_bytes
    recipe = resolve("qwen3.8-27b").recipe
    for drafting, expected_bytes in ((False, 158148864), (True, 186001664)):
        pool = ContinuationPool.for_model(config, 3, 2, "meta", mtp=drafting)
        assert continuation_layout(config, mtp=drafting).row_bytes == expected_bytes
        planned = recipe.costs(1, recipe.speculation if drafting else None).state_row_bytes
        assert planned == (193865984 if drafting else expected_bytes)
        assert pool.layout.row_bytes <= planned
        assert page_bytes(config, mtp=drafting) == recipe.costs(1, recipe.speculation if drafting else None).page_bytes == 4194304
        assert len(pool.pages) == 32
        assert all(not name.startswith("draft") for name in pool.pages)
        rings = [region for region in pool.layout.regions if region.name.startswith("draft")]
        assert len(rings) == (10 if drafting else 0)
        for region in rings:
            tensor = pool.reserved_region(region.name)
            assert tensor.shape == (3, 2048, 8, 128)
            assert tensor.dtype == torch.float8_e4m3fn
        for index in range(64):
            if index % 4 != 3:
                assert pool.reserved_region(f"layer{index}.convolution").shape[-1] == (10 if drafting else 3)


def test_parallel_speculative_catalog_and_explicit_ordinary_mode():
    from ignition.parameters import SpeculationParameters
    from hyperflare_recipes.recipes.qwen38_dense.bootstrap import PreparationConfig

    recipe = resolve("qwen3.8-27b").recipe
    assert recipe.speculation.draft_tokens == 7
    assert recipe.max_draft_tokens == 15
    assert recipe.speculation.adaptive and recipe.speculation.packed_verification
    assert recipe.speculation.token_capacity == 128
    assert (recipe.concurrency, recipe.max_concurrency) == (32, 64)
    base = PreparationConfig(draft_snapshot=Path("draft")).parameters
    config = PreparationConfig(draft_snapshot=Path("draft"), parameters=replace(base, max_concurrency=32))
    shapes = config.speculative_round_shapes
    assert {(batch, 1, batch) for batch in (1, 2, 4, 8, 16, 32)} <= set(shapes)
    assert any(batch == 32 and width == 8 and packed == 128 for batch, width, packed in shapes)
    assert all(packed <= 128 for _, _, packed in shapes)
    assert sum(width > 1 for _, width, _ in shapes) <= 64
    assert config.speculative_graph_budget == 64
    assert PreparationConfig(parameters=replace(base, speculation=None)).speculative_round_shapes == ()
    fixed = PreparationConfig(
        draft_snapshot=Path("draft"),
        parameters=replace(base, speculation=replace(base.speculation, draft_tokens=3, adaptive=False)),
    )
    assert {width for _, width, _ in fixed.speculative_round_shapes} == {1, 4}
    with pytest.raises(ValueError):
        PreparationConfig(
            draft_snapshot=Path("draft"),
            parameters=replace(
                base,
                speculation=SpeculationParameters(draft_tokens=16, max_draft_tokens=16, token_capacity=128),
            ),
        )


@pytest.mark.parametrize("location", ["decoder", "projector"])
@pytest.mark.parametrize("key,value", [("output_multiplier", .5), ("final_logit_softcapping", 20.)])
def test_nonraw_draft_logits_rejected(target, location, key, value):
    from hyperflare_recipes.recipes.qwen38_dense import draft_config
    raw = copy.deepcopy(DRAFT_CONFIG)
    (raw if location == "decoder" else raw["dflash_config"])[key] = value
    with pytest.raises(ValueError):
        draft_config.from_dict(raw, target)


def test_pinned_checkpoint_metadata_rejects_precision_and_non_square_shape_errors(config):
    from hyperflare_recipes.components.dflash2_weights import validate_metadata
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from .test_qwen38_dense_dflash_cuda import DRAFT
    if not (DRAFT / "model.safetensors").is_file():
        pytest.skip("requires pinned Qwen DFlash2 checkpoint")
    manifest = inspect_indexed_checkpoint(DRAFT)
    validate_metadata(manifest, config.draft)
    assert manifest.tensors["layers.0.self_attn.o_proj.weight"].shape == (5120, 4096)
    for name, shape, dtype in (("fc.weight", (5120, 25600), "F32"),
            ("layers.0.self_attn.q_proj.weight", (5120, 5120), "BF16"),
            ("layers.0.self_attn.o_proj.weight", (5120, 5120), "BF16")):
        tensors = dict(manifest.tensors)
        tensors[name] = replace(tensors[name], shape=shape, dtype=dtype)
        with pytest.raises(ValueError, match=name):
            validate_metadata(replace(manifest, tensors=tensors), config.draft)
    tensors = dict(manifest.tensors)
    del tensors["candidate_selector.predecessor_codebook"]
    with pytest.raises(ValueError, match="tensor names"):
        validate_metadata(replace(manifest, tensors=tensors), config.draft)


def test_qad_plan_reserves_only_the_selected_proposal_head(target):
    from ignition import planning

    model = resolve("qwen3.8-27b-qad")
    base = model.recipe.parameters
    gpu = planning.Gpu(0, "SM120", "GPU-0", 48 << 30, 32 << 30, (12, 0))

    def plan(head):
        params = replace(
            base, max_concurrency=1, vision=replace(base.vision, language_model_only=True),
            draft_quantization=replace(base.draft_quantization, draft_head_quantization=head),
        )
        return planning.fit(model.recipe, model.checkpoint, (gpu,), parameters=params, reserve_bytes=0)

    shared, nvfp4, mxfp8 = plan(None), plan("nvfp4"), plan("mxfp8")
    # With 32 GiB free, the target and draft fit only if they share the BF16 head.
    assert shared.fits and not nvfp4.fits and not mxfp8.fits
    elements = target.vocabulary * target.hidden
    assert nvfp4.weights_bytes - shared.weights_bytes == elements // 2 + elements // 16 + 4
    assert mxfp8.weights_bytes - shared.weights_bytes == elements + 2 * (elements // 32)


@pytest.mark.parametrize("online", [False, True])
@pytest.mark.parametrize("head", [None, "mxfp8", "nvfp4"])
def test_qad_precision_options_reach_preparation_plan(online, head):
    from ignition import planning
    from ignition.cli import parse_args
    from ignition.cli.preparation import resolve_parameters
    from hyperflare_recipes.recipes import recipes
    from hyperflare_recipes.recipes.qwen38_dense.bootstrap import PreparationConfig

    flags = (["--online-mxfp8"] if online else []) + (["--draft-head-quantization", head] if head else [])
    args = parse_args(["bench", "qwen3.8-27b-qad", *flags], recipes=recipes())
    model = resolve(args.model)
    assert model.checkpoint.repository == "local-inference-lab/Qwen3.8-27B-NVFP4-QAD"
    assert model.checkpoint.revision == "b9389787cbb5a09fbcf3517bdf673b5a56b16b02"
    assert resolve("qwen3.8-27b").checkpoint.repository == "nvidia/Qwen3.8-27B-NVFP4"
    gpus = (planning.Gpu(0, "SM120", "GPU-0", 96 << 30, 95 << 30, (12, 0)),)
    params = replace(resolve_parameters(model, args), max_concurrency=1)
    plan = planning.fit(model.recipe, model.checkpoint, gpus, parameters=params, reserve_bytes=0)
    assert plan.parameters.online_mxfp8.enabled == online
    assert plan.parameters.draft_quantization.draft_head_quantization == head
    assert plan.to_dict()["online_mxfp8"] == online
    assert plan.to_dict()["speculation"]["draft_head_quantization"] == head
    base = PreparationConfig(draft_snapshot=Path("draft")).parameters
    cfg_params = replace(
        base,
        online_mxfp8=replace(base.online_mxfp8, enabled=online),
        draft_quantization=replace(base.draft_quantization, draft_head_quantization=head),
    )
    config = PreparationConfig(draft_snapshot=Path("draft"), parameters=cfg_params)
    assert config.online_mxfp8 == online and config.draft_head_quantization == head
    if head:
        with pytest.raises(ValueError, match="requires DFlash or DFlash2"):
            PreparationConfig(parameters=replace(cfg_params, speculation=None))


@pytest.mark.parametrize("width", [1, 8, 16])
def test_native_depth_sizes_proposal_and_recovery_storage(config, width):
    from types import SimpleNamespace
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from ignition.components.sampling import DeviceRequestState
    from hyperflare_recipes.recipes.qwen38_dense.dflash import SpeculativePreparation
    from hyperflare_recipes.recipes.qwen38_dense.pool import ContinuationPool

    pool = ContinuationPool.for_model(config, 3, 2, "meta", mtp=True, verification_width=width)
    requests = DeviceRequestState.allocate("meta", vocab_size=config.vocabulary, capacity=2)
    weights = SimpleNamespace(config=config, shard=TensorParallelShard(0, 1),
        tree=SimpleNamespace(embed_tokens=SimpleNamespace(weight=torch.empty((config.vocabulary, config.hidden), device="meta"))),
        head=None, draft_head=None)
    owner = SpeculativePreparation(weights, pool, requests, None, None,
        completion=None, frame=None, sequence=None, session=None, workspace=None,
        verification_width=width)
    assert owner.study_width is None
    assert owner.block_proposal_broadcast is True
    assert owner.forwards.draft.keywords["shortlist_only"] is True
    assert owner.block_size == owner.draft_scratch.block_size == width
    assert (owner.draft_scratch.tokens, owner.draft_scratch.hidden_size) == (2 * width, config.hidden)
    assert owner.records.delta.shape == (48, 2, 48, width, 128)
    assert owner.records.keys.shape == (48, 2, 16, width, 128)
    assert owner.records[0].delta.stride(0) == 48 * width * 128
    assert pool.recurrent(0).convolution.shape == (3, 10240, 2 + width)
    assert config.draft.block_size == config.draft.text["dflash_config"]["block_size"] == 8
    expected_bytes = 186001664 + 48 * 10240 * (width - 8) * 2
    assert pool.layout.row_bytes == expected_bytes
    assert pool.layout.row_bytes <= resolve("qwen3.8-27b").recipe.ranks[1].state_row_bytes


@pytest.mark.parametrize("width", [1, 8, 16])
@pytest.mark.parametrize("capacity", [16, 64])
def test_native_depth_catalog_preserves_logical_and_packed_capacities(width, capacity):
    from hyperflare_recipes.recipes.qwen38_dense.bootstrap import PreparationConfig

    base = PreparationConfig(draft_snapshot=Path("draft")).parameters
    spec = replace(
        base.speculation,
        draft_tokens=width - 1,
        token_capacity=capacity,
        packed_verification=width > 1,
        graph_budget=64 if width > 1 else None,
        mtp_only=width > 1,
    )
    config = PreparationConfig(
        draft_snapshot=Path("draft"),
        parameters=replace(base, max_concurrency=8, speculation=spec),
    )
    shapes = config.speculative_round_shapes
    assert config.verification_width == width
    assert {(b, 1, b) for b in (1, 2, 4, 8)} <= set(shapes)
    assert all(p <= min(capacity, b * w) for b, w, p in shapes)
    if width > 1:
        assert (8, width, min(capacity, 8 * width)) in shapes
        assert sum(w > 1 for _, w, _ in shapes) <= 64
    assert config.decode_tokens == max(p for _, _, p in shapes)
    assert config.decode_samples == 8 * width


@pytest.mark.parametrize("width", [0, 17, True])
def test_continuation_rejects_unsupported_verification_capacity(config, width):
    from hyperflare_recipes.recipes.qwen38_dense.pool import continuation_layout

    with pytest.raises(ValueError, match="verification capacity"):
        continuation_layout(config, mtp=True, verification_width=width)


def test_qwen38_dense_prepare_resolves_draft_snapshot(tmp_path, monkeypatch):
    import contextlib
    from types import SimpleNamespace

    from hyperflare_recipes.components import model as model_mod
    from hyperflare_recipes.recipes.qwen38_dense import bootstrap

    class _StopAfterLoad(RuntimeError):
        pass

    model_snapshot = tmp_path / "qwen38_dense_model"
    model_snapshot.mkdir()
    draft_real = tmp_path / "draft_real"
    draft_real.mkdir()
    draft_link = tmp_path / "draft_link"
    draft_link.symlink_to(draft_real)

    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda *a, **kw: pytest.fail("single-rank preparation must not download from Hub"),
    )
    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)

    validated = []
    monkeypatch.setattr(
        model_mod,
        "validate_max_position_embeddings",
        lambda path, context, **kw: validated.append(Path(path)),
    )
    inspected = []
    monkeypatch.setattr(
        bootstrap,
        "inspect_indexed_checkpoint",
        lambda path: (inspected.append(Path(path)), SimpleNamespace(shards=()))[1],
    )
    loaded = []

    def fake_load(*a, draft_snapshot=None, **kw):
        loaded.append(draft_snapshot)
        raise _StopAfterLoad()

    monkeypatch.setattr(bootstrap.ModelWeights, "load", staticmethod(fake_load))

    config = bootstrap.PreparationConfig(draft_snapshot=draft_link)
    storage = SimpleNamespace(transient=lambda: contextlib.nullcontext())

    with pytest.raises(_StopAfterLoad):
        bootstrap.prepare(model_snapshot, config, core_storage=storage)

    expected = draft_real.resolve()
    assert validated == [model_snapshot.resolve(), expected]
    assert inspected == [model_snapshot.resolve(), expected]
    assert loaded == [expected]


MMFLASH_9B_CONFIG = {
    "architectures": ["DFlashDraftModel"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "block_size": 16,
    "bos_token_id": 248043,
    "dflash_config": {
        "mask_token_id": 248070,
        "target_layer_ids": [1, 8, 15, 22, 29],
    },
    "draft_vocab_size": 248320,
    "dtype": "bfloat16",
    "eos_token_id": 248044,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "initializer_range": 0.02,
    "intermediate_size": 12288,
    "layer_types": ["full_attention"] * 5,
    "max_position_embeddings": 262144,
    "max_window_layers": 5,
    "model_type": "qwen3",
    "num_attention_heads": 32,
    "num_hidden_layers": 5,
    "num_key_value_heads": 8,
    "num_target_layers": 32,
    "pad_token_id": None,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
    "sliding_window": None,
    "tie_word_embeddings": False,
    "use_cache": True,
    "use_sliding_window": False,
    "vocab_size": 248320,
}

MMFLASH_4B_CONFIG = {
    **MMFLASH_9B_CONFIG,
    "hidden_size": 2560,
    "intermediate_size": 9728,
}


def _qwen35_target(hidden: int):
    from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig

    text = dict(
        hidden_size=hidden,
        vocab_size=248320,
        num_hidden_layers=32,
        num_key_value_heads=4,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        layer_types=["full_attention" if i % 4 == 3 else "linear_attention" for i in range(32)],
    )
    return ModelConfig(text, {})


def test_mmflash_dflash_config_and_paged_pool_geometry():
    from hyperflare_recipes.components.dflash import DFlashConfig
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38_dense import draft_config
    from hyperflare_recipes.recipes.qwen38_dense.pool import ContinuationPool, continuation_layout, page_bytes

    target_cfg = _qwen35_target(4096)
    draft = draft_config.from_dict(copy.deepcopy(MMFLASH_9B_CONFIG), target_cfg)
    assert isinstance(draft, DFlashConfig)
    assert draft.is_full_attention is True
    assert draft.is_causal is False
    assert (draft.layers, draft.block_size, draft.noise_token) == (5, 16, 248070)
    assert draft.target_layers == (1, 8, 15, 22, 29)
    assert (draft.attention.heads, draft.attention.kv_heads, draft.attention.key_dim) == (32, 8, 128)
    assert (draft.attention.window, draft.attention.theta, draft.attention.rotary_dim) == (None, 10000000, 128)
    draft.validate_shard(TensorParallelShard(0, 1))

    full_cfg = replace(target_cfg, draft=draft)
    model = resolve("qwen3.5-9b")
    pool = ContinuationPool.for_model(full_cfg, 3, 2, "meta", mtp=True, verification_width=16)
    assert continuation_layout(full_cfg, mtp=True, verification_width=16).row_bytes == 60_825_856
    planned = model.recipe.costs(1, model.recipe.speculation, model.checkpoint)
    assert pool.layout.row_bytes == planned.state_row_bytes
    assert page_bytes(full_cfg, mtp=True) == planned.page_bytes == 3_407_872
    # 8 target full-attention layers (16 fields) + 5 draft full-attention layers (10 fields).
    assert len(pool.pages) == 26
    assert sum(name.startswith("draft") for name in pool.pages) == 10
    draft_k, draft_v = pool.draft_attention(0, full_cfg)
    assert draft_k.shape == draft_v.shape == (2, 128, 8, 128)
    assert draft_k.dtype == draft_v.dtype == torch.float8_e4m3fn
    for index in range(32):
        if index % 4 != 3:
            assert pool.reserved_region(f"layer{index}.convolution").shape[-1] == 18


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d.__setitem__("block_size", 17), "block_size"),
    (lambda d: d.__setitem__("block_size", 8), "block_size"),
    (lambda d: d.__setitem__("num_hidden_layers", 4), "num_hidden_layers"),
    (lambda d: d.__setitem__("intermediate_size", 8192), "intermediate_size"),
    (lambda d: d.__setitem__("num_key_value_heads", 4), "num_key_value_heads"),
    (lambda d: d.__setitem__("head_dim", 256), "head_dim"),
    (lambda d: d.__setitem__("use_sliding_window", True), "use_sliding_window"),
    (lambda d: d.__setitem__("sliding_window", 2048), "sliding_window"),
    (lambda d: d.__setitem__("layer_types", ["sliding_attention"] * 5), "full_attention"),
    (lambda d: d.__setitem__("draft_vocab_size", 248000), "draft_vocab_size"),
    (lambda d: d.__setitem__("num_target_layers", 64), "num_target_layers"),
    (lambda d: d["dflash_config"].__setitem__("target_layer_ids", [1, 8, 15, 22, 30]), "dflash_config"),
    (lambda d: d["dflash_config"].__setitem__("mask_token_id", 0), "dflash_config"),
    (lambda d: d.__setitem__("output_multiplier", 0.5), "output transform"),
    (lambda d: d.__setitem__("final_logit_softcapping", 30.0), "output transform"),
])
def test_mmflash_dflash_config_rejects_invalid_geometry(mutate, match):
    from hyperflare_recipes.recipes.qwen38_dense import draft_config

    raw = copy.deepcopy(MMFLASH_9B_CONFIG)
    mutate(raw)
    with pytest.raises(ValueError, match=match):
        draft_config.from_dict(raw, _qwen35_target(4096))


def test_mmflash_dflash_config_rejects_unpinned_target_and_sliding_window(target):
    from hyperflare_recipes.components.dflash import DFlashConfig
    from hyperflare_recipes.recipes.qwen38_dense import draft_config

    # draft_config.from_dict enforces pinned MMFlash profiles by target geometry fail-closed.
    with pytest.raises(ValueError, match="no pinned Qwen dense profile"):
        draft_config.from_dict(copy.deepcopy(MMFLASH_9B_CONFIG), target)
    with pytest.raises(ValueError, match="no pinned Qwen dense profile"):
        draft_config.from_dict(copy.deepcopy(MMFLASH_4B_CONFIG), _qwen35_target(2560))

    # DFlashConfig itself rejects sliding-window drafts fail-closed even without a pinned profile.
    sliding = copy.deepcopy(MMFLASH_9B_CONFIG)
    sliding.update(use_sliding_window=True, sliding_window=2048, layer_types=["sliding_attention"] * 5)
    with pytest.raises(ValueError, match="sliding-window draft is not supported"):
        DFlashConfig.from_dict(sliding, target_hidden=4096, target_vocabulary=248320, target_layers=32)


def test_mmflash_draft_source_dispatches_geometry_and_draft_bytes():
    from hyperflare_recipes.recipes.qwen38_dense import draft_config
    from hyperflare_recipes.recipes.qwen38_dense.recipe import (
        CANONICAL_27B_GEOMETRY,
        CANONICAL_4B_GEOMETRY,
        CANONICAL_9B_GEOMETRY,
        _DRAFT_BYTES_27B,
        _DRAFT_BYTES_9B,
    )

    assert draft_config.draft_source(CANONICAL_27B_GEOMETRY) == (draft_config.REPOSITORY, draft_config.REVISION)
    assert draft_config.draft_source(CANONICAL_9B_GEOMETRY) == (
        draft_config.MMFLASH_9B_REPOSITORY, draft_config.MMFLASH_9B_REVISION,
    )
    assert draft_config.draft_source(None, draft_bytes=_DRAFT_BYTES_9B) == (
        draft_config.MMFLASH_9B_REPOSITORY, draft_config.MMFLASH_9B_REVISION,
    )
    assert draft_config.draft_source(None, draft_bytes=_DRAFT_BYTES_27B) == (
        draft_config.REPOSITORY, draft_config.REVISION,
    )
    with pytest.raises(ValueError, match="no pinned draft checkpoint"):
        draft_config.draft_source(CANONICAL_4B_GEOMETRY)


def test_mmflash_validate_metadata_and_weight_containers():
    from types import SimpleNamespace
    from hyperflare_recipes.components.dflash import validate_dflash_metadata
    from hyperflare_recipes.recipes.qwen38_dense import draft_config
    from ignition.preparation.rebuild_manifest import CONTAINER_FIELDS

    draft = draft_config.from_dict(copy.deepcopy(MMFLASH_9B_CONFIG), _qwen35_target(4096))
    tensors = {
        "fc.weight": SimpleNamespace(shape=(4096, 20480), dtype="BF16"),
        "hidden_norm.weight": SimpleNamespace(shape=(4096,), dtype="BF16"),
        "norm.weight": SimpleNamespace(shape=(4096,), dtype="BF16"),
    }
    for layer in range(5):
        p = f"layers.{layer}."
        for name, shape in (
            ("self_attn.q_proj.weight", (4096, 4096)),
            ("self_attn.k_proj.weight", (1024, 4096)),
            ("self_attn.v_proj.weight", (1024, 4096)),
            ("self_attn.o_proj.weight", (4096, 4096)),
            ("self_attn.q_norm.weight", (128,)),
            ("self_attn.k_norm.weight", (128,)),
            ("input_layernorm.weight", (4096,)),
            ("post_attention_layernorm.weight", (4096,)),
            ("mlp.gate_proj.weight", (12288, 4096)),
            ("mlp.up_proj.weight", (12288, 4096)),
            ("mlp.down_proj.weight", (4096, 12288)),
        ):
            tensors[p + name] = SimpleNamespace(shape=shape, dtype="BF16")
    manifest = SimpleNamespace(tensors=tensors)
    validate_dflash_metadata(manifest, draft)

    bad_dtype = dict(tensors, **{"fc.weight": SimpleNamespace(shape=(4096, 20480), dtype="F32")})
    with pytest.raises(ValueError, match="fc.weight"):
        validate_dflash_metadata(SimpleNamespace(tensors=bad_dtype), draft)

    missing = dict(tensors)
    del missing["layers.4.mlp.down_proj.weight"]
    with pytest.raises(ValueError, match="tensor names"):
        validate_dflash_metadata(SimpleNamespace(tensors=missing), draft)

    assert CONTAINER_FIELDS["hyperflare_recipes.components.dflash.DFlashWeights"] == (
        "projection", "hidden_norm", "context_kv", "norm", "layers",
    )
    assert CONTAINER_FIELDS["hyperflare_recipes.components.dflash.DFlashLayerWeights"] == (
        "qkv", "output", "query_norm", "key_norm", "input_norm", "post_attention_norm", "mlp",
    )


@pytest.mark.parametrize("width", [1, 8, 16])
def test_mmflash_speculative_preparation_sizes_dflash_and_gdn_records(width):
    from types import SimpleNamespace
    from hyperflare_recipes.components.dflash import DFlashScratch, PreparedDFlashContext, PreparedDFlashDraft
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38_dense import draft_config
    from hyperflare_recipes.recipes.qwen38_dense.dflash import SpeculativePreparation, context_factory
    from hyperflare_recipes.recipes.qwen38_dense.pool import ContinuationPool
    from ignition.components.sampling import DeviceRequestState

    target_cfg = _qwen35_target(4096)
    full_cfg = replace(target_cfg, draft=draft_config.from_dict(copy.deepcopy(MMFLASH_9B_CONFIG), target_cfg))
    pool = ContinuationPool.for_model(full_cfg, 3, 2, "meta", mtp=True, verification_width=width)
    requests = DeviceRequestState.allocate("meta", vocab_size=full_cfg.vocabulary, capacity=2)
    weights = SimpleNamespace(
        config=full_cfg,
        shard=TensorParallelShard(0, 1),
        tree=SimpleNamespace(
            embed_tokens=SimpleNamespace(weight=torch.empty((full_cfg.vocabulary, full_cfg.hidden), device="meta"))
        ),
        head=None,
        draft_head=None,
    )
    owner = SpeculativePreparation(
        weights, pool, requests, None, None,
        completion=None, frame=None, sequence=None, session=None, workspace=None,
        verification_width=width,
    )
    assert isinstance(owner.draft_scratch, DFlashScratch)
    assert owner.block_proposal_broadcast is True
    assert owner.forwards.draft.func is PreparedDFlashDraft
    assert owner.forwards.context.func is PreparedDFlashContext
    assert context_factory(weights, compact_prefill=True).func is PreparedDFlashContext
    assert owner.block_size == owner.draft_scratch.block_size == width
    assert owner.records.delta.shape == (24, 2, 32, width, 128)
    assert owner.records.keys.shape == (24, 2, 16, width, 128)

    # Serialization omits preparation-only registries and closures.
    from ignition.preparation.forward_metadata import dumps, loads

    owner.owners.append(object())
    restored = loads(dumps(SimpleNamespace(owner=owner)))
    assert restored.owner.owners == []
    assert restored.owner.forwards is None
    assert restored.owner.block_size == width


def test_mmflash_stage_paged_tail_and_multimodal_context_slots():
    from types import SimpleNamespace
    from hyperflare_recipes.components.dflash import PreparedDFlashContext, stage_paged_tail
    from hyperflare_recipes.components.dflash2 import _rotary

    # Verify stage_paged_tail across page-start, page-straddling, page-aligned, negative-start, and inactive rows.
    page_tokens, kv_heads, head_dim = 4, 2, 4
    history = torch.arange(3 * page_tokens * kv_heads * head_dim, dtype=torch.bfloat16).view(
        3, page_tokens, kv_heads, head_dim
    ).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    values = (torch.arange(12 * kv_heads * head_dim, dtype=torch.bfloat16).view(12, kv_heads, head_dim) + 100.0)
    metadata = SimpleNamespace(
        starts=torch.tensor([0, 3, 4, -1], dtype=torch.int64),
        lengths=torch.tensor([3, 3, 3, 0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3, 6, 9, 12], dtype=torch.int32),
        page_table=torch.tensor([[0, 1], [1, 2], [0, 2], [2, 1]], dtype=torch.int32),
    )
    tail = stage_paged_tail(history, values, metadata, tail_pages=2)
    assert tail.shape == (8, page_tokens, kv_heads, head_dim)
    assert tail.dtype == torch.float8_e4m3fn
    # Row 0 (start=0): prefix=0, slots 0..2 from values[0..2], rest 0.
    assert torch.equal(tail[0, :3], values[:3].to(torch.float8_e4m3fn))
    assert torch.all(tail[0, 3:] == 0)
    # Row 1 (start=3, page 1): prefix=3 from history[1, 0..2], then values[3..5] across slots 3..5.
    assert torch.equal(tail[2, :3], history[1, :3])
    assert torch.equal(tail[2, 3], values[3].to(torch.float8_e4m3fn))
    assert torch.equal(tail[3, :2], values[4:6].to(torch.float8_e4m3fn))
    assert torch.all(tail[3, 2:] == 0)
    # Row 2 (start=4): prefix=0, slots 0..2 from values[6..8].
    assert torch.equal(tail[4, :3], values[6:9].to(torch.float8_e4m3fn))
    # Row 3 (inactive length=0 with negative sentinel start): all zero without OOB indexing.
    assert torch.all(tail[6:] == 0)

    # Verify PreparedDFlashContext full-attention paged slot computation and 3-axis M-RoPE rotation.
    written = []
    ctx = object.__new__(PreparedDFlashContext)
    ctx.page_tokens = 4
    ctx.kv_heads, ctx.key_dim, ctx.value_dim = 1, 8, 8
    ctx.project = ctx.gather = ctx.norm = ctx.project_kv = lambda x: x
    ctx.inverse = 1.0 / (10000.0 ** (torch.arange(0, 8, 2, dtype=torch.float32) / 8))
    ctx.layers = [(lambda x: x, lambda k, v, s: written.append((k, v, s)))]
    positions = torch.tensor([3, 4, 5, -1], dtype=torch.int64)
    rotary_pos = torch.stack((positions + 10, positions + 20, positions + 30), dim=1)
    ctx_meta = SimpleNamespace(
        positions=positions,
        rotary_positions=rotary_pos,
        starts=torch.tensor([3], dtype=torch.int64),
        requests=torch.tensor([0, 0, 0, 0], dtype=torch.int64),
        token_page_table=torch.tensor([[2, 5]] * 4, dtype=torch.int32),
    )
    aux = torch.randn((4, 16), generator=torch.Generator().manual_seed(7)).bfloat16()
    ctx(aux, torch.tensor([2], dtype=torch.int32), ctx_meta)
    (key, value, slots), = written
    # Only first 2 tokens (positions 3 -> page 2 slot 3 = 11, position 4 -> page 5 slot 0 = 20) are accepted.
    assert slots.tolist() == [11, 20, -1, -1]
    assert torch.equal(key, _rotary(aux[:, :8].view(4, 1, 8), rotary_pos[:, 0], ctx.inverse))
    assert torch.equal(value, aux[:, 8:].view(4, 1, 8))


def test_mmflash_draft_checkpoint_cli_and_local_bypass(tmp_path, monkeypatch):
    import json
    from ignition import planning
    from ignition.cli import parse_args, preparation
    from ignition.cli.config import Configuration
    from ignition.errors import UsageError
    from hyperflare_recipes.recipes import recipes

    draft_dir = tmp_path / "local-mmflash"
    draft_dir.mkdir()
    (draft_dir / "config.json").write_text(json.dumps(MMFLASH_9B_CONFIG))
    (draft_dir / "model.safetensors").write_bytes(b"")

    cfg_path = tmp_path / "flare.toml"
    cfg_path.write_text("")
    configuration = Configuration.load(cfg_path)
    gpu = planning.Gpu(0, "SM120", "GPU-0", 96 << 30, 95 << 30, (12, 0))
    host = preparation.Host((gpu,), None)

    model = resolve("qwen3.5-9b")
    args = parse_args(["export", "qwen3.5-9b", "--draft-checkpoint", str(draft_dir)], recipes=recipes())
    params = preparation.resolve_parameters(model, args, configuration)
    plan = preparation.derive(configuration, model, host, gpus="0", parameters=params)
    assert plan.parameters.draft_checkpoint == str(draft_dir)
    assert plan.speculation.method == "dflash"
    assert plan.speculation.draft_tokens == 15

    # Missing draft files fail closed during validation.
    bad_dir = tmp_path / "empty-draft"
    bad_dir.mkdir()
    bad_args = parse_args(["export", "qwen3.5-9b", "--draft-checkpoint", str(bad_dir)], recipes=recipes())
    with pytest.raises(UsageError, match="config.json and model.safetensors"):
        preparation.resolve_parameters(model, bad_args, configuration)

    # Mismatched draft architecture or geometry fails closed during validation.
    dflash2_dir = tmp_path / "local-dflash2"
    dflash2_dir.mkdir()
    (dflash2_dir / "config.json").write_text(json.dumps(DRAFT_CONFIG))
    (dflash2_dir / "model.safetensors").write_bytes(b"")
    wrong_arch_args = parse_args(["export", "qwen3.5-9b", "--draft-checkpoint", str(dflash2_dir)], recipes=recipes())
    with pytest.raises(UsageError, match="expected architectures"):
        preparation.resolve_parameters(model, wrong_arch_args, configuration)

    for bad_name, mutation in (
        ("bad-layers", {"num_hidden_layers": 3}),
        ("bad-block-size", {"block_size": 8}),
        ("bad-sliding-window", {"sliding_window": 2048}),
        ("bad-taps", {"dflash_config": {**MMFLASH_9B_CONFIG["dflash_config"], "target_layer_ids": [1, 8, 15, 22, 30]}}),
    ):
        wrong_geom_dir = tmp_path / f"local-mmflash-{bad_name}"
        wrong_geom_dir.mkdir()
        (wrong_geom_dir / "config.json").write_text(json.dumps({**MMFLASH_9B_CONFIG, **mutation}))
        (wrong_geom_dir / "model.safetensors").write_bytes(b"")
        wrong_geom_args = parse_args(["export", "qwen3.5-9b", "--draft-checkpoint", str(wrong_geom_dir)], recipes=recipes())
        with pytest.raises(UsageError, match="disagrees with the budgeted 9B MMFlash profile"):
            preparation.resolve_parameters(model, wrong_geom_args, configuration)

    # --online-mxfp8 records draft_body_quantization="mxfp8" in DRAFT_WEIGHT scope for qwen3.5-9b,
    # and omits it when speculation is disabled via --no-mtp.
    from ignition.parameters import ParameterContext, ParameterScope

    mxfp8_args = parse_args(["export", "qwen3.5-9b", "--online-mxfp8"], recipes=recipes())
    mxfp8_params = preparation.resolve_parameters(model, mxfp8_args, configuration)
    mxfp8_plan = preparation.derive(configuration, model, host, gpus="0", parameters=mxfp8_params)
    mxfp8_ctx = ParameterContext(
        recipe=model.recipe, checkpoint=model.checkpoint,
        root=mxfp8_plan.parameters, defaults=model.recipe.parameters,
        world_size=mxfp8_plan.world_size, gpus=mxfp8_plan.gpus,
    )
    assert (
        "speculation.draft_body_quantization",
        ParameterScope.DRAFT_WEIGHT,
        "mxfp8",
    ) in mxfp8_plan.parameters.manifest_parameters(mxfp8_ctx)

    nomtp_mxfp8_args = parse_args(["export", "qwen3.5-9b", "--no-mtp", "--online-mxfp8"], recipes=recipes())
    nomtp_mxfp8_params = preparation.resolve_parameters(model, nomtp_mxfp8_args, configuration)
    nomtp_mxfp8_plan = preparation.derive(configuration, model, host, gpus="0", parameters=nomtp_mxfp8_params)
    nomtp_mxfp8_ctx = ParameterContext(
        recipe=model.recipe, checkpoint=model.checkpoint,
        root=nomtp_mxfp8_plan.parameters, defaults=model.recipe.parameters,
        world_size=nomtp_mxfp8_plan.world_size, gpus=nomtp_mxfp8_plan.gpus,
    )
    assert all(
        key != "speculation.draft_body_quantization"
        for key, _, _ in nomtp_mxfp8_plan.parameters.manifest_parameters(nomtp_mxfp8_ctx)
    )

    # 27B rejects --speculative-method dflash and rejects a DFlashDraftModel --draft-checkpoint.
    model_27b = resolve("qwen3.8-27b")
    with pytest.raises(SystemExit) as method_err:
        parse_args(["export", "qwen3.8-27b", "--speculative-method", "dflash"], recipes=recipes())
    assert method_err.value.code == 2
    wrong_27b_args = parse_args(["export", "qwen3.8-27b", "--draft-checkpoint", str(draft_dir)], recipes=recipes())
    with pytest.raises(UsageError, match="expected architectures"):
        preparation.resolve_parameters(model_27b, wrong_27b_args, configuration)

    # Unknown or missing expected_method fails closed during local draft validation.
    from hyperflare_recipes.recipes.qwen38_dense.recipe import _validate_local_draft_checkpoint

    for bad_method in (None, "unknown"):
        with pytest.raises(UsageError, match="unsupported speculative method"):
            _validate_local_draft_checkpoint(draft_dir, bad_method)

    # prepare() uses local --draft-checkpoint without calling snapshot_download.
    captured = []
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda *a, **kw: pytest.fail("must not download when --draft-checkpoint is provided"),
    )
    monkeypatch.setattr(
        "hyperflare_recipes.recipes.qwen38_dense.bootstrap.prepare",
        lambda snapshot, config, **kw: captured.append(config) or "prepared",
    )
    assert model.recipe.prepare(tmp_path, plan, compile_forwards=False, kernel_cache=None, progress=None) == "prepared"
    assert captured[0].draft_snapshot == draft_dir.resolve()


def test_dflash_templates_share_zero_filled_tail_buffers():
    from hyperflare_recipes.components.dflash import DFlashScratch, _dflash_templates
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38_dense import draft_config

    draft = draft_config.from_dict(copy.deepcopy(MMFLASH_9B_CONFIG), _qwen35_target(4096))
    shard = TensorParallelShard(0, 1)
    examples = {}
    large = _dflash_templates(
        draft, shard, DFlashScratch.allocate(draft, shard, 32, block_size=16), "cpu", page_tokens=128, examples=examples
    )
    small = _dflash_templates(
        draft, shard, DFlashScratch.allocate(draft, shard, 16, block_size=16), "cpu", page_tokens=128, examples=examples
    )
    assert large.tail_key.dtype == large.tail_value.dtype == torch.float8_e4m3fn
    assert large.tail_key.shape == (4, 128, 8, 128)
    assert small.tail_key.shape == (2, 128, 8, 128)
    assert small.tail_key.untyped_storage().data_ptr() == large.tail_key.untyped_storage().data_ptr()
    assert small.tail_value.untyped_storage().data_ptr() == large.tail_value.untyped_storage().data_ptr()
    assert torch.all(large.tail_key.view(torch.uint8) == 0)
    assert torch.all(large.tail_value.view(torch.uint8) == 0)


@pytest.mark.parametrize(
    ("world_size", "rank", "online_mxfp8", "expected_batches"),
    [
        # 5-layer DFlash BF16: 1 persistent (33 tensors) + 5 per-layer temp (5 each) = 6 flushes (down from 42)
        (1, 0, False, [(False, 33), *((True, 5),) * 5]),
        # 5-layer DFlash online_mxfp8: 1 persistent (22) + 1 top temp (1) + 5 per-layer temp (7 each) = 7 flushes
        (1, 0, True, [(False, 22), (True, 1), *((True, 7),) * 5]),
        # TP2 rank 0 & rank 1 (both BF16 and online_mxfp8) verify exact row/column extent slicing
        (2, 0, False, [(False, 33), *((True, 5),) * 5]),
        (2, 1, True, [(False, 22), (True, 1), *((True, 7),) * 5]),
    ],
    ids=["tp1_bf16", "tp1_mxfp8", "tp2_r0_bf16", "tp2_r1_mxfp8"],
)
def test_dflash_weights_load_batched_flushes_and_parity(
    tmp_path,
    monkeypatch,
    world_size: int,
    rank: int,
    online_mxfp8: bool,
    expected_batches: list[tuple[bool, int]],
):
    from dataclasses import dataclass, fields
    from safetensors.torch import safe_open, save_file
    from hyperflare_recipes.components import dflash as dflash_mod
    from hyperflare_recipes.components.dflash import DFlashConfig, DFlashWeights
    from hyperflare_recipes.components.parallel import TensorParallelShard

    @dataclass(frozen=True)
    class _Mxfp8Tag:
        data: torch.Tensor

    h, inter, q_heads, kv_heads, head_dim, layers = 128, 256, 4, 2, 32, 5
    q_dim, kv_dim = q_heads * head_dim, kv_heads * head_dim
    raw_cfg = dict(
        model_type="qwen3",
        architectures=["DFlashDraftModel"],
        hidden_act="silu",
        dtype="bfloat16",
        attention_bias=False,
        attention_dropout=0.0,
        tie_word_embeddings=False,
        is_causal=False,
        hidden_size=h,
        intermediate_size=inter,
        num_hidden_layers=layers,
        num_attention_heads=q_heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        vocab_size=256,
        rms_norm_eps=1e-6,
        layer_types=["full_attention"] * layers,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000_000.0},
        block_size=8,
        dflash_config=dict(
            target_layer_ids=[1, 3, 5, 7, 9],
            mask_token_id=255,
        ),
    )
    cfg = DFlashConfig.from_dict(
        raw_cfg,
        target_hidden=h,
        target_vocabulary=256,
        target_layers=12,
    )
    shard = TensorParallelShard(rank, world_size)

    g = torch.Generator().manual_seed(20261229 + rank + int(online_mxfp8))

    def bf16(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16)

    src: dict[str, torch.Tensor] = {
        "fc.weight": bf16((h, h * len(cfg.target_layers))),
        "hidden_norm.weight": bf16((h,)),
        "norm.weight": bf16((h,)),
    }
    for i in range(layers):
        p = f"layers.{i}."
        src.update({
            p + "self_attn.q_proj.weight": bf16((q_dim, h)),
            p + "self_attn.k_proj.weight": bf16((kv_dim, h)),
            p + "self_attn.v_proj.weight": bf16((kv_dim, h)),
            p + "self_attn.o_proj.weight": bf16((h, q_dim)),
            p + "self_attn.q_norm.weight": bf16((head_dim,)),
            p + "self_attn.k_norm.weight": bf16((head_dim,)),
            p + "input_layernorm.weight": bf16((h,)),
            p + "post_attention_layernorm.weight": bf16((h,)),
            p + "mlp.gate_proj.weight": bf16((inter, h)),
            p + "mlp.up_proj.weight": bf16((inter, h)),
            p + "mlp.down_proj.weight": bf16((h, inter)),
        })
    save_file(src, tmp_path / "model.safetensors")

    batches: list[tuple[bool, int]] = []

    class _CountingDirectLoader:
        def __init__(self, manifest, device, *, progress=None, progress_label=None):
            del device, progress, progress_label
            self._manifest = manifest
            self._handle = None

        def __enter__(self):
            self._handle = safe_open(tmp_path / "model.safetensors", framework="pt", device="cpu")
            return self

        def __exit__(self, exc_type, exc, tb):
            self._handle = None
            return False

        def load_tensor(self, name: str, *args, **kwargs):
            raise AssertionError(f"unbatched load_tensor({name!r}) must not be called")

        def load_tensors(self, names, *, extents=None, temporary=False):
            assert len(names) == len(set(names))
            ext_seq = (None,) * len(names) if extents is None else extents
            batches.append((bool(temporary), len(names)))
            out = []
            for name, ext in zip(names, ext_seq, strict=True):
                assert name in self._manifest.tensors
                tensor = self._handle.get_tensor(name)
                if ext is not None:
                    tensor = tensor[ext]
                out.append(tensor.contiguous().clone())
            return tuple(out)

    monkeypatch.setattr(dflash_mod, "DirectWeightLoader", _CountingDirectLoader)
    monkeypatch.setattr(dflash_mod, "persistent_cat", lambda parts, dim=0: torch.cat(list(parts), dim=dim))
    if online_mxfp8:
        monkeypatch.setattr(dflash_mod, "quantize_bf16_linear_as_mxfp8", lambda w: _Mxfp8Tag(w.clone()))

    loaded = DFlashWeights.load(
        tmp_path,
        cfg,
        torch.device("cpu"),
        shard,
        online_mxfp8=online_mxfp8,
    )

    assert batches == expected_batches
    assert sum(n for _, n in batches) == len(src)
    assert tuple(f.name for f in fields(DFlashWeights)) == (
        "projection", "hidden_norm", "context_kv", "norm", "layers",
    )

    def _assert_mat(actual, expected: torch.Tensor):
        if online_mxfp8:
            assert isinstance(actual, _Mxfp8Tag)
            assert torch.equal(actual.data, expected)
        else:
            assert isinstance(actual, torch.Tensor)
            assert torch.equal(actual, expected)

    fc0, fc1 = shard.partition(h, alignment=64)
    q0, q1 = shard.partition(q_dim, alignment=head_dim)
    kv_h0, kv_h1 = shard.replicated_partition(kv_heads)
    kv0, kv1 = kv_h0 * head_dim, kv_h1 * head_dim
    i0, i1 = shard.partition(inter, alignment=128)

    _assert_mat(loaded.projection, src["fc.weight"][fc0:fc1, :])
    assert torch.equal(loaded.hidden_norm, src["hidden_norm.weight"])
    assert torch.equal(loaded.norm, src["norm.weight"])
    assert len(loaded.layers) == layers

    expected_ctx = []
    for i, layer in enumerate(loaded.layers):
        p = f"layers.{i}."
        q_exp = src[p + "self_attn.q_proj.weight"][q0:q1, :]
        k_exp = src[p + "self_attn.k_proj.weight"][kv0:kv1, :]
        v_exp = src[p + "self_attn.v_proj.weight"][kv0:kv1, :]
        _assert_mat(layer.qkv, torch.cat((q_exp, k_exp, v_exp), dim=0))
        expected_ctx.append(torch.cat((k_exp, v_exp), dim=0))
        _assert_mat(layer.output, src[p + "self_attn.o_proj.weight"][:, q0:q1])
        assert torch.equal(layer.query_norm, src[p + "self_attn.q_norm.weight"])
        assert torch.equal(layer.key_norm, src[p + "self_attn.k_norm.weight"])
        assert torch.equal(layer.input_norm, src[p + "input_layernorm.weight"])
        assert torch.equal(layer.post_attention_norm, src[p + "post_attention_layernorm.weight"])
        g_exp = src[p + "mlp.gate_proj.weight"][i0:i1, :]
        u_exp = src[p + "mlp.up_proj.weight"][i0:i1, :]
        _assert_mat(layer.mlp.gate_up, torch.cat((g_exp, u_exp), dim=0))
        _assert_mat(layer.mlp.down, src[p + "mlp.down_proj.weight"][:, i0:i1])

    _assert_mat(loaded.context_kv, torch.cat(expected_ctx, dim=0))
