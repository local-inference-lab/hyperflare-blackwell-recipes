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
        with pytest.raises(ValueError, match="requires DFlash2"):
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
