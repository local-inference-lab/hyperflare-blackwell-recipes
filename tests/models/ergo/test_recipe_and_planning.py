# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for Ergo recipe planning, continuation pool layout, contract, and static math."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.ergo.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.ergo.config import ModelConfig
from hyperflare_recipes.recipes.ergo.contract import prepare as prepare_contract
from hyperflare_recipes.recipes.ergo.dspark_config import DSparkConfig
from hyperflare_recipes.recipes.ergo.pool import (
    ContinuationPool,
    DRAFT_KV_DTYPE,
    KV_DTYPE,
    PAGE_TOKENS,
    continuation_layout,
    page_bytes,
)
from hyperflare_recipes.recipes.ergo.residual import residual_coefficients
from ignition import planning
from ignition.errors import CapacityError
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature


def _released_config(quant_method: str = "mxfp4") -> ModelConfig:
    if quant_method == "mxfp4":
        quant = {"quant_method": "mxfp4"}
    elif quant_method == "mxfp8":
        quant = {
            "quant_method": "mxfp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [1, 32],
        }
    else:
        quant = None
    return ModelConfig.from_dict({
        "model_type": "ergo",
        "architectures": ["ErgoForCausalLM"],
        "hidden_size": 8192,
        "num_hidden_layers": 64,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_dense_blocks": 1,
        "first_dense_intermediate_size": 32768,
        "moe_intermediate_size": 4096,
        "shared_intermediate_size": 8192,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_routed_scaling_factor": 2.8284271247461903,
        "moe_routing_method": "sigmoid_topk",
        "moe_expert_output_rms_norm": True,
        "moe_latent_size": 0,
        "local_attention_window": 512,
        "global_attention_every_n_layers": 4,
        "global_attention_scale": None,
        "max_position_embeddings": 1048576,
        "vocab_size": 262144,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": False,
        "quantization_config": quant,
    })


def _released_dspark_config(target: ModelConfig) -> DSparkConfig:
    return DSparkConfig.from_dict(
        {
            "architectures": ["DSparkDraftModel"],
            "attention_bias": False,
            "block_size": 8,
            "confidence_head_with_markov": True,
            "dflash_config": {
                "attention_mode": "gqa",
                "confidence_head_with_markov": True,
                "enable_confidence_head": True,
                "markov_head_type": "vanilla",
                "markov_rank": 256,
                "mask_token_id": 4,
                "projector_type": "dspark",
                "target_layer_ids": [1, 16, 31, 46, 61],
            },
            "draft_vocab_size": 262144,
            "dtype": "bfloat16",
            "enable_confidence_head": True,
            "head_dim": 128,
            "hidden_act": "silu",
            "hidden_size": 8192,
            "intermediate_size": 16384,
            "layer_types": ["sliding_attention"] * 5,
            "markov_head_type": "vanilla",
            "markov_rank": 256,
            "max_position_embeddings": 1048576,
            "model_type": "qwen3",
            "num_attention_heads": 64,
            "num_hidden_layers": 5,
            "num_key_value_heads": 8,
            "num_target_layers": 64,
            "rms_norm_eps": 1e-12,
            "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
            "rope_theta": 1000000,
            "sliding_window": 32768,
            "tie_word_embeddings": False,
            "use_sliding_window": True,
            "vocab_size": 262144,
        },
        target,
    )


def _gpus(count: int, gib: int = 96):
    return tuple(
        planning.Gpu(i, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{i}", gib << 30, (gib - 1) << 30, (12, 0))
        for i in range(count)
    )


def test_ergo_aliases_resolve_pinned_checkpoints():
    mxfp4 = resolve("ergo")
    assert mxfp4.recipe.name == "ergo"
    assert mxfp4.checkpoint.repository == "Amazon-FMR/Ergo"
    assert mxfp4.checkpoint.revision == "5700ec7df58ec686f71aff5705e640c03aa530f9"
    assert mxfp4.checkpoint.stored_bytes == 625_993_710_592

    mxfp8 = resolve("ergo-mxfp8")
    assert mxfp8.recipe is mxfp4.recipe
    assert mxfp8.checkpoint.repository == "Amazon-FMR/Ergo-mxfp8"
    assert mxfp8.checkpoint.revision == "badd2eca7a6b08fac13d11766c3b207084f7737c"
    assert mxfp8.checkpoint.stored_bytes == 1_171_460_423_680


@pytest.mark.parametrize("world_size", [4, 8, 16])
@pytest.mark.parametrize("with_dspark", [False, True])
def test_ergo_declared_rank_costs_match_pool_layout_and_meta_allocation(world_size, with_dspark):
    model = resolve("ergo")
    cfg = _released_config("mxfp4")
    if with_dspark:
        cfg = replace(cfg, draft=_released_dspark_config(cfg))
    shard = TensorParallelShard(0, world_size)
    cfg.validate_shard(shard)

    layout = continuation_layout(cfg, shard)
    pb = page_bytes(cfg, shard)
    costs = model.recipe.costs(world_size, model.recipe.speculation if with_dspark else None)
    assert layout.row_bytes == costs.state_row_bytes
    assert pb == costs.page_bytes

    pool = ContinuationPool.allocate(cfg, shard, slots=3, pages=4, device="meta")
    assert pool.layout.row_bytes == costs.state_row_bytes
    expected_paged_regions = 32 + (10 if with_dspark else 0)
    assert len(pool.pages) == expected_paged_regions
    assert sum(page[0].nbytes for page in pool.pages.values()) == costs.page_bytes
    for layer in range(cfg.layers):
        for kind in ("key", "value"):
            cache = pool.cache(layer, kind)
            assert cache.dtype == KV_DTYPE
        if cfg.is_local_layer(layer):
            stride = pool.window_page_stride(layer)
            assert stride * PAGE_TOKENS * cfg.attention(layer).local(shard)[1] * cfg.head_dim == pool.layout.row_bytes
            pages = pool.window_pages(layer, "key")
            assert pages.dtype == KV_DTYPE
            assert pages.shape[1:] == (PAGE_TOKENS, cfg.attention(layer).local(shard)[1], cfg.head_dim)
    if with_dspark:
        _, local_draft_kv = cfg.draft.local_heads(shard)
        for layer in range(cfg.draft.layers):
            for kind in ("key", "value"):
                dcache = pool.draft_cache(layer, kind)
                assert dcache.dtype == DRAFT_KV_DTYPE
                assert dcache.shape[1:] == (PAGE_TOKENS, local_draft_kv, cfg.draft.head_dim)


def test_ergo_planning_selects_supported_tp_sizes_for_mxfp4_and_mxfp8():
    mxfp4 = resolve("ergo")
    plan8 = planning.fit(mxfp4.recipe, mxfp4.checkpoint, _gpus(8, gib=96), parameters=mxfp4.recipe.parameters)
    assert plan8.world_size == 8
    assert plan8.context == 1_048_576
    assert plan8.page_tokens == PAGE_TOKENS

    mxfp8 = resolve("ergo-mxfp8")
    plan16 = planning.fit(mxfp8.recipe, mxfp8.checkpoint, _gpus(16, gib=96), parameters=mxfp8.recipe.parameters)
    assert plan16.world_size == 16

    with pytest.raises(CapacityError, match="needs 4 or 8 or 16 GPUs"):
        planning.plan(
            mxfp4.recipe,
            mxfp4.checkpoint,
            _gpus(8, gib=96),
            selected=(0, 1),
            parameters=mxfp4.recipe.parameters,
        )


def test_ergo_recipe_adapter_forwards_single_and_multi_host_configs(monkeypatch, tmp_path):
    import huggingface_hub

    seen = []
    monkeypatch.setattr(
        "ignition.preparation.rank_group.prepare_group",
        lambda snapshot, config, prepare_fn, **kwargs: seen.append((config, kwargs)) or "group",
    )
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *args, **kwargs: str(tmp_path / "hub-dspark"))
    model = resolve("ergo")
    plan = planning.fit(model.recipe, model.checkpoint, _gpus(8, gib=96), parameters=model.recipe.parameters)

    assert model.recipe.prepare(tmp_path, plan, compile_forwards=False, kernel_cache=tmp_path, progress=None) == "group"
    config, kwargs = seen.pop()
    assert isinstance(config, PreparationConfig)
    assert config.devices == tuple(range(8))
    assert config.hosts is None
    assert config.compile_decoder is False
    assert config.minimum_pages == plan.minimum_pages
    assert config.stream_overlap is True
    assert config.native_dense_activations is False
    assert config.drafting is True
    assert config.draft_checkpoint == str(tmp_path / "hub-dspark")
    assert config.draft_tokens == 8
    assert kwargs["ranks"] is None

    rendezvous = SimpleNamespace(hosts=tuple(f"node-{i}" for i in range(8)))
    model.recipe.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None, ranks=rendezvous)
    config, kwargs = seen.pop()
    assert config.devices == (0,) * 8
    assert config.hosts == rendezvous.hosts
    assert kwargs["ranks"] is rendezvous

    plain_plan = planning.fit(
        model.recipe,
        model.checkpoint,
        _gpus(8, gib=96),
        parameters=replace(model.recipe.parameters, speculation=None),
    )
    model.recipe.prepare(tmp_path, plain_plan, compile_forwards=False, kernel_cache=tmp_path, progress=None)
    plain_config, _ = seen.pop()
    assert plain_config.drafting is False
    assert plain_config.draft_checkpoint is None


@pytest.mark.parametrize("drafting", [False, True])
def test_ergo_contract_declares_continuation_state_and_global_kv_regions(drafting):
    cfg = _released_config("mxfp4")
    if drafting:
        cfg = replace(cfg, draft=_released_dspark_config(cfg))
    shard = TensorParallelShard(0, 8)
    pool = ContinuationPool.allocate(cfg, shard, slots=3, pages=4, device="meta")
    buffers = {
        "state_pool": pool.backing,
        "request_pending_token": torch.empty((2,), dtype=torch.int64, device="meta"),
        "page_tables": torch.empty((2, 4), dtype=torch.int32, device="meta"),
    }
    signatures = {
        "prefill128": GraphSignature("prefill", 1, 128, ("token_ids", "live_rows")),
        "decode1": GraphSignature("decode", 1, 1, ("live_rows",)),
    }
    contract = prepare_contract(signatures, buffers, pool, vocabulary=cfg.vocabulary, drafting=drafting)
    assert contract["vocabulary"] == cfg.vocabulary
    assert contract["cache"]["page_tokens"] == PAGE_TOKENS
    kinds = [r["kind"] for r in contract["cache"]["regions"]]
    assert kinds[0] == p.CONTINUATION_STATE
    assert kinds[1:] == [p.PAGED_KEY_VALUE] * (42 if drafting else 32)
    assert contract["frontend"]["tools"] == {
        "kind": p.TAGGED_JSON,
        "wrapping_newlines": 0,
        "tag_separator": "",
        "open": "<ctrl3>",
        "close": "<ctrl4>",
    }
    assert contract["frontend"]["reasoning"] == {
        "kind": p.THINK_TAGS,
        "open": "<ctrl1>",
        "close": "<ctrl2>",
        "wrapping_newlines": 0,
        "terminal_markers": ["<ctrl3>"],
    }


def test_residual_coefficients_match_fp64_without_cancellation():
    scales = torch.tensor([-20.0, -5.0, -1.0, 0.0, 0.5, 1.0, 5.0, 12.0, 20.0], dtype=torch.float32)
    branch, residual = residual_coefficients(scales)
    assert branch.dtype == torch.float32 and residual.dtype == torch.float32
    assert torch.isfinite(branch).all() and torch.isfinite(residual).all()

    s64 = scales.double()
    expected_branch = torch.sigmoid(s64)
    expected_residual = torch.sqrt(1.0 - expected_branch * expected_branch)
    # Large positive scales remain accurate in FP32 via the exp(-s) identity.
    torch.testing.assert_close(branch.double(), expected_branch, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(residual.double(), expected_residual, rtol=1e-5, atol=1e-7)
    assert (residual > 0).all()

    with pytest.raises(ValueError, match="contiguous 1D"):
        residual_coefficients(torch.zeros((2, 2), dtype=torch.float32))


@pytest.mark.parametrize(
    "case",
    ["peer_download", "peer_local_subdir", "peer_embedded_missing", "rank0_no_download"],
)
def test_ergo_prepare_rank_resolves_peer_draft_checkpoint(tmp_path, monkeypatch, case):
    import fnmatch
    from types import SimpleNamespace
    from ignition.parameters import SpeculationParameters
    from hyperflare_recipes.recipes.ergo import bootstrap as ergo_bootstrap
    from hyperflare_recipes.recipes.ergo.dspark_config import (
        DRAFT_DIRECTORY,
        DSPARK_REPOSITORY,
        DSPARK_REVISION,
    )

    class _StopAfterLoad(RuntimeError):
        pass

    model_snapshot = tmp_path / "ergo_model"
    model_snapshot.mkdir()
    rank0_real = tmp_path / "rank0_mount" / "dspark_cache"
    rank0_link = tmp_path / "rank0_symlink"
    rank0_link.symlink_to(rank0_real)
    peer_hub_draft = tmp_path / "peer_hub_dspark"
    peer_hub_draft.mkdir()
    peer_hub_link = tmp_path / "peer_hub_link"
    peer_hub_link.symlink_to(peer_hub_draft)
    peer_hub_cache = str(tmp_path / "peer_hf_cache")
    monkeypatch.setenv("HF_HUB_CACHE", peer_hub_cache)

    if case in ("peer_local_subdir", "peer_download"):
        bundled = model_snapshot / DRAFT_DIRECTORY
        bundled.mkdir()
        (bundled / "config.json").write_text("{}")
        (bundled / "model.safetensors").write_text("")

    downloads = []
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda repo, **kw: downloads.append((repo, kw)) or str(peer_hub_link),
    )
    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(
        ergo_bootstrap,
        "inspect_indexed_checkpoint",
        lambda _p: SimpleNamespace(shards=()),
    )
    seen_draft = []

    def fake_load(manifest, device, *, shard, progress=None, core_storage=None, draft_snapshot=None, **_kwargs):
        seen_draft.append(draft_snapshot)
        raise _StopAfterLoad()

    monkeypatch.setattr(ergo_bootstrap.ModelWeights, "load", staticmethod(fake_load))

    params = replace(
        ergo_bootstrap._default_parameters(),
        speculation=SpeculationParameters(draft_tokens=3),
    )
    is_peer = case != "rank0_no_download"
    config = ergo_bootstrap.PreparationConfig(
        parameters=params,
        devices=(0, 0),
        hosts=("spark-0", "spark-1"),
        draft_checkpoint=str(rank0_link),
        draft_is_embedded=(case in ("peer_local_subdir", "peer_embedded_missing")),
    )
    if case == "peer_embedded_missing":
        with pytest.raises(FileNotFoundError, match="embedded draft checkpoint"):
            ergo_bootstrap.prepare_rank(model_snapshot, config, rank=1, group=object())
        assert downloads == []
        return

    with pytest.raises(_StopAfterLoad):
        ergo_bootstrap.prepare_rank(
            model_snapshot,
            config,
            rank=1 if is_peer else 0,
            group=object(),
        )

    assert len(seen_draft) == 1
    if case == "peer_download":
        assert seen_draft[0] == peer_hub_draft.resolve()
        assert len(downloads) == 1
        repo, kw = downloads[0]
        assert repo == DSPARK_REPOSITORY
        assert kw["revision"] == DSPARK_REVISION
        assert kw["cache_dir"] == peer_hub_cache
        patterns = kw["allow_patterns"]
        for fname in (
            "config.json",
            "model.safetensors",
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
        ):
            assert any(fnmatch.fnmatch(fname, pat) for pat in patterns), fname
    elif case == "peer_local_subdir":
        assert seen_draft[0] == (model_snapshot / DRAFT_DIRECTORY).resolve()
        assert downloads == []
    else:
        assert seen_draft[0] == rank0_real.resolve()
        assert downloads == []


def test_ergo_expert_parallel_parameter_and_shard_validation():
    from hyperflare_recipes.parameters import ExpertParallelParameters
    from hyperflare_recipes.recipes.ergo.bootstrap import PreparationConfig

    cfg = _released_config("mxfp4")
    for world in (2, 4, 8, 16):
        cfg.validate_shard(TensorParallelShard(0, world), expert_parallel=True)

    # num_experts not divisible by world_size must fail under expert_parallel.
    bad_cfg = replace(cfg, text={**cfg.text, "num_experts": 10})
    with pytest.raises(ValueError, match="divisible by world_size"):
        bad_cfg.validate_shard(TensorParallelShard(0, 4), expert_parallel=True)

    model = resolve("ergo")
    ep_params = replace(
        model.recipe.parameters,
        expert_parallel=ExpertParallelParameters(enabled=True),
        speculation=replace(model.recipe.parameters.speculation, mtp_only=False),
    )
    plan = planning.fit(model.recipe, model.checkpoint, _gpus(8, gib=96), parameters=ep_params)
    prep = PreparationConfig(parameters=plan.parameters, devices=tuple(range(8)))
    assert prep.expert_parallel is True
    assert "expert_parallel" in plan.parameters.to_dict()
    assert plan.parameters.to_dict()["expert_parallel"] is True


def test_ergo_mxfp8_projections_parameter_and_planning():
    from hyperflare_recipes.recipes.ergo.bootstrap import PreparationConfig

    model = resolve("ergo")
    mxfp8_params = replace(
        model.recipe.parameters,
        mxfp8_projections=True,
        speculation=replace(model.recipe.parameters.speculation, mtp_only=False),
    )
    plan = planning.fit(model.recipe, model.checkpoint, _gpus(8, gib=96), parameters=mxfp8_params)
    prep = PreparationConfig(parameters=plan.parameters, devices=tuple(range(8)))
    assert prep.mxfp8_projections is True
    assert plan.parameters.to_dict()["mxfp8_projections"] is True
