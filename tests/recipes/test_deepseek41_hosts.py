# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek TP4 host placement and channels preserve the local preparation contract."""

from types import SimpleNamespace

import pytest

from ignition import planning
from hyperflare_recipes.recipes.deepseek41 import bootstrap, recipe


def test_four_hosts_may_each_use_their_own_gpu_zero():
    config = bootstrap.PreparationConfig(devices=(0,) * 4, hosts=("hertz", "faraday", "ampere", "maxwell"))
    assert config.devices == (0,) * 4
    with pytest.raises(ValueError, match="distinct GPUs"):
        bootstrap.PreparationConfig(devices=(0,) * 4)
    with pytest.raises(ValueError, match="distinct GPUs"):
        bootstrap.PreparationConfig(devices=(0,) * 4, hosts=("hertz",) * 4)


@pytest.mark.parametrize("world", [3, 4, 6])
@pytest.mark.parametrize("draft_tokens", [5, 7])
@pytest.mark.parametrize("remote", [False, True])
def test_recipe_dispatches_the_complete_plan_to_the_rank_group(monkeypatch, remote, draft_tokens, world):
    from dataclasses import replace
    from ignition.parameters import SpeculationParameters
    from ignition.preparation import rank_group
    from hyperflare_recipes.parameters import ExpertScaleCompressionParameters

    gpus = tuple(planning.Gpu(i, "GB10", f"GPU-{i}", 128 << 30, 120 << 30, (12, 1)) for i in range(world))
    params = replace(
        recipe.RECIPE.parameters,
        max_concurrency=16,
        speculation=SpeculationParameters(
            draft_tokens=draft_tokens, max_draft_tokens=7, token_capacity=128,
            packed_verification=True, draft_prefix_selection="gpu", graph_budget=64,
        ),
        expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
    )
    plan = planning.fit(recipe.RECIPE, recipe.RECIPE.checkpoints[0], gpus,
                        parameters=params, reserve_bytes=6 << 30)
    ranks = SimpleNamespace(hosts=("hertz", "faraday", "ampere", "maxwell", "kelvin", "curie")[:world]) if remote else None
    calls, result, storage = [], object(), object()
    monkeypatch.setattr(rank_group, "prepare_group", lambda *args, **kwargs: calls.append((args, kwargs)) or result)
    assert recipe.prepare("checkpoint", plan, compile_forwards=True, kernel_cache=None, progress=None,
                          core_storage=storage, ranks=ranks) is result
    (snapshot, config, forward), kwargs = calls[0]
    assert snapshot == "checkpoint" and forward is bootstrap.prepare_rank
    assert config.devices == ((0,) * world if remote else tuple(range(world)))
    assert config.hosts == (ranks.hosts if remote else None)
    assert config.max_active == 16 and config.draft_tokens == draft_tokens
    assert (16, 16 * (draft_tokens + 1)) in config.packed_speculative_shapes
    assert config.expert_scale_compression == "csf"
    assert kwargs["ranks"] is ranks and kwargs["checkpoint"] is plan.checkpoint
    assert kwargs["core_storage"] is storage


@pytest.mark.parametrize("draft_tokens", [0, 5, 7])
def test_remote_channels_cover_vocab_and_sampling_results_without_pcie(monkeypatch, draft_tokens):
    from dataclasses import replace
    from ignition.parameters import SpeculationParameters

    spec = None if draft_tokens == 0 else SpeculationParameters(
        draft_tokens=draft_tokens, max_draft_tokens=7, token_capacity=128,
        packed_verification=True, draft_prefix_selection="gpu", graph_budget=64,
    )
    config = bootstrap.PreparationConfig(
        devices=(0,) * 4, hosts=("a", "b", "c", "d"),
        parameters=replace(recipe.RECIPE.parameters, max_concurrency=16, speculation=spec),
    )
    calls, runtime, storage = [], object(), object()
    monkeypatch.setattr(bootstrap, "create_roce_runtime",
        lambda group, device, **kwargs: calls.append(kwargs) or runtime)
    for name in ("create_all_reduce_runtime", "create_all_gather_runtime", "create_dma_all_reduce_runtime",
                 "create_result_broadcast_runtime"):
        monkeypatch.setattr(bootstrap, name, lambda *args, **kwargs: pytest.fail("host ranks cannot use CUDA IPC"))
    channels = bootstrap._collective_runtimes(config, None, None,
        coordinator=SimpleNamespace(spans_hosts=True), core_storage=storage,
        verification_samples=config.decode_tokens)
    assert channels == (runtime, runtime, runtime, runtime if draft_tokens else None,
                        runtime if draft_tokens else None)
    assert calls[0]["core_storage"] is storage
    assert calls[0]["pipe_tokens"] == 4096
    assert calls[0]["max_tokens"] >= config.decode_tokens
    sample_rows = max(config.decode_tokens, config.request_capacity * draft_tokens)
    assert calls[0]["gather_bytes"] >= sample_rows * (129280 // 4) * 4
    if draft_tokens:
        from hyperflare_recipes.components.collectives import packed_broadcast_layout
        from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
        from hyperflare_recipes.components.speculation import SpeculativeAcceptance

        layouts = (PreparedDraftDistribution.broadcast_layout(16),
                   SpeculativeAcceptance.broadcast_layout(16, draft_tokens + 1))
        assert calls[0]["gather_bytes"] >= max(packed_broadcast_layout(layout.values())[1] for layout in layouts)


def test_local_target_and_draft_channels_preserve_their_element_widths(monkeypatch):
    from dataclasses import replace

    config = bootstrap.PreparationConfig(
        parameters=replace(recipe.RECIPE.parameters, max_concurrency=1),
    )
    channels = []
    def gather(group, device, **kwargs):
        result = object()
        channels.append((result, kwargs))
        return result
    monkeypatch.setattr(bootstrap, 'create_all_gather_runtime', gather)
    for name in ('create_all_reduce_runtime', 'create_dma_all_reduce_runtime', 'create_result_broadcast_runtime'):
        monkeypatch.setattr(bootstrap, name, lambda *args, **kwargs: object())
    result = bootstrap._collective_runtimes(config, None, None,
        coordinator=SimpleNamespace(spans_hosts=False),
        core_storage=SimpleNamespace(peer_storage=object()), verification_samples=8)
    assert result[2] is channels[0][0]
    assert result[4] is channels[1][0]
    assert channels[0][1]['columns'] == 2 * 129280
    assert channels[1][1]['columns'] == 129280
    assert channels[0][1]['max_rows'] == channels[1][1]['max_rows'] == 8


def test_draft_factory_uses_its_bf16_channel_without_changing_target(monkeypatch):
    target_runtime, draft_runtime = object(), object()
    calls = []
    monkeypatch.setattr(bootstrap, 'PreparedDraft', lambda *args, **kwargs: calls.append(kwargs) or object())
    target, draft = bootstrap._forward_factories('bf16', vision=None, draft_vocabulary_runtime=draft_runtime)
    draft(vocabulary_runtime=target_runtime)
    assert calls[0]['vocabulary_runtime'] is draft_runtime
    assert target.keywords['mla_compute_mode'] == calls[0]['mla_compute_mode'] == 'bf16'


@pytest.mark.parametrize(
    "case",
    ["peer_download", "peer_local_subdir", "peer_embedded_missing", "rank0_no_download"],
)
def test_deepseek41_prepare_rank_resolves_peer_dfly2_checkpoint(tmp_path, monkeypatch, case):
    import contextlib
    import fnmatch
    import json
    from dataclasses import replace
    from pathlib import Path
    from types import SimpleNamespace

    import torch
    from ignition.parameters import SpeculationParameters
    from hyperflare_recipes.components import tiered_moe_offload
    from hyperflare_recipes.components import model as model_mod
    from hyperflare_recipes.recipes.deepseek41.config import (
        DFLY2_DRAFT_DIRECTORY,
        DFLY2_REPOSITORY,
        DFLY2_REVISION,
    )

    class _StopAfterDflyInspect(RuntimeError):
        pass

    model_snapshot = tmp_path / "ds41_model"
    model_snapshot.mkdir()
    rank0_real = tmp_path / "rank0_mount" / "dfly2_cache"
    rank0_link = tmp_path / "rank0_dfly_link"
    rank0_link.symlink_to(rank0_real)
    peer_hub_dfly = tmp_path / "peer_hub_dfly2"
    peer_hub_dfly.mkdir()
    peer_hub_link = tmp_path / "peer_hub_dfly_link"
    peer_hub_link.symlink_to(peer_hub_dfly)
    peer_hub_cache = str(tmp_path / "peer_hf_cache")
    monkeypatch.setenv("HF_HUB_CACHE", peer_hub_cache)

    if case in ("peer_local_subdir", "peer_download"):
        bundled = model_snapshot / DFLY2_DRAFT_DIRECTORY
        bundled.mkdir()
        (bundled / "config.json").write_text("{}")
        (bundled / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w": "model-00001-of-00002.safetensors"}})
        )
        (bundled / "model-00001-of-00002.safetensors").write_text("")

    downloads = []
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda repo, **kw: downloads.append((repo, kw)) or str(peer_hub_link),
    )
    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(model_mod, "validate_max_position_embeddings", lambda *a, **kw: None)
    monkeypatch.setattr(
        bootstrap,
        "CollectivePreparation",
        lambda _g: SimpleNamespace(spans_hosts=True),
    )
    monkeypatch.setattr(
        tiered_moe_offload.TieredMoeAttachment,
        "configure",
        classmethod(
            lambda cls, *a, **kw: SimpleNamespace(
                enabled=False,
                packer=None,
                shares_resident_slabs=False,
                bind_weights=lambda *a, **kw: None,
            )
        ),
    )
    monkeypatch.setattr(
        bootstrap.ModelWeights,
        "load",
        staticmethod(lambda *a, **kw: SimpleNamespace(config=object(), head=object(), allocated_bytes=0)),
    )

    inspected = []

    def fake_inspect(path):
        inspected.append(Path(path))
        if len(inspected) == 1:
            return SimpleNamespace(snapshot=model_snapshot, metadata_path=model_snapshot, shards=())
        raise _StopAfterDflyInspect()

    monkeypatch.setattr(bootstrap, "inspect_indexed_checkpoint", fake_inspect)

    params = replace(
        recipe.RECIPE.parameters,
        speculation=SpeculationParameters(
            method="dfly2",
            draft_tokens=5,
            max_draft_tokens=5,
            packed_verification=True,
            draft_prefix_selection="gpu",
        ),
        vocabulary_parallel_sampling=True,
    )
    is_peer = case != "rank0_no_download"
    config = bootstrap.PreparationConfig(
        parameters=params,
        devices=(0, 0, 0, 0),
        hosts=("spark-0", "spark-1", "spark-2", "spark-3"),
        draft_checkpoint=str(rank0_link),
        draft_is_embedded=(case in ("peer_local_subdir", "peer_embedded_missing")),
    )
    storage = SimpleNamespace(transient=lambda: contextlib.nullcontext())

    if case == "peer_embedded_missing":
        with pytest.raises(FileNotFoundError, match="embedded draft checkpoint"):
            bootstrap.prepare_rank(
                model_snapshot,
                config,
                rank=1,
                group=object(),
                core_storage=storage,
            )
        assert downloads == []
        return

    with pytest.raises(_StopAfterDflyInspect):
        bootstrap.prepare_rank(
            model_snapshot,
            config,
            rank=1 if is_peer else 0,
            group=object(),
            core_storage=storage,
        )

    assert len(inspected) == 2
    if case == "peer_download":
        assert inspected[1] == peer_hub_dfly.resolve()
        assert len(downloads) == 1
        repo, kw = downloads[0]
        assert repo == DFLY2_REPOSITORY
        assert kw["revision"] == DFLY2_REVISION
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
        assert inspected[1] == (model_snapshot / DFLY2_DRAFT_DIRECTORY).resolve()
        assert downloads == []
    else:
        assert inspected[1] == rank0_real.resolve()
        assert downloads == []


def test_deepseek41_flash_1214_checkpoint_registration_and_resolution(tmp_path):
    """DeepSeek-V4.1-Flash-1214 resolves by alias or repository and inherits the deepseek41 recipe."""
    from dataclasses import replace

    from hyperflare_recipes.parameters import ExpertScaleCompressionParameters
    from hyperflare_recipes.recipes import aliases, resolve

    alias = "deepseek-v4.1-flash-1214"
    repository = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    revision = "8108c1f477ea07125394e8be834696f6f9b13cfe"

    assert alias in aliases()

    baseline = resolve("deepseek-v4.1-flash")
    resolved = resolve(alias)

    assert resolved.directory is None
    assert resolved.recipe is recipe.RECIPE
    assert resolved.recipe is baseline.recipe
    assert resolve(repository).checkpoint is resolved.checkpoint
    assert resolve(f"{repository}@{revision}").checkpoint is resolved.checkpoint
    assert resolved.model_id == repository
    assert resolved.source == revision[:8]
    assert resolved.snapshot(tmp_path) == (
        tmp_path / "models--deepseek-ai--DeepSeek-V4.1-Flash-1214" / "snapshots" / revision
    )

    checkpoint = resolved.checkpoint
    assert checkpoint.alias == alias
    assert checkpoint.repository == repository
    assert checkpoint.revision == revision
    assert checkpoint.architecture == "DeepseekV41ForCausalLM"
    assert checkpoint.stored_bytes == baseline.checkpoint.stored_bytes == 510_286_023_000
    assert checkpoint.device_bytes == baseline.checkpoint.device_bytes == 306_557_453_640
    assert checkpoint.draft_bytes == baseline.checkpoint.draft_bytes == 7_932_874_632
    assert checkpoint.scale_compressed_device_bytes == {"csf": 298_063_988_040}
    assert resolved.recipe.served_model_name == "DeepSeek-V4.1-Flash"
    assert resolved.recipe.context == 1048576
    assert resolved.recipe.page_tokens == 128
    assert resolved.recipe.parameters == baseline.recipe.parameters

    gpus = tuple(
        planning.Gpu(index, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{index}", 96 << 30, 95 << 30, (12, 0))
        for index in range(4)
    )
    baseline_plan = planning.fit(baseline.recipe, baseline.checkpoint, gpus, parameters=baseline.recipe.parameters)
    csf_plan = planning.fit(resolved.recipe, checkpoint, gpus, parameters=resolved.recipe.parameters)
    native_params = replace(
        resolved.recipe.parameters,
        expert_scale_compression=ExpertScaleCompressionParameters(encoding=None),
    )
    native_plan = planning.fit(resolved.recipe, checkpoint, gpus, parameters=native_params)
    assert csf_plan.weights_bytes == baseline_plan.weights_bytes
    assert csf_plan.weights_bytes < native_plan.weights_bytes
    assert csf_plan.parameters == baseline_plan.parameters


def test_deepseek41_parameter_validation_skips_pcie_dcp_probe_for_unresolved_or_multi_host(monkeypatch):
    from dataclasses import replace

    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext

    def fail_probe():
        raise AssertionError("_pcie_dcp_supports_tp3 must not be called")

    monkeypatch.setattr(recipe.DeepSeek41Parameters, "_pcie_dcp_supports_tp3", staticmethod(fail_probe))

    checkpoint = recipe.RECIPE.checkpoints[0]
    unresolved_ctx = ParameterContext(recipe=recipe.RECIPE, checkpoint=checkpoint, gpus=(), world_size=None)
    params = replace(
        recipe.RECIPE.parameters,
        vocabulary_parallel_sampling=True,
        row_shard_prefill=True,
        row_shard_attention=True,
    )
    params.validate(unresolved_ctx)

    multi_host_params = replace(params, multi_host=True)
    multi_host_params.validate(unresolved_ctx)
    assert multi_host_params.filter_world_sizes((1, 2, 3, 4, 6), unresolved_ctx) == (3, 4)

    sm120_tp3 = tuple(
        planning.Gpu(index, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{index}", 96 << 30, 95 << 30, (12, 0))
        for index in range(3)
    )
    tp3_ctx = ParameterContext(recipe=recipe.RECIPE, checkpoint=checkpoint, gpus=sm120_tp3, world_size=3)
    assert 3 in multi_host_params._allowed_vocabulary_parallel_world_sizes(tp3_ctx)
    assert 3 in multi_host_params._allowed_row_shard_prefill_world_sizes(tp3_ctx)
    multi_host_params.validate(tp3_ctx)

    probed = []

    def false_probe():
        probed.append(True)
        return False

    monkeypatch.setattr(recipe.DeepSeek41Parameters, "_pcie_dcp_supports_tp3", staticmethod(false_probe))
    with pytest.raises(UsageError, match="--vocabulary-parallel-sampling has no TP3 gather"):
        params.validate(tp3_ctx)
    assert probed == [True]


def test_deepseek41_tight_integrated_preparation_scopes(monkeypatch):
    import torch

    from ignition.preparation import compile_pool, host_memory

    integrated = SimpleNamespace(is_integrated=True)
    discrete = SimpleNamespace(is_integrated=False)

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: integrated)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(host_memory, "device_memory_info", lambda _device: (11 << 30, 128 << 30))
    monkeypatch.setattr(compile_pool, "device_memory_info", lambda _device: (11 << 30, 128 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 11 << 30)

    default_scratch = 2 << 30
    tight_scratch = 3 << 30
    default_min_worker = 4 << 30
    tight_min_worker = (2 << 30) + bootstrap._TIGHT_INTEGRATED_COMPILE_WORKER_DEVICE_BYTES

    assert host_memory.candidate_scratch_limit(0, headroom_bytes=1 << 30) == default_scratch
    assert compile_pool.compiler_resources(0, headroom_bytes=1 << 30, compile_workers=4).min_worker_bytes == (
        default_min_worker
    )

    for is_exl3, world_size, expected_tight in (
        (False, 3, True),
        (True, 2, True),
        (True, 3, True),
        (False, 4, False),
        (False, 6, False),
    ):
        with bootstrap._tuning_growth_scope(0, is_exl3=is_exl3, world_size=world_size):
            expected_scratch = tight_scratch if expected_tight else default_scratch
            assert host_memory.candidate_scratch_limit(0, headroom_bytes=1 << 30) == expected_scratch
            _, race = host_memory.tuning_limits(0, 4, headroom_bytes=1 << 30)
            assert race == expected_scratch // 4
        assert host_memory.candidate_scratch_limit(0, headroom_bytes=1 << 30) == default_scratch

        with bootstrap._compile_worker_scope(0, is_exl3=is_exl3, world_size=world_size):
            resources = compile_pool.compiler_resources(0, headroom_bytes=1 << 30, compile_workers=4)
            if expected_tight:
                assert resources.min_worker_bytes == tight_min_worker
                assert compile_pool.allocate_workers([resources], [10], ["spark"]) == [1]
            else:
                assert resources.min_worker_bytes == default_min_worker
                with pytest.raises(MemoryError, match="no capacity"):
                    compile_pool.allocate_workers([resources], [10], ["spark"])
        assert compile_pool.compiler_resources(0, headroom_bytes=1 << 30, compile_workers=4).min_worker_bytes == (
            default_min_worker
        )

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: discrete)
    monkeypatch.setattr(host_memory, "device_memory_info", lambda _device: (4 << 30, 96 << 30))
    monkeypatch.setattr(compile_pool, "device_memory_info", lambda _device: (4 << 30, 96 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 64 << 30)
    with bootstrap._tuning_growth_scope(0, is_exl3=True, world_size=3):
        assert host_memory.candidate_scratch_limit(0, headroom_bytes=1 << 30) == (2 << 30)
    with bootstrap._compile_worker_scope(0, is_exl3=True, world_size=3):
        discrete_resources = compile_pool.compiler_resources(0, headroom_bytes=1 << 30, compile_workers=4)
        assert discrete_resources.capacity == 3

