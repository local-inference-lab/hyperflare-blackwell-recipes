# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""External draft models share the configured target-checkpoint hub cache."""

from dataclasses import replace
from importlib import import_module
import sys
from types import SimpleNamespace

import pytest

from ignition import planning
from ignition.cli.config import Configuration
from ignition.cli.preparation import Host, derive
from hyperflare_recipes.recipes import ResolvedModel, recipes


@pytest.mark.parametrize(
    "name,embedded",
    [("nemotron_h", False), ("kimi3", False), ("kimi3", True), ("muse_spark", False),
     ("muse_glimmer", False), ("muse_glimmer", True), ("qwen38_dense", False)],
)
@pytest.mark.parametrize("custom_cache", [False, True])
@pytest.mark.parametrize("drafting", [False, True])
def test_draft_preparation_selects_local_or_hub_snapshot(monkeypatch, tmp_path, name, custom_cache, drafting, embedded):
    import huggingface_hub

    monkeypatch.setenv("HOME", str(tmp_path))
    values = {"paths": {"hub_cache": str(tmp_path / "custom-hub")}} if custom_cache else {}
    configuration = Configuration(tmp_path / "config.toml", values, exists=True)
    hub_cache = configuration.directory("hub_cache")
    recipe = next(recipe for recipe in recipes() if recipe.name == name)
    model = ResolvedModel(recipe, recipe.checkpoints[0])
    world = recipe.tensor_parallel[0]
    gpus = tuple(planning.Gpu(i, "Blackwell", f"GPU-{i}", 256 << 30, 250 << 30, (12, 0))
                 for i in range(world))
    params = replace(recipe.parameters, max_concurrency=4, speculation=recipe.speculation if drafting else None)
    plan = derive(configuration, model, Host(gpus, None), gpus=f"0-{world - 1}", parameters=params)
    assert plan.hub_cache == hub_cache

    draft = import_module(f"hyperflare_recipes.recipes.{name}." + ("config" if name == "kimi3" else "draft_config"))
    repository = draft.DSPARK_REPOSITORY if name == "kimi3" else draft.REPOSITORY
    revision = draft.DSPARK_REVISION if name == "kimi3" else draft.REVISION
    snapshot = hub_cache / f"models--{repository.replace('/', '--')}" / "snapshots" / revision
    if drafting:
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text("{}")
        (snapshot / "model.safetensors").touch()

    # Use the real hub reader offline: it must find this exact cached revision,
    # even when the library was imported before Flare's cache configuration.
    download = huggingface_hub.snapshot_download
    downloads = []

    def cached_download(repository, **options):
        downloads.append(repository)
        assert options["allow_patterns"] == ("config.json", "model.safetensors")
        return download(repository, **options, local_files_only=True)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", cached_download)

    def prepare_model(snapshot, config, **options):
        return config

    def preparation_config(**options):
        return SimpleNamespace(**(dict(draft_checkpoint=None) | options))

    monkeypatch.setitem(sys.modules, f"hyperflare_recipes.recipes.{name}.bootstrap", SimpleNamespace(
        PreparationConfig=preparation_config, prepare=prepare_model, prepare_rank=prepare_model))
    monkeypatch.setitem(sys.modules, "ignition.preparation.rank_group", SimpleNamespace(
        prepare_group=lambda snapshot, config, prepare, **options: config))
    target = tmp_path / "target"
    if embedded:
        subdir = "assistant" if name == "muse_glimmer" else "dspark"
        snapshot = target / subdir
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text("{}")
        (snapshot / "model.safetensors").touch()
    config = recipe.prepare(target, plan, compile_forwards=True, kernel_cache=None, progress=None)
    assert (config.parameters.speculation is not None) is drafting
    if name in ("muse_spark", "muse_glimmer", "qwen38_dense"):
        assert getattr(config, "draft_snapshot", None) == (snapshot if drafting else None)
        if name == "muse_glimmer":
            assert getattr(config, "draft_is_embedded", False) is (drafting and embedded)
        if drafting:
            spec = config.parameters.speculation
            assert spec.widths == plan.speculation.widths
            assert spec.fixed_width == plan.speculation.fixed_width
            assert spec.effective_token_capacity(config.parameters.max_concurrency) == (
                128 if name == "qwen38_dense" else 64 if name == "muse_glimmer" else 32
            )
            assert spec.graph_budget == (16 if name == "muse_glimmer" else 64)
    else:
        assert config.draft_checkpoint == (str(snapshot) if drafting else None)
    assert downloads == ([repository] if drafting and not embedded else [])


@pytest.mark.parametrize("custom_cache", [False, True])
@pytest.mark.parametrize("method", [None, "dspark", "dflash2"])
def test_inkling2_mini_dflash2_uses_configured_hub_cache(monkeypatch, tmp_path, custom_cache, method):
    import huggingface_hub
    from hyperflare_recipes.recipes.inkling2 import dflash

    monkeypatch.setenv("HOME", str(tmp_path))
    values = {"paths": {"hub_cache": str(tmp_path / "custom-hub")}} if custom_cache else {}
    configuration = Configuration(tmp_path / "config.toml", values, exists=True)
    hub_cache = configuration.directory("hub_cache")
    recipe = next(r for r in recipes() if r.name == "inkling2_mini")
    model = ResolvedModel(recipe, recipe.checkpoints[0])
    gpus = (planning.Gpu(0, "Blackwell", "GPU-0", 256 << 30, 250 << 30, (12, 0)),)
    speculation = None if method is None else replace(recipe.speculation, method=method)
    params = replace(recipe.parameters, max_concurrency=4, speculation=speculation)
    plan = derive(configuration, model, Host(gpus, None), gpus="0", parameters=params)
    assert plan.hub_cache == hub_cache

    snapshot = hub_cache / f"models--{dflash.REPOSITORY.replace('/', '--')}" / "snapshots" / dflash.REVISION
    if method == "dflash2":
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text("{}")
        (snapshot / "model.safetensors").touch()

    download = huggingface_hub.snapshot_download
    downloads = []

    def cached_download(repository, **options):
        downloads.append(repository)
        assert options["allow_patterns"] == ("config.json", "model.safetensors")
        return download(repository, **options, local_files_only=True)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", cached_download)
    monkeypatch.setitem(sys.modules, "hyperflare_recipes.recipes.inkling2.bootstrap", SimpleNamespace(
        PreparationConfig=lambda **options: SimpleNamespace(**options),
        prepare_rank=lambda snapshot, config, **options: config,
    ))
    config = recipe.prepare(tmp_path / "target", plan, compile_forwards=True, kernel_cache=None, progress=None)
    assert config.draft_snapshot == (snapshot if method == "dflash2" else None)
    assert downloads == ([dflash.REPOSITORY] if method == "dflash2" else [])


def test_resolve_draft_snapshot_skips_incomplete_indexed_peer_copy(tmp_path):
    import json
    import shutil

    import torch
    from safetensors.torch import save_file

    from hyperflare_recipes.components.draft_snapshot import resolve_draft_snapshot
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "config.json").write_text("{}")
    weights = {"embed": "model.safetensors", "head": "model-head.safetensors"}
    (shared / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))
    save_file({"embed": torch.ones(1)}, shared / weights["embed"])
    peer = shutil.copytree(shared, tmp_path / "peer")
    save_file({"head": torch.ones(1)}, shared / weights["head"])

    selected = resolve_draft_snapshot(
        shared, repository="org/draft", revision="rev1", rank=1, hosts=("primary", "peer"),
        allow_sharded=True, local_subdir=peer, expect_local_subdir=True,
    )
    assert set(inspect_indexed_checkpoint(selected).tensors) == {"embed", "head"}
