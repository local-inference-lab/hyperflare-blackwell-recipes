# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral CPU tests for scoped CoreStorage.transient() loading and tight integrated budgets."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.mistral5 import bootstrap
from hyperflare_recipes.recipes.mistral5 import weights as m5_weights
from ignition.preparation import compile_pool, host_memory


class _RecordingCoreStorage:
    def __init__(self) -> None:
        self.depth = 0
        self.events: list[object] = []

    @contextmanager
    def transient(self, *, allow_pinned: bool = False):
        self.depth += 1
        self.events.append(("enter", allow_pinned))
        try:
            yield
        finally:
            self.depth -= 1
            self.events.append(("exit", allow_pinned))


@dataclass(frozen=True)
class _FakeMTP:
    norm: torch.Tensor
    draft_head: object | None = None


@pytest.mark.parametrize("include_mtp", [True, False], ids=["with_mtp", "no_mtp"])
@pytest.mark.parametrize("use_storage", [True, False], ids=["recording_storage", "none_storage"])
def test_weights_load_scopes_transient_contexts_around_head_chunks_and_mtp(
    monkeypatch: pytest.MonkeyPatch,
    include_mtp: bool,
    use_storage: bool,
) -> None:
    storage = _RecordingCoreStorage() if use_storage else None
    events = storage.events if storage is not None else []
    blocks_spec = tuple(
        SimpleNamespace(block_idx=i, is_moe=(i > 0))
        for i in range(7)  # 1 dense + 6 MoE -> chunks [0,1,2,3,4] and [5,6]
    )
    manifest = SimpleNamespace(
        config=SimpleNamespace(
            blocks=blocks_spec,
            mtp=SimpleNamespace(is_moe=True),
            dim=64,
        )
    )
    seen_moe_indices: list[tuple[int, int | None]] = []

    class _FakeLoader:
        def __init__(self, *args, **kwargs) -> None:
            self.mapped_host_bytes = 0

        def __enter__(self):
            events.append(("loader_enter", storage.depth if storage else 0))
            return self

        def __exit__(self, *exc) -> None:
            events.append(("loader_exit", storage.depth if storage else 0))

        def load_embeddings(self):
            events.append(("embeddings", storage.depth if storage else 0))
            return torch.zeros((4, 64), dtype=torch.bfloat16)

        def load_readout(self):
            events.append(("readout", storage.depth if storage else 0))
            return torch.zeros((3,)), torch.ones((64,))

        def load_lm_head(self):
            events.append(("lm_head", storage.depth if storage else 0))
            return torch.zeros((4, 64), dtype=torch.bfloat16)

        def load_block(self, block_idx: int, *, moe_layer_idx: int | None = None, **kwargs):
            seen_moe_indices.append((block_idx, moe_layer_idx))
            events.append((f"block_{block_idx}", storage.depth if storage else 0))
            return SimpleNamespace(block_idx=block_idx)

        def load_mtp(self, idx: int, *, moe_layer_idx: int | None = None, **kwargs):
            events.append(("mtp", moe_layer_idx, storage.depth if storage else 0))
            return _FakeMTP(norm=torch.ones((64,)))

    monkeypatch.setattr(m5_weights, "Mistral5WeightLoader", _FakeLoader)
    monkeypatch.setattr(
        m5_weights,
        "_quantize_draft_head",
        lambda *a, **kw: (events.append(("draft_head", storage.depth if storage else 0)) or "q_draft"),
    )

    loaded = m5_weights.Mistral5Weights.load(
        manifest,
        torch.device("cpu"),
        shard=TensorParallelShard(0, 1),
        include_mtp=include_mtp,
        draft_head_quantization="nvfp4" if include_mtp else None,
        core_storage=storage,
    )

    assert seen_moe_indices == [(0, None), (1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5)]
    if not use_storage:
        assert (loaded.mtp is not None) is include_mtp
        return

    assert storage is not None and storage.depth == 0
    expected = [
        ("loader_enter", 0),
        ("enter", False),
        ("embeddings", 1),
        ("readout", 1),
        ("lm_head", 1),
        ("exit", False),
        ("enter", False),
        ("block_0", 1),
        ("block_1", 1),
        ("block_2", 1),
        ("block_3", 1),
        ("block_4", 1),
        ("exit", False),
        ("enter", False),
        ("block_5", 1),
        ("block_6", 1),
        ("exit", False),
    ]
    if include_mtp:
        expected.extend([
            ("enter", False),
            ("mtp", None, 1),
            ("draft_head", 1),
            ("exit", False),
        ])
    expected.append(("loader_exit", 0))
    assert events == expected


def test_prepare_rank_releases_shard_paths_page_cache_on_integrated_cuda_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    shard_a = tmp_path / "model-00001.safetensors"
    shard_b = tmp_path / "model-00002.safetensors"
    overlay_path = tmp_path / "mtp_overlay.safetensors"
    overlay_path.write_bytes(b"")
    evicted: list[list[Path]] = []
    released_unused: list[bool] = []
    vision_depths: list[int] = []

    class _FakeStorage:
        def __init__(self) -> None:
            self.depth = 0
            self.host_allocate = None

        @contextmanager
        def transient(self, *, allow_pinned: bool = False):
            self.depth += 1
            try:
                yield
            finally:
                self.depth -= 1

    fake_storage = _FakeStorage()
    fake_manifest = SimpleNamespace(
        snapshot=tmp_path,
        shard_paths=(shard_a, shard_b),
        config=SimpleNamespace(max_position_embeddings=1_048_576, validate_shard=lambda _s: None, mtp=None),
    )

    monkeypatch.setattr(bootstrap, "inspect_mistral5_checkpoint", lambda _snap: fake_manifest)
    monkeypatch.setattr(bootstrap, "validate_checkpoint_inventory", lambda *a, **kw: None)
    monkeypatch.setattr(bootstrap, "_configure_tiered_moe", lambda *a, **kw: SimpleNamespace(
        enabled=False,
        shares_resident_slabs=False,
        packer=None,
        close=lambda: None,
    ))
    monkeypatch.setattr(bootstrap, "_is_low_vram_discrete_gpu", lambda _d: False)
    monkeypatch.setattr(bootstrap, "release_page_cache", lambda paths: evicted.append(list(paths)))
    monkeypatch.setattr(bootstrap, "release_unused", lambda: released_unused.append(True))
    monkeypatch.setattr(bootstrap.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(bootstrap.torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(bootstrap.Mistral5Weights, "load", lambda *a, **kw: SimpleNamespace(config=fake_manifest.config))
    monkeypatch.setattr(bootstrap.PixtralVisionSpec, "from_config", lambda _cfg: SimpleNamespace())
    monkeypatch.setattr(bootstrap, "DirectWeightLoader", lambda *a, **kw: contextmanager(lambda: (yield None))())
    monkeypatch.setattr(
        bootstrap.PixtralVisionWeights,
        "load",
        lambda *a, **kw: (vision_depths.append(fake_storage.depth) or SimpleNamespace()),
    )
    stop = RuntimeError("stop after weight load")
    monkeypatch.setattr(bootstrap, "_prepare_rank_body", lambda *a, **kw: (_ for _ in ()).throw(stop))

    from hyperflare_recipes.recipes.mistral5.recipe import LocalSparkParameters, RECIPE

    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = bootstrap.PreparationConfig(
        parameters=replace(
            RECIPE.parameters,
            localspark=LocalSparkParameters(mtp_overlay=f"~/{overlay_path.name}"),
        )
    )
    monkeypatch.setattr(
        bootstrap.torch.cuda,
        "get_device_properties",
        lambda _d: SimpleNamespace(is_integrated=True, multi_processor_count=48, major=12, minor=0),
    )
    with pytest.raises(RuntimeError, match="stop after weight load"):
        bootstrap.prepare_rank(tmp_path, cfg, rank=0, group=None, core_storage=fake_storage)

    assert vision_depths == [1]
    assert fake_storage.depth == 0
    assert evicted == [[shard_a, shard_b, overlay_path.resolve()]]
    assert released_unused == [True]

    evicted.clear()
    monkeypatch.setattr(
        bootstrap.torch.cuda,
        "get_device_properties",
        lambda _d: SimpleNamespace(is_integrated=False, multi_processor_count=110, major=12, minor=0),
    )
    with pytest.raises(RuntimeError, match="stop after weight load"):
        bootstrap.prepare_rank(tmp_path, cfg, rank=0, group=None, core_storage=fake_storage)

    assert evicted == []
    assert released_unused == [True, True]


def test_tight_integrated_tuning_and_compile_worker_scopes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(host_memory, "device_memory_info", lambda _d: (11 << 30, 128 << 30))
    monkeypatch.setattr(compile_pool, "device_memory_info", lambda _d: (11 << 30, 128 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 11 << 30)

    default_scratch = 2 << 30
    tight_scratch = 3 << 30
    default_min_worker = 4 << 30
    tight_min_worker = (2 << 30) + bootstrap._TIGHT_INTEGRATED_COMPILE_WORKER_DEVICE_BYTES

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: SimpleNamespace(is_integrated=True))
    with bootstrap._tuning_growth_scope("cuda:0"):
        assert host_memory.candidate_scratch_limit(0, headroom_bytes=1 << 30) == tight_scratch
    assert host_memory.candidate_scratch_limit(0, headroom_bytes=1 << 30) == default_scratch

    with bootstrap._compile_worker_scope("cuda:0"):
        resources = compile_pool.compiler_resources(0, headroom_bytes=1 << 30, compile_workers=4)
        assert resources.min_worker_bytes == tight_min_worker
    assert compile_pool.compiler_resources(0, headroom_bytes=1 << 30, compile_workers=4).min_worker_bytes == default_min_worker

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: SimpleNamespace(is_integrated=False))
    with bootstrap._tuning_growth_scope("cuda:0"):
        assert host_memory.candidate_scratch_limit(0, headroom_bytes=1 << 30) == (9 << 30)
    with bootstrap._compile_worker_scope("cuda:0"):
        assert compile_pool.compiler_resources(0, headroom_bytes=1 << 30, compile_workers=4).min_worker_bytes == (2 << 30)
