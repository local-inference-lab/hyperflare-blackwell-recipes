# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Flush-batching and field-parity tests for MiMo V2 and MiniMax M3 VisionWeights.load."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.mimo_v2 import vision_weights as mimo_vision
from hyperflare_recipes.recipes.minimax_m3 import vision as minimax_vision

cuda = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1",
)


def _shard(rank: int, world_size: int):
    def partition(width: int, alignment: int = 1) -> tuple[int, int]:
        step = width // world_size
        assert step % alignment == 0
        return rank * step, (rank + 1) * step

    def replicated_partition(count: int) -> tuple[int, int]:
        step = count // world_size
        return rank * step, (rank + 1) * step

    return SimpleNamespace(
        rank=rank,
        world_size=world_size,
        partition=partition,
        replicated_partition=replicated_partition,
    )


def _mimo_config(depth: int = 2, intermediate_size: int = 256) -> dict:
    return {
        "hidden_size": 1280,
        "vision_config": {
            "hidden_size": 1280,
            "num_heads": 32,
            "num_key_value_heads": 8,
            "qk_channels": 64,
            "kv_channels": 64,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "patch_size": 16,
            "out_hidden_size": 1280,
            "hidden_act": "silu",
            "intermediate_size": intermediate_size,
            "depth": depth,
            "use_sink": True,
            "fullatt_block_indexes": [1],
        },
    }


def _mimo_sources(depth: int = 2, intermediate_size: int = 256, *, seed: int = 9101) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)

    def bf16(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {
        "visual.patch_embed.proj.weight": bf16((1280, 3, 2, 16, 16)),
        "visual.merger.ln_q.weight": bf16((1280,)),
        "visual.merger.mlp.0.weight": bf16((5120, 5120)),
        "visual.merger.mlp.2.weight": bf16((1280, 5120)),
    }
    for i in range(depth):
        p = f"visual.blocks.{i}"
        tensors[p + ".norm1.weight"] = bf16((1280,))
        tensors[p + ".norm2.weight"] = bf16((1280,))
        tensors[p + ".attn.qkv.weight"] = bf16((3072, 1280))
        tensors[p + ".attn.qkv.bias"] = bf16((3072,))
        tensors[p + ".attn.proj.weight"] = bf16((1280, 2048))
        tensors[p + ".attn.proj.bias"] = bf16((1280,))
        tensors[p + ".mlp.gate_proj.weight"] = bf16((intermediate_size, 1280))
        tensors[p + ".mlp.up_proj.weight"] = bf16((intermediate_size, 1280))
        tensors[p + ".mlp.down_proj.weight"] = bf16((1280, intermediate_size))
        tensors[p + ".mlp.gate_proj.bias"] = bf16((intermediate_size,))
        tensors[p + ".mlp.up_proj.bias"] = bf16((intermediate_size,))
        tensors[p + ".mlp.down_proj.bias"] = bf16((1280,))
        if i != 1:
            tensors[p + ".attn.sinks"] = bf16((32,))
    return tensors


def _minimax_config() -> dict:
    return {
        "projector_hidden_size": 6144,
        "vision_config": {
            "hidden_size": 1280,
            "num_attention_heads": 16,
            "num_hidden_layers": 32,
            "intermediate_size": 5120,
            "patch_size": 14,
            "hidden_act": "gelu",
            "layer_norm_eps": 1e-5,
            "rope_theta": 10000.0,
        },
    }


def _minimax_sources(*, seed: int = 9201, narrow: int = 4) -> dict[str, torch.Tensor]:
    """Build all 32-layer MiniMax M3 vision tensors with exact sliced axes and compact non-sliced axes."""
    gen = torch.Generator().manual_seed(seed)

    def bf16(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {
        "vision_tower.vision_model.embeddings.patch_embedding.weight": (
            torch.randn((8, 3, 2, 2), generator=gen, dtype=torch.float32) * 0.25
        ),
        "vision_tower.vision_model.pre_layrnorm.weight": bf16((1280,)),
        "vision_tower.vision_model.pre_layrnorm.bias": bf16((1280,)),
    }
    for i in range(32):
        p = f"vision_tower.vision_model.encoder.layers.{i}"
        tensors[p + ".layer_norm1.weight"] = bf16((1280,))
        tensors[p + ".layer_norm1.bias"] = bf16((1280,))
        tensors[p + ".layer_norm2.weight"] = bf16((1280,))
        tensors[p + ".layer_norm2.bias"] = bf16((1280,))
        for role in ("q", "k", "v"):
            tensors[f"{p}.self_attn.{role}_proj.weight"] = bf16((1280, narrow))
            tensors[f"{p}.self_attn.{role}_proj.bias"] = bf16((1280,))
        tensors[p + ".self_attn.out_proj.weight"] = bf16((narrow, 1280))
        tensors[p + ".self_attn.out_proj.bias"] = bf16((narrow,))
        tensors[p + ".mlp.fc1.weight"] = bf16((5120, narrow))
        tensors[p + ".mlp.fc1.bias"] = bf16((5120,))
        tensors[p + ".mlp.fc2.weight"] = bf16((narrow, 5120))
        tensors[p + ".mlp.fc2.bias"] = bf16((narrow,))
    for prefix in ("multi_modal_projector", "patch_merge_mlp"):
        tensors[prefix + ".linear_1.weight"] = bf16((6144, narrow))
        tensors[prefix + ".linear_1.bias"] = bf16((6144,))
        tensors[prefix + ".linear_2.weight"] = bf16((narrow, 6144))
        tensors[prefix + ".linear_2.bias"] = bf16((narrow,))
    return tensors


def _assert_mimo_parity(loaded: mimo_vision.VisionWeights, sources: dict[str, torch.Tensor], shard, depth: int) -> None:
    q = shard.partition(32 * 64, alignment=64)
    first, last = shard.replicated_partition(8)
    k = first * 64, last * 64
    intermediate = shard.partition(256, alignment=64)
    merge = shard.partition(1280 * 4, alignment=64)
    sink_heads = shard.partition(32)
    ranges = (q, (2048 + k[0], 2048 + k[1]), (2560 + k[0], 2560 + k[1]))

    assert torch.equal(loaded.patch.cpu(), sources["visual.patch_embed.proj.weight"].flatten(1))
    assert torch.equal(loaded.norm.cpu(), sources["visual.merger.ln_q.weight"])
    assert torch.equal(loaded.merge_up.cpu(), sources["visual.merger.mlp.0.weight"][slice(*merge), :])
    assert torch.equal(loaded.merge_down.cpu(), sources["visual.merger.mlp.2.weight"][:, slice(*merge)])
    assert len(loaded.layers) == depth
    for i, layer in enumerate(loaded.layers):
        p = f"visual.blocks.{i}"
        assert torch.equal(layer.norm1.cpu(), sources[p + ".norm1.weight"])
        assert torch.equal(layer.norm2.cpu(), sources[p + ".norm2.weight"])
        exp_qkv = torch.cat([sources[p + ".attn.qkv.weight"][slice(*r), :] for r in ranges], dim=0)
        exp_qkv_bias = torch.cat([sources[p + ".attn.qkv.bias"][slice(*r)] for r in ranges], dim=0)
        assert torch.equal(layer.qkv.cpu(), exp_qkv)
        assert torch.equal(layer.qkv_bias.cpu(), exp_qkv_bias)
        assert torch.equal(layer.output.cpu(), sources[p + ".attn.proj.weight"][:, slice(*q)])
        assert torch.equal(layer.output_bias.cpu(), sources[p + ".attn.proj.bias"])
        if i == 1:
            assert layer.sink is None
        else:
            assert layer.sink is not None
            assert layer.sink.dtype == torch.float32
            assert torch.equal(layer.sink.cpu(), sources[p + ".attn.sinks"][slice(*sink_heads)].float())
        exp_gu = torch.cat(
            [
                sources[p + ".mlp.gate_proj.weight"][slice(*intermediate), :],
                sources[p + ".mlp.up_proj.weight"][slice(*intermediate), :],
            ],
            dim=0,
        )
        exp_gu_bias = torch.cat(
            [
                sources[p + ".mlp.gate_proj.bias"][slice(*intermediate)],
                sources[p + ".mlp.up_proj.bias"][slice(*intermediate)],
            ],
            dim=0,
        )
        assert torch.equal(layer.mlp.gate_up.cpu(), exp_gu)
        assert torch.equal(layer.mlp.down.cpu(), sources[p + ".mlp.down_proj.weight"][:, slice(*intermediate)])
        assert torch.equal(layer.gate_up_bias.cpu(), exp_gu_bias)
        assert torch.equal(layer.down_bias.cpu(), sources[p + ".mlp.down_proj.bias"])


def _assert_minimax_parity(loaded: minimax_vision.VisionWeights, sources: dict[str, torch.Tensor], shard) -> None:
    h = shard.partition(1280)
    m = shard.partition(5120)
    p = shard.partition(6144)

    assert loaded.patch.dtype == torch.float32
    assert torch.equal(
        loaded.patch.cpu(),
        sources["vision_tower.vision_model.embeddings.patch_embedding.weight"].flatten(1),
    )
    assert torch.equal(loaded.norm[0].cpu(), sources["vision_tower.vision_model.pre_layrnorm.weight"])
    assert torch.equal(loaded.norm[1].cpu(), sources["vision_tower.vision_model.pre_layrnorm.bias"])
    assert len(loaded.layers) == 32
    for i, layer in enumerate(loaded.layers):
        prefix = f"vision_tower.vision_model.encoder.layers.{i}"
        assert torch.equal(layer["norm1"][0].cpu(), sources[prefix + ".layer_norm1.weight"])
        assert torch.equal(layer["norm1"][1].cpu(), sources[prefix + ".layer_norm1.bias"])
        assert torch.equal(layer["norm2"][0].cpu(), sources[prefix + ".layer_norm2.weight"])
        assert torch.equal(layer["norm2"][1].cpu(), sources[prefix + ".layer_norm2.bias"])
        exp_qkv_w = torch.cat(
            [sources[f"{prefix}.self_attn.{r}_proj.weight"][slice(*h), :] for r in ("q", "k", "v")],
            dim=0,
        )
        exp_qkv_b = torch.cat(
            [sources[f"{prefix}.self_attn.{r}_proj.bias"][slice(*h)] for r in ("q", "k", "v")],
            dim=0,
        )
        assert torch.equal(layer["qkv"][0].cpu(), exp_qkv_w)
        assert torch.equal(layer["qkv"][1].cpu(), exp_qkv_b)
        assert torch.equal(layer["output"][0].cpu(), sources[prefix + ".self_attn.out_proj.weight"][:, slice(*h)])
        assert torch.equal(layer["output"][1].cpu(), sources[prefix + ".self_attn.out_proj.bias"])
        assert torch.equal(layer["up"][0].cpu(), sources[prefix + ".mlp.fc1.weight"][slice(*m), :])
        assert torch.equal(layer["up"][1].cpu(), sources[prefix + ".mlp.fc1.bias"][slice(*m)])
        assert torch.equal(layer["down"][0].cpu(), sources[prefix + ".mlp.fc2.weight"][:, slice(*m)])
        assert torch.equal(layer["down"][1].cpu(), sources[prefix + ".mlp.fc2.bias"])
    for attr, prefix in (("projector", "multi_modal_projector"), ("merger", "patch_merge_mlp")):
        pair = getattr(loaded, attr)
        assert torch.equal(pair[0][0].cpu(), sources[prefix + ".linear_1.weight"][slice(*p), :])
        assert torch.equal(pair[0][1].cpu(), sources[prefix + ".linear_1.bias"][slice(*p)])
        assert torch.equal(pair[1][0].cpu(), sources[prefix + ".linear_2.weight"][:, slice(*p)])
        assert torch.equal(pair[1][1].cpu(), sources[prefix + ".linear_2.bias"])


def test_mimo_v2_vision_weights_load_batches_flushes_and_validates(monkeypatch):
    """Verify MiMo V2 VisionWeights.load uses 1 persistent batch + 1 temporary batch per block."""
    depth = 2
    cfg = _mimo_config(depth=depth)
    sources = _mimo_sources(depth=depth)
    shard = _shard(rank=1, world_size=2)
    batch_calls: list[tuple[int, bool]] = []

    class _RecordingLoader:
        def __init__(self, manifest, device, *, prefixes=None, progress=None, progress_label=None):
            self.device = device

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_tensor(self, *args, **kwargs):
            raise AssertionError("MiMo V2 VisionWeights.load must batch transfers via load_tensors")

        def load_tensors(self, names, *, extents=None, temporary=False):
            batch_calls.append((len(names), temporary))
            extents = (None,) * len(names) if extents is None else extents
            out = []
            for name, extent in zip(names, extents, strict=True):
                tensor = sources[name]
                if extent is not None:
                    tensor = tensor[extent]
                out.append(tensor.clone())
            return tuple(out)

    monkeypatch.setattr(mimo_vision, "DirectWeightLoader", _RecordingLoader)
    monkeypatch.setattr(mimo_vision, "persistent_cat", lambda ts, dim=0: torch.cat(ts, dim=dim))
    monkeypatch.setattr(mimo_vision, "persistent_copy", lambda t: t.clone())

    loaded = mimo_vision.VisionWeights.load(object(), cfg, torch.device("cpu"), shard)
    assert batch_calls == [(4 + depth * 6, False), (11, True), (10, True)]
    _assert_mimo_parity(loaded, sources, shard, depth)

    # Non-BF16 checkpoint tensor must fail validation with the original message.
    sources["visual.blocks.0.norm1.weight"] = sources["visual.blocks.0.norm1.weight"].float()
    with pytest.raises(ValueError, match="MiMo vision requires BF16 weights: blocks.0.norm1.weight"):
        mimo_vision.VisionWeights.load(object(), cfg, torch.device("cpu"), shard)


def test_minimax_m3_vision_weights_load_batches_flushes_and_validates(monkeypatch, tmp_path):
    """Verify MiniMax M3 VisionWeights.load uses 1 persistent batch + 1 temporary QKV batch per layer."""
    (tmp_path / "config.json").write_text(json.dumps(_minimax_config()))
    sources = _minimax_sources()
    shard = _shard(rank=2, world_size=4)
    batch_calls: list[tuple[int, bool]] = []

    class _RecordingLoader:
        def __init__(self, manifest, device, *, prefixes=None, progress=None, progress_label=None):
            self.device = device
            self._sources = sources

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_tensor(self, *args, **kwargs):
            raise AssertionError("MiniMax M3 VisionWeights.load must batch transfers via load_tensors")

        def load_tensors(self, names, *, extents=None, temporary=False):
            batch_calls.append((len(names), temporary))
            extents = (None,) * len(names) if extents is None else extents
            out = []
            for name, extent in zip(names, extents, strict=True):
                tensor = sources[name]
                if extent is not None:
                    tensor = tensor[extent]
                out.append(tensor.clone())
            return tuple(out)

    monkeypatch.setattr(minimax_vision, "DirectWeightLoader", _RecordingLoader)
    monkeypatch.setattr(minimax_vision, "persistent_cat", lambda ts, dim=0: torch.cat(ts, dim=dim))

    manifest = SimpleNamespace(metadata_path=tmp_path)
    loaded = minimax_vision.VisionWeights.load(manifest, torch.device("cpu"), shard=shard)
    assert batch_calls == [(331, False)] + [(6, True)] * 32
    _assert_minimax_parity(loaded, sources, shard)

    # Wrong patch_embedding dtype must fail fast before issuing any load_tensors call.
    batch_calls.clear()
    sources["vision_tower.vision_model.embeddings.patch_embedding.weight"] = (
        sources["vision_tower.vision_model.embeddings.patch_embedding.weight"].bfloat16()
    )
    with pytest.raises(ValueError, match="vision weights require torch.float32 checkpoint storage"):
        minimax_vision.VisionWeights.load(manifest, torch.device("cpu"), shard=shard)
    assert batch_calls == []


@cuda
def test_mimo_v2_and_minimax_m3_vision_weights_batched_flushes_on_disk_cuda(monkeypatch, tmp_path):
    """Exercise real on-disk safetensors DirectWeightLoader flush batching for MiMo V2 and MiniMax M3 vision."""
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from safetensors.torch import save_file

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    flushes = 0
    orig_init = DirectWeightLoader.__enter__

    def _counting_enter(self):
        loader = orig_init(self)
        orig_flush = loader._session.flush

        def _count():
            nonlocal flushes
            flushes += 1
            return orig_flush()

        loader._session.flush = _count
        return loader

    monkeypatch.setattr(DirectWeightLoader, "__enter__", _counting_enter)

    # 1. MiMo V2 VisionWeights.load on-disk CUDA parity & flush count
    # (1 persistent batch + depth temporary batches + 1 DirectWeightLoader.__exit__ flush).
    depth = 2
    mimo_cfg = _mimo_config(depth=depth)
    mimo_tensors = _mimo_sources(depth=depth, seed=9301)
    mimo_dir = tmp_path / "mimo_vit"
    mimo_dir.mkdir()
    save_file(mimo_tensors, str(mimo_dir / "model-00001-of-00001.safetensors"))
    (mimo_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in sorted(mimo_tensors)}})
    )
    mimo_shard = _shard(rank=1, world_size=2)
    flushes = 0
    mimo_loaded = mimo_vision.VisionWeights.load(
        inspect_indexed_checkpoint(mimo_dir), mimo_cfg, device, mimo_shard
    )
    torch.cuda.synchronize(device)
    assert flushes == 1 + depth + 1
    _assert_mimo_parity(mimo_loaded, mimo_tensors, mimo_shard, depth)
    del mimo_loaded

    # 2. MiniMax M3 VisionWeights.load on-disk CUDA parity & flush count
    # (1 persistent batch + 32 temporary QKV batches + 1 DirectWeightLoader.__exit__ flush).
    mm_tensors = _minimax_sources(seed=9401)
    mm_dir = tmp_path / "minimax_vit"
    mm_dir.mkdir()
    (mm_dir / "config.json").write_text(json.dumps(_minimax_config()))
    save_file(mm_tensors, str(mm_dir / "model-00001-of-00001.safetensors"))
    (mm_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in sorted(mm_tensors)}})
    )
    mm_shard = _shard(rank=2, world_size=4)
    flushes = 0
    mm_loaded = minimax_vision.VisionWeights.load(
        inspect_indexed_checkpoint(mm_dir), device, shard=mm_shard
    )
    torch.cuda.synchronize(device)
    assert flushes == 34
    _assert_minimax_parity(mm_loaded, mm_tensors, mm_shard)
