# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Flush-batching and field-parity tests for Inkling 2 and GLM-5.3 VisionWeights.load."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.glm53 import vision as glm53_vision
from hyperflare_recipes.recipes.inkling2 import vision as inkling2_vision

cuda = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1",
)


def _make_inkling2_vit_module(depth: int = 3, hidden: int = 16) -> nn.Module:
    class _Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(hidden, hidden)
            self.k_proj = nn.Linear(hidden, hidden)
            self.v_proj = nn.Linear(hidden, hidden)
            self.out_proj = nn.Linear(hidden, hidden)

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.layernorm_before = nn.LayerNorm(hidden)
            self.self_attn = _Attn()
            self.layernorm_after = nn.LayerNorm(hidden)
            self.mlp_fc1 = nn.Linear(hidden, hidden * 2)

    class _Embeddings(nn.Module):
        def __init__(self):
            super().__init__()
            self.position_embedding = nn.Embedding(8, hidden)
            self.patch_proj = nn.Linear(12, hidden)

    class _Tower(nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = _Embeddings()
            self.layers = nn.ModuleList(_Layer() for _ in range(depth))
            self.post_layernorm = nn.LayerNorm(hidden)

    with torch.device("meta"):
        return _Tower()


def _make_glm53_vit_module(depth: int = 3, hidden: int = 16, downsample_shape=(4096, 1024, 2, 2)) -> nn.Module:
    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = nn.LayerNorm(hidden)
            self.qkv = nn.Linear(hidden, 3 * hidden)
            self.proj = nn.Linear(hidden, hidden)
            self.norm2 = nn.LayerNorm(hidden)

    class _Visual(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList(_Block() for _ in range(depth))
            self.downsample = nn.Conv2d(downsample_shape[1], downsample_shape[0], kernel_size=2, stride=2, bias=True)

    with torch.device("meta"):
        return _Visual()


def _inkling2_sources(module: nn.Module, *, seed: int = 8101) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    sources = {}
    for path, param in module.named_parameters():
        cp = path.removesuffix(".weight") if path == "embeddings.position_embedding.weight" else path
        sources["model.vision_tower." + cp] = (
            torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.25
        ).to(torch.bfloat16)
    return sources


def test_inkling2_vision_weights_load_batches_flushes_and_validates(monkeypatch):
    """Verify Inkling2 VisionWeights.load uses 1 flush for non-QKV params and 1 flush per layer for QKV."""
    depth = 3
    module = _make_inkling2_vit_module(depth=depth, hidden=16)
    sources = _inkling2_sources(module, seed=8101)

    flush_batches: list[tuple[int, bool]] = []

    class _RecordingLoader:
        def load_tensors(self, names, *, extents=None, temporary=False):
            del extents
            flush_batches.append((len(names), bool(temporary)))
            return tuple(sources[name].clone() for name in names)

        def load_tensor(self, name, **kw):
            raise AssertionError(f"unbatched load_tensor({name!r}) should not be called")

    monkeypatch.setattr(inkling2_vision, "persistent_cat", lambda parts, dim=0: torch.cat(list(parts), dim=dim))
    loaded = inkling2_vision.VisionWeights.load(module, _RecordingLoader())

    # 1 persistent batch for all non-QKV params + 1 temporary batch of 6 QKV tensors per layer.
    assert len(flush_batches) == 1 + depth
    assert flush_batches[0][1] is False
    assert flush_batches[1:] == [(6, True)] * depth

    for path, _ in module.named_parameters():
        parent, _, _ = path.rpartition(".")
        if parent.endswith((".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj")):
            continue
        cp = path.removesuffix(".weight") if path == "embeddings.position_embedding.weight" else path
        assert torch.equal(loaded.parameters[path], sources["model.vision_tower." + cp])
    for i in range(depth):
        prefix = f"layers.{i}.self_attn"
        for attr in ("weight", "bias"):
            exp = torch.cat(
                [sources[f"model.vision_tower.{prefix}.{role}_proj.{attr}"] for role in ("q", "k", "v")],
                dim=0,
            )
            assert torch.equal(loaded.parameters[f"{prefix}.qkv.{attr}"], exp)

    # Validation still rejects non-BF16 direct and QKV parameters.
    bad_direct = dict(sources)
    bad_direct["model.vision_tower.post_layernorm.weight"] = bad_direct["model.vision_tower.post_layernorm.weight"].float()
    loader_bad = SimpleNamespace(load_tensors=lambda names, **kw: tuple(bad_direct[n] for n in names))
    with pytest.raises(ValueError, match="post_layernorm.weight"):
        inkling2_vision.VisionWeights.load(module, loader_bad)

    bad_qkv = dict(sources)
    bad_qkv["model.vision_tower.layers.0.self_attn.k_proj.bias"] = bad_qkv["model.vision_tower.layers.0.self_attn.k_proj.bias"].float()
    loader_bad_qkv = SimpleNamespace(load_tensors=lambda names, **kw: tuple(bad_qkv[n] for n in names))
    with pytest.raises(ValueError, match="layers.0.self_attn Q/K/V bias"):
        inkling2_vision.VisionWeights.load(module, loader_bad_qkv)


def test_glm53_vision_weights_load_batches_non_linear_parameters(monkeypatch):
    """Verify GLM-5.3 VisionWeights.load loads all non-Linear parameters in one load_tensors flush."""
    depth = 3
    gen = torch.Generator().manual_seed(8201)
    module_real_ds = _make_glm53_vit_module(depth=depth, hidden=16, downsample_shape=(4096, 1024, 2, 2))
    sources_real = {
        "model.visual." + path: (
            torch.arange(4096 * 1024 * 4, dtype=torch.int32).remainder(17).to(torch.bfloat16).view(4096, 1024, 2, 2)
            if path == "downsample.weight"
            else (torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        )
        for path, param in module_real_ds.named_parameters()
    }

    linear_calls: list[str] = []
    batch_calls: list[tuple[str, ...]] = []

    class _RecordingLoader:
        def load_linear(self, prefix):
            linear_calls.append(prefix)
            return ("linear", prefix)

        def load_tensors(self, names, *, extents=None, temporary=False):
            del extents, temporary
            batch_calls.append(tuple(names))
            return tuple(sources_real[n].clone() for n in names)

        def load_tensor(self, name, **kw):
            raise AssertionError(f"unbatched load_tensor({name!r}) should not be called")

    monkeypatch.setattr(glm53_vision, "persistent_copy", lambda t: t.clone())
    loaded = glm53_vision.VisionWeights.load(module_real_ds, _RecordingLoader())

    # All non-Linear parameters loaded in exactly 1 load_tensors call.
    assert len(batch_calls) == 1
    assert len(linear_calls) == depth * 2
    for name in batch_calls[0]:
        path = name.removeprefix("model.visual.")
        assert torch.equal(loaded.parameters[path], sources_real[name])
    for prefix in linear_calls:
        key = prefix.removeprefix("model.visual.")
        assert loaded.projections[key] == ("linear", prefix)
    expected_ds = sources_real["model.visual.downsample.weight"].permute(0, 2, 3, 1).reshape(4096, 4096)
    assert torch.equal(loaded.downsample, expected_ds)


@cuda
def test_inkling2_and_glm53_vision_weights_batched_flushes_on_disk_cuda(tmp_path):
    """Exercise real on-disk safetensors DirectWeightLoader flush batching for Inkling2 and GLM-5.3 vision."""
    from safetensors.torch import save_file
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    # 1. Inkling2 VisionWeights.load on-disk CUDA parity & flush count.
    depth = 3
    ink_mod = _make_inkling2_vit_module(depth=depth, hidden=16)
    ink_tensors = _inkling2_sources(ink_mod, seed=8301)
    ink_dir = tmp_path / "ink_vit"
    ink_dir.mkdir()
    save_file(ink_tensors, str(ink_dir / "model-00001-of-00001.safetensors"))
    (ink_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in sorted(ink_tensors)}})
    )
    with DirectWeightLoader(inspect_indexed_checkpoint(ink_dir), device, prefixes=("model.vision_tower.",)) as loader:
        flushes = 0
        orig_flush = loader._session.flush

        def _count_ink():
            nonlocal flushes
            flushes += 1
            return orig_flush()

        loader._session.flush = _count_ink
        ink_loaded = inkling2_vision.VisionWeights.load(ink_mod, loader)
        assert flushes == 1 + depth
    torch.cuda.synchronize(device)
    assert torch.equal(
        ink_loaded.parameters["embeddings.position_embedding.weight"].cpu(),
        ink_tensors["model.vision_tower.embeddings.position_embedding"],
    )
    exp_qkv0 = torch.cat(
        [ink_tensors[f"model.vision_tower.layers.0.self_attn.{r}_proj.weight"] for r in ("q", "k", "v")],
        dim=0,
    )
    assert torch.equal(ink_loaded.parameters["layers.0.self_attn.qkv.weight"].cpu(), exp_qkv0)

    # 2. GLM-5.3 VisionWeights.load on-disk CUDA parity & flush count (non-Linear params in 1 flush).
    glm_mod = _make_glm53_vit_module(depth=depth, hidden=16, downsample_shape=(4096, 1024, 2, 2))
    gen = torch.Generator().manual_seed(8401)
    glm_tensors = {
        "model.visual." + path: (
            torch.zeros(param.shape, dtype=torch.bfloat16)
            if path == "downsample.weight"
            else (torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        )
        for path, param in glm_mod.named_parameters()
    }
    glm_tensors["model.visual.downsample.weight"][0, 0, 1, 0] = 3.5
    glm_dir = tmp_path / "glm_vit"
    glm_dir.mkdir()
    save_file(glm_tensors, str(glm_dir / "model-00001-of-00001.safetensors"))
    (glm_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in sorted(glm_tensors)}})
    )
    with DirectWeightLoader(inspect_indexed_checkpoint(glm_dir), device, prefixes=("model.visual.",)) as loader:
        flushes = 0
        orig_flush = loader._session.flush

        def _count_glm():
            nonlocal flushes
            flushes += 1
            return orig_flush()

        loader._session.flush = _count_glm
        loader.load_linear = lambda prefix: ("linear", prefix)
        glm_loaded = glm53_vision.VisionWeights.load(glm_mod, loader)
        assert flushes == 1
    torch.cuda.synchronize(device)
    assert torch.equal(
        glm_loaded.parameters["blocks.2.norm2.bias"].cpu(),
        glm_tensors["model.visual.blocks.2.norm2.bias"],
    )
    assert glm_loaded.downsample[0, 2048].item() == pytest.approx(3.5)
