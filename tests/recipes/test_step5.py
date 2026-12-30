# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Step-5 checkpoint declarations, quantization exclusions, and cache geometry."""

import copy
import json
import os
from pathlib import Path

import pytest

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.step5.config import ModelConfig
from hyperflare_recipes.recipes.step5.frontend import prepare_frontend
from hyperflare_recipes.recipes.step5.pool import continuation_layout, page_bytes


@pytest.fixture(scope="module")
def checkpoint_config():
    model = resolve("step5-preview-nvfp4")
    snapshot = Path(os.environ.get("FLARE_STEP5_SNAPSHOT", model.snapshot(Path.home() / ".cache/huggingface/hub")))
    if not (snapshot / "config.json").exists():
        pytest.skip("Step-5 checkpoint configuration is unavailable")
    return json.loads((snapshot / "config.json").read_text())


@pytest.mark.parametrize("world", [4, 8, 16])
@pytest.mark.parametrize("mtp", [False, True])
def test_declared_cache_geometry(checkpoint_config, world, mtp):
    config = ModelConfig.from_dict(checkpoint_config)
    shard = TensorParallelShard(0, world)
    config.validate_shard(shard)
    recipe = resolve("stepfun-ai/Step-5-Preview-NVFP4").recipe
    costs = recipe.costs(world, recipe.speculation if mtp else None)
    assert costs.state_row_bytes == continuation_layout(config, shard, mtp=mtp).row_bytes
    assert costs.page_bytes == page_bytes(config, shard)
    covered = []
    for rank in range(world):
        first, last, width = config.vocabulary_partition(TensorParallelShard(rank, world))
        assert width % 64 == 0
        covered.extend(range(first, last))
    assert covered == list(range(config.vocabulary))


def test_expert_precision_comes_from_metadata(checkpoint_config):
    config = ModelConfig.from_dict(checkpoint_config)
    assert config.expert_format("model.layers.3.moe") == "nvfp4"
    assert config.expert_format("model.layers.88.moe") == "bf16"
    changed = copy.deepcopy(checkpoint_config)
    changed["quantization_config"]["ignore"].append("*layers.3.moe.experts*")
    assert ModelConfig.from_dict(changed).expert_format("model.layers.3.moe") == "bf16"
    changed["quantization_config"]["ignore"].pop()
    changed["quantization_config"]["ignore"].append("*layers.3.moe.experts.0.gate_proj")
    with pytest.raises(ValueError, match="one declared weight format"):
        ModelConfig.from_dict(changed).expert_format("model.layers.3.moe")


def test_sampling_defaults():
    assert resolve("step5-preview-nvfp4").recipe.sampling_defaults.as_dict() == {
        "seed": 0, "temperature": 1., "top_p": .95, "top_k": -1, "min_p": 0., "repetition_penalty": 1.,
        "presence_penalty": 0., "frequency_penalty": 0.}


@pytest.mark.parametrize("world", [4, 8, 16])
def test_serial_expert_layers_share_scale_storage(checkpoint_config, world):
    import torch

    from hyperflare_recipes.recipes.step5.weights import Step5WeightLoader

    loader = Step5WeightLoader.__new__(Step5WeightLoader)
    loader.config = ModelConfig.from_dict(checkpoint_config)
    loader.shard = TensorParallelShard(0, world)
    loader.device = torch.device("meta")
    loader.expert_scale_compression = "csf"
    local = loader.config.text["moe_intermediate_size"] // world
    a4 = loader.expert_scale_scratch(local)
    a16 = loader.expert_scale_scratch((local + 127) // 128 * 128)
    for source, target, owner in zip(a4, a16, loader.scale_scratch, strict=True):
        assert source.is_contiguous() and target.is_contiguous()
        assert source.untyped_storage()._cdata == target.untyped_storage()._cdata == owner.untyped_storage()._cdata
        assert source.numel() <= target.numel() == owner.numel()


def test_generation_stops_at_chat_and_base_eos(tmp_path):
    from tokenizers import Tokenizer, models

    Tokenizer(models.WordLevel({"<base_eos>": 0, "<pad>": 1, "<|im_end|>": 2})).save(
        str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}))
    assert prepare_frontend(tmp_path, eos_token_ids=[0, 1])["eos_token_ids"] == [0, 1, 2]
    assert prepare_frontend(tmp_path, eos_token_ids=[0, 2])["eos_token_ids"] == [0, 2]
    with pytest.raises(ValueError, match="EOS token IDs"):
        prepare_frontend(tmp_path, eos_token_ids=[0, 0])
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<missing>"}))
    with pytest.raises(ValueError, match="EOS marker is missing"):
        prepare_frontend(tmp_path, eos_token_ids=[0, 1])


def test_vision_text_and_draft_scratch_declarations_are_disjoint(checkpoint_config):
    from dataclasses import fields, is_dataclass
    import torch
    from hyperflare_recipes.recipes.step5.decoder import Scratch
    from hyperflare_recipes.recipes.step5.vision import VisionScratch

    config = ModelConfig.from_dict(checkpoint_config)
    shard = TensorParallelShard(0, 4)
    vision = VisionScratch.allocate(65536, shard, 'meta')
    text = Scratch.allocate(config, shard, 4096, 1, 1048576, 'meta')
    decode = Scratch.allocate(config, shard, 16, 16, 1048576, 'meta')
    draft = Scratch.allocate(config, shard, 64, 64, 1048576, 'meta')

    def tensors(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif is_dataclass(value):
            for field in fields(value):
                yield from tensors(getattr(value, field.name))

    seen = set()
    for execution in (vision, text, decode, draft):
        for tensor in tensors(execution):
            storage = tensor.untyped_storage()._cdata
            assert storage not in seen
            seen.add(storage)
    vision_view = vision.rows(4096)
    vision_ref = VisionScratch.allocate(4096, shard, "meta")
    for parent, actual, expected in zip(
        tensors(vision), tensors(vision_view), tensors(vision_ref), strict=True
    ):
        assert actual.shape == expected.shape
        assert actual.stride() == expected.stride()
        assert actual.dtype == expected.dtype
        assert actual.untyped_storage()._cdata == parent.untyped_storage()._cdata

    text_view = text.rows(128, 1)
    text_ref = Scratch.allocate(config, shard, 128, 1, 1048576, "meta")
    for parent, actual, expected in zip(
        tensors(text), tensors(text_view), tensors(text_ref), strict=True
    ):
        assert actual.shape == expected.shape
        assert actual.stride() == expected.stride()
        assert actual.dtype == expected.dtype
        assert actual.untyped_storage()._cdata == parent.untyped_storage()._cdata
    assert text.attention.key.dtype == text.attention.value.dtype == torch.bfloat16


def _make_step5_vision_tensors(*, layers: int, width: int, hidden: int, seed: int = 1234):
    import torch

    gen = torch.Generator().manual_seed(seed)

    def _bf16(*shape):
        return torch.randn(shape, generator=gen, dtype=torch.bfloat16)

    tensors = {
        "vision_model.conv1.weight": _bf16(width, 3, 2, 2),
        "vision_model.positional_embedding": _bf16(16, width),
        "vision_model.ln_pre.weight": _bf16(width),
        "vision_model.ln_pre.bias": _bf16(width),
        "vision_model.vit_downsampler1.weight": _bf16(2 * width, width, 2, 2),
        "vision_model.vit_downsampler1.bias": _bf16(2 * width),
        "vision_model.vit_downsampler2.weight": _bf16(4 * width, 2 * width, 2, 2),
        "vision_model.vit_downsampler2.bias": _bf16(4 * width),
        "vit_large_projector.weight": _bf16(hidden, 4 * width),
    }
    for i in range(layers):
        p = f"vision_model.transformer.resblocks.{i}."
        tensors[p + "ln_1.weight"] = _bf16(width)
        tensors[p + "ln_1.bias"] = _bf16(width)
        tensors[p + "ln_2.weight"] = _bf16(width)
        tensors[p + "ln_2.bias"] = _bf16(width)
        tensors[p + "ls_1.gamma"] = _bf16(width)
        tensors[p + "ls_2.gamma"] = _bf16(width)
        tensors[p + "attn.in_proj_weight"] = _bf16(3 * width, width)
        tensors[p + "attn.in_proj_bias"] = _bf16(3 * width)
        tensors[p + "attn.out_proj.weight"] = _bf16(width, width)
        tensors[p + "attn.out_proj.bias"] = _bf16(width)
        tensors[p + "mlp.c_fc.weight"] = _bf16(8960, width)
        tensors[p + "mlp.c_fc.bias"] = _bf16(8960)
        tensors[p + "mlp.c_proj.weight"] = _bf16(width, 8960)
        tensors[p + "mlp.c_proj.bias"] = _bf16(width)
    return tensors


def _assert_vision_weights_match(weights, tensors, shard, *, width: int, hidden: int, n_layers: int):
    import torch

    first, last = shard.partition(width)
    m0, m1 = shard.partition(8960)
    d0, d1 = shard.partition(2 * width)
    h0, h1 = shard.partition(hidden)
    assert torch.equal(weights.patch.cpu(), tensors["vision_model.conv1.weight"].flatten(1))
    assert torch.equal(weights.position.cpu(), tensors["vision_model.positional_embedding"])
    assert torch.equal(weights.norm[0].cpu(), tensors["vision_model.ln_pre.weight"])
    assert torch.equal(weights.norm[1].cpu(), tensors["vision_model.ln_pre.bias"])
    assert torch.equal(weights.first[0].cpu(), tensors["vision_model.vit_downsampler1.weight"][d0:d1].flatten(1))
    assert torch.equal(weights.first[1].cpu(), tensors["vision_model.vit_downsampler1.bias"][d0:d1])
    assert torch.equal(weights.second[0].cpu(), tensors["vision_model.vit_downsampler2.weight"][:, d0:d1].flatten(1))
    assert torch.equal(weights.second[1].cpu(), tensors["vision_model.vit_downsampler2.bias"])
    assert torch.equal(weights.projector.cpu(), tensors["vit_large_projector.weight"][h0:h1, :])
    assert len(weights.layers) == n_layers
    for i, layer in enumerate(weights.layers):
        p = f"vision_model.transformer.resblocks.{i}."
        assert torch.equal(layer["norm1"][0].cpu(), tensors[p + "ln_1.weight"])
        assert torch.equal(layer["norm1"][1].cpu(), tensors[p + "ln_1.bias"])
        assert torch.equal(layer["norm2"][0].cpu(), tensors[p + "ln_2.weight"])
        assert torch.equal(layer["norm2"][1].cpu(), tensors[p + "ln_2.bias"])
        assert torch.equal(layer["scale1"].cpu(), tensors[p + "ls_1.gamma"])
        assert torch.equal(layer["scale2"].cpu(), tensors[p + "ls_2.gamma"])
        expected_qkv = torch.cat(
            [tensors[p + "attn.in_proj_weight"][j * width + first : j * width + last] for j in range(3)],
            dim=0,
        )
        expected_qkv_bias = torch.cat(
            [tensors[p + "attn.in_proj_bias"][j * width + first : j * width + last] for j in range(3)],
            dim=0,
        )
        assert torch.equal(layer["qkv"][0].cpu(), expected_qkv)
        assert torch.equal(layer["qkv"][1].cpu(), expected_qkv_bias)
        assert torch.equal(layer["output"][0].cpu(), tensors[p + "attn.out_proj.weight"][:, first:last])
        assert torch.equal(layer["output"][1].cpu(), tensors[p + "attn.out_proj.bias"])
        assert torch.equal(layer["up"][0].cpu(), tensors[p + "mlp.c_fc.weight"][m0:m1, :])
        assert torch.equal(layer["up"][1].cpu(), tensors[p + "mlp.c_fc.bias"][m0:m1])
        assert torch.equal(layer["down"][0].cpu(), tensors[p + "mlp.c_proj.weight"][:, m0:m1])
        assert torch.equal(layer["down"][1].cpu(), tensors[p + "mlp.c_proj.bias"])


def test_step5_vision_weights_load_batches_flushes_and_validates_bf16_cpu():
    """VisionWeights.load must batch all copies into 1 flush, preserve TP slicing, and reject non-BF16 before flushing."""
    from types import SimpleNamespace
    import torch
    from hyperflare_recipes.recipes.step5.vision_weights import VisionWeights

    width, hidden, n_layers = 16, 32, 3
    tensors = _make_step5_vision_tensors(layers=n_layers, width=width, hidden=hidden)

    class _CountingSession:
        def __init__(self):
            self.flushes = 0
            self.pending = []

        def flush(self):
            self.flushes += 1
            for dst, src in self.pending:
                dst.copy_(src)
            self.pending.clear()

    class _CountingVisionLoader:
        def __init__(self, sources, shard):
            self.config = SimpleNamespace(vision={"width": width, "layers": n_layers}, hidden=hidden)
            self.shard = shard
            self.device = torch.device("cpu")
            self._sources = sources
            self._session = _CountingSession()

        def _copy(self, dst, src):
            self._session.pending.append((dst, src))

        def _queue_tensor(self, name, *, dtype=None, extent=None, temporary=False):
            del temporary
            src = self._sources[name]
            if extent is not None:
                src = src[extent]
            dst = torch.empty(src.shape, dtype=src.dtype if dtype is None else dtype, device=self.device)
            self._copy(dst, src)
            return dst

    shard = TensorParallelShard(1, 2)
    loader = _CountingVisionLoader(tensors, shard)
    weights = VisionWeights.load(loader)
    assert loader._session.flushes == 1
    _assert_vision_weights_match(weights, tensors, shard, width=width, hidden=hidden, n_layers=n_layers)

    # Non-BF16 storage in a deep layer must fail closed BEFORE queuing any copies or flushing.
    bad = dict(tensors)
    bad["vision_model.transformer.resblocks.2.mlp.c_proj.weight"] = bad[
        "vision_model.transformer.resblocks.2.mlp.c_proj.weight"
    ].float()
    bad_loader = _CountingVisionLoader(bad, shard)
    with pytest.raises(ValueError, match="expected BF16 storage"):
        VisionWeights.load(bad_loader)
    assert bad_loader._session.flushes == 0
    assert bad_loader._session.pending == []


def test_step5_vision_weights_load_direct_loader_cuda(tmp_path):
    """Real DirectWeightLoader VisionWeights.load on CUDA executes 1 flush and matches disk tensors bitwise."""
    from types import SimpleNamespace
    import torch

    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("Set FLARE_RUN_CUDA_TESTS=1 on a CUDA GPU to run Step-5 VisionWeights CUDA test")

    from safetensors.torch import save_file
    from hyperflare_recipes.components.weights import DirectWeightLoader
    from hyperflare_recipes.recipes.step5.vision_weights import VisionWeights
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    width, hidden, n_layers = 64, 128, 4
    tensors = _make_step5_vision_tensors(layers=n_layers, width=width, hidden=hidden, seed=777)
    ckpt = tmp_path / "step5_vit"
    ckpt.mkdir()
    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(ckpt / shard_name))
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard_name for k in sorted(tensors)}})
    )
    manifest = inspect_indexed_checkpoint(ckpt)
    device = torch.device("cuda:0")
    shard = TensorParallelShard(0, 4)

    with DirectWeightLoader(manifest, device, prefixes=("vision_model.", "vit_large_projector.")) as loader:
        loader.config = SimpleNamespace(vision={"width": width, "layers": n_layers}, hidden=hidden)
        loader.shard = shard
        orig_flush = loader._session.flush
        flushes = 0

        def _counting_flush():
            nonlocal flushes
            flushes += 1
            orig_flush()

        loader._session.flush = _counting_flush
        weights = VisionWeights.load(loader)
        assert flushes == 1, f"expected 1 batched flush for Step-5 VisionWeights.load, got {flushes}"
        _assert_vision_weights_match(weights, tensors, shard, width=width, hidden=hidden, n_layers=n_layers)
