# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 vision encoder parity with the checkpoint implementation."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from transformers.models.gemma4.configuration_gemma4 import (
    Gemma4TextConfig,
    Gemma4VisionConfig,
)

from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.gemma4.vision import (
    PreparedVision,
    VisionMetadata,
    VisionScratch,
    VisionWeights,
    _PreparedClippableProjection,
    matches_supported_vision_contract,
    resolve_vision_tower_spec,
)
from tests.recipes.test_gemma4 import _vision_raw

CUDA = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                          reason="requires explicit GPU assignment and FLARE_RUN_CUDA_TESTS=1")


@pytest.mark.parametrize("clipped", [False, True])
def test_matches_supported_vision_contract_requires_matching_geometry_and_flags(clipped):
    raw = _vision_raw(clipped=clipped)
    spec = resolve_vision_tower_spec(raw)
    assert spec is not None and matches_supported_vision_contract(raw)
    assert resolve_vision_tower_spec({**raw, "rope_parameters": None, "attention_bias": None}) == spec
    assert spec == resolve_vision_tower_spec(Gemma4VisionConfig.from_dict(raw))
    assert spec.tower_bytes == (334_730_112 if clipped else 1_139_100_768)
    assert not matches_supported_vision_contract(None)
    assert matches_supported_vision_contract({**raw, "rope_theta": None})
    assert not matches_supported_vision_contract({k: v for k, v in raw.items() if k != "num_key_value_heads"})
    for field, value in (
        ("model_type", "gemma4_unified_vision"), ("attention_bias", True), ("hidden_activation", "gelu"),
        ("standardize", clipped), ("use_clipped_linears", not clipped), ("num_key_value_heads", 8),
        ("num_attention_heads", 8), ("hidden_size", 1024), ("head_dim", 128), ("num_hidden_layers", 15),
        ("intermediate_size", 4096), ("patch_size", 14), ("pooling_kernel_size", 2),
        ("position_embedding_size", 512), ("rope_parameters", {"rope_theta": 10000.0}),
    ):
        assert not matches_supported_vision_contract({**raw, field: value}), field


def test_unified_vision_is_rejected_before_loading_or_allocating():
    unsupported = {**_vision_raw(clipped=True), "model_type": "gemma4_unified_vision"}
    with pytest.raises(ValueError, match="27-layer.*16-layer"):
        VisionWeights.from_checkpoint(object(), unsupported, {"hidden_size": 3840})
    with pytest.raises(ValueError, match="27-layer.*16-layer"):
        VisionScratch.allocate(18, "cpu", text_hidden=3840, vision_config=unsupported)


class _TensorLoader(dict):
    """Read the tensors of an in-memory Transformers state dict by checkpoint key."""

    def load_tensor(self, name):
        return self[name]

    def load_tensors(self, names):
        return tuple(self[name] for name in names)


@pytest.fixture(scope="module", params=[False, True], ids=["standardized", "clipped"])
def vision_checkpoint(request):
    raw = _vision_raw(clipped=request.param)
    text = Gemma4TextConfig(hidden_size=1536 if request.param else 5376)
    module, embed = _modules(Gemma4VisionConfig.from_dict(raw), text)
    # Only the scalar bounds need values for loading and rebuild metadata checks.
    loader = _TensorLoader()
    for name, tensor in module.state_dict().items():
        value = torch.empty_like(tensor, device="cpu", dtype=torch.bfloat16)
        if value.ndim == 0:
            value.fill_(-torch.inf if name.endswith("_min") else torch.inf)
        loader[f"model.vision_tower.{name}"] = value
    loader["model.embed_vision.embedding_projection.weight"] = torch.empty_like(
        embed.embedding_projection.weight, device="cpu", dtype=torch.bfloat16
    )
    return raw, text, module, embed, loader


def test_vision_weights_from_checkpoint_preserves_every_persistent_view(vision_checkpoint):
    from ignition.preparation.rebuild_manifest import (
        declare_weights,
        rebuild_weights_metadata,
        weight_payload_declaration,
    )

    raw, text, module, _, loader = vision_checkpoint
    weights = VisionWeights.from_checkpoint(loader, raw, text)
    assert weights.projection.shape == (text.hidden_size, raw["hidden_size"])
    assert weights.parameters.keys() == dict(module.named_parameters()).keys()
    declaration = declare_weights({"vision": weights}, components=("vision",))
    metadata = rebuild_weights_metadata(declaration)
    assert not metadata["unavailable"]
    views = {t["name"]: t for t in metadata["tensors"]}
    assert views.keys() == {v["name"] for v in weight_payload_declaration(declaration)["views"]}
    assert len(views) == len(loader)
    assert views["vision.projection"]["address"] == weights.projection.data_ptr()
    assert sum(v["extent"] for k, v in views.items() if k != "vision.projection") == (
        334_730_112 if raw["use_clipped_linears"] else 1_139_100_768
    )
    if raw["standardize"]:
        assert not weights.buffers
        for key in ("std_bias", "std_scale"):
            assert views[f"vision.{key}"]["address"] == loader[f"model.vision_tower.{key}"].data_ptr()
    else:
        assert weights.std_bias is weights.std_scale is None
        assert len(weights.parameters) == 210 and len(weights.buffers) == 448
        assert weights.buffers.keys() == module.state_dict().keys() - weights.parameters.keys()
        for path, bound in weights.buffers.items():
            entry = views[f"vision.buffers[{path!r}]"]
            assert entry["shape"] == [] and entry["extent"] == 2
            assert entry["address"] == bound.data_ptr() == loader[f"model.vision_tower.{path}"].data_ptr()


def test_vision_weights_reject_incompatible_checkpoint_tensors(vision_checkpoint):
    raw, text, _, _, loader = vision_checkpoint
    projection = "model.embed_vision.embedding_projection.weight"
    invalid = [
        ("model.vision_tower.patch_embedder.input_proj.weight", torch.zeros(1, dtype=torch.bfloat16), "shape"),
        (projection, torch.empty(text.hidden_size, 1, dtype=torch.bfloat16), "projection"),
        (projection, torch.empty_like(loader[projection], dtype=torch.float32), "projection"),
    ]
    if raw["standardize"]:
        invalid.extend([
            ("model.vision_tower.std_bias", torch.zeros(1152), "BF16"),
            ("model.vision_tower.std_scale", torch.zeros(768, dtype=torch.bfloat16), "shape"),
        ])
    else:
        path = "model.vision_tower.encoder.layers.15.mlp.down_proj.output_max"
        invalid.extend([
            (path, None, "clip buffer.*output_max"),
            (path, torch.tensor(0.5), "BF16 scalar"),
            (path, torch.ones(1, dtype=torch.bfloat16), "BF16 scalar"),
            (path, torch.tensor(torch.nan, dtype=torch.bfloat16), "NaN"),
        ])
    for path, value, error in invalid:
        bad = _TensorLoader(loader)
        if value is None:
            del bad[path]
        else:
            bad[path] = value
        with pytest.raises(ValueError, match=error):
            VisionWeights.from_checkpoint(bad, raw, text)


def test_prepared_vision_rejects_missing_buffers_and_incompatible_scratch(vision_checkpoint):
    raw, text, module, embed, loader = vision_checkpoint
    weights = VisionWeights.load(module, embed, loader)
    scratch = VisionScratch.allocate(18, "cpu", text_hidden=text.hidden_size, vision_config=raw)
    metadata = VisionMetadata.allocate(18, "cpu")
    if raw["standardize"]:
        invalid = replace(weights, std_scale=None)
        error = "std_scale"
    else:
        invalid = replace(weights, buffers=weights.buffers.copy())
        del invalid.buffers["encoder.layers.15.self_attn.o_proj.input_min"]
        error = "clip buffer.*input_min"
    with pytest.raises(ValueError, match=error):
        PreparedVision(module, embed, scratch, metadata, invalid, session=None)
    for name in ("hidden", "query", "key", "value", "gate", "up", "normed", "output"):
        bad = replace(scratch, **{name: getattr(scratch, name)[..., :-1]})
        with pytest.raises(ValueError, match=f"{name} scratch"):
            PreparedVision(module, embed, bad, metadata, weights, session=None)


def test_clipped_projection_matches_hf_and_uses_live_scalar_bounds():
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ClippableLinear

    reference = Gemma4ClippableLinear(Gemma4VisionConfig(use_clipped_linears=True), 2, 2).bfloat16()
    reference.requires_grad_(False)
    reference.linear.weight.copy_(torch.tensor([[0.25, 0], [0, 4]]))
    reference.input_min.fill_(-1)
    reference.input_max.fill_(2)
    reference.output_min.fill_(-0.75)
    reference.output_max.fill_(0.5)
    buffers = {f"proj.{key}": value for key, value in reference.named_buffers()}
    prepared = _PreparedClippableProjection(reference.linear, buffers, "proj")
    x = torch.tensor([[-4, 1], [3, -1]], dtype=torch.bfloat16)
    expected = torch.tensor([[-0.25, 0.5], [0.5, -0.75]], dtype=torch.bfloat16)
    assert torch.equal(prepared(x), reference(x)) and torch.equal(prepared(x), expected)
    reference.input_min.fill_(-2)
    reference.output_max.fill_(1)
    assert torch.equal(prepared(x), reference(x)) and not torch.equal(prepared(x), expected)


@pytest.mark.parametrize("clipped", [False, True])
def test_vision_scratch_rows_slices_patch_and_pooled_buffers(clipped):
    config = _vision_raw(clipped=True) if clipped else None
    hidden, heads, dim, intermediate = (768, 12, 64, 3072) if clipped else (1152, 16, 72, 4304)
    scratch = VisionScratch.allocate(36, "cpu", text_hidden=64, vision_config=config)
    view = scratch.rows(18)
    assert view.patch_input.shape == (18, 768)
    assert view.hidden.shape == view.attention.shape == view.projected.shape == (18, hidden)
    assert view.query.shape == view.key.shape == view.value.shape == (18, heads, dim)
    assert view.gate.shape == view.up.shape == (18, intermediate)
    assert view.normed.shape == (2, hidden)
    assert view.output.shape == (2, 64)
    assert view.query.data_ptr() == scratch.query.data_ptr()
    assert view.output.data_ptr() == scratch.output.data_ptr()
    with pytest.raises(ValueError, match="capacity"):
        scratch.rows(45)
    with pytest.raises(ValueError, match="capacity"):
        scratch.rows(10)


def test_vision_metadata_allocate_sizes_cu_seqlens_by_image_count():
    meta_one = VisionMetadata.allocate(18, torch.device("cpu"))
    assert meta_one.cu_seqlens.shape == (2,)
    meta_three = VisionMetadata.allocate(18, torch.device("cpu"), images=3)
    assert meta_three.cu_seqlens.shape == (4,)
    for bad_images in (0, -2, True):
        with pytest.raises(ValueError, match="positive image count"):
            VisionMetadata.allocate(18, torch.device("cpu"), images=bad_images)


def test_pool_segments_matches_gemma4_pooler_on_mixed_aspect_ratios():
    from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionPooler

    from hyperflare_recipes.recipes.gemma4.vision import _pool_segments

    def grid(width, height):
        xs = torch.arange(width, dtype=torch.int64).repeat(height)
        ys = torch.arange(height, dtype=torch.int64).repeat_interleave(width)
        return torch.stack((xs, ys), dim=-1)

    capacity = 2520
    pos0 = grid(15, 21)
    pos1 = grid(45, 45)
    p0, p1 = pos0.shape[0], pos1.shape[0]
    t0, t1 = p0 // 9, p1 // 9
    torch.manual_seed(0)
    h0 = torch.randn(p0, 1152, dtype=torch.bfloat16)
    h1 = torch.randn(p1, 1152, dtype=torch.bfloat16)

    pooler = Gemma4VisionPooler(Gemma4VisionConfig(hidden_size=1152))
    expected0, _ = pooler(h0[None], pos0[None], torch.zeros((1, p0), dtype=torch.bool), output_length=t0)
    expected1, _ = pooler(h1[None], pos1[None], torch.zeros((1, p1), dtype=torch.bool), output_length=t1)

    packed_hidden = torch.randn(capacity, 1152, dtype=torch.bfloat16)
    packed_hidden[:p0] = h0
    packed_hidden[p0:p0 + p1] = h1
    packed_pos = torch.full((capacity, 2), -1, dtype=torch.int64)
    packed_pos[:p0] = pos0
    packed_pos[p0:p0 + p1] = pos1
    padding = (packed_pos == -1).all(-1)
    # Include a trailing zero-length segment [p0 + p1, p0 + p1].
    cu = torch.tensor([0, p0, p0 + p1, p0 + p1], dtype=torch.int32)
    pooled = _pool_segments(packed_hidden, packed_pos, padding, cu, pooler.root_hidden_size)
    torch.testing.assert_close(pooled[:t0], expected0[0], rtol=1e-2, atol=0.2)
    torch.testing.assert_close(pooled[t0:t0 + t1], expected1[0], rtol=1e-2, atol=0.2)
    assert not pooled[t0 + t1:].count_nonzero()


def snapshot(aliases=("gemma-4-31b", "gemma-4-31b-nvfp4")) -> Path:
    from hyperflare_recipes.recipes import resolve

    hub = Path(os.environ.get("HF_HUB_CACHE") or (Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"))
    for alias in aliases:
        try:
            path = resolve(alias).snapshot(hub)
        except Exception:
            continue
        if (
            path is not None
            and (path / "config.json").is_file()
            and ((path / "model.safetensors.index.json").is_file() or (path / "model.safetensors").is_file())
        ):
            return path
    pytest.skip(f"No cached checkpoint among {aliases}")


def _configs(path):
    raw = json.loads((path / "config.json").read_text())
    vision = Gemma4VisionConfig.from_dict(raw["vision_config"])
    vision._attn_implementation = "eager"
    text = Gemma4TextConfig.from_dict(raw["text_config"])
    return vision, text


def _modules(vision, text):
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4MultimodalEmbedder,
        Gemma4VisionModel,
    )
    with torch.device("meta"):
        module = Gemma4VisionModel(vision)
        embed = Gemma4MultimodalEmbedder(vision, text)
    return module.eval().requires_grad_(False), embed.eval().requires_grad_(False)


def _assign(module, embed, weights):
    for path, tensor in weights.parameters.items():
        parent, _, attribute = path.rpartition(".")
        setattr(module.get_submodule(parent), attribute,
                torch.nn.Parameter(tensor, requires_grad=False))
    if weights.std_bias is not None:
        module.std_bias = torch.nn.Buffer(weights.std_bias)
    if weights.std_scale is not None:
        module.std_scale = torch.nn.Buffer(weights.std_scale)
    for path, tensor in weights.buffers.items():
        parent, _, attribute = path.rpartition(".")
        setattr(module.get_submodule(parent), attribute, torch.nn.Buffer(tensor))
    embed.embedding_projection.weight = torch.nn.Parameter(weights.projection, requires_grad=False)
    return module, embed


def _input(path, capacity):
    from PIL import Image
    from transformers import AutoImageProcessor

    processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
    width, height = 91, 37
    pixels = bytes(component for y in range(height) for x in range(width)
                   for component in ((x * 7 + 31) % 256, (y * 11) % 256, (x + y * 3) % 256))
    result = processor(images=[Image.frombytes("RGB", (width, height), pixels)], return_tensors="pt")
    positions = result["image_position_ids"][0]
    valid = (positions >= 0).all(-1)
    patches = int(valid.sum())
    padded_pixels = torch.zeros((capacity, 768), dtype=torch.float32)
    padded_positions = torch.full((capacity, 2), -1, dtype=torch.int64)
    padded_pixels[:patches] = result["pixel_values"][0, :patches]
    padded_positions[:patches] = positions[:patches]
    return padded_pixels, padded_positions, patches, int(result["num_soft_tokens_per_image"][0])


def _check_stages(prepared, reference, reference_embed, pixels, metadata, patches, tokens, *, start=0, exact=False):
    """Compare each stage for one packed image using identical inputs to isolate arithmetic and layout errors."""
    from transformers.masking_utils import create_bidirectional_mask

    from hyperflare_recipes.recipes.gemma4.vision import _pool_segments

    errors = []

    def compare(name, actual, expected):
        if exact:
            torch.testing.assert_close(actual, expected, atol=0, rtol=0, msg=lambda msg: f"{name}: {msg}")
        relative = float((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12))
        errors.append((name, relative))
        assert relative < 0.03, errors

    capacity = prepared.capacity
    padding = (metadata.position_ids == -1).all(-1)
    patch_rows = slice(start, start + patches)
    token_rows = slice(start // 9, start // 9 + tokens)
    valid_pos = metadata.position_ids[None, patch_rows]
    no_pad = torch.zeros((1, patches), dtype=torch.bool, device=pixels.device)

    patch_input = ((pixels.float() - 0.5) * 2).to(torch.bfloat16)
    actual_patch = prepared.patch_linear(patch_input) + prepared.module.patch_embedder._position_embeddings(
        metadata.position_ids, padding
    )
    ref_hidden = reference.patch_embedder(pixels[None, patch_rows], valid_pos, no_pad)
    compare("patch", actual_patch[patch_rows], ref_hidden[0])

    ref_mask = create_bidirectional_mask(
        config=reference.config,
        inputs_embeds=ref_hidden,
        attention_mask=torch.ones((1, patches), dtype=torch.bool, device=pixels.device),
    )
    ref_rope = reference.encoder.rotary_emb(ref_hidden, valid_pos)
    actual_buf = torch.zeros((capacity, ref_hidden.shape[-1]), dtype=ref_hidden.dtype, device=pixels.device)
    actual_cos, actual_sin = prepared.module.encoder.rotary_emb(actual_buf, metadata.position_ids[None])
    actual_cos, actual_sin = actual_cos[0], actual_sin[0]

    for index, (actual_block, ref_block) in enumerate(
        zip(prepared.module.encoder.layers, reference.encoder.layers, strict=True)
    ):
        actual_buf.zero_()
        actual_buf[patch_rows] = ref_hidden[0]
        actual_out = actual_block(
            actual_buf,
            attention_mask=None,
            position_embeddings=(actual_cos, actual_sin),
            position_ids=metadata.position_ids,
            cu_seqlens=metadata.cu_seqlens,
        )
        ref_out = ref_block(
            ref_hidden,
            attention_mask=ref_mask,
            position_embeddings=ref_rope,
            position_ids=valid_pos,
        )
        compare(f"block{index}", actual_out[patch_rows], ref_out[0])
        ref_hidden = ref_out

    actual_buf.zero_()
    actual_buf[patch_rows] = ref_hidden[0]
    actual_pooled = _pool_segments(
        actual_buf, metadata.position_ids, padding, metadata.cu_seqlens, prepared.module.pooler.root_hidden_size
    )
    ref_pooled, _ = reference.pooler(ref_hidden, valid_pos, no_pad, output_length=tokens)
    if reference.config.standardize:
        actual_pooled = (actual_pooled - prepared.module.std_bias.float()) * prepared.module.std_scale.float()
        ref_pooled = (ref_pooled - reference.std_bias.float()) * reference.std_scale.float()
    ref_features = ref_pooled[0].bfloat16()
    compare("pooled_features", actual_pooled[token_rows].bfloat16(), ref_features)

    embed_input = torch.zeros_like(actual_pooled, dtype=torch.bfloat16)
    embed_input[token_rows] = ref_features
    actual_embed = prepared.embedding_projection(prepared.embed.embedding_pre_projection_norm(embed_input))[token_rows]
    ref_out_embed = reference_embed(ref_features[None])[0]
    compare("embed", actual_embed, ref_out_embed)
    return max(relative for _, relative in errors)


def _randomize_clipped_vision(reference, embed, generator, *, exact):
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ClippableLinear

    for name, weight in (*reference.named_parameters(), *embed.named_parameters()):
        if weight.ndim == 1:
            if "post_" in name:
                weight.fill_(1 / 64)
            elif "self_attn" in name:
                weight.fill_(0.25)
            else:
                weight.fill_(1)
        elif not exact:
            weight.normal_(std=0.02, generator=generator)
        elif weight.ndim == 2:
            # Random channel selections keep dot products exactly representable in BF16.
            index = torch.randint(weight.shape[1], (weight.shape[0], 1), device=weight.device, generator=generator)
            weight.zero_().scatter_(1, index, 1.0)
        else:
            weight.zero_()  # The exact case keeps patches constant within each image.
    clip_index = 0
    for name, layer in reference.named_modules():
        if isinstance(layer, Gemma4ClippableLinear):
            # Assign distinct asymmetric bounds per layer and projection so swapped clip bindings fail parity.
            # The gated product entering down_proj has a smaller range than the normalized inputs.
            base = 1 / 256 if name.endswith("down_proj") else 0.25
            lo_scale = 0.75 + 0.004 * (clip_index % 17)
            hi_scale = 0.85 + 0.005 * ((clip_index * 3 + 5) % 19)
            out_lo_scale = 0.40 + 0.003 * ((clip_index * 7 + 1) % 13)
            out_hi_scale = 0.50 + 0.004 * ((clip_index * 11 + 2) % 15)
            layer.input_min.fill_(-base * lo_scale)
            layer.input_max.fill_(base * hi_scale)
            layer.output_min.fill_(-base * out_lo_scale)
            layer.output_max.fill_(base * out_hi_scale)
            clip_index += 1


def test_direct_weight_loader_loads_scalar_clip_buffers_and_rejects_missing(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from safetensors.torch import load_file, save_file

    raw = _vision_raw(clipped=True)
    text = Gemma4TextConfig(hidden_size=1536)
    module, embed = _modules(Gemma4VisionConfig.from_dict(raw), text)
    tensors = {}
    for index, (name, tensor) in enumerate(module.state_dict().items()):
        value = torch.zeros(tensor.shape, dtype=torch.bfloat16)
        if value.ndim == 0:
            value.fill_(-0.25 - 0.001 * index if name.endswith("_min") else 0.25 + 0.001 * index)
        tensors[f"model.vision_tower.{name}"] = value
    tensors["model.embed_vision.embedding_projection.weight"] = torch.zeros(
        embed.embedding_projection.weight.shape, dtype=torch.bfloat16
    )

    def enter(loader):
        selected = loader._selected_names()
        loaded = {}
        for shard_name in sorted({loader.manifest.tensors[name].shard for name in selected}):
            for name, value in load_file(loader.manifest.snapshot / shard_name).items():
                if name in selected:
                    loaded[name] = value
        loader._sources = loaded
        loader._session = SimpleNamespace(flush=lambda: None)
        loader._copy = lambda dst, src, **kwargs: dst.copy_(src)
        return loader

    monkeypatch.setattr(DirectWeightLoader, "__enter__", enter)
    monkeypatch.setattr(DirectWeightLoader, "__exit__", lambda *args: None)

    shard = tmp_path / "model.safetensors"
    save_file(tensors, shard)
    manifest = inspect_indexed_checkpoint(tmp_path)
    with DirectWeightLoader(manifest, torch.device("cpu"),
                            prefixes=("model.vision_tower.", "model.embed_vision.")) as loader:
        weights = VisionWeights.from_checkpoint(loader, raw, text)
    assert weights.std_bias is weights.std_scale is None
    assert len(weights.parameters) == 210 and len(weights.buffers) == 448
    for path, bound in weights.buffers.items():
        assert bound.shape == () and bound.dtype == torch.bfloat16
        assert torch.equal(bound, tensors[f"model.vision_tower.{path}"])

    missing_key = "model.vision_tower.encoder.layers.15.mlp.down_proj.output_max"
    del tensors[missing_key]
    bad_dir = tmp_path / "missing_clip"
    bad_dir.mkdir()
    save_file(tensors, bad_dir / "model.safetensors")
    bad_manifest = inspect_indexed_checkpoint(bad_dir)
    with DirectWeightLoader(bad_manifest, torch.device("cpu"),
                            prefixes=("model.vision_tower.", "model.embed_vision.")) as loader:
        with pytest.raises(ValueError, match="clip buffer.*output_max"):
            VisionWeights.from_checkpoint(loader, raw, text)


@CUDA
@torch.no_grad()
def test_standardized_1152_vision_matches_hf_and_cuda_graph_replay():
    from b12x.preparation import PreparationSession
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionRotaryEmbedding

    from tests.components._triton_test_support import (
        assert_cuda_graph_zero_alloc_replay,
    )

    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.fail("assign a CUDA device explicitly")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    previous_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        generator = torch.Generator(device=device).manual_seed(211)
        vision = Gemma4VisionConfig.from_dict(_vision_raw(clipped=False))
        vision._attn_implementation = "eager"
        text = Gemma4TextConfig(hidden_size=2816)
        reference, reference_embed = _modules(vision, text)
        reference.bfloat16().to_empty(device=device)
        reference_embed.bfloat16().to_empty(device=device)
        reference.encoder.rotary_emb = Gemma4VisionRotaryEmbedding(vision).to(device)
        for name, weight in (*reference.named_parameters(), *reference_embed.named_parameters()):
            if weight.ndim == 1:
                weight.fill_(1 / 64 if "post_" in name else (0.25 if "self_attn" in name else 1))
            else:
                weight.normal_(std=0.02, generator=generator)
        reference.std_bias.normal_(std=0.1, generator=generator)
        reference.std_scale.uniform_(0.5, 1.5, generator=generator)
        loader = _TensorLoader({f"model.vision_tower.{k}": t for k, t in reference.state_dict().items()})
        loader["model.embed_vision.embedding_projection.weight"] = reference_embed.embedding_projection.weight.detach()
        weights = VisionWeights.from_checkpoint(loader, vision, text)
        assert not weights.buffers and weights.std_bias is not None and weights.std_scale is not None

        capacity = 630
        positions = [torch.cartesian_prod(torch.arange(h, device=device), torch.arange(w, device=device)).flip(1)
                     for w, h in ((9, 12), (21, 9))]
        images = [torch.rand((len(pos), 768), device=device, generator=generator) for pos in positions]
        expected = [reference_embed(reference(img[None], pos[None]).last_hidden_state)
                    for img, pos in zip(images, positions, strict=True)]

        pixels = torch.full((capacity, 768), 17.25, device=device)
        metadata = VisionMetadata.allocate(capacity, device, images=2)
        output = torch.empty((capacity // 9, text.hidden_size), device=device, dtype=torch.bfloat16)
        arena = ScratchArena(device)
        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            scratch = VisionScratch.allocate(capacity, device, text_hidden=text.hidden_size, vision_config=vision)
            prepared = PreparedVision(
                *_modules(vision, text), scratch, metadata, weights, session=session, workspace=arena,
            ).functional(session=session)
            session.freeze()
            arena.finalize()
            arena.freeze()
            arena.release_preparation()
            del scratch

            def run_step():
                return output.copy_(prepared(pixels, metadata))

            compiled = compile_forward(run_step)
            compiled()

            def reset():
                start = 0
                for i in range(2):
                    end = start + len(images[i])
                    pixels[start:end].copy_(images[i])
                    metadata.position_ids[start:end].copy_(positions[i])
                    metadata.cu_seqlens[i + 1:].fill_(end)
                    start = end
                metadata.num_patches.fill_(start)
                output.fill_(torch.nan)

            assert_cuda_graph_zero_alloc_replay(compiled, (output,), reset=reset, check_determinism=True)
            start = 0
            for i in range(2):
                patches = len(images[i])
                tokens = patches // 9
                _check_stages(prepared, reference, reference_embed, pixels, metadata, patches, tokens,
                              start=start, exact=False)
                actual = output[start // 9:start // 9 + tokens]
                relative = (actual.float() - expected[i].float()).norm() / expected[i].float().norm()
                assert relative < 0.03, (i, relative)
                start += patches
            assert not output[start // 9:].count_nonzero()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_allow_tf32


@CUDA
@pytest.mark.parametrize("exact", [True, False], ids=["exact", "dense"])
@torch.no_grad()
def test_clipped_768_vision_matches_hf_gemma4_vision_model_and_cuda_graph_replay(exact):
    from b12x.preparation import PreparationSession
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4ClippableLinear,
        Gemma4VisionRotaryEmbedding,
    )

    from tests.components._triton_test_support import (
        assert_cuda_graph_zero_alloc_replay,
    )

    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.fail("assign a CUDA device explicitly")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    previous_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        _run_clipped_768_vision_cuda_check(
            exact,
            device,
            PreparationSession=PreparationSession,
            compile_forward=compile_forward,
            ScratchArena=ScratchArena,
            Gemma4ClippableLinear=Gemma4ClippableLinear,
            Gemma4VisionRotaryEmbedding=Gemma4VisionRotaryEmbedding,
            assert_cuda_graph_zero_alloc_replay=assert_cuda_graph_zero_alloc_replay,
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_allow_tf32


def _run_clipped_768_vision_cuda_check(
    exact,
    device,
    *,
    PreparationSession,
    compile_forward,
    ScratchArena,
    Gemma4ClippableLinear,
    Gemma4VisionRotaryEmbedding,
    assert_cuda_graph_zero_alloc_replay,
):
    generator = torch.Generator(device=device).manual_seed(173)
    vision = Gemma4VisionConfig.from_dict(_vision_raw(clipped=True))
    vision._attn_implementation = "eager"
    text = Gemma4TextConfig(hidden_size=1536 if exact else 2560)
    reference, reference_embed = _modules(vision, text)
    reference.bfloat16().to_empty(device=device)
    reference_embed.bfloat16().to_empty(device=device)
    reference.encoder.rotary_emb = Gemma4VisionRotaryEmbedding(vision).to(device)
    _randomize_clipped_vision(reference, reference_embed, generator, exact=exact)
    loader = _TensorLoader({f"model.vision_tower.{k}": t for k, t in reference.state_dict().items()})
    loader["model.embed_vision.embedding_projection.weight"] = reference_embed.embedding_projection.weight.detach()
    weights = VisionWeights.from_checkpoint(loader, vision, text)

    capacity = 630
    positions = [torch.cartesian_prod(torch.arange(h, device=device), torch.arange(w, device=device)).flip(1)
                 for w, h in ((9, 12), (21, 9))]
    if exact:
        # Constant values within a segment make attention independent of softmax reduction order.
        # Opposite signs across segments expose accidental cross-image attention.
        patch = torch.randint(2, (1, 768), device=device, generator=generator).float()
        images = [patch.expand(len(positions[0]), -1), (1 - patch).expand(len(positions[1]), -1)]
    else:
        images = [torch.rand((len(pos), 768), device=device, generator=generator) for pos in positions]

    def encode(image, pos):
        return reference_embed(reference(image[None], pos[None]).last_hidden_state)

    expected = [encode(image, pos) for image, pos in zip(images, positions, strict=True)]
    if not exact:
        # Disable one family at a time without changing any weight or clipping buffer.
        for family in ("self_attn", "mlp"):
            layers = [layer for name, layer in reference.named_modules()
                      if family in name and isinstance(layer, Gemma4ClippableLinear)]
            for layer in layers:
                layer.use_clipped_linears = False
            unclipped = encode(images[0], positions[0])
            for layer in layers:
                layer.use_clipped_linears = True
            delta = (unclipped.float() - expected[0].float()).norm() / expected[0].float().norm()
            assert delta > 0.03, (family, delta)

    pixels = torch.full((capacity, 768), 17.25, device=device)
    metadata = VisionMetadata.allocate(capacity, device, images=2)
    output = torch.empty((capacity // 9, text.hidden_size), device=device, dtype=torch.bfloat16)
    arena = ScratchArena(device)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        scratch = VisionScratch.allocate(capacity, device, text_hidden=text.hidden_size, vision_config=vision)
        prepared = PreparedVision(
            *_modules(vision, text), scratch, metadata, weights, session=session, workspace=arena,
        ).functional(session=session)
        session.freeze()
        arena.finalize()
        arena.freeze()
        arena.release_preparation()
        del scratch

        def run_step():
            return output.copy_(prepared(pixels, metadata))

        compiled = compile_forward(run_step)
        compiled()
        for count in (1, 2):
            # Capture on the preceding layout, then change the live rows and poison the destination.
            def reset(count=count):
                start = 0
                for i in range(count):
                    end = start + len(images[i])
                    pixels[start:end].copy_(images[i])
                    metadata.position_ids[start:end].copy_(positions[i])
                    metadata.cu_seqlens[i + 1:].fill_(end)
                    start = end
                metadata.num_patches.fill_(start)
                output.fill_(torch.nan)

            assert_cuda_graph_zero_alloc_replay(compiled, (output,), reset=reset, check_determinism=True)
            start = 0
            for i in range(count):
                patches = len(images[i])
                tokens = patches // 9
                _check_stages(prepared, reference, reference_embed, pixels, metadata, patches, tokens,
                              start=start, exact=exact)
                actual = output[start // 9:start // 9 + tokens]
                if exact:
                    torch.testing.assert_close(actual, expected[i], rtol=0, atol=0)
                else:
                    relative = (actual.float() - expected[i].float()).norm() / expected[i].float().norm()
                    assert relative < 0.03, (count, i, relative)
                start += patches
            assert not output[start // 9:].count_nonzero()


@CUDA
@pytest.mark.parametrize(
    "aliases",
    [
        pytest.param(("gemma-4-31b", "gemma-4-31b-nvfp4"), id="standardized"),
        pytest.param(("gemma-4-e2b", "gemma-4-e4b", "gemma-4-e4b-nvfp4"), id="clipped"),
    ],
)
@torch.no_grad()
def test_vision_encoder_matches_checkpoint(aliases, record_property):
    from b12x.preparation import PreparationSession
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena

    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.fail("assign a CUDA device explicitly")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    path = snapshot(aliases)
    manifest = inspect_indexed_checkpoint(path)
    capacity = 2520
    vision_cfg, text_cfg = _configs(path)
    module, embed = _modules(vision_cfg, text_cfg)
    with DirectWeightLoader(manifest, device,
                            prefixes=("model.vision_tower.", "model.embed_vision.")) as loader:
        weights = VisionWeights.load(module, embed, loader)
    reference, reference_embed = _assign(*_modules(*_configs(path)), weights)
    from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionRotaryEmbedding
    reference.encoder.rotary_emb = Gemma4VisionRotaryEmbedding(reference.config).to(device)
    pixels, positions, patches, tokens = _input(path, capacity)
    pixels, positions = pixels.to(device), positions.to(device)
    expected = reference_embed(reference(pixels[None], positions[None]).last_hidden_state).float()
    reference.config._attn_implementation = "sdpa"
    sdpa = reference_embed(reference(pixels[None], positions[None]).last_hidden_state).float()
    reference.config._attn_implementation = "eager"
    spread = float((sdpa - expected).norm() / expected.norm().clamp_min(1e-12))

    # Poison trailing padded pixel rows to verify padding rows never leak into live output.
    pixels[patches:].fill_(17.25)

    arena = ScratchArena(device)
    scratch = VisionScratch.allocate(
        capacity, device, text_hidden=weights.projection.shape[0], vision_config=vision_cfg
    )
    template_metadata = VisionMetadata.allocate(capacity, device, images=2)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        prepared = PreparedVision(
            module, embed, scratch, template_metadata, weights,
            session=session, workspace=arena,
        )
        foreign_metadata = VisionMetadata.allocate(capacity, device, images=2)
        with pytest.raises(ValueError, match="bound PreparedVision"):
            prepared(pixels, foreign_metadata)
        del foreign_metadata
        prepared = prepared.functional(session=session)
        session.freeze()
        arena.finalize()
        arena.freeze()
        arena.release_preparation()
        assert arena.nbytes == 0
        assert prepared.scratch is prepared.metadata is None
        del scratch, template_metadata

        metadata = VisionMetadata.allocate(capacity, device, images=2)
        metadata.position_ids.copy_(positions)
        metadata.cu_seqlens.copy_(torch.tensor([0, patches, patches], dtype=torch.int32, device=device))
        metadata.num_patches.fill_(patches)
        output = torch.empty((capacity // 9, weights.projection.shape[0]), dtype=torch.bfloat16, device=device)

        def run_step():
            return output.copy_(prepared(pixels, metadata))

        compiled = compile_forward(run_step)
        compiled()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            compiled()
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        assert not output[tokens:].count_nonzero()
        actual = output[:tokens].float()

        max_stage_error = _check_stages(prepared, reference, reference_embed, pixels, metadata, patches, tokens)
        record_property("maximum_stage_relative_l2", max_stage_error)

        # Measure canonical eager-vs-SDPA spread on reference to calibrate whole-tower BF16 drift
        # while enforcing < 0.03 per-stage L2 error via _check_stages above.
        relative = float((actual - expected).norm() / expected.norm().clamp_min(1e-12))
        cosine = float(torch.nn.functional.cosine_similarity(
            actual.flatten(), expected.flatten(), dim=0))
        norm_ratio = float(actual.norm() / expected.norm().clamp_min(1e-12))
        max_abs_ratio = float((actual - expected).abs().max() / expected.abs().max().clamp_min(1e-12))
        metrics = {
            "relative_l2": relative,
            "canonical_backend_relative_l2": spread,
            "maximum_stage_relative_l2": max_stage_error,
            "cosine": cosine,
            "norm_ratio": norm_ratio,
            "max_abs_ratio": max_abs_ratio,
        }
        print(f"gemma4_vision_parity={json.dumps(metrics)}")
        record_property("numerical_error", json.dumps(metrics))
        assert relative < spread + 0.03, metrics
        assert cosine > 0.99, cosine
        assert abs(norm_ratio - 1) < 0.02, norm_ratio

        # Multi-sequence cu_seqlens isolation and segmented pooling: pack two (0, 0)-based images
        # of distinct aspect ratios (15x21 = 315 patches / 35 tokens and 45x45 = 2025 patches / 225 tokens)
        # and verify both images match single-image execution and the checkpoint reference inside CUDAGraph.
        def _grid(width, height):
            xs = torch.arange(width, device=device, dtype=torch.int64).repeat(height)
            ys = torch.arange(height, device=device, dtype=torch.int64).repeat_interleave(width)
            return torch.stack((xs, ys), dim=-1)

        grid0 = _grid(15, 21)
        grid1 = _grid(45, 45)
        p0, p1 = grid0.shape[0], grid1.shape[0]
        t0, t1 = p0 // 9, p1 // 9
        img0_pixels = pixels[:p0].clone()
        img1_pixels = ((torch.arange(p1 * 768, device=device, dtype=torch.float32).reshape(p1, 768) % 97) / 96.0)
        ref0 = reference_embed(reference(img0_pixels[None], grid0[None]).last_hidden_state).float()
        ref1 = reference_embed(reference(img1_pixels[None], grid1[None]).last_hidden_state).float()

        pixels.fill_(17.25)
        pixels[:p0] = img0_pixels
        metadata.position_ids.fill_(-1)
        metadata.position_ids[:p0] = grid0
        metadata.cu_seqlens.copy_(torch.tensor([0, p0, p0], dtype=torch.int32, device=device))
        metadata.num_patches.fill_(p0)
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        single0_out = output[:t0].float().clone()

        pixels.fill_(17.25)
        pixels[:p1] = img1_pixels
        metadata.position_ids.fill_(-1)
        metadata.position_ids[:p1] = grid1
        metadata.cu_seqlens.copy_(torch.tensor([0, p1, p1], dtype=torch.int32, device=device))
        metadata.num_patches.fill_(p1)
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        single1_out = output[:t1].float().clone()

        pixels.fill_(17.25)
        pixels[:p0] = img0_pixels
        pixels[p0:p0 + p1] = img1_pixels
        metadata.position_ids.fill_(-1)
        metadata.position_ids[:p0] = grid0
        metadata.position_ids[p0:p0 + p1] = grid1
        metadata.cu_seqlens.copy_(torch.tensor([0, p0, p0 + p1], dtype=torch.int32, device=device))
        metadata.num_patches.fill_(p0 + p1)
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        assert not output[t0 + t1:].count_nonzero()
        packed0 = output[:t0].float()
        packed1 = output[t0:t0 + t1].float()
        c0 = float(torch.nn.functional.cosine_similarity(packed0.flatten(), single0_out.flatten(), dim=0))
        c1 = float(torch.nn.functional.cosine_similarity(packed1.flatten(), single1_out.flatten(), dim=0))
        assert c0 > 0.9999, c0
        assert c1 > 0.9999, c1
        for packed_img, ref_img in ((packed0, ref0), (packed1, ref1)):
            assert float((packed_img - ref_img).norm() / ref_img.norm().clamp_min(1e-12)) < 0.15
            assert float(torch.nn.functional.cosine_similarity(
                packed_img.flatten(), ref_img.flatten(), dim=0)) > 0.99

        merged_meta = VisionMetadata.allocate(capacity, device)
        merged_meta.position_ids.copy_(metadata.position_ids)
        merged_meta.cu_seqlens.copy_(torch.tensor([0, p0 + p1], dtype=torch.int32, device=device))
        merged_meta.num_patches.fill_(p0 + p1)
        merged_out = prepared(pixels, merged_meta)
        merged_diff = float(
            (merged_out[:t0].float() - single0_out).norm()
            / single0_out.norm().clamp_min(1e-12)
        )
        assert merged_diff > 1e-2, merged_diff
