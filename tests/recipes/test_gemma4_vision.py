# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 vision encoder parity with the checkpoint implementation."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.components.weights import DirectWeightLoader
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from hyperflare_recipes.recipes.gemma4.vision import (
    PreparedVision,
    VisionMetadata,
    VisionScratch,
    VisionWeights,
    matches_supported_vision_contract,
)

CUDA = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                          reason="requires explicit GPU assignment and FLARE_RUN_CUDA_TESTS=1")


def test_matches_supported_vision_contract_accepts_31b_and_26b_and_rejects_e2b_and_12b():
    from transformers.models.gemma4.configuration_gemma4 import Gemma4VisionConfig

    supported = {
        "model_type": "gemma4_vision",
        "hidden_size": 1152,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "head_dim": 72,
        "intermediate_size": 4304,
        "num_hidden_layers": 27,
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "attention_bias": False,
        "hidden_activation": "gelu_pytorch_tanh",
        "standardize": True,
        "use_clipped_linears": False,
    }
    assert matches_supported_vision_contract(supported)
    assert matches_supported_vision_contract(Gemma4VisionConfig.from_dict(supported))
    assert not matches_supported_vision_contract(None)
    assert not matches_supported_vision_contract({k: v for k, v in supported.items() if k != "num_key_value_heads"})
    assert not matches_supported_vision_contract({**supported, "num_key_value_heads": 8})
    assert not matches_supported_vision_contract({**supported, "attention_bias": True})
    assert not matches_supported_vision_contract({**supported, "hidden_activation": "gelu"})
    assert not matches_supported_vision_contract({**supported, "standardize": False})
    assert not matches_supported_vision_contract({**supported, "use_clipped_linears": True})
    assert not matches_supported_vision_contract({**supported, "model_type": "gemma4_unified_vision"})
    # E2B / E4B use a 16-block 768-dim clipped-linear tower without standardize buffers.
    assert not matches_supported_vision_contract({
        "model_type": "gemma4_vision",
        "hidden_size": 768,
        "num_attention_heads": 12,
        "num_key_value_heads": 12,
        "head_dim": 64,
        "intermediate_size": 3072,
        "num_hidden_layers": 16,
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "standardize": False,
        "use_clipped_linears": True,
    })


def test_vision_weights_from_checkpoint_rejects_unsupported_config_before_loading():
    from transformers.models.gemma4.configuration_gemma4 import (
        Gemma4TextConfig,
        Gemma4VisionConfig,
    )

    e2b_vision = {
        "model_type": "gemma4_vision",
        "hidden_size": 768,
        "num_attention_heads": 12,
        "num_key_value_heads": 12,
        "head_dim": 64,
        "intermediate_size": 3072,
        "num_hidden_layers": 16,
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "standardize": False,
        "use_clipped_linears": True,
    }
    with pytest.raises(ValueError, match="27-layer 1152-dim standardized non-clipped"):
        VisionWeights.from_checkpoint(object(), e2b_vision, {"hidden_size": 1536})

    from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel

    with torch.device("meta"):
        vision_cfg = Gemma4VisionConfig(
            hidden_size=1152,
            num_attention_heads=16,
            num_key_value_heads=16,
            head_dim=72,
            intermediate_size=4304,
            num_hidden_layers=27,
            standardize=True,
            use_clipped_linears=False,
        )
        meta_module = Gemma4VisionModel(vision_cfg)
    expected_shapes = {f"model.vision_tower.{name}": p.shape for name, p in meta_module.named_parameters()}
    expected_shapes["model.vision_tower.std_bias"] = (1152,)
    expected_shapes["model.vision_tower.std_scale"] = (1152,)

    class StubLoader:
        def load_tensor(self, name):
            if name == "model.embed_vision.embedding_projection.weight":
                return torch.zeros((256, 1152), dtype=torch.bfloat16)
            return torch.zeros((1,), dtype=torch.bfloat16)

        def load_tensors(self, names):
            return tuple(torch.zeros(expected_shapes[name], dtype=torch.bfloat16) for name in names)

    text_cfg = Gemma4TextConfig(hidden_size=256)
    weights = VisionWeights.from_checkpoint(StubLoader(), vision_cfg, text_cfg)
    assert weights.projection.shape == (256, 1152)

    class BadShapeLoader(StubLoader):
        def load_tensors(self, names):
            tensors = list(super().load_tensors(names))
            tensors[0] = torch.zeros((1,), dtype=torch.bfloat16)
            return tuple(tensors)

    with pytest.raises(ValueError, match="shape"):
        VisionWeights.from_checkpoint(BadShapeLoader(), vision_cfg, text_cfg)


def test_vision_scratch_rows_slices_patch_and_pooled_buffers():
    scratch = VisionScratch.allocate(36, torch.device("cpu"), text_hidden=64)
    view = scratch.rows(18)
    assert view.patch_input.shape == (18, 768)
    assert view.hidden.shape == (18, 1152)
    assert view.query.shape == (18, 16, 72)
    assert view.normed.shape == (2, 1152)
    assert view.output.shape == (2, 64)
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
    from transformers.models.gemma4.configuration_gemma4 import Gemma4VisionConfig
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


def snapshot() -> Path:
    from hyperflare_recipes.recipes import resolve

    hub = Path(os.environ.get("HF_HUB_CACHE") or (Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"))
    for alias in ("gemma-4-31b", "gemma-4-31b-nvfp4"):
        try:
            path = resolve(alias).snapshot(hub)
        except Exception:
            continue
        if path is not None and (path / "config.json").is_file() and (path / "model.safetensors.index.json").is_file():
            return path
    pytest.skip("Gemma 4 31B checkpoint is not cached")


def _configs(path):
    from transformers.models.gemma4.configuration_gemma4 import (
        Gemma4TextConfig,
        Gemma4VisionConfig,
    )
    raw = json.loads((path / "config.json").read_text())
    vision = Gemma4VisionConfig.from_dict(raw["vision_config"])
    vision._attn_implementation = "eager"
    text = Gemma4TextConfig.from_dict(raw["text_config"])
    return vision, text


def _modules(path):
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4MultimodalEmbedder,
        Gemma4VisionModel,
    )
    vision, text = _configs(path)
    with torch.device("meta"):
        module = Gemma4VisionModel(vision)
        embed = Gemma4MultimodalEmbedder(vision, text)
    return module.eval().requires_grad_(False), embed.eval().requires_grad_(False)


def _assign(module, embed, weights):
    for path, tensor in weights.parameters.items():
        parent, _, attribute = path.rpartition(".")
        setattr(module.get_submodule(parent), attribute,
                torch.nn.Parameter(tensor, requires_grad=False))
    module.std_bias = torch.nn.Buffer(weights.std_bias)
    module.std_scale = torch.nn.Buffer(weights.std_scale)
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


def _check_stages(prepared, reference, reference_embed, pixels, metadata, patches, tokens):
    """Compare each stage with identical input to isolate arithmetic and layout errors."""
    from transformers.masking_utils import create_bidirectional_mask

    from hyperflare_recipes.recipes.gemma4.vision import _pool_segments

    errors = []

    def compare(name, actual, expected):
        relative = float((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12))
        errors.append((name, relative))
        assert relative < 0.03, errors

    capacity = prepared.capacity
    padding = (metadata.position_ids == -1).all(-1)
    valid_pos = metadata.position_ids[None, :patches]
    no_pad = torch.zeros((1, patches), dtype=torch.bool, device=pixels.device)

    patch_input = ((pixels.float() - 0.5) * 2).to(torch.bfloat16)
    actual_patch = prepared.patch_linear(patch_input) + prepared.module.patch_embedder._position_embeddings(
        metadata.position_ids, padding
    )
    ref_hidden = reference.patch_embedder(pixels[None, :patches], valid_pos, no_pad)
    compare("patch", actual_patch[:patches], ref_hidden[0])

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
        actual_buf[:patches] = ref_hidden[0]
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
        compare(f"block{index}", actual_out[:patches], ref_out[0])
        ref_hidden = ref_out

    actual_buf.zero_()
    actual_buf[:patches] = ref_hidden[0]
    actual_pooled = _pool_segments(
        actual_buf, metadata.position_ids, padding, metadata.cu_seqlens, prepared.module.pooler.root_hidden_size
    )
    actual_std = ((actual_pooled - prepared.module.std_bias.float()) * prepared.module.std_scale.float()).to(
        torch.bfloat16
    )
    ref_pooled, _ = reference.pooler(ref_hidden, valid_pos, no_pad, output_length=tokens)
    ref_std = ((ref_pooled[0].float() - reference.std_bias.float()) * reference.std_scale.float()).to(
        torch.bfloat16
    )
    compare("pool_standardize", actual_std[:tokens], ref_std)

    std_buf = torch.zeros((capacity // 9, ref_std.shape[-1]), dtype=ref_std.dtype, device=pixels.device)
    std_buf[:tokens] = ref_std
    actual_embed = prepared.embedding_projection(prepared.embed.embedding_pre_projection_norm(std_buf))[:tokens]
    ref_out_embed = reference_embed(ref_std[None])[0]
    compare("embed", actual_embed, ref_out_embed)
    return max(relative for _, relative in errors)


@CUDA
@torch.no_grad()
def test_vision_encoder_matches_checkpoint(record_property):
    from b12x.preparation import PreparationSession
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena

    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.fail("assign a CUDA device explicitly")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    path = snapshot()
    manifest = inspect_indexed_checkpoint(path)
    capacity = 2520
    module, embed = _modules(path)
    with DirectWeightLoader(manifest, device,
                            prefixes=("model.vision_tower.", "model.embed_vision.")) as loader:
        weights = VisionWeights.load(module, embed, loader)
    reference, reference_embed = _assign(*_modules(path), weights)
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
    scratch = VisionScratch.allocate(capacity, device, text_hidden=weights.projection.shape[0])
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
