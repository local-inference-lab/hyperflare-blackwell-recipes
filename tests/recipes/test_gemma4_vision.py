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
    supported = {
        "model_type": "gemma4_vision",
        "hidden_size": 1152,
        "num_attention_heads": 16,
        "head_dim": 72,
        "intermediate_size": 4304,
        "num_hidden_layers": 27,
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "standardize": True,
        "use_clipped_linears": False,
    }
    assert matches_supported_vision_contract(supported)
    assert not matches_supported_vision_contract(None)
    assert not matches_supported_vision_contract({**supported, "standardize": False})
    assert not matches_supported_vision_contract({**supported, "use_clipped_linears": True})
    assert not matches_supported_vision_contract({**supported, "model_type": "gemma4_unified_vision"})
    # E2B / E4B use a 16-block 768-dim clipped-linear tower without standardize buffers.
    assert not matches_supported_vision_contract({
        "model_type": "gemma4_vision",
        "hidden_size": 768,
        "num_attention_heads": 12,
        "head_dim": 64,
        "intermediate_size": 3072,
        "num_hidden_layers": 16,
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "standardize": False,
        "use_clipped_linears": True,
    })


def test_vision_weights_from_checkpoint_rejects_unsupported_config_before_loading():
    e2b_vision = {
        "model_type": "gemma4_vision",
        "hidden_size": 768,
        "num_attention_heads": 12,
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

    # Poison trailing padded pixel rows to verify padding rows never leak into live output.
    pixels[patches:].fill_(17.25)

    arena = ScratchArena(device)
    scratch = VisionScratch.allocate(capacity, device, text_hidden=weights.projection.shape[0])
    template_metadata = VisionMetadata(
        position_ids=torch.full((capacity, 2), -1, dtype=torch.int64, device=device),
        cu_seqlens=torch.zeros(3, dtype=torch.int32, device=device),
        num_patches=torch.zeros(1, dtype=torch.int32, device=device),
    )
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        prepared = PreparedVision(
            module, embed, scratch, template_metadata, weights,
            session=session, workspace=arena,
        ).functional(session=session)
        session.freeze()
        arena.finalize()
        arena.freeze()
        arena.release_preparation()
        assert arena.nbytes == 0
        assert prepared.scratch is prepared.metadata is None
        del scratch, template_metadata

        metadata = VisionMetadata.allocate(capacity, device)
        metadata.position_ids.copy_(positions)
        metadata.cu_seqlens.copy_(torch.tensor([0, patches], dtype=torch.int32, device=device))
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

        # Gemma 4 vision is numerically chaotic in BF16: the checkpoint's own
        # BF16 and FP32 encoders differ by about 13% relative L2 on this image,
        # while both feature norms agree within 0.1%. Compare direction, scale,
        # and magnitude rather than demanding bitwise BF16 agreement.
        relative = float((actual - expected).norm() / expected.norm().clamp_min(1e-12))
        cosine = float(torch.nn.functional.cosine_similarity(
            actual.flatten(), expected.flatten(), dim=0))
        norm_ratio = float(actual.norm() / expected.norm().clamp_min(1e-12))
        max_abs_ratio = float((actual - expected).abs().max() / expected.abs().max().clamp_min(1e-12))
        metrics = {
            "relative_l2": relative,
            "cosine": cosine,
            "norm_ratio": norm_ratio,
            "max_abs_ratio": max_abs_ratio,
        }
        print(f"gemma4_vision_parity={json.dumps(metrics)}")
        record_property("numerical_error", json.dumps(metrics))
        assert relative < 0.15, relative
        assert cosine > 0.99, cosine
        assert abs(norm_ratio - 1) < 0.02, norm_ratio
        assert max_abs_ratio < 0.30, max_abs_ratio

        # Multi-sequence cu_seqlens isolation: two 30x21 patch grids (630 patches = 70 tokens each)
        # packed into the same capacity=2520 buffer must keep sequence 0 identical to single-sequence
        # execution when cu_seqlens=[0, 630, 1260], while merging them into [0, 1260] alters sequence 0.
        seq_w, seq_h = 30, 21
        seq_patches = seq_w * seq_h
        seq_tokens = seq_patches // 9
        xs = torch.arange(seq_w, device=device, dtype=torch.int64).repeat(seq_h)
        ys = torch.arange(seq_h, device=device, dtype=torch.int64).repeat_interleave(seq_w)
        grid0 = torch.stack((xs, ys), dim=-1)
        grid1 = grid0.clone()
        grid1[:, 1] += seq_h

        single_pixels = torch.full((capacity, 768), 17.25, dtype=torch.float32, device=device)
        single_pixels[:seq_patches] = pixels[:seq_patches]
        single_positions = torch.full((capacity, 2), -1, dtype=torch.int64, device=device)
        single_positions[:seq_patches] = grid0
        single_meta = VisionMetadata(
            position_ids=single_positions,
            cu_seqlens=torch.tensor([0, seq_patches], dtype=torch.int32, device=device),
            num_patches=torch.tensor([seq_patches], dtype=torch.int32, device=device),
        )
        single_out = prepared(single_pixels, single_meta).clone()

        packed_pixels = single_pixels.clone()
        packed_pixels[seq_patches:2 * seq_patches] = (1.0 - pixels[:seq_patches]).clamp(0.0, 1.0)
        packed_positions = single_positions.clone()
        packed_positions[seq_patches:2 * seq_patches] = grid1
        packed_meta = VisionMetadata(
            position_ids=packed_positions,
            cu_seqlens=torch.tensor([0, seq_patches, 2 * seq_patches], dtype=torch.int32, device=device),
            num_patches=torch.tensor([2 * seq_patches], dtype=torch.int32, device=device),
        )
        packed_out = prepared(packed_pixels, packed_meta).clone()
        assert not packed_out[2 * seq_tokens:].count_nonzero()
        seq0_cosine = float(torch.nn.functional.cosine_similarity(
            packed_out[:seq_tokens].float().flatten(),
            single_out[:seq_tokens].float().flatten(),
            dim=0,
        ))
        assert seq0_cosine > 0.9999, seq0_cosine

        merged_meta = VisionMetadata(
            position_ids=packed_positions,
            cu_seqlens=torch.tensor([0, 2 * seq_patches], dtype=torch.int32, device=device),
            num_patches=torch.tensor([2 * seq_patches], dtype=torch.int32, device=device),
        )
        merged_out = prepared(packed_pixels, merged_meta)
        merged_diff = float(
            (merged_out[:seq_tokens].float() - single_out[:seq_tokens].float()).norm()
            / single_out[:seq_tokens].float().norm().clamp_min(1e-12)
        )
        assert merged_diff > 1e-2, merged_diff
