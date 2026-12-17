# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity tests for Qwen3.5 dense 4B and 9B vision towers, GDN/attention decoders, and tied heads."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.qwen38.vision import PreparedVision, VisionMetadata, VisionScratch, VisionWeights
from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig, TEXT_PREFIX
from hyperflare_recipes.recipes.qwen38_dense.decoder import PreparedDecoder, Scratch
from hyperflare_recipes.recipes.qwen38_dense.pool import ContinuationPool
from hyperflare_recipes.recipes.qwen38_dense.vision_state import vision_math_mode
from hyperflare_recipes.recipes.qwen38_dense.weights import ModelWeights, _Qwen38DenseWeightLoader

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires assigned CUDA GPU")


def _reference_vision_inputs(grid_thw, device):
    """Build VisionMetadata tensors via Transformers' canonical Qwen vision helpers."""
    from transformers.vision_utils import (
        get_vision_interpolation_indices_and_weights,
        get_vision_position_ids,
    )

    grid_cpu = grid_thw.cpu()
    indices, interp_weights = get_vision_interpolation_indices_and_weights(
        grid_cpu, num_grid_per_side=48, mode="bilinear", align_corners=True, spatial_merge_size=2,
    )
    pos_ids = get_vision_position_ids(grid_cpu, 2)
    return indices.to(device), interp_weights.to(device), pos_ids.to(device)


@pytest.mark.parametrize("variant,vision_cfg", [
    ("4b", dict(
        model_type="qwen3_5", depth=24, hidden_size=1024, num_heads=16,
        intermediate_size=4096, out_hidden_size=2560, num_position_embeddings=2304,
        patch_size=16, temporal_patch_size=2, spatial_merge_size=2, in_channels=3,
        hidden_act="gelu_pytorch_tanh",
    )),
    ("9b", dict(
        model_type="qwen3_5", depth=27, hidden_size=1152, num_heads=16,
        intermediate_size=4304, out_hidden_size=4096, num_position_embeddings=2304,
        patch_size=16, temporal_patch_size=2, spatial_merge_size=2, in_channels=3,
        hidden_act="gelu_pytorch_tanh",
    )),
])
@torch.no_grad()
def test_qwen35_vision_tower_captured_parity(variant, vision_cfg, monkeypatch):
    from transformers import Qwen3_5VisionConfig, Qwen3_5VisionModel
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    torch.manual_seed(1234 if variant == "4b" else 5678)
    cfg = Qwen3_5VisionConfig.from_dict(vision_cfg)
    reference = Qwen3_5VisionModel(cfg).to(device=device, dtype=torch.bfloat16).eval()
    for p in reference.parameters():
        p.normal_(0, 0.02)

    sources = {f"model.visual.{name}": tensor.detach().clone() for name, tensor in reference.named_parameters()}
    manifest = SimpleNamespace(
        snapshot=None,
        metadata_path=None,
        tensors={name: SimpleNamespace(shape=t.shape, dtype="BF16") for name, t in sources.items()},
    )

    def enter(loader):
        loader._sources = sources
        loader._session = SimpleNamespace(flush=lambda: None)
        loader._copy = lambda dst, src, **kwargs: dst.copy_(src)
        return loader

    monkeypatch.setattr(DirectWeightLoader, "__enter__", enter)
    monkeypatch.setattr(DirectWeightLoader, "__exit__", lambda *args: None)

    with torch.device("meta"):
        load_module = Qwen3_5VisionModel(cfg)
        graph_module = Qwen3_5VisionModel(cfg)
    load_module.eval().requires_grad_(False)
    graph_module.eval().requires_grad_(False)
    with _Qwen38DenseWeightLoader(manifest, device, prefixes=("model.visual.",), quantization={}) as loader:
        vision_weights = VisionWeights.load(load_module, loader)

    capacity = 256
    scratch = VisionScratch.allocate(
        capacity,
        device,
        vision_cfg["out_hidden_size"],
        hidden_size=vision_cfg["hidden_size"],
        num_heads=vision_cfg["num_heads"],
        intermediate_size=vision_cfg["intermediate_size"],
    )
    metadata = VisionMetadata.allocate(capacity, 1, device)
    pixels = torch.zeros((capacity, 1536), device=device, dtype=torch.bfloat16)
    with RecordedPreparationSession(
        device=device, checkpoint=f"qwen35-vision-{variant}",
        workload_schema="qwen35-vision-parity", numerical_policy="default", autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        encoder = PreparedVision(
            graph_module, scratch, metadata, vision_weights,
            session=session, name=f"vision_{variant}",
            projection_workspace=arena, attention_workspace=arena,
            math_mode=vision_math_mode(device),
        ).functional(session=session)
        session.tune(show_progress=False)
        output_buf = torch.empty((capacity // 4, vision_cfg["out_hidden_size"]), device=device, dtype=torch.bfloat16)
        compiled = compile_forward(lambda: output_buf.copy_(encoder(pixels, metadata)))
        compiled()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()

        live_patches = 64  # 1 x 8 x 8 grid -> 16 merged features
        grid_thw = torch.tensor([[1, 8, 8]], device=device, dtype=torch.int64)
        live_pixels = torch.randn((live_patches, 1536), device=device, dtype=torch.bfloat16) * 0.5
        indices, interp_weights, pos_ids = _reference_vision_inputs(grid_thw, device)
        pixels.zero_()
        pixels[:live_patches].copy_(live_pixels)
        metadata.interpolation_indices.zero_()
        metadata.interpolation_indices[:live_patches].copy_(indices)
        metadata.interpolation_weights.zero_()
        metadata.interpolation_weights[:live_patches].copy_(interp_weights)
        metadata.position_ids.zero_()
        metadata.position_ids[:live_patches].copy_(pos_ids)
        metadata.cu_seqlens.copy_(torch.tensor([0, live_patches], device=device, dtype=torch.int32))
        metadata.num_patches.fill_(live_patches)

        expected = reference(live_pixels, grid_thw=grid_thw).pooler_output
        output_buf.fill_(float("nan"))
        torch.cuda.synchronize(device)
        allocated = torch.cuda.memory_allocated(device)
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_allocated(device) == allocated
        actual = output_buf[: live_patches // 4]
        rel = float((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12))
        assert rel < 0.015, f"{variant} vision relative L2 {rel:.6f}"
        assert not output_buf[live_patches // 4 :].any()
        graph.reset()


@pytest.mark.parametrize("variant,hidden,inter,tied", [
    ("4b", 2560, 9216, True),
    ("9b", 4096, 12288, False),
])
@pytest.mark.parametrize("online_mxfp8", [False, True])
@torch.no_grad()
def test_qwen35_dense_4layer_decoder_prefill_and_decode_parity(variant, hidden, inter, tied, online_mxfp8, tmp_path, monkeypatch):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    torch.manual_seed(2026)
    vocab = 512
    layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    text_dict = {
        "model_type": "qwen3_5_text",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "vocab_size": vocab,
        "num_hidden_layers": 4,
        "layer_types": layer_types,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "hidden_act": "silu",
        "attention_bias": False,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "eos_token_id": 1,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
        },
    }
    if tied:
        text_dict["tie_word_embeddings"] = True
    raw = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": tied,
        "text_config": text_dict,
    }
    ckpt_dir = tmp_path / f"{variant}_{online_mxfp8}"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps(raw))

    hf_cfg = Qwen3_5TextConfig.from_dict({**text_dict, "tie_word_embeddings": tied})
    reference = Qwen3_5ForCausalLM(hf_cfg).to(device=device, dtype=torch.bfloat16).eval()
    for name, param in reference.named_parameters():
        if name.endswith(("A_log", "dt_bias")):
            param.uniform_(-1.0, 0.5)
        elif "norm" in name:
            param.normal_(0, 0.05)
        else:
            param.normal_(0, 0.02)
    if tied:
        reference.tie_weights()

    sources = {}
    for name, param in reference.model.named_parameters():
        sources[f"{TEXT_PREFIX}.{name}"] = param.detach().clone()
    if not tied:
        sources["lm_head.weight"] = reference.lm_head.weight.detach().clone()

    manifest = SimpleNamespace(
        snapshot=ckpt_dir,
        metadata_path=ckpt_dir,
        tensors={name: SimpleNamespace(shape=t.shape, dtype="BF16") for name, t in sources.items()},
    )

    def enter(loader):
        loader._sources = sources
        loader._session = SimpleNamespace(flush=lambda: None)
        loader._copy = lambda dst, src, **kwargs: dst.copy_(src)
        return loader

    monkeypatch.setattr(DirectWeightLoader, "__enter__", enter)
    monkeypatch.setattr(DirectWeightLoader, "__exit__", lambda *args: None)

    loaded = ModelWeights.load(manifest, device, online_mxfp8=online_mxfp8)
    assert (loaded.head is loaded.tree.embed_tokens.weight) is tied

    config = ModelConfig.load(ckpt_dir)
    pool = ContinuationPool.for_model(config, slots=4, pages=4, device=device, mtp=False)
    prompt_len = 12
    prefill_cap = 16
    tokens = torch.randint(0, vocab, (1, prompt_len + 1), device=device, dtype=torch.long)
    bf16_prefill = reference(input_ids=tokens[:, :prompt_len], use_cache=True)
    bf16_decode = reference(input_ids=tokens[:, prompt_len:], past_key_values=bf16_prefill.past_key_values, use_cache=True)
    expected_bf16_prefill = bf16_prefill.logits[0, -1].float()
    expected_bf16_decode = bf16_decode.logits[0, 0].float()
    if online_mxfp8:
        from b12x.quantization.mxfp8 import dequantize_mxfp8_rows_torch, quantize_mxfp8_rows_torch

        # Quantize and dequantize each eligible linear layer independently so the reference reflects
        # MXFP8 weight rounding while still testing packed qkvz/ba/qgkv weight layout and kernels.
        for submodule in reference.model.modules():
            if isinstance(submodule, torch.nn.Linear):
                encoded = quantize_mxfp8_rows_torch(submodule.weight.data)
                submodule.weight.data.copy_(
                    dequantize_mxfp8_rows_torch(encoded.values, encoded.scale_rows).to(torch.bfloat16)
                )
        ref_prefill = reference(input_ids=tokens[:, :prompt_len], use_cache=True)
        ref_decode = reference(input_ids=tokens[:, prompt_len:], past_key_values=ref_prefill.past_key_values, use_cache=True)
        expected_prefill = ref_prefill.logits[0, -1].float()
        expected_decode = ref_decode.logits[0, 0].float()
    else:
        expected_prefill = expected_bf16_prefill
        expected_decode = expected_bf16_decode

    prefill_meta = Metadata.allocate(prefill_cap, 1, 4, device)
    decode_meta = Metadata.allocate(1, 1, 4, device)
    prefill_scratch = Scratch.allocate(prefill_cap, 1, config, device)
    decode_scratch = Scratch.allocate(1, 1, config, device)

    with RecordedPreparationSession(
        device=device, checkpoint=f"qwen35-decoder-{variant}-{online_mxfp8}",
        workload_schema="qwen35-decoder-parity", numerical_policy="default", autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        prefill_dec = PreparedDecoder(
            loaded, prefill_scratch, prefill_meta, pool, mode="prefill",
            vocabulary_runtime=None, coordinator=None, session=session, name="prefill", workspace=arena,
        )
        decode_dec = PreparedDecoder(
            loaded, decode_scratch, decode_meta, pool, mode="decode",
            vocabulary_runtime=None, coordinator=None, session=session, name="decode", workspace=arena,
        )
        session.tune(show_progress=False)

        prefill_logits = torch.empty((1, vocab), device=device, dtype=torch.bfloat16)
        decode_logits = torch.empty((1, vocab), device=device, dtype=torch.bfloat16)

        def run_prefill():
            _, logits, *_ = prefill_dec(prefill_meta)
            prefill_logits.copy_(logits)

        def run_decode():
            _, logits, *_ = decode_dec(decode_meta)
            decode_logits.copy_(logits)

        starts = torch.zeros(1, dtype=torch.int64, device=device)
        lengths = torch.ones(1, dtype=torch.int32, device=device)
        rows = torch.ones(1, dtype=torch.int64, device=device)
        pages = torch.zeros((1, 4), dtype=torch.int32, device=device)
        live_rows = torch.ones(1, dtype=torch.int32, device=device)
        chunk_tokens = torch.zeros((1, prefill_cap), dtype=torch.int64, device=device)

        prefill_meta.set(starts, lengths, rows, pages, chunk_tokens, live_rows)
        decode_meta.set(starts, lengths, rows, pages, tokens[:, :1].contiguous(), live_rows)

        c_prefill = compile_forward(run_prefill)
        c_decode = compile_forward(run_decode)
        pool.clear_for_preparation()
        c_prefill()
        c_decode()
        g_prefill, g_decode = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(g_prefill):
            c_prefill()
        with session.capture(), torch.cuda.graph(g_decode):
            c_decode()
        session.freeze()

        pool.clear_for_preparation()
        # Write a non-zero sentinel into inactive slot 2 and verify slot 0 and slot 2 survive replay untouched.
        pool.backing[2].fill_(0x5A)

        # Split the 12-token prompt across two prefill chunks (7 + 5) before width-1 decode.
        for start, count in ((0, 7), (7, 5)):
            starts.fill_(start)
            lengths.fill_(count)
            chunk_tokens.zero_()
            chunk_tokens[0, :count].copy_(tokens[0, start : start + count])
            prefill_meta.set(starts, lengths, rows, pages, chunk_tokens, live_rows)
            prefill_meta.sample_indices.fill_(count - 1)
            prefill_logits.fill_(float("nan"))
            before_null = pool.backing[0].clone()
            before_unused = pool.backing[2].clone()
            torch.cuda.synchronize(device)
            allocated = torch.cuda.memory_allocated(device)
            g_prefill.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == allocated
            assert torch.equal(pool.backing[0], before_null)
            assert torch.equal(pool.backing[2], before_unused)

        starts.fill_(prompt_len)
        lengths.fill_(1)
        next_token = tokens[:, prompt_len : prompt_len + 1].contiguous()
        decode_meta.set(starts, lengths, rows, pages, next_token, live_rows)
        decode_logits.fill_(float("nan"))
        before_null = pool.backing[0].clone()
        before_unused = pool.backing[2].clone()
        torch.cuda.synchronize(device)
        allocated = torch.cuda.memory_allocated(device)
        g_decode.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_allocated(device) == allocated
        assert torch.equal(pool.backing[0], before_null)
        assert torch.equal(pool.backing[2], before_unused)

        tol = 0.025 if online_mxfp8 else 0.02
        for stage, actual, expected, expected_bf16 in (
            ("prefill", prefill_logits[0].float(), expected_prefill, expected_bf16_prefill),
            ("decode", decode_logits[0].float(), expected_decode, expected_bf16_decode),
        ):
            diff = (actual - expected).abs()
            rel = float(diff.norm() / expected.norm().clamp_min(1e-12))
            max_abs = float(diff.max())
            assert rel < tol, f"{variant} online_mxfp8={online_mxfp8} {stage} rel_l2={rel:.6f}"
            assert max_abs < float(expected.abs().max()) * 0.06 + 1e-3, (
                f"{variant} online_mxfp8={online_mxfp8} {stage} max_abs={max_abs:.6f}"
            )
            if online_mxfp8:
                cos = float(torch.nn.functional.cosine_similarity(actual, expected_bf16, dim=0))
                assert cos > 0.985, f"{variant} online_mxfp8=True {stage} bf16_cos={cos:.6f}"
        g_prefill.reset()
        g_decode.reset()
