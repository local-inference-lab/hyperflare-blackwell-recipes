# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Exact-checkpoint vision encoder and native CUDA graph qualification."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from tests.components.completion_support import completion_outputs

from hyperflare_recipes.recipes.qwen38.checkpoint import inspect_qwen38_checkpoint
from ignition.preparation.graphs import PreparedGraphBundle
from hyperflare_recipes.recipes.qwen38.vision import PreparedVision, VisionMetadata, VisionScratch, VisionWeights
from hyperflare_recipes.recipes.qwen38.weights import QwenWeightLoader
from hyperflare_recipes.reference.qwen38_quant import (
    CheckpointTensors, decode_mxfp8, decode_nvfp4, quantize_mxfp8_activation,
    read_nvfp4_projection,
)

CUDA = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                         reason="requires explicit GPU assignment and FLARE_RUN_CUDA_TESTS=1")


class ObservedVisionGeneration:
    def __init__(self, handoff, encoder, errors):
        self.handoff, self.encoder, self.errors = handoff, encoder, errors

    def __call__(self):
        values, metadata = self.handoff.begin()
        output = self.encoder(values["pixels"], metadata)
        self.handoff.finish(values, output)
        self.errors.copy_(values["errors"])


def test_vision_buffer_geometry():
    metadata = VisionMetadata.allocate(256, 2, torch.device("cpu"))
    scratch = VisionScratch.allocate(256, torch.device("cpu"))
    assert scratch.patches.shape == (256, 1536)
    assert scratch.query.shape == (256, 16, 72)
    assert scratch.output.shape == (64, 2560)
    assert VisionScratch.allocate(256, torch.device("cpu"), 5120).output.shape == (64, 5120)
    assert metadata.position_ids.shape == (256, 2)
    assert metadata.cu_seqlens.shape == (3,)
    assert metadata.num_patches.item() == 0
    with pytest.raises(ValueError):
        VisionScratch.allocate(255, torch.device("cpu"))


def test_vision_rotation_selects_by_model_class():
    from transformers.models.qwen3_5 import modeling_qwen3_5
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
    from transformers.models.qwen4_exp import modeling_qwen4_exp
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel

    from hyperflare_recipes.recipes.qwen38.vision import _vision_rotation

    geometry = dict(depth=1, hidden_size=32, num_heads=2, intermediate_size=64,
                    out_hidden_size=32, in_channels=3, patch_size=16)
    flash_config = Qwen4ExpVisionConfig(**geometry, model_type="qwen4_exp")
    with torch.device("meta"):
        flash = Qwen4ExpVisionModel(flash_config)
        dense = Qwen3_5VisionModel(Qwen3_5VisionConfig(**geometry))
    assert flash_config.model_type == "qwen4_exp"
    assert _vision_rotation(flash) == (
        modeling_qwen4_exp.Qwen4ExpVisionRotaryEmbedding,
        modeling_qwen4_exp.apply_rotary_pos_emb_vision)
    assert _vision_rotation(dense) == (
        modeling_qwen3_5.Qwen3_5VisionRotaryEmbedding,
        modeling_qwen3_5.apply_rotary_pos_emb_vision)
    with pytest.raises(ValueError, match=r"unsupported vision model Identity"):
        _vision_rotation(torch.nn.Identity())


def test_vision_rejects_mismatched_output_width():
    from types import SimpleNamespace
    config = SimpleNamespace(hidden_size=1152, num_heads=16, intermediate_size=4304, depth=27,
                             out_hidden_size=2560)
    scratch = VisionScratch.allocate(256, torch.device("cpu"), 5120)
    with pytest.raises(ValueError, match=r"width 5120 differs from the module out_hidden_size 2560"):
        PreparedVision(SimpleNamespace(config=config), scratch, None, None, session=None)


@pytest.fixture(scope="module")
def manifest():
    path = Path("/data/checkpoint-releases/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD")
    path = Path(os.environ.get("FLARE_QWEN38_SNAPSHOT", path))
    if not path.exists():
        pytest.skip("exact checkpoint is unavailable")
    return inspect_qwen38_checkpoint(path)


def _module(manifest, *, attn_implementation: str = "eager"):
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel
    config = Qwen4ExpVisionConfig.from_dict(json.loads((manifest.snapshot / "config.json").read_text())["vision_config"])
    config._attn_implementation = attn_implementation
    with torch.device("meta"):
        module = Qwen4ExpVisionModel(config)
    return module.eval().requires_grad_(False)


class _ReferenceProjection(torch.nn.Module):
    def __init__(self, weight, bias, *, quantized, scale=1.):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)
        self.quantized, self.scale = quantized, scale

    def forward(self, source):
        source = quantize_mxfp8_activation(source) if self.quantized else source.float()
        return ((source @ self.weight.T) * self.scale).bfloat16() + self.bias


def _reference(manifest, weights, device, *, attn_implementation: str = "eager"):
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionRotaryEmbedding
    module = _module(manifest, attn_implementation=attn_implementation)
    for path, value in weights.parameters.items():
        parent, _, attribute = path.rpartition(".")
        setattr(module.get_submodule(parent), attribute, torch.nn.Parameter(value, requires_grad=False))
    with CheckpointTensors(manifest, byte_budget=512 << 20) as reader:
        for path in weights.projections:
            prefix = f"model.visual.{path}"
            if ".attn." in path:
                decoded = decode_mxfp8(reader.read(prefix + ".weight"), reader.read(prefix + ".weight_scale"))
                scale, quantized = 1., True
            else:
                packed = read_nvfp4_projection(reader, prefix)
                decoded = decode_nvfp4(packed.packed, packed.scales, torch.ones_like(packed.weight_scale_2)).bfloat16().float()
                scale, quantized = packed.weight_scale_2.item(), False
            parent, _, attribute = path.rpartition(".")
            setattr(module.get_submodule(parent), attribute,
                    _ReferenceProjection(decoded.to(device), weights.parameters[path + ".bias"],
                                         quantized=quantized, scale=scale))
    module.rotary_pos_emb = Qwen4ExpVisionRotaryEmbedding(module.config).to(device)
    return module


def _input(manifest, variant):
    from PIL import Image
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(manifest.snapshot, local_files_only=True)
    width, height = 256, 256
    pixels = bytes(component for y in range(height) for x in range(width)
                   for component in ((x * 7 + variant * 31) % 256, (y * 11) % 256, (x + y * 3) % 256))
    image = Image.frombytes("RGB", (width, height), pixels)
    return processor.image_processor(images=[image], return_tensors="pt")


@pytest.fixture(scope="module")
def dense_manifest():
    value = os.environ.get("FLARE_QWEN38_DENSE_SNAPSHOT")
    if not value:
        pytest.skip("requires FLARE_QWEN38_DENSE_SNAPSHOT naming a Qwen3.8-27B checkpoint")
    path = Path(value)
    if not path.is_dir():
        pytest.skip("FLARE_QWEN38_DENSE_SNAPSHOT does not name a checkpoint directory")
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    return inspect_indexed_checkpoint(path)


def _dense_module(manifest):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
    config = Qwen3_5VisionConfig.from_dict(json.loads((manifest.snapshot / "config.json").read_text())["vision_config"])
    # The checkpoint states no attention implementation, so Transformers selects its
    # default SDPA kernel. The prepared encoder runs a varlen flash kernel; forcing an
    # eager reference would measure kernel selection instead of this graph.
    with torch.device("meta"):
        module = Qwen3_5VisionModel(config)
    return module.eval().requires_grad_(False)


def _dense_reference(manifest, weights, device):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionRotaryEmbedding
    module = _dense_module(manifest)
    for path, value in weights.parameters.items():
        parent, _, attribute = path.rpartition(".")
        setattr(module.get_submodule(parent), attribute, torch.nn.Parameter(value, requires_grad=False))
    for path, weight in weights.projections.items():
        assert isinstance(weight, torch.Tensor) and weight.dtype == torch.bfloat16, path
        module.get_submodule(path).weight = torch.nn.Parameter(weight, requires_grad=False)
    module.rotary_pos_emb = Qwen3_5VisionRotaryEmbedding(module.config).to(device)
    return module


# Limits of the prepared Qwen3.8 Flash-Next quantized vision encoder (MXFP8 attention qkv/proj,
# NVFP4 a16 MLP/merger, BF16 patch_embed, b12x varlen flash attention) against the Transformers
# SDPA forward of the same decoded weights.
#
# Measured on SM120 across all 27 blocks on identical inputs (137 contracted ops + RoPE table):
#   patch_embed + pos_embed: <= 0.000175 | rotary_pos_emb tables: exact match
#   all 108 MXFP8/NVFP4 block projections: <= 0.000225 | merger: <= 0.000157
#   all 27 b12x.attention.varlen layers vs FP32-score / BF16-probability attention: 0.00149..0.00205
#
# End-to-end across 27 blocks (54 MXFP8-quantized attention projections), small attention
# rounding differences amplify across depth to ~0.06..0.12 whole-output relative L2 even between
# pure-CPU PyTorch attention references (variant-0 unrounded FP32 scores vs eager BF16-rounded
# QK: 0.095164; tiled online_64 vs unrounded FP32 scores: 0.0713 / 0.0811; PyTorch GPU SDPA
# vs eager: 0.0877 / 0.0783), while per-token cosine similarity remains >= 0.976 (mean >= 0.997).
#
# Measured on SM120 for synthetic variants 0 and 1 at 256 patches against the SDPA reference.
# These measurements do not qualify the other shipped capacities or SM121. Tuples contain
# (relative_l2, token_relative_l2_max, cosine_mean, cosine_min).
#   prepared vs SDPA:
#     variant 0: (0.101760, 0.349126, 0.997940, 0.983795)
#     variant 1: (0.058999, 0.226775, 0.998666, 0.976289)
#   faults (rotated / shifted / exchanged):
#     variant 0: (0.805966, 4.449375, 0.765429, 0.371900) /
#                (0.237140, 0.824840, 0.978918, 0.736770) /
#                (0.186995, 0.756955, 0.989826, 0.829525)
#     variant 1: (0.815388, 4.218157, 0.754117, 0.432161) /
#                (0.252588, 0.856247, 0.978462, 0.677783) /
#                (0.184329, 1.088547, 0.990255, 0.754058)
# Per-operator contracts catch kernel/weight/bias regressions at 1e-3..3e-3, while the end-to-end
# SDPA + cosine + per-token relative L2 + fault-injection gates catch spatial, magnitude, and
# graph-wiring regressions.
_FLASH_OP_GEMM_RELATIVE_L2 = 0.001
_FLASH_OP_ATTN_RELATIVE_L2 = 0.003
_FLASH_RELATIVE_L2 = 0.13
_FLASH_TOKEN_RELATIVE_L2_MAX = 0.55
_FLASH_COSINE_MEAN = 0.995
_FLASH_COSINE_MIN = 0.95


def _measure_vision_agreement(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, object]:
    actual_f, expected_f = actual.float(), expected.float()
    expected_token_norms = expected_f.norm(dim=1)
    cosine = (actual_f * expected_f).sum(1) / (
        actual_f.norm(dim=1) * expected_token_norms
    ).clamp_min(1e-12)
    token_rel_l2 = (actual_f - expected_f).norm(dim=1) / expected_token_norms.clamp_min(1e-12)
    return dict(
        relative_l2=float((actual_f - expected_f).norm() / expected_f.norm().clamp_min(1e-12)),
        token_relative_l2_max=float(token_rel_l2.max()),
        max_absolute=float((actual_f - expected_f).abs().max()),
        cosine_mean=float(cosine.mean()),
        cosine_min=float(cosine.min()),
        below={floor: float((cosine < floor).float().mean()) for floor in (0.999, 0.99, 0.9)},
    )


def _flash_agreement_violates(measured: dict[str, object]) -> bool:
    import math

    gated = ("relative_l2", "token_relative_l2_max", "cosine_mean", "cosine_min")
    if not all(isinstance(measured[key], (int, float)) and math.isfinite(measured[key]) for key in gated):
        return True
    return (
        measured["relative_l2"] > _FLASH_RELATIVE_L2
        or measured["token_relative_l2_max"] > _FLASH_TOKEN_RELATIVE_L2_MAX
        or measured["cosine_mean"] < _FLASH_COSINE_MEAN
        or measured["cosine_min"] < _FLASH_COSINE_MIN
    )


@torch.no_grad()
def _verify_flash_operator_contracts(prepared, reference, pixels, metadata) -> dict[str, float]:
    from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_rotary_pos_emb_vision

    def rel_l2(a, b):
        af, bf = a.float(), b.float()
        return float((af - bf).norm() / bf.norm().clamp_min(1e-12))

    module = prepared.module
    h_ref = reference.patch_embed(pixels)
    h_nat = prepared.patch_embed(pixels.to(torch.bfloat16))
    pos_ref = (reference.pos_embed(metadata.interpolation_indices) * metadata.interpolation_weights[:, :, None]).sum(1)
    h_ref = h_ref + pos_ref.to(h_ref.dtype)
    pos_nat = (module.pos_embed(metadata.interpolation_indices) * metadata.interpolation_weights[:, :, None]).sum(1)
    h_nat = h_nat + pos_nat.to(h_nat.dtype)
    patch_err = rel_l2(h_nat, h_ref)
    assert patch_err < _FLASH_OP_GEMM_RELATIVE_L2, f"patch+pos rel_l2={patch_err}"

    rope_ref = reference.rotary_pos_emb(h_ref, metadata.position_ids)
    rope_nat = module.rotary_pos_emb(h_nat, metadata.position_ids)
    assert torch.equal(rope_nat[0], rope_ref[0]) and torch.equal(rope_nat[1], rope_ref[1])

    cu = metadata.cu_seqlens
    cu_ref = torch.tensor([0, pixels.shape[0]], dtype=torch.int32, device=pixels.device)
    max_qkv = max_raw_attn = max_proj = max_fc1 = max_fc2 = 0.0
    for idx, (bn, br) in enumerate(zip(module.blocks, reference.blocks, strict=True)):
        n1 = br.norm1(h_ref)
        qkv_r = br.attn.qkv(n1)
        qkv_n = bn.attn.qkv(n1)
        e_qkv = rel_l2(qkv_n, qkv_r)
        assert e_qkv < _FLASH_OP_GEMM_RELATIVE_L2, f"block {idx} qkv rel_l2={e_qkv}"
        max_qkv = max(max_qkv, e_qkv)

        q_r, k_r, v_r = qkv_r.reshape(pixels.shape[0], 3, 16, 72).permute(1, 0, 2, 3).unbind(0)
        q_r, k_r = apply_rotary_pos_emb_vision(q_r, k_r, *rope_ref)
        raw_n = bn.attn.attention(q_r.contiguous(), k_r.contiguous(), v_r.contiguous(), cu).view(pixels.shape[0], 1152)
        scores = torch.matmul(q_r.transpose(0, 1).float(), k_r.transpose(0, 1).float().transpose(-1, -2)) * (72 ** -0.5)
        probs = torch.softmax(scores, dim=-1).to(v_r.dtype)
        raw_r = torch.matmul(probs, v_r.transpose(0, 1)).transpose(0, 1).contiguous().view(pixels.shape[0], 1152)
        e_raw = rel_l2(raw_n, raw_r)
        assert e_raw < _FLASH_OP_ATTN_RELATIVE_L2, f"block {idx} varlen_attn rel_l2={e_raw}"
        max_raw_attn = max(max_raw_attn, e_raw)

        proj_r = br.attn.proj(raw_r)
        proj_n = bn.attn.proj(raw_r)
        e_proj = rel_l2(proj_n, proj_r)
        assert e_proj < _FLASH_OP_GEMM_RELATIVE_L2, f"block {idx} proj rel_l2={e_proj}"
        max_proj = max(max_proj, e_proj)

        res = h_ref + br.attn(n1, cu_seqlens=cu_ref, position_embeddings=rope_ref)
        n2 = br.norm2(res)
        fc1_r = br.mlp.linear_fc1(n2)
        fc1_n = bn.mlp.linear_fc1(n2)
        e_fc1 = rel_l2(fc1_n, fc1_r)
        assert e_fc1 < _FLASH_OP_GEMM_RELATIVE_L2, f"block {idx} fc1 rel_l2={e_fc1}"
        max_fc1 = max(max_fc1, e_fc1)

        act = br.mlp.act_fn(fc1_r)
        fc2_r = br.mlp.linear_fc2(act)
        fc2_n = bn.mlp.linear_fc2(act)
        e_fc2 = rel_l2(fc2_n, fc2_r)
        assert e_fc2 < _FLASH_OP_GEMM_RELATIVE_L2, f"block {idx} fc2 rel_l2={e_fc2}"
        max_fc2 = max(max_fc2, e_fc2)

        h_ref = br(h_ref, cu_seqlens=cu_ref, position_embeddings=rope_ref)

    merger_err = rel_l2(module.merger(h_ref), reference.merger(h_ref))
    assert merger_err < _FLASH_OP_GEMM_RELATIVE_L2, f"merger rel_l2={merger_err}"
    return dict(
        patch_pos=patch_err,
        max_qkv=max_qkv,
        max_varlen_attn=max_raw_attn,
        max_proj=max_proj,
        max_fc1=max_fc1,
        max_fc2=max_fc2,
        merger=merger_err,
    )


def test_flash_vision_agreement_limits():
    import math

    # Equal-norm unit tokens let each of the four numeric gates be tripped strictly in isolation.
    base = torch.zeros((64, 16), dtype=torch.float32)
    base[:, 0] = 1.0
    exact = _measure_vision_agreement(base, base)
    assert exact["relative_l2"] == 0.0 and exact["token_relative_l2_max"] == 0.0
    assert exact["cosine_mean"] == pytest.approx(1.0) and exact["cosine_min"] == pytest.approx(1.0)
    assert not _flash_agreement_violates(exact)

    # 1. relative_l2-only violation (uniform +15% scale: cosines stay 1.0, token_rel_l2=0.15 <= 0.55).
    m_rel = _measure_vision_agreement(base * 1.15, base)
    assert m_rel["relative_l2"] > _FLASH_RELATIVE_L2
    assert m_rel["token_relative_l2_max"] <= _FLASH_TOKEN_RELATIVE_L2_MAX
    assert m_rel["cosine_mean"] >= _FLASH_COSINE_MEAN and m_rel["cosine_min"] >= _FLASH_COSINE_MIN
    assert _flash_agreement_violates(m_rel)

    # 2. token_relative_l2_max-only controls immediately below and above the limit. Changing
    # one of 64 equal-norm tokens keeps whole-output relative L2 at 0.0675 / 0.0700 and all
    # cosines at 1.0, so these controls isolate the localized-token gate in both directions.
    for delta, violated in ((0.54, False), (0.56, True)):
        scaled_one = base.clone()
        scaled_one[0] *= 1.0 + delta
        m_tok = _measure_vision_agreement(scaled_one, base)
        assert m_tok["relative_l2"] <= _FLASH_RELATIVE_L2
        assert m_tok["token_relative_l2_max"] == pytest.approx(delta)
        assert m_tok["cosine_mean"] >= _FLASH_COSINE_MEAN and m_tok["cosine_min"] >= _FLASH_COSINE_MIN
        assert _flash_agreement_violates(m_tok) is violated

    # 3. cosine_min-only violation (rotating 1 of 64 tokens by 18.5 deg: cos_min=0.9483 < 0.95, all other gates pass).
    theta_min = math.radians(18.5)
    rot_one = base.clone()
    rot_one[0, 0], rot_one[0, 1] = math.cos(theta_min), math.sin(theta_min)
    m_cmin = _measure_vision_agreement(rot_one, base)
    assert m_cmin["relative_l2"] <= _FLASH_RELATIVE_L2
    assert m_cmin["token_relative_l2_max"] <= _FLASH_TOKEN_RELATIVE_L2_MAX
    assert m_cmin["cosine_mean"] >= _FLASH_COSINE_MEAN and m_cmin["cosine_min"] < _FLASH_COSINE_MIN
    assert _flash_agreement_violates(m_cmin)

    # 4. cosine_mean-only violation (rotating all 64 tokens by 6.5 deg: cos_mean=0.9936 < 0.995, all other gates pass).
    theta_mean = math.radians(6.5)
    rot_all = base.clone()
    rot_all[:, 0], rot_all[:, 1] = math.cos(theta_mean), math.sin(theta_mean)
    m_cmean = _measure_vision_agreement(rot_all, base)
    assert m_cmean["relative_l2"] <= _FLASH_RELATIVE_L2
    assert m_cmean["token_relative_l2_max"] <= _FLASH_TOKEN_RELATIVE_L2_MAX
    assert m_cmean["cosine_mean"] < _FLASH_COSINE_MEAN and m_cmean["cosine_min"] >= _FLASH_COSINE_MIN
    assert _flash_agreement_violates(m_cmean)

    # 5. Non-finite metrics (NaN, +Inf, -Inf) must always violate the gate, including NaN reference outputs.
    for key in ("relative_l2", "token_relative_l2_max", "cosine_mean", "cosine_min"):
        for bad in (float("nan"), float("inf"), float("-inf")):
            poisoned = dict(exact, **{key: bad})
            assert _flash_agreement_violates(poisoned), (key, bad)
    nan_ref = base.clone()
    nan_ref[0, 0] = float("nan")
    assert _flash_agreement_violates(_measure_vision_agreement(base, nan_ref))


@torch.no_grad()
def _run_flash_vision_qualification(manifest, *, use_native_worker: bool, record_property) -> None:
    from b12x.preparation import PreparationSession
    from transformers.vision_utils import (
        get_vision_position_ids, get_vision_interpolation_indices_and_weights,
    )
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.fail("assign a CUDA device explicitly")
    if use_native_worker:
        flare_heliopause = pytest.importorskip("flare_heliopause")
        if not hasattr(flare_heliopause, "GraphReplayWorker"):
            pytest.skip("raw native worker replay requires the flare_heliopause qualification Cargo feature")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    assert torch.cuda.get_device_capability(device) in ((12, 0), (12, 1))
    torch.backends.cuda.matmul.allow_tf32 = False
    module = _module(manifest, attn_implementation="sdpa")
    with QwenWeightLoader(manifest, device, prefixes=("model.visual.",)) as loader:
        weights = VisionWeights.load(module, loader)
    reference = _reference(manifest, weights, device, attn_implementation="sdpa")
    scratch = VisionScratch.allocate(256, device)
    metadata = VisionMetadata.allocate(256, 2, device)
    pixels = torch.zeros((256, 1536), dtype=torch.float32, device=device)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        prepared = PreparedVision(module, scratch, metadata, weights, session=session)
        prepared.functional(session=session)
        session.freeze()
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))

        def forward():
            scratch.output.copy_(prepared(pixels, metadata))

        with torch.cuda.stream(stream):
            forward()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            forward()
        worker = (
            PreparedGraphBundle(device=0, graphs={"vision": graph},
                buffers={"pixels": pixels, "embeddings": scratch.output},
                resources=(prepared, weights, session, stream)).start_worker()
            if use_native_worker else None
        )
        errors = []
        try:
            for variant in (0, 1):
                inputs = _input(manifest, variant)
                assert inputs.pixel_values.shape == pixels.shape
                grid = inputs.image_grid_thw
                indices, weights_ref = get_vision_interpolation_indices_and_weights(
                    grid, num_grid_per_side=48, mode="bilinear", align_corners=True, spatial_merge_size=2)
                metadata.interpolation_indices.copy_(indices)
                metadata.interpolation_weights.copy_(weights_ref)
                positions = get_vision_position_ids(grid, 2).to(device)
                metadata.position_ids.copy_(positions)
                metadata.cu_seqlens.copy_(torch.tensor([0, 256, 256], dtype=torch.int32))
                metadata.num_patches.fill_(256)
                values = inputs.pixel_values.to(device)

                op_contracts = _verify_flash_operator_contracts(prepared, reference, values, metadata)
                expected = reference(values, grid.to(device)).pooler_output.float()

                def replay(patch_values=values, position_ids=positions, *, check_allocs=False):
                    pixels.copy_(patch_values)
                    metadata.position_ids.copy_(position_ids)
                    torch.cuda.synchronize(device)
                    scratch.output.fill_(float("nan"))
                    torch.cuda.synchronize(device)
                    allocated = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                    if worker is not None:
                        ticket = worker.submit(0)
                        completion = worker.poll(timeout_ms=30000)
                        assert completion is not None and completion.ticket == ticket and completion.error is None
                    else:
                        with torch.cuda.stream(stream):
                            graph.replay()
                        stream.synchronize()
                    if check_allocs:
                        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocated
                    return scratch.output.float().clone()

                first = replay(check_allocs=True)
                second = replay(check_allocs=True)
                shifted_positions = positions.clone()
                shifted_positions[128:, 0] += 1
                exchanged = values.clone()
                exchanged[:4], exchanged[4:8] = values[4:8], values[:4]
                faults = {
                    "rotated": replay(patch_values=values.roll(4, 0)),
                    "shifted": replay(position_ids=shifted_positions),
                    "exchanged": replay(patch_values=exchanged),
                }
                restored = replay(check_allocs=True)

                assert torch.equal(first, second) and torch.equal(restored, first)
                measured = {
                    "variant": variant,
                    "operator_contracts": op_contracts,
                    "prepared": _measure_vision_agreement(first, expected),
                    **{name: _measure_vision_agreement(output, expected) for name, output in faults.items()},
                }
                errors.append(measured)
                assert not _flash_agreement_violates(measured["prepared"]), measured
                undetected = [name for name in faults if not _flash_agreement_violates(measured[name])]
                assert not undetected, measured
        finally:
            if worker is not None:
                worker.close()
            else:
                torch.cuda.synchronize(device)
                graph.reset()
        record_property("numerical_errors", json.dumps(errors))


@CUDA
@torch.no_grad()
def test_actual_vision_encoder_cuda_graph_agreement(manifest, record_property):
    _run_flash_vision_qualification(manifest, use_native_worker=False, record_property=record_property)


@CUDA
@torch.no_grad()
def test_actual_vision_encoder_native_replay(manifest, record_property):
    _run_flash_vision_qualification(manifest, use_native_worker=True, record_property=record_property)


# Limits of the prepared 27B vision encoder against the Transformers BF16 forward of the
# same weights. Both evaluate in BF16; the prepared path packs patches with a GEMM instead
# of a convolution and runs varlen flash attention where Transformers selects SDPA, so the
# two outputs differ by operator rounding. The prepared output repeats bit for bit.
#
# Measured for the synthetic image of this test at 256, 1,024, 4,096 and 16,384 patches:
#   relative L2 distance of the whole output to the BF16 forward
#     RTX 5090 (SM120): 0.0343, 0.0329, 0.0228, 0.0260
#     DGX Spark GB10 (SM121): 0.0431, 0.0189, 0.0227, 0.0261
#   fraction of output tokens whose cosine to the reference token is below 0.99
#     DGX Spark GB10: 0, 0, 0, 0.00073 (3 of 4,096 tokens; the lowest cosine is 0.976)
#     RTX 5090: not measured
# The distance limit is the largest measured value, 0.0431, with a margin of one quarter.
# The token limit admits 0.2% of the tokens below 0.99, 2.7 times the largest measured
# fraction; no measured token is below 0.9.
_DENSE_RELATIVE_L2 = 0.054
_DENSE_TOKEN_COSINE = 0.99
_DENSE_TOKEN_FRACTION = 0.002
# Faults in the prepared encoder's inputs, measured on DGX Spark GB10 at the same four
# capacities as (relative L2, fraction of tokens below 0.99):
#   patch rows rotated by one merge block: (0.620, 0.953), (0.755, 0.992), (0.748, 0.990), (0.783, 0.985)
#   row coordinate of the second half of the patches shifted by one:
#     (0.263, 0.266), (0.246, 0.211), (0.199, 0.133), (0.141, 0.070)
#   one merge block exchanged with its neighbour: (0.152, 0.094), (0.072, 0.012), (0.031, 0.0010), (0.030, 0.0010)
# The first two break both limits at every capacity. The exchange changes two output
# tokens; it breaks the limits up to 1,024 patches and stays within them at 4,096 and
# 16,384 patches, where two of 1,024 or 4,096 tokens move the whole output by less than
# operator rounding does. The test requires its detection only up to 1,024 patches.
_DENSE_EXCHANGE_DETECTED_PATCHES = 1024


@CUDA
@pytest.mark.parametrize("capacity", [256, 1024, 4096, 16384])
@torch.no_grad()
def test_dense_vision_encoder_native_replay(dense_manifest, capacity, record_property):
    """Replay the 27B BF16 vision tower and compare it with the Transformers BF16 forward.

    The prepared encoder is deterministic, so a repeat is bit-identical. Its output is
    held to two limits against the BF16 forward: the relative L2 distance of the whole
    output, and the fraction of output tokens whose cosine to the reference token is
    below a floor. Two faults in the prepared encoder's inputs must break a limit at every
    capacity: the patch rows rotated by one merge block, and the row coordinate of the
    second half of the patches shifted by one. A third, one merge block exchanged with
    its neighbour, must break one up to 1,024 patches; the limits cannot detect it beyond.
    """
    from math import isqrt

    from b12x.preparation import PreparationSession
    from PIL import Image
    from transformers import AutoProcessor
    from transformers.vision_utils import (
        get_vision_position_ids, get_vision_interpolation_indices_and_weights,
    )
    from hyperflare_recipes.components.weights import DirectWeightLoader
    from hyperflare_recipes.recipes.qwen38_dense.vision_state import vision_math_mode

    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.fail("assign a CUDA device explicitly")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    assert torch.cuda.get_device_capability(device) in ((12, 0), (12, 1))
    torch.backends.cuda.matmul.allow_tf32 = False
    module = _dense_module(dense_manifest)
    with DirectWeightLoader(dense_manifest, device, prefixes=("model.visual.",)) as loader:
        weights = VisionWeights.load(module, loader)
    reference = _dense_reference(dense_manifest, weights, device)
    processor = AutoProcessor.from_pretrained(dense_manifest.snapshot, local_files_only=True)
    side = 16 * isqrt(capacity)
    axis = torch.arange(side, dtype=torch.int64)
    x, y = torch.meshgrid(axis, axis, indexing="xy")
    pixels = torch.stack([(x * 7) % 256, (y * 11) % 256, (x + y * 3) % 256],
                         dim=-1).to(torch.uint8).numpy()
    processed = processor.image_processor(images=[Image.fromarray(pixels)], return_tensors="pt")
    values = processed["pixel_values"].to(device)
    grid = processed["image_grid_thw"].to(device)
    assert int(grid[0][1] * grid[0][2]) == capacity

    scratch = VisionScratch.allocate(capacity, device, module.config.out_hidden_size)
    metadata = VisionMetadata.allocate(capacity, 1, device)
    buffer = torch.zeros((capacity, 1536), dtype=torch.float32, device=device)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        prepared = PreparedVision(module, scratch, metadata, weights, session=session,
                                  math_mode=vision_math_mode(device))
        prepared.functional(session=session)
        session.freeze()
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))

        def forward():
            scratch.output.copy_(prepared(buffer, metadata))

        with torch.cuda.stream(stream):
            forward()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            forward()
        worker = PreparedGraphBundle(device=0, graphs={"vision": graph},
            buffers={"pixels": buffer, "embeddings": scratch.output},
            resources=(prepared, weights, session, stream)).start_worker()
        try:
            indices, interpolation = get_vision_interpolation_indices_and_weights(
                grid, num_grid_per_side=48, mode="bilinear", align_corners=True, spatial_merge_size=2)
            metadata.interpolation_indices.copy_(indices)
            metadata.interpolation_weights.copy_(interpolation)
            metadata.position_ids.copy_(get_vision_position_ids(grid, 2))
            metadata.cu_seqlens.copy_(torch.tensor([0, capacity], dtype=torch.int32))
            metadata.num_patches.fill_(capacity)
            positions = metadata.position_ids.clone()

            def replay(patches=values, position_ids=positions):
                buffer.copy_(patches)
                metadata.position_ids.copy_(position_ids)
                # Input writes run on the default stream and the graph replays on its own.
                torch.cuda.synchronize(device)
                ticket = worker.submit(0)
                completion = worker.poll(timeout_ms=120000)
                assert completion is not None and completion.ticket == ticket
                assert completion.error is None
                return scratch.output.float().clone()

            first = replay()
            second = replay()
            # The reference keeps the original inputs. A rotation by one merge block encodes
            # every patch at its neighbour's position. Shifting the row coordinate of the
            # second half of the patches changes the rotary offsets between the halves;
            # shifting every row would change no offset. Exchanging one merge block with
            # its neighbour misplaces eight of the patches.
            shifted_positions = positions.clone()
            shifted_positions[capacity // 2:, 0] += 1
            exchanged = values.clone()
            exchanged[:4], exchanged[4:8] = values[4:8], values[:4]
            faults = {
                "rotated": replay(patches=values.roll(4, 0)),
                "shifted": replay(position_ids=shifted_positions),
                "exchanged": replay(patches=exchanged),
            }
            restored = replay()
            expected = reference(values, grid).pooler_output.float()
        finally:
            worker.close()

    def measure(actual):
        cosine = (actual * expected).sum(1) / (actual.norm(dim=1) * expected.norm(dim=1)).clamp_min(1e-12)
        return dict(
            relative_l2=float((actual - expected).norm() / expected.norm()),
            max_absolute=float((actual - expected).abs().max()),
            cosine_min=float(cosine.min()),
            below={floor: float((cosine < floor).float().mean()) for floor in (0.999, 0.99, 0.9)})

    def violates(measured):
        return (measured["relative_l2"] > _DENSE_RELATIVE_L2
                or measured["below"][_DENSE_TOKEN_COSINE] > _DENSE_TOKEN_FRACTION)

    record = dict(capacity=capacity, tokens=first.shape[0], prepared=measure(first),
                  **{name: measure(output) for name, output in faults.items()})
    record_property("numerical_errors", json.dumps(record))
    report = "\n".join(f"{name} at {capacity} patches: {json.dumps(value)}"
                       for name, value in record.items() if isinstance(value, dict))
    assert torch.equal(first, second) and torch.equal(restored, first)
    assert not violates(record["prepared"]), report
    required = [name for name in faults
                if name != "exchanged" or capacity <= _DENSE_EXCHANGE_DETECTED_PATCHES]
    undetected = [name for name in required if not violates(record[name])]
    assert not undetected, report


@CUDA
@torch.no_grad()
def test_vision_generation_compiles_in_worker_and_replays_after_poisoning(manifest, tmp_path):
    from b12x.preparation import PreparationSession
    from ignition.preparation.compile_pool import CompilePool
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.recipes.qwen38.sampling import DeviceRequestState
    from hyperflare_recipes.recipes.qwen38.vision_state import (
        PreparedVisionHandoff, VisionFeatureState, VisionInputs,
    )
    from transformers.vision_utils import get_vision_position_ids, get_vision_interpolation_indices_and_weights

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    module = _module(manifest)
    with QwenWeightLoader(manifest, device, prefixes=("model.visual.",)) as loader:
        weights = VisionWeights.load(module, loader)
    arena = ScratchArena(device)
    scratch = VisionScratch.allocate(256, device)
    inputs, features = VisionInputs.allocate(device), VisionFeatureState.allocate(device, capacity=1)
    requests = DeviceRequestState.allocate(device, capacity=1)
    requests.generation.fill_(7)
    requests.status.fill_(1)
    records = torch.zeros((2, 1, 32), dtype=torch.int64, device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.ones(1, dtype=torch.int64, device=device)
    handoff = PreparedVisionHandoff(inputs, features, requests, scratch.output, completion_outputs(records), frame, sequence,
                                   pixels=scratch.patches)
    handoff.prepare()
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        encoder = PreparedVision(module, scratch, handoff.metadata, weights, session=session,
                                 projection_workspace=arena, attention_workspace=arena)
        arena.finalize()
        metadata_example, errors = handoff.metadata, torch.empty_like(handoff.errors)
        handoff.functional()
        encoder.functional(session=session)
        session.freeze()
        forward = ObservedVisionGeneration(handoff, encoder, errors)
        path = tmp_path / "vision.pt2"
        with CompilePool(device, compile_workers=1) as compilers:
            compilers.submit(forward, path).result()
        with path.open("rb") as file:
            compiled = torch.compiler.load_compiled_function(file)
        grid = torch.tensor([[1, 16, 16]], device=device)
        indices, factors = get_vision_interpolation_indices_and_weights(
            grid, num_grid_per_side=48, mode="bilinear", align_corners=True, spatial_merge_size=2)
        inputs.vision_interpolation_indices[:256].copy_(indices)
        inputs.vision_interpolation_weights[:256].copy_(factors)
        inputs.vision_position_ids[:256].copy_(get_vision_position_ids(grid, 2))
        inputs.vision_cu_seqlens[1] = 256
        inputs.vision_num_patches.fill_(256)
        inputs.vision_slot.zero_()
        inputs.vision_generation.fill_(7)
        features.feature_slot.zero_()
        inputs.vision_pixel_values[:256].normal_()
        def reset():
            features.count.zero_()
            features.generation.zero_()
            requests.status.fill_(1)

        reset()
        forward()
        expected = features.arena[0, :64].clone()
        reset()
        compiled(forward)
        reset()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            compiled(forward)
        worker = PreparedGraphBundle(device=0, graphs={"vision": graph}, buffers={},
            resources=(forward, compiled, arena, session)).start_worker()
        try:
            for _ in range(2):
                for tensor in vars(scratch).values():
                    tensor.fill_(float("nan") if tensor.is_floating_point() else -37)
                errors.fill_(-37)
                for tensor in vars(metadata_example).values():
                    tensor.fill_(float("nan") if tensor.is_floating_point() else -37)
                reset()
                features.arena.fill_(float("nan"))
                torch.cuda.synchronize()
                allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
                ticket = worker.submit(0)
                result = worker.poll(timeout_ms=30000)
                assert result is not None and result.ticket == ticket and result.error is None
                assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations
                assert errors.item() == 0
                assert features.count.item() == 64
                torch.testing.assert_close(features.arena[0, :64], expected, rtol=0, atol=0)
        finally:
            worker.close()


@CUDA
@pytest.mark.parametrize("capacity", [256, 16384])
@pytest.mark.parametrize("compiled", [False, True])
@torch.no_grad()
def test_vision_native_replay_matches_reference_after_poisoning(manifest, capacity, compiled):
    from b12x.preparation import PreparationSession
    from transformers.vision_utils import get_vision_position_ids, get_vision_interpolation_indices_and_weights

    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    modules = [_module(manifest), _module(manifest)]
    with QwenWeightLoader(manifest, device, prefixes=("model.visual.",)) as loader:
        weights = VisionWeights.load(modules[0], loader)
    scratch = [VisionScratch.allocate(capacity, device), VisionScratch.allocate(capacity, device)]
    metadata = [VisionMetadata.allocate(capacity, 1, device),
                VisionMetadata.allocate(capacity, 1, device)]
    pixels = torch.zeros((capacity, 1536), dtype=torch.float32, device=device)
    side = int(capacity ** .5)
    grid = torch.tensor([[1, side, side]], device=device)
    indices, factors = get_vision_interpolation_indices_and_weights(
        grid, num_grid_per_side=48, mode="bilinear", align_corners=True, spatial_merge_size=2)
    positions = get_vision_position_ids(grid, 2)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        prepared = [PreparedVision(module, s, m, weights, session=session, name=f"vision{i}")
                    for i, (module, s, m) in enumerate(zip(modules, scratch, metadata, strict=True))]
        for encoder in prepared:
            encoder.functional(session=session)
        session.freeze()
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        graphs = {}
        owners = []
        for index, encoder in enumerate(prepared):
            forward = lambda encoder=encoder, index=index: scratch[index].output.copy_(encoder(pixels, metadata[index]))
            if compiled and index == 1:
                import io
                from ignition.preparation.aot import aot_forward

                artifact = aot_forward(forward)
                artifact(forward)
                data = type(artifact).serialize(artifact).serialized_data
                restored = torch.compiler.load_compiled_function(io.BytesIO(data))
                owners.extend((forward, artifact, restored))
                forward = lambda owner=forward, restored=restored: restored(owner)
            with torch.cuda.stream(stream):
                forward()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                forward()
            graphs[str(index)] = graph
        worker = PreparedGraphBundle(device=0, graphs=graphs, buffers={"pixels": pixels},
            resources=(*prepared, *owners, weights, session, stream)).start_worker()
        try:
            for seed in (31, 72):
                pixels.normal_(generator=torch.Generator(device=device).manual_seed(seed))
                for example in scratch:
                    for tensor in vars(example).values():
                        tensor.fill_(float("nan") if tensor.is_floating_point() else -37)
                for m in metadata:
                    m.interpolation_indices.copy_(indices)
                    m.interpolation_weights.copy_(factors)
                    m.position_ids.copy_(positions)
                    m.cu_seqlens.copy_(torch.tensor([0, capacity], dtype=torch.int32, device=device))
                    m.num_patches.fill_(capacity)
                torch.cuda.synchronize(device)
                allocations = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                for index in (0, 1):
                    ticket = worker.submit(index)
                    result = worker.poll(timeout_ms=30000)
                    assert result is not None and result.ticket == ticket and result.error is None
                assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocations
                torch.testing.assert_close(scratch[1].output, scratch[0].output, rtol=0, atol=0)
        finally:
            worker.close()


@CUDA
@torch.no_grad()
def test_qwen38_vision_scratch_graph_buffer_pool_cuda_aliasing_parity_and_retire():
    """Aliased VisionScratch + DecoderScratch saves GPU VRAM, matches unaliased CUDAGraph vision output, and retires completely."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA device")
    import gc
    from torch.multiprocessing.reductions import StorageWeakRef
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel
    from hyperflare_recipes.components.collectives import release_preparation_session_owners
    from hyperflare_recipes.recipes.qwen38.decoder import DecoderScratch
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.scratch import GraphBufferPool, ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    g = QWEN38_GEOMETRY

    # 1. Verify real GPU VRAM savings of aliased single VisionScratch + DecoderScratch vs separate 4x VisionScratch + DecoderScratch.
    patches, tokens, sample_rows = 4096, 1024, 8
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    base_sep = torch.cuda.memory_allocated(device)
    sep_v = [VisionScratch.allocate(cap, device, out_hidden_size=g.vision_out_hidden_size) for cap in (4096, 1024, 256, 64)]
    sep_d = DecoderScratch.allocate(
        tokens, device, sample_rows=sample_rows, world_size=4, hyperconnection_lowrank=g.hc_lowrank, geometry=g
    )
    separate_bytes = torch.cuda.memory_allocated(device) - base_sep
    del sep_v, sep_d
    torch.cuda.empty_cache()

    base_pooled = torch.cuda.memory_allocated(device)
    pool = GraphBufferPool(device, chunk_bytes=2 << 20)
    dec_buf = pool.cursor()
    pooled_v = VisionScratch.allocate(
        patches, device, out_hidden_size=g.vision_out_hidden_size, buffers=pool.cursor()
    )
    pooled_d = DecoderScratch.allocate(
        tokens,
        device,
        sample_rows=sample_rows,
        world_size=4,
        hyperconnection_lowrank=g.hc_lowrank,
        geometry=g,
        buffers=dec_buf,
    )
    pooled_bytes = torch.cuda.memory_allocated(device) - base_pooled
    assert pooled_bytes < separate_bytes, (
        f"expected aliased GPU scratch ({pooled_bytes}) < separate GPU scratch ({separate_bytes})"
    )
    assert (
        {getattr(pooled_v, f).untyped_storage().data_ptr() for f in pooled_v.__dataclass_fields__}
        & {pooled_d.residual.untyped_storage().data_ptr(), pooled_d.ple.embedding.untyped_storage().data_ptr()}
    )

    # 2. Verify functional PreparedVision captured into a CUDAGraph produces bit-exact output
    # whether declared from aliased GraphBufferPool VisionScratch or standalone VisionScratch.
    capacity = 64
    vcfg = Qwen4ExpVisionConfig(
        depth=27,
        hidden_size=1152,
        num_heads=16,
        intermediate_size=4304,
        out_hidden_size=g.vision_out_hidden_size,
        patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
        in_channels=3,
        num_position_embeddings=2304,
    )
    gen = torch.Generator(device=device).manual_seed(2028)
    with torch.device("meta"):
        ref_mod = Qwen4ExpVisionModel(vcfg).eval().requires_grad_(False)
    parameters: dict[str, torch.Tensor] = {}
    projections: dict[str, torch.Tensor] = {}
    for path, param in ref_mod.named_parameters():
        is_proj = (
            path.endswith(".weight")
            and not path.startswith("patch_embed.")
            and path.split(".")[-2] in ("qkv", "proj", "linear_fc1", "linear_fc2")
        )
        tensor = (
            torch.ones(param.shape, dtype=torch.bfloat16, device=device)
            if "norm" in path and path.endswith(".weight")
            else (
                torch.zeros(param.shape, dtype=torch.bfloat16, device=device)
                if path.endswith(".bias")
                else torch.randn(param.shape, dtype=torch.bfloat16, device=device, generator=gen) * 0.02
            )
        )
        if is_proj:
            projections[path.removesuffix(".weight")] = tensor
        else:
            parameters[path] = tensor
    weights = VisionWeights(parameters=parameters, projections=projections)

    pixels = torch.randn((capacity, 1536), dtype=torch.float32, device=device, generator=gen) * 0.1
    pos_ids = torch.zeros((capacity, 2), dtype=torch.int64, device=device)
    pos_ids[:, 0] = torch.arange(capacity, device=device) // 8
    pos_ids[:, 1] = torch.arange(capacity, device=device) % 8
    interp_idx = torch.zeros((capacity, 4), dtype=torch.int64, device=device)
    interp_w = torch.full((capacity, 4), 0.25, dtype=torch.float32, device=device)
    cu = torch.tensor([0, capacity], dtype=torch.int32, device=device)
    num_patches = torch.tensor([capacity], dtype=torch.int32, device=device)

    def run_graph(
        aliased: bool,
        *,
        shared_vision: VisionScratch | None = None,
        shared_decoder: DecoderScratch | None = None,
    ) -> torch.Tensor:
        arena = ScratchArena(device)
        meta = VisionMetadata.allocate(capacity, 1, device)
        with torch.device("meta"):
            mod = Qwen4ExpVisionModel(vcfg).eval().requires_grad_(False)
        if aliased:
            assert shared_vision is not None
            decl_scratch = shared_vision.rows(capacity)
        else:
            decl_scratch = VisionScratch.allocate(capacity, device, out_hidden_size=g.vision_out_hidden_size)
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"qwen38-vision-alias-{int(aliased)}",
            workload_schema="qwen38-vision-alias-v1",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            session.register_scratch(arena)
            encoder = PreparedVision(
                mod,
                decl_scratch,
                meta,
                weights,
                session=session,
                name="vision64",
                projection_workspace=arena,
                attention_workspace=arena,
            )
            encoder.functional(session=session)
            if aliased:
                assert shared_decoder is not None
                shared_decoder.residual.fill_(123.0)
                shared_decoder.ple.embedding.fill_(-456.0)
            session.tune()
            arena.release_preparation()
            release_preparation_session_owners(session)
            session.freeze()

            out = torch.full((capacity // 4, g.vision_out_hidden_size), float("nan"), dtype=torch.bfloat16, device=device)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                out.copy_(encoder(pixels, meta))
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out.copy_(encoder(pixels, meta))
            stream.synchronize()
            meta.interpolation_indices.copy_(interp_idx)
            meta.interpolation_weights.copy_(interp_w)
            meta.position_ids.copy_(pos_ids)
            meta.cu_seqlens.copy_(cu)
            meta.num_patches.copy_(num_patches)
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            return out.clone()

    out_unaliased = run_graph(aliased=False)
    out_aliased = run_graph(aliased=True, shared_vision=pooled_v, shared_decoder=pooled_d)
    assert torch.isfinite(out_aliased).all()
    torch.testing.assert_close(out_aliased, out_unaliased, rtol=0.0, atol=0.0)
    del pooled_v, pooled_d, dec_buf, pool
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Verify 100% of pooled GraphBufferPool chunks inside CoreStorage.scratch_pool() expire
    # BEFORE scratch_pool.retire() while PreparedVision and unfrozen session remain live.
    with CoreStorage(rank=0, world=1, device=0) as core_storage:
        arena = ScratchArena(device)
        meta = VisionMetadata.allocate(capacity, 1, device)
        scratch_pool = core_storage.scratch_pool()
        graph_buffers = GraphBufferPool(device, chunk_bytes=2 << 20)
        decoder_buffers = graph_buffers.cursor()
        with scratch_pool:
            vision_storage = VisionScratch.allocate(
                512, device, out_hidden_size=g.vision_out_hidden_size, buffers=graph_buffers.cursor()
            )
            decoder_storage = DecoderScratch.allocate(
                128,
                device,
                sample_rows=4,
                world_size=1,
                hyperconnection_lowrank=g.hc_lowrank,
                geometry=g,
                buffers=decoder_buffers,
            )
        chunk_refs = [
            StorageWeakRef(chunk.untyped_storage())
            for chunks in graph_buffers.chunks.values()
            for chunk in chunks
        ]
        assert chunk_refs, "expected GraphBufferPool backing chunks inside CoreStorage.scratch_pool()"

        with RecordedPreparationSession(
            device=device,
            checkpoint="qwen38-retire-check",
            workload_schema="qwen38-retire-v1",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            session.register_scratch(arena)
            with torch.device("meta"):
                mod = Qwen4ExpVisionModel(vcfg).eval().requires_grad_(False)
            encoder = PreparedVision(
                mod,
                vision_storage.rows(capacity),
                meta,
                weights,
                session=session,
                name="vision64",
                projection_workspace=arena,
                attention_workspace=arena,
            )
            encoder.functional(session=session)
            session.tune()
            arena.release_preparation()
            del vision_storage, decoder_storage, decoder_buffers, graph_buffers
            release_preparation_session_owners(session)
            gc.collect()
            torch.cuda.empty_cache()

            alive_chunks = sum(not ref.expired() for ref in chunk_refs)
            assert alive_chunks == 0, f"{alive_chunks}/{len(chunk_refs)} pooled scratch chunks stayed pinned"

            scratch_pool.retire()
            torch.cuda.synchronize(device)
            stats = scratch_pool.stats() if hasattr(scratch_pool, "stats") else None
            if isinstance(stats, dict) and "reserved_bytes.all.current" in stats:
                assert stats["reserved_bytes.all.current"] == 0
            assert encoder is not None
