# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mistral 5 Pixtral vision encoder parity, merge-order equivalence, and CUDA graph replay tests."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.recipes.mistral5.vision import (
    PixtralVisionSpec,
    PreparedPixtralVisionEncoder,
    ReferencePixtralVisionModel,
    VISION_HEAD_DIM,
    VISION_HIDDEN_SIZE,
    VISION_IMAGE_TOKEN_ID,
    VISION_MAX_PATCHES,
    VISION_MAX_PATCHES_PER_SIDE,
    VISION_NUM_LAYERS,
    VISION_OUT_HIDDEN_SIZE,
    VISION_PATCH_FEATURES,
    VisionMetadata,
    VisionScratch,
    _ref_patch_merger_permute,
    build_pixtral_rotary_cache,
    load_vision_weights,
    pack_pixtral_image_patches,
    precompute_freqs_cis_2d,
)
from hyperflare_recipes.recipes.mistral5.vision_state import (
    FEATURES,
    PATCH_CAPACITIES,
    PreparedVisionGeneration,
    VisionInputs,
)

DEFAULT_SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview"
    / "snapshots/9cd610c3f4de49ebdaed5ca745acee74757713d6"
)
EXPECTED_VISION_WEIGHT_BYTES = 3_339_231_232

CUDA = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires explicit GPU assignment and FLARE_RUN_CUDA_TESTS=1",
)


def _checkpoint_dir() -> Path:
    path = Path(os.environ.get("FLARE_MISTRAL5_SNAPSHOT", str(DEFAULT_SNAPSHOT)))
    if not (path / "params.json").is_file():
        pytest.skip(f"NemoChonk Nano checkpoint is unavailable at {path}")
    return path


def _cosine_and_diffs(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float, float, float]:
    a = actual.float()
    b = expected.float()
    diff = (a - b).abs()
    cos = float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item())
    rel_l2 = float((a - b).norm().item() / max(b.norm().item(), 1e-12))
    return cos, rel_l2, float(diff.max().item()), float(diff.mean().item())


def _synthetic_image(height: int, width: int, seed: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return torch.randn((3, height, width), dtype=torch.float32, device=device, generator=generator).clamp(-2.0, 2.0)


@dataclass
class _EncoderForward:
    encoder: PreparedPixtralVisionEncoder
    pixels: torch.Tensor
    metadata: VisionMetadata
    output: torch.Tensor

    def __call__(self) -> torch.Tensor:
        self.output.copy_(self.encoder(self.pixels, self.metadata))
        return self.output


# ---------------------------------------------------------------------------
# CPU geometry, ABI, RoPE, merge-block permutation, and validation tests
# ---------------------------------------------------------------------------


def test_spec_and_geometry_contracts():
    default_spec = PixtralVisionSpec()
    assert default_spec.hidden_size == VISION_HIDDEN_SIZE == 2048
    assert default_spec.head_dim == VISION_HEAD_DIM == 128
    assert default_spec.num_hidden_layers == VISION_NUM_LAYERS == 30
    assert default_spec.patch_features == VISION_PATCH_FEATURES == 588
    assert default_spec.max_patches_per_side == VISION_MAX_PATCHES_PER_SIDE == 110
    assert default_spec.max_patches == VISION_MAX_PATCHES == 12100
    assert default_spec.text_hidden_size == VISION_OUT_HIDDEN_SIZE == 3072
    assert default_spec.gelu_approximate == "tanh"

    assert PATCH_CAPACITIES == (64, 256, 1024, 4096, 12100)
    assert all(c > 0 and c % 4 == 0 for c in PATCH_CAPACITIES)
    assert list(PATCH_CAPACITIES) == sorted(set(PATCH_CAPACITIES))
    assert PATCH_CAPACITIES[-1] >= VISION_MAX_PATCHES
    assert FEATURES >= 4 * (VISION_MAX_PATCHES // 4)

    if (DEFAULT_SNAPSHOT / "params.json").is_file():
        loaded = PixtralVisionSpec.from_config(DEFAULT_SNAPSHOT)
        assert loaded == default_spec

    # Duck-typed config matching Mistral5Config(vision=..., dim=..., norm_eps=...).
    duck = SimpleNamespace(
        dim=3072,
        norm_eps=1e-5,
        vision=SimpleNamespace(
            image_token_id=10,
            image_break_token_id=12,
            image_end_token_id=13,
            intermediate_size=6144,
            num_hidden_layers=30,
            num_attention_heads=16,
            mm_projector_id="patch_merge",
            spatial_merge_size=2,
            hidden_size=2048,
            num_channels=3,
            image_size=1540,
            max_image_size=1540,
            patch_size=14,
            rope_theta=10000.0,
            add_pre_mm_projector_layer_norm=True,
            adapter_bias=False,
            projector_gelu_tanh_approximate=True,
        ),
    )
    assert PixtralVisionSpec.from_config(duck) == default_spec

    with pytest.raises(ValueError):
        PixtralVisionSpec(adapter_bias=True)
    with pytest.raises(ValueError):
        PixtralVisionSpec(max_image_size=1530)


def test_metadata_scratch_and_inputs_cpu_shapes():
    meta = VisionMetadata.allocate(256, 2, "cpu")
    assert meta.position_ids.shape == (256, 2)
    assert meta.position_ids.dtype == torch.int64
    assert meta.cu_seqlens.shape == (3,)
    assert meta.num_patches.shape == (1,)

    scratch = VisionScratch.allocate(1024, "cpu").rows(256)
    assert scratch.patches.shape == (256, 588)
    assert scratch.hidden.shape == (256, 2048)
    assert scratch.qkv.shape == (256, 6144)
    assert scratch.query.shape == (256, 16, 128)
    assert scratch.key.shape == (256, 16, 128)
    assert scratch.value.shape == (256, 16, 128)
    assert scratch.merged.shape == (64, 2048)
    assert scratch.output.shape == (64, 3072)
    with pytest.raises(ValueError):
        scratch.rows(255)

    inputs = VisionInputs.allocate("cpu", max_patches=256)
    buffers = inputs.buffers()
    assert set(buffers) == {
        "vision_pixel_values",
        "vision_position_ids",
        "vision_cu_seqlens",
        "vision_num_patches",
        "vision_slot",
        "vision_generation",
        "vision_feature_offset",
    }
    assert inputs.vision_pixel_values.shape == (256, 588)
    assert inputs.vision_pixel_values.dtype == torch.float32
    assert inputs.vision_position_ids.shape == (256, 2)
    assert inputs.vision_position_ids.dtype == torch.int64
    assert inputs.vision_cu_seqlens.shape == (2,)
    assert inputs.vision_slot.tolist() == [-1]


def test_pack_image_patches_merge_block_order_and_patch_merger_equivalence():
    # Non-square image: 56x84 -> 4x6 patches -> 2x3 merged blocks (24 patches, 6 merged tokens).
    image = torch.arange(3 * 56 * 84, dtype=torch.float32).reshape(3, 56, 84)
    patches, positions = pack_pixtral_image_patches(image)
    assert patches.shape == (24, 588)
    assert positions.shape == (24, 2)

    expected_positions = [
        [bh * 2 + dh, bw * 2 + dw]
        for bh in range(2)
        for bw in range(3)
        for dh in range(2)
        for dw in range(2)
    ]
    assert positions.tolist() == expected_positions
    for idx, (row, col) in enumerate(expected_positions):
        expected_patch = image[:, row * 14 : (row + 1) * 14, col * 14 : (col + 1) * 14].reshape(-1)
        torch.testing.assert_close(patches[idx], expected_patch, rtol=0, atol=0)

    # Verify load-time permuted patch_merger weight on (bh, bw, dh, dw) tokens matches F.unfold verbatim.
    torch.manual_seed(7)
    gh, gw, hidden = 4, 6, 32
    row_major_tokens = torch.randn((gh * gw, hidden), dtype=torch.float32)
    raw_weight = torch.randn((hidden, hidden * 4), dtype=torch.float32)

    ref_unfolded = _ref_patch_merger_permute(row_major_tokens, [(gh, gw)], spatial_merge_size=2)
    ref_merged = F.linear(ref_unfolded, raw_weight)

    perm = torch.arange(gh * gw).reshape(gh // 2, 2, gw // 2, 2).permute(0, 2, 1, 3).reshape(-1)
    block_tokens = row_major_tokens[perm].reshape(gh * gw // 4, 4 * hidden)
    permuted_weight = raw_weight.view(hidden, hidden, 4).permute(0, 2, 1).reshape(hidden, 4 * hidden).contiguous()
    fast_merged = F.linear(block_tokens, permuted_weight)

    torch.testing.assert_close(fast_merged, ref_merged, rtol=1e-5, atol=1e-5)

    with pytest.raises(ValueError):
        pack_pixtral_image_patches(torch.zeros((3, 42, 56)))


def test_rotary_2d_frequency_split_and_cache_layout():
    spec = PixtralVisionSpec()
    freqs_cis = torch.view_as_real(
        precompute_freqs_cis_2d(spec.head_dim, spec.max_patches_per_side, spec.max_patches_per_side, spec.rope_theta)
    )
    cache = build_pixtral_rotary_cache(spec, "cpu")
    assert cache.shape == (110 * 110, 128)
    assert cache.dtype == torch.float32

    for row, col in ((0, 0), (3, 17), (109, 42), (55, 109)):
        entry = cache[row * 110 + col]
        torch.testing.assert_close(entry[:64], freqs_cis[row, col, :, 0], rtol=0, atol=0)
        torch.testing.assert_close(entry[64:], freqs_cis[row, col, :, 1], rtol=0, atol=0)
        # First 32 pairs depend only on row (freqs[::2]); last 32 pairs depend only on col (freqs[1::2]).
        base_freqs = 1.0 / (spec.rope_theta ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))
        torch.testing.assert_close(entry[:32], (row * base_freqs[::2]).cos(), rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(entry[32:64], (col * base_freqs[1::2]).cos(), rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(entry[64:96], (row * base_freqs[::2]).sin(), rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(entry[96:128], (col * base_freqs[1::2]).sin(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "fault",
    ["none", "nan_pixel", "pos_oob", "pos_neg", "stale_gen", "bad_cu", "unaligned_count"],
)
def test_vision_generation_sanitizes_invalid_uploads_cpu(monkeypatch, fault):
    from hyperflare_recipes.recipes.mistral5 import vision_state as vs

    captured: dict[str, object] = {}

    class _StubEncoder:
        capacity = 8
        config = PixtralVisionSpec()

        def __call__(self, pixels: torch.Tensor, metadata: VisionMetadata) -> torch.Tensor:
            captured["pixels"] = pixels.clone()
            captured["metadata"] = metadata
            return torch.ones((2, 3072), dtype=torch.bfloat16)

    inputs = VisionInputs.allocate("cpu", max_patches=8)
    inputs.vision_pixel_values[:4].fill_(1.5)
    inputs.vision_position_ids[:4].copy_(torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.int64))
    inputs.vision_cu_seqlens.copy_(torch.tensor([0, 4], dtype=torch.int32))
    inputs.vision_num_patches.fill_(4)
    inputs.vision_slot.fill_(1)
    inputs.vision_generation.fill_(9)
    inputs.vision_feature_offset.fill_(0)

    if fault == "nan_pixel":
        inputs.vision_pixel_values[2, 10] = float("nan")
    elif fault == "pos_oob":
        inputs.vision_position_ids[1, 1] = VISION_MAX_PATCHES_PER_SIDE
    elif fault == "pos_neg":
        inputs.vision_position_ids[1, 0] = -1
    elif fault == "stale_gen":
        inputs.vision_generation.fill_(8)
    elif fault == "bad_cu":
        inputs.vision_cu_seqlens[1] = 8
    elif fault == "unaligned_count":
        inputs.vision_num_patches.fill_(6)
        inputs.vision_cu_seqlens[1] = 6

    state = SimpleNamespace(
        arena=torch.zeros((2, 16, 3072), dtype=torch.bfloat16),
        requests=SimpleNamespace(
            capacity=2,
            generation=torch.tensor([0, 9], dtype=torch.int64),
            status=torch.tensor([0, 1], dtype=torch.int32),
        ),
        generation=torch.tensor([0, 0], dtype=torch.int64),
        count=torch.tensor([0, 0], dtype=torch.int32),
        feature_slot=torch.tensor([0], dtype=torch.int32),
    )

    def _stub_pub(*_args):
        def _publish(output, count, errors):
            captured["published"] = (output, count.clone(), errors.clone())

        return _publish

    monkeypatch.setattr(vs, "PreparedFeaturePublication", _stub_pub)
    gen = PreparedVisionGeneration(_StubEncoder(), inputs, state, None, None, None)
    _, errors = gen.forward()
    _, pub_count, pub_errors = captured["published"]
    meta = captured["metadata"]
    assert isinstance(meta, VisionMetadata)
    if fault == "none":
        assert errors.tolist() == [0]
        assert pub_errors.tolist() == [0]
        assert pub_count.tolist() == [1]
        assert meta.cu_seqlens.tolist() == [0, 4]
        assert torch.all(captured["pixels"][:4] == 1.5)
        assert torch.count_nonzero(captured["pixels"][4:]) == 0
    else:
        assert errors.tolist() == [1]
        assert pub_errors.tolist() == [1]
        assert pub_count.tolist() == [0]
        assert meta.cu_seqlens.tolist() == [0, 0]
        assert meta.num_patches.tolist() == [0]
        assert torch.count_nonzero(meta.position_ids) == 0
        assert torch.count_nonzero(captured["pixels"]) == 0


# ---------------------------------------------------------------------------
# Real-checkpoint GPU parity, merge order, and CUDA graph replay tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_vision_models():
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.fail("assign a CUDA device explicitly via CUDA_VISIBLE_DEVICES")
    ckpt = _checkpoint_dir()
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    weights = load_vision_weights(ckpt, device)
    reference = ReferencePixtralVisionModel.from_checkpoint(ckpt, device)
    rotary_cache = build_pixtral_rotary_cache(weights.spec, device)
    return device, weights, reference, rotary_cache


@CUDA
@torch.no_grad()
def test_real_checkpoint_weight_loading_and_vram(real_vision_models):
    _, weights, _, rotary_cache = real_vision_models
    assert weights.allocated_bytes == EXPECTED_VISION_WEIGHT_BYTES
    assert weights.patch_conv.shape == (2048, 588)
    assert weights.ln_pre.shape == (2048,)
    assert len(weights.layers) == 30
    for layer in weights.layers:
        assert layer.attention_norm.shape == (2048,)
        assert layer.qkv.shape == (6144, 2048)
        assert layer.wo.shape == (2048, 2048)
        assert layer.ffn_norm.shape == (2048,)
        assert layer.mlp.gate_up.shape == (12288, 2048)
        assert layer.mlp.down.shape == (2048, 6144)
    assert weights.pre_mm_projector_norm.shape == (2048,)
    assert weights.patch_merger.shape == (2048, 8192)
    assert weights.adapter_w_in.shape == (3072, 2048)
    assert weights.adapter_w_out.shape == (3072, 3072)
    assert rotary_cache.shape == (12100, 128)


@CUDA
@torch.no_grad()
def test_real_checkpoint_layer_by_layer_and_merge_parity(real_vision_models, record_property):
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena

    device, weights, reference, rotary_cache = real_vision_models
    height, width, capacity = 448, 672, 4096
    gh, gw = height // 14, width // 14
    n_patches = gh * gw
    n_merged = n_patches // 4

    img = _synthetic_image(height, width, seed=123, device=device)
    _, ref_stages = reference.forward([img], use_eager_attention=True, return_intermediates=True)

    pixels, positions = pack_pixtral_image_patches(img)
    perm = torch.arange(n_patches, device=device).reshape(gh // 2, 2, gw // 2, 2).permute(0, 2, 1, 3).reshape(-1)

    scratch = VisionScratch.allocate(capacity, device)
    prep_meta = VisionMetadata.allocate(capacity, 1, device)
    arena = ScratchArena(device)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        encoder = PreparedPixtralVisionEncoder(
            weights,
            scratch,
            prep_meta,
            session=session,
            name="vision_layers",
            attention_workspace=arena,
            rotary_cache=rotary_cache,
        )
        # Bound-mode sanity check before switching to functional mode.
        arena.finalize()
        session.freeze()

        pix_buf = torch.zeros((capacity, 588), dtype=torch.float32, device=device)
        pix_buf[:n_patches].copy_(pixels)
        meta = VisionMetadata.allocate(capacity, 1, device)
        meta.position_ids[:n_patches].copy_(positions)
        meta.cu_seqlens[1] = n_patches
        meta.num_patches.fill_(n_patches)

        bound_out = encoder(pix_buf, meta).clone()
        assert torch.count_nonzero(bound_out[n_merged:]) == 0

    # Functional-mode isolated per-stage and per-layer parity across all 30 blocks.
    scratch_fn = VisionScratch.allocate(capacity, device)
    prep_meta_fn = VisionMetadata.allocate(capacity, 1, device)
    arena_fn = ScratchArena(device)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        encoder_fn = PreparedPixtralVisionEncoder(
            weights,
            scratch_fn,
            prep_meta_fn,
            session=session,
            name="vision_layers_fn",
            attention_workspace=arena_fn,
            rotary_cache=rotary_cache,
        )
        encoder_fn.functional(session=session)
        arena_fn.finalize()
        session.freeze()

        fn_out = encoder_fn(pix_buf, meta)
        torch.testing.assert_close(fn_out, bound_out, rtol=0, atol=0)

        flat_pos = encoder_fn._flat_positions(meta.position_ids)

        # Stage 1: patch_conv
        p_patch = encoder_fn.patch_embed(pix_buf.to(torch.bfloat16))[:n_patches]
        cos, rel, max_abs, mean_abs = _cosine_and_diffs(p_patch, ref_stages["patch_conv"][perm])
        assert cos > 0.999999 and max_abs < 0.02

        # Stage 2: ln_pre
        inp = torch.zeros((capacity, 2048), dtype=torch.bfloat16, device=device)
        inp[:n_patches].copy_(ref_stages["patch_conv"][perm])
        p_ln = encoder_fn.ln_pre(inp)[:n_patches]
        cos, rel, max_abs, mean_abs = _cosine_and_diffs(p_ln, ref_stages["ln_pre"][perm])
        assert cos > 0.999999 and max_abs < 0.02

        # Stage 3: all 30 transformer layers isolated with identical reference inputs.
        layer_metrics: list[dict[str, float | int]] = []
        prev_ref = ref_stages["ln_pre"]
        for idx in range(30):
            inp.zero_()
            inp[:n_patches].copy_(prev_ref[perm])
            act = encoder_fn.layers[idx](
                inp,
                rotary_cache=encoder_fn.rotary_cache,
                flat_positions=flat_pos,
                cu_seqlens=meta.cu_seqlens,
                scratch=None,
            )[:n_patches]
            exp = ref_stages[f"layer.{idx}"][perm]
            cos, rel, max_abs, mean_abs = _cosine_and_diffs(act, exp)
            layer_metrics.append(
                {"layer": idx, "cos": cos, "rel_l2": rel, "max_abs": max_abs, "mean_abs": mean_abs}
            )
            assert cos > 0.99998 and rel < 0.005, layer_metrics[-1]
            prev_ref = ref_stages[f"layer.{idx}"]

        # Stage 4: pre_mm_projector_norm
        inp.zero_()
        inp[:n_patches].copy_(ref_stages["layer.29"][perm])
        p_norm = encoder_fn.pre_mm_projector_norm(inp)[:n_patches]
        cos, rel, max_abs, mean_abs = _cosine_and_diffs(p_norm, ref_stages["pre_mm_projector_norm"][perm])
        assert cos > 0.999995 and max_abs < 0.02

        # Stage 5: 2x2 patch_merger (merge-block order + load-time permuted weight vs F.unfold).
        inp.zero_()
        inp[:n_patches].copy_(ref_stages["pre_mm_projector_norm"][perm])
        p_merge = encoder_fn.patch_merger(inp.view(capacity // 4, 8192))[:n_merged]
        cos_m, rel_m, max_m, mean_m = _cosine_and_diffs(p_merge, ref_stages["patch_merger"])
        assert cos_m > 0.999995 and max_m < 0.02

        # Stage 6: vision_language_adapter (w_in -> GeLU tanh -> w_out).
        inp_m = torch.zeros((capacity // 4, 2048), dtype=torch.bfloat16, device=device)
        inp_m[:n_merged].copy_(ref_stages["patch_merger"])
        p_adapt = encoder_fn.adapter_out(
            F.gelu(encoder_fn.adapter_in(inp_m), approximate="tanh")
        )[:n_merged]
        cos_a, rel_a, max_a, mean_a = _cosine_and_diffs(p_adapt, ref_stages["output"])
        assert cos_a > 0.999995 and max_a < 0.02

        record_property(
            "isolated_stage_summary",
            json.dumps(
                {
                    "min_layer_cos": min(m["cos"] for m in layer_metrics),
                    "max_layer_rel_l2": max(m["rel_l2"] for m in layer_metrics),
                    "patch_merger_cos": cos_m,
                    "patch_merger_max_abs": max_m,
                    "adapter_cos": cos_a,
                    "adapter_max_abs": max_a,
                }
            ),
        )


@CUDA
@torch.no_grad()
@pytest.mark.parametrize(
    ("height", "width", "capacity"),
    [
        (112, 112, 64),
        (224, 224, 256),
        (448, 448, 1024),
        (448, 672, 4096),
        (1540, 1540, 12100),
    ],
)
def test_real_checkpoint_end_to_end_and_cudagraph_replay(
    real_vision_models, height, width, capacity, record_property
):
    from b12x.preparation import PreparationSession
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.graphs import PreparedGraphBundle
    from ignition.preparation.scratch import ScratchArena

    device, weights, reference, rotary_cache = real_vision_models
    img = _synthetic_image(height, width, seed=height * 31 + width, device=device)

    ref_sdpa = reference.forward([img], use_eager_attention=False)
    use_eager = height * width <= 448 * 672
    ref_eager = reference.forward([img], use_eager_attention=True) if use_eager else ref_sdpa
    _, ref_spread, _, _ = _cosine_and_diffs(ref_sdpa, ref_eager)

    pixels, positions = pack_pixtral_image_patches(img)
    n_patches = pixels.shape[0]
    n_merged = n_patches // 4
    assert n_patches <= capacity

    scratch = VisionScratch.allocate(capacity, device)
    prep_meta = VisionMetadata.allocate(capacity, 1, device)
    arena = ScratchArena(device)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        encoder = PreparedPixtralVisionEncoder(
            weights,
            scratch,
            prep_meta,
            session=session,
            name=f"vision{capacity}",
            attention_workspace=arena,
            rotary_cache=rotary_cache,
        )
        encoder.functional(session=session)
        arena.finalize()
        session.freeze()

        pix_buf = torch.zeros((capacity, 588), dtype=torch.float32, device=device)
        meta = VisionMetadata.allocate(capacity, 1, device)
        out_buf = torch.empty((capacity // 4, 3072), dtype=torch.bfloat16, device=device)
        owner = _EncoderForward(encoder, pix_buf, meta, out_buf)
        compiled = compile_forward(owner)

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            compiled()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            compiled()
        stream.synchronize()

        worker = PreparedGraphBundle(
            device=0,
            graphs={"vision": graph},
            buffers={"pixels": pix_buf, "output": out_buf},
            resources=(encoder, owner, compiled, session, arena, stream),
        ).start_worker()
        try:
            # Fill inactive pixel rows with non-zero garbage to verify cu_seqlens padding isolation.
            pix_buf.fill_(7.0)
            pix_buf[:n_patches].copy_(pixels)
            meta.position_ids.zero_()
            meta.position_ids[:n_patches].copy_(positions)
            meta.cu_seqlens.copy_(torch.tensor([0, n_patches], dtype=torch.int32, device=device))
            meta.num_patches.fill_(n_patches)

            eager_out = encoder(pix_buf, meta).clone()
            out_buf.fill_(float("nan"))
            torch.cuda.synchronize(device)
            alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            ticket = worker.submit(0)
            completion = worker.poll(timeout_ms=30000)
            assert completion is not None and completion.ticket == ticket and completion.error is None
            alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            assert alloc_after == alloc_before

            # Captured CUDA graph replay matches eager execution bit-for-bit and zeroes inactive tail.
            torch.testing.assert_close(out_buf, eager_out, rtol=0, atol=0)
            assert torch.count_nonzero(out_buf[n_merged:]) == 0

            actual = out_buf[:n_merged]
            cos_sdpa, rel_sdpa, max_sdpa, mean_sdpa = _cosine_and_diffs(actual, ref_sdpa)
            cos_eager, rel_eager, max_eager, mean_eager = _cosine_and_diffs(actual, ref_eager)
            metrics = {
                "size": f"{height}x{width}",
                "patches": n_patches,
                "capacity": capacity,
                "cos_vs_sdpa": cos_sdpa,
                "rel_l2_vs_sdpa": rel_sdpa,
                "max_abs_vs_sdpa": max_sdpa,
                "mean_abs_vs_sdpa": mean_sdpa,
                "cos_vs_eager": cos_eager,
                "ref_sdpa_vs_eager_rel_l2": ref_spread,
            }
            record_property("parity_metrics", json.dumps(metrics))
            assert cos_sdpa > 0.995, metrics
            assert mean_sdpa < 0.005, metrics
            assert rel_eager < ref_spread + 0.08, metrics
        finally:
            worker.close()
            graph.reset()


@CUDA
@torch.no_grad()
def test_real_checkpoint_vision_generation_aot_publication_and_injection(real_vision_models):
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.paged_batch import BatchInputs
    from ignition.components.completion import CompletionOutputs
    from ignition.components.sampling import DeviceRequestState
    from ignition.components.vision_state import PrefillVisionInputs, VisionState
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.graphs import PreparedGraphBundle
    from ignition.preparation.scratch import ScratchArena

    device, weights, _, rotary_cache = real_vision_models
    capacity = 256
    scratch = VisionScratch.allocate(capacity, device)
    prep_meta = VisionMetadata.allocate(capacity, 1, device)
    arena = ScratchArena(device)
    inputs = VisionInputs.allocate(device)
    requests = DeviceRequestState.allocate(device, vocab_size=262144, capacity=2)
    batch = BatchInputs.allocate(4, 1, device, capacity=2)
    prefill = PrefillVisionInputs.allocate(4, device)
    state = VisionState(
        batch,
        prefill,
        requests,
        image_token=VISION_IMAGE_TOKEN_ID,
        features=256,
        hidden=VISION_OUT_HIDDEN_SIZE,
        image_slots=1,
    )
    completion = CompletionOutputs.allocate((2, 2, 32), device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.ones(1, dtype=torch.int64, device=device)

    requests.generation[1] = 7
    requests.status[1] = 1
    inputs.vision_slot.fill_(1)
    inputs.vision_generation.fill_(7)
    state.feature_slot.zero_()

    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        encoder = PreparedPixtralVisionEncoder(
            weights,
            scratch,
            prep_meta,
            session=session,
            name="vision_gen_256",
            attention_workspace=arena,
            rotary_cache=rotary_cache,
        )
        encoder.functional(session=session)
        arena.finalize()
        session.freeze()

        operation = PreparedVisionGeneration(encoder, inputs, state, completion, frame, sequence)
        artifact = aot_forward(operation)

        def run():
            artifact(operation)

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            run()
        stream.synchronize()
        requests.status[1] = 1
        requests.error_code.zero_()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
        stream.synchronize()
        requests.status[1] = 1
        requests.error_code.zero_()

        worker = PreparedGraphBundle(
            device=0,
            graphs={"vision": graph},
            buffers={},
            resources=(operation, artifact, session, arena, inputs, state, requests, completion, stream),
        ).start_worker()

        def replay():
            torch.cuda.synchronize(device)
            alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            ticket = worker.submit(0)
            done = worker.poll(timeout_ms=30000)
            assert done is not None and done.ticket == ticket and done.error is None
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before

        try:
            # Publish two images sequentially for slot 1 (224x224 -> 64 features, then 112x112 -> 16 features).
            offset = 0
            for idx, side in enumerate((224, 112)):
                img = _synthetic_image(side, side, seed=100 + idx, device=device)
                pixels, positions = pack_pixtral_image_patches(img)
                count = pixels.shape[0]
                inputs.vision_pixel_values.fill_(float("nan"))
                inputs.vision_pixel_values[:count].copy_(pixels)
                inputs.vision_position_ids[:count].copy_(positions)
                inputs.vision_num_patches.fill_(count)
                inputs.vision_cu_seqlens.copy_(torch.tensor([0, count], dtype=torch.int32, device=device))
                inputs.vision_feature_offset.fill_(offset)
                requests.status[1] = 1
                requests.error_code.zero_()

                expected, err_eager = operation.forward()
                assert err_eager.item() == 0
                expected_slice = expected[: count // 4].clone()
                state.count[1] = offset
                if offset == 0:
                    state.generation[1] = 0
                state.arena[:, offset:].fill_(float("nan"))

                replay()
                assert requests.status[1].item() == 1
                assert requests.error_code[1].item() == 0
                assert state.generation.tolist() == [0, 7]
                assert state.count.tolist() == [0, offset + count // 4]
                torch.testing.assert_close(
                    state.arena[0, offset : offset + count // 4],
                    expected_slice,
                    rtol=0,
                    atol=0,
                )
                assert torch.isnan(state.arena[0, offset + count // 4 :]).all()
                offset += count // 4

            # Verify prefill token injection for [IMG] token ID 10.
            batch.row_slot_ids[0], batch.row_generations[0] = 1, 7
            batch.token_ids.copy_(
                torch.tensor([5, VISION_IMAGE_TOKEN_ID, VISION_IMAGE_TOKEN_ID, 13], device=device)
            )
            prefill.vision_token_indices.copy_(torch.tensor([-1, 0, offset - 1, -1], device=device))
            assert bool(state.validate_prefill(batch.token_ids, torch.tensor([4], device=device)).item())
            embedding = torch.ones((4, VISION_OUT_HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            state.inject(batch, embedding)
            assert (embedding[0] == 1).all()
            assert (embedding[3] == 1).all()
            torch.testing.assert_close(embedding[1], state.arena[0, 0], rtol=0, atol=0)
            torch.testing.assert_close(embedding[2], state.arena[0, offset - 1], rtol=0, atol=0)

            # Verify stale generation upload leaves arena, count, and reused slot status untouched.
            before = state.arena.clone()
            requests.generation[1] = 8
            replay()
            assert requests.status[1].item() == 1
            assert state.count.tolist() == [0, offset]
            torch.testing.assert_close(state.arena, before, rtol=0, atol=0, equal_nan=True)
        finally:
            worker.close()
            graph.reset()



def test_vision_persistent_allocations_record_numeric_metadata_cpu(monkeypatch) -> None:
    """Verify Pixtral vision rotary cache and persistent weights call record_numeric_tensor."""
    from hyperflare_recipes.recipes.mistral5 import vision as vision_mod

    recorded: list[int] = []
    monkeypatch.setattr(vision_mod, "record_numeric_tensor", lambda t: recorded.append(id(t)))

    spec = vision_mod.PixtralVisionSpec(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        patch_size=2,
        spatial_merge_size=2,
        text_hidden_size=16,
        image_size=8,
        max_image_size=8,
    )
    cos_sin = vision_mod.build_pixtral_rotary_cache(spec, torch.device("cpu"))
    assert id(cos_sin) in recorded

    recorded.clear()
    h = spec.hidden_size
    inter = spec.intermediate_size
    m2 = spec.patches_per_feature
    p0 = "vision_encoder.transformer.layers.0"
    tensors = {
        "vision_encoder.patch_conv.weight": torch.zeros((h, 3, spec.patch_size, spec.patch_size), dtype=torch.bfloat16),
        "vision_encoder.ln_pre.weight": torch.ones((h,), dtype=torch.bfloat16),
        "pre_mm_projector_norm.weight": torch.ones((h,), dtype=torch.bfloat16),
        "patch_merger.merging_layer.weight": torch.zeros((h, h * m2), dtype=torch.bfloat16),
        "vision_language_adapter.w_in.weight": torch.zeros((spec.text_hidden_size, h), dtype=torch.bfloat16),
        "vision_language_adapter.w_out.weight": torch.zeros((spec.text_hidden_size, spec.text_hidden_size), dtype=torch.bfloat16),
        f"{p0}.attention_norm.weight": torch.ones((h,), dtype=torch.bfloat16),
        f"{p0}.attention.wq.weight": torch.zeros((h, h), dtype=torch.bfloat16),
        f"{p0}.attention.wk.weight": torch.zeros((h, h), dtype=torch.bfloat16),
        f"{p0}.attention.wv.weight": torch.zeros((h, h), dtype=torch.bfloat16),
        f"{p0}.attention.wo.weight": torch.zeros((h, h), dtype=torch.bfloat16),
        f"{p0}.ffn_norm.weight": torch.ones((h,), dtype=torch.bfloat16),
        f"{p0}.feed_forward.w1.weight": torch.zeros((inter, h), dtype=torch.bfloat16),
        f"{p0}.feed_forward.w2.weight": torch.zeros((h, inter), dtype=torch.bfloat16),
        f"{p0}.feed_forward.w3.weight": torch.zeros((inter, h), dtype=torch.bfloat16),
    }
    weights = vision_mod.PixtralVisionWeights.from_reader(tensors.__getitem__, torch.device("cpu"), spec=spec)
    layer = weights.layers[0]
    expected_tensors = (
        weights.patch_conv,
        weights.ln_pre,
        weights.pre_mm_projector_norm,
        weights.patch_merger,
        weights.adapter_w_in,
        weights.adapter_w_out,
        layer.attention_norm,
        layer.qkv,
        layer.wo,
        layer.ffn_norm,
        layer.mlp.gate_up,
        layer.mlp.down,
    )
    assert len(recorded) == len(expected_tensors)
    assert set(recorded) == {id(t) for t in expected_tensors}
