# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the opt-in Hy4.1-flash dense MXFP4/MXFP8/NVFP4 packing paths."""

from types import SimpleNamespace

import pytest
import torch

from b12x._lib.intrinsics.reference import as_grouped_scale_view
from b12x.gemm.blockscaled._a16 import NVFP4LinearWeight
from b12x.quantization import swizzle_block_scale

from hyperflare_recipes.reference.ergo import dequantize_mxfp4, dequantize_mxfp8
from hyperflare_recipes.recipes.hy41 import config, decoder_layer, exl3, weights


def _synthetic_layer(seed: int = 5, k_dim: int = 128, n_dim: int = 128):
    gen = torch.Generator().manual_seed(seed)
    trellis = torch.randint(-32768, 32767, (k_dim // 16, n_dim // 16, 96), generator=gen, dtype=torch.int16)
    suh = (torch.randn(k_dim, generator=gen) * 0.5).to(torch.float16)
    svh = (torch.randn(n_dim, generator=gen) * 0.5).to(torch.float16)
    return trellis, suh, svh


def _dequantize_nvfp4(values, scales, gain):
    rows, half_cols = values.shape
    cols = half_cols * 2
    codes = torch.empty((rows, cols), dtype=torch.uint8, device=values.device)
    codes[:, 0::2] = values & 0x0F
    codes[:, 1::2] = (values >> 4) & 0x0F
    levels = torch.tensor(exl3._FP4_E2M1_LEVELS, dtype=torch.float32, device=values.device)
    mag = levels[(codes & 0x07).long()]
    sign = torch.where((codes & 0x08) != 0, -1.0, 1.0)
    eff = scales.float() * gain.float()
    return ((mag * sign).view(rows, cols // 16, 16) * eff.unsqueeze(-1)).reshape(rows, cols)


def test_quantize_mul1_to_mxfp4_blocks_shapes_dtypes_and_roundtrip():
    trellis, suh, svh = _synthetic_layer()
    cache = exl3.Exl3DequantCache()
    dense = exl3.dequantize_mul1_linear(trellis, suh, svh, cache=cache)
    packed, scales = exl3.quantize_mul1_to_mxfp4_blocks(trellis, suh, svh, cache=cache)
    assert packed.shape == (128, 64) and packed.dtype == torch.uint8
    assert scales.shape == (128, 4) and scales.dtype == torch.uint8
    assert bool(((scales > 0) & (scales < 255)).all())
    # MXFP4 decode approximates the dense weight at E2M1 precision.
    approx = dequantize_mxfp4(packed, scales)
    assert approx.shape == dense.shape and bool(torch.isfinite(approx).all())
    rel = (approx - dense).abs().max().item() / dense.abs().max().item()
    assert rel < 0.25


def test_quantize_mul1_to_nvfp4_blocks_shapes_dtypes_and_roundtrip():
    trellis, suh, svh = _synthetic_layer()
    cache = exl3.Exl3DequantCache()
    dense = exl3.dequantize_mul1_linear(trellis, suh, svh, cache=cache)
    values, scales, gain = exl3.quantize_mul1_to_nvfp4_blocks(trellis, suh, svh, cache=cache)
    assert values.shape == (128, 64) and values.dtype == torch.uint8
    assert scales.shape == (128, 8) and scales.dtype == torch.float8_e4m3fn
    assert gain.shape == (1,) and gain.dtype == torch.float32 and float(gain) > 0
    approx = _dequantize_nvfp4(values, scales, gain)
    assert approx.shape == dense.shape and bool(torch.isfinite(approx).all())
    rel = (approx - dense).norm().item() / dense.norm().item()
    assert 0.05 < rel < 0.12


def test_dense_format_byte_counts_and_default_is_mxfp8():
    trellis, suh, svh = _synthetic_layer()
    cache = exl3.Exl3DequantCache()
    fp8_values, fp8_scales = exl3.quantize_mul1_to_mxfp8_blocks(trellis, suh, svh, cache=cache)
    fp4_values, fp4_scales = exl3.quantize_mul1_to_mxfp4_blocks(trellis, suh, svh, cache=cache)
    nv_values, nv_scales, nv_gain = exl3.quantize_mul1_to_nvfp4_blocks(trellis, suh, svh, cache=cache)
    assert fp8_values.shape == (128, 128) and fp8_values.dtype == torch.float8_e4m3fn
    assert fp8_scales.shape == (128, 4) and fp8_scales.dtype == torch.uint8
    # MXFP8 decode round-trip and unchanged default byte count.
    approx_fp8 = dequantize_mxfp8(fp8_values, fp8_scales)
    assert approx_fp8.shape == (128, 128)

    params = 128 * 128
    fp8_bytes = fp8_values.numel() * fp8_values.element_size() + fp8_scales.numel()
    fp4_bytes = fp4_values.numel() * fp4_values.element_size() + fp4_scales.numel()
    nv_block_bytes = nv_values.numel() * nv_values.element_size() + nv_scales.numel() * nv_scales.element_size()
    assert fp8_bytes / params == pytest.approx(1.03125)
    assert fp4_bytes / params == pytest.approx(0.53125)
    assert nv_block_bytes / params == pytest.approx(0.5625)
    assert nv_gain.numel() * nv_gain.element_size() == 4
    assert fp4_bytes / fp8_bytes == pytest.approx(0.515, abs=1e-3)
    assert config.DENSE_FORMAT == "mxfp8"
    assert config.DENSE_FORMATS == ("mxfp8", "nvfp4", "mxfp4")


def test_nvfp4_block_scale_layout_matches_b12x_expectation():
    rows, cols = 128, 128
    scale = torch.arange(rows * (cols // 16), dtype=torch.float32).reshape(rows, cols // 16)
    scale = (scale % 64 + 1).to(torch.float8_e4m3fn)
    swizzled = swizzle_block_scale(scale)
    assert swizzled.shape == (rows, cols // 16) and swizzled.dtype == torch.float8_e4m3fn
    assert swizzled.is_contiguous()
    # b12x validates F8_128x4 physical storage and builds the grouped MMA view.
    mma = as_grouped_scale_view(swizzled.view(torch.uint8).view(1, -1), rows, cols)
    assert mma.shape == (32, 4, rows // 128, 4, cols // 64, 1)
    recovered = decoder_layer._unswizzle_scale_rows(mma, rows, cols // 16)
    assert torch.equal(recovered.view(torch.uint8), scale.view(torch.uint8))


def _fake_loader(monkeypatch):
    captured = []

    def fake_pack_weight(values, scales, *, recipe=None, allocate=None, global_scale=None,
                         global_scale_kind="multiplier"):
        captured.append(
            {
                "values": values.clone(),
                "scales": scales.clone(),
                "recipe": recipe,
                "global_scale": None if global_scale is None else global_scale.clone(),
                "global_scale_kind": global_scale_kind,
                "allocate": allocate,
            }
        )
        in_features = values.shape[1] * (2 if recipe in ("mxfp4", "nvfp4") else 1)
        return SimpleNamespace(
            values=values,
            scales=scales,
            global_scale=global_scale,
            in_features=in_features,
            out_features=values.shape[0],
            recipe=recipe,
        )

    monkeypatch.setattr("b12x.gemm.blockscaled.pack_weight", fake_pack_weight)

    loader = object.__new__(weights.Hy41WeightLoader)
    loader.config = SimpleNamespace(text={"vocab_size": 128, "hidden_size": 128})
    loader.dense_format = config.DENSE_FORMAT
    loader.device = torch.device("cpu")
    loader._exl3_cache = exl3.Exl3DequantCache()
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._require_open = lambda: None
    loader._copy = lambda dst, src, numeric=True: dst.copy_(src)
    loader._mul1_sentinel = lambda prefix: None
    trellis, suh, svh = _synthetic_layer()
    loader._sources = {
        "lm_head.trellis": trellis,
        "lm_head.suh": suh,
        "lm_head.svh": svh,
    }
    return loader, captured


def test_load_mxfp4_linear_packs_e2m1_values_and_swizzled_scales(monkeypatch):
    loader, captured = _fake_loader(monkeypatch)
    packed = loader.load_mxfp4_linear("lm_head", chunk_n=2048)
    assert packed.recipe == "mxfp4"
    assert len(captured) == 1
    entry = captured[0]
    assert entry["values"].shape == (128, 64) and entry["values"].dtype == torch.uint8
    assert entry["scales"].shape == (128, 4) and entry["scales"].dtype == torch.uint8
    assert bool((entry["scales"].view(torch.uint8) < 255).all())
    assert entry["global_scale"] is None


def test_default_dense_path_is_byte_identical_mxfp8(monkeypatch):
    loader, captured = _fake_loader(monkeypatch)
    loader.load_dense_linear("lm_head")
    assert len(captured) == 1
    entry = captured[0]
    trellis = loader._sources["lm_head.trellis"]
    suh = loader._sources["lm_head.suh"]
    svh = loader._sources["lm_head.svh"]
    expected_values, expected_scales = exl3.quantize_mul1_to_mxfp8_blocks(
        trellis, suh, svh, cache=exl3.Exl3DequantCache())
    assert entry["recipe"] == "mxfp8"
    assert entry["global_scale"] is None
    assert torch.equal(entry["values"].view(torch.uint8), expected_values.view(torch.uint8))
    assert torch.equal(entry["scales"], expected_scales)


def test_load_nvfp4_linear_packs_e2m1_values_and_swizzled_e4m3_scales(monkeypatch):
    loader, captured = _fake_loader(monkeypatch)
    packed = loader.load_nvfp4_linear("lm_head", chunk_n=2048)
    assert packed.recipe == "nvfp4"
    assert len(captured) == 1
    entry = captured[0]
    assert entry["values"].shape == (128, 64) and entry["values"].dtype == torch.uint8
    assert entry["scales"].shape == (128, 8) and entry["scales"].dtype == torch.float8_e4m3fn
    assert entry["global_scale"].shape == (1,) and entry["global_scale"].dtype == torch.float32
    assert entry["global_scale_kind"] == "multiplier"
    assert entry["recipe"] == "nvfp4"


def test_dense_linear_dispatch_respects_dense_format(monkeypatch, tmp_path):
    loader, captured = _fake_loader(monkeypatch)
    assert loader.dense_format == "mxfp8"
    calls = []
    monkeypatch.setattr(loader, "load_mxfp8_linear", lambda prefix, **kw: calls.append(("mxfp8", prefix)))
    monkeypatch.setattr(loader, "load_mxfp4_linear", lambda prefix, **kw: calls.append(("mxfp4", prefix)))
    monkeypatch.setattr(loader, "load_nvfp4_linear", lambda prefix, **kw: calls.append(("nvfp4", prefix)))
    loader.load_dense_linear("lm_head")
    assert calls == [("mxfp8", "lm_head")]

    calls.clear()
    loader.dense_format = "mxfp4"
    loader.load_dense_linear("lm_head", chunk_n=512)
    assert calls == [("mxfp4", "lm_head")]

    calls.clear()
    loader.dense_format = "nvfp4"
    loader.load_dense_linear("lm_head")
    assert calls == [("nvfp4", "lm_head")]
    assert captured == []

    # Explicit constructor override selects the format without touching the default.
    from pathlib import Path

    fixture = Path(__file__).resolve().parent / "fixtures" / "hy41_exl3_config.json"
    (tmp_path / "config.json").write_text(fixture.read_text())
    default_loader = weights.Hy41WeightLoader(
        SimpleNamespace(metadata_path=tmp_path, tensors={}), "cpu")
    assert default_loader.dense_format == "mxfp8"
    default_loader.close()
    for fmt in ("nvfp4", "mxfp4"):
        opt_in = weights.Hy41WeightLoader(
            SimpleNamespace(metadata_path=tmp_path, tensors={}), "cpu", dense_format=fmt)
        assert opt_in.dense_format == fmt
        opt_in.close()
    with pytest.raises(ValueError, match="unsupported Hy4.1 dense format"):
        weights.Hy41WeightLoader(
            SimpleNamespace(metadata_path=tmp_path, tensors={}), "cpu", dense_format="fp8")


def _nvfp4_weight(rows, cols, *, gain, seed=0):
    gen = torch.Generator().manual_seed(seed)
    values = torch.randint(0, 256, (rows, cols // 2), generator=gen, dtype=torch.uint8)
    scale = torch.randint(1, 60, (rows, cols // 16), generator=gen).to(torch.float32)
    scale = scale.to(torch.float8_e4m3fn)
    swizzled = swizzle_block_scale(scale)
    mma = as_grouped_scale_view(swizzled.view(torch.uint8).view(1, -1), rows, cols)
    return NVFP4LinearWeight(
        values=values,
        scale_mma=mma,
        global_scale=torch.tensor([gain], dtype=torch.float32),
        global_scale_kind="multiplier",
        in_features=cols,
        out_features=rows,
    )


def test_gate_up_fusion_reassembles_nvfp4_rows_and_scales(monkeypatch):
    rows, cols = 128, 256
    gate = _nvfp4_weight(rows, cols, gain=0.5, seed=1)
    up = _nvfp4_weight(rows, cols, gain=0.5, seed=2)
    captured = {}

    def fake_pack_weight(values, scales, *, recipe=None, global_scale=None,
                         global_scale_kind="multiplier", allocate=None):
        captured.update(values=values, scales=scales, recipe=recipe,
                        global_scale=global_scale, global_scale_kind=global_scale_kind)
        mma = as_grouped_scale_view(scales.view(torch.uint8).view(1, -1), values.shape[0], cols)
        return SimpleNamespace(
            values=values, scale_mma=mma, global_scale=global_scale,
            global_scale_kind=global_scale_kind, in_features=cols,
            out_features=values.shape[0])

    monkeypatch.setattr("b12x.gemm.blockscaled.pack_weight", fake_pack_weight)
    merged = decoder_layer._gate_up_weight(gate, up, rows)
    assert merged.out_features == 2 * rows and merged.in_features == cols
    assert captured["recipe"] == "nvfp4"
    assert torch.equal(captured["values"], torch.cat((gate.values, up.values), dim=0))
    assert torch.equal(captured["global_scale"], gate.global_scale)
    assert captured["global_scale_kind"] == "multiplier"
    # The two row blocks of the fused scales recover the original weights' scales.
    fused_mma = as_grouped_scale_view(captured["scales"].view(torch.uint8).view(1, -1), 2 * rows, cols)
    combined = decoder_layer._unswizzle_scale_rows(fused_mma, 2 * rows, cols // 16)
    assert torch.equal(combined[:rows].view(torch.uint8),
                       decoder_layer._unswizzle_scale_rows(gate.scale_mma, rows, cols // 16).view(torch.uint8))
    assert torch.equal(combined[rows:].view(torch.uint8),
                       decoder_layer._unswizzle_scale_rows(up.scale_mma, rows, cols // 16).view(torch.uint8))


def test_load_dense_gate_up_fuses_pair_into_one_packed_weight(monkeypatch):
    """The loader packs gate+up ONCE as a single fused weight (no separate gate/up).

    Regression: the loader returned two separate packed weights, and every
    prepared decoder layer re-packed them per target graph (~478 MiB/graph).
    """
    loader, captured = _fake_loader(monkeypatch)
    # Extend the fake sources with an up_proj pair for "lm_head" (same shape).
    trellis, suh, svh = loader._sources["lm_head.trellis"], loader._sources["lm_head.suh"], loader._sources["lm_head.svh"]
    loader.config = SimpleNamespace(
        text={"vocab_size": 128, "hidden_size": 128})
    # expected_exl3_linear_shape needs a layer-qualified prefix; use a small fake table.
    monkeypatch.setattr(
        "hyperflare_recipes.recipes.hy41.exl3.expected_exl3_linear_shape",
        lambda cfg, prefix: (128, 128))
    for name in ("gate", "up"):
        loader._sources[f"{name}.trellis"] = trellis
        loader._sources[f"{name}.suh"] = suh
        loader._sources[f"{name}.svh"] = svh
    fused = loader.load_dense_gate_up("gate", "up", chunk_n=2048)
    assert len(captured) == 1, "gate/up must pack into ONE fused weight"
    entry = captured[0]
    assert entry["recipe"] == "mxfp8"
    assert entry["values"].shape == (256, 128)
    assert fused.out_features == 256
    # Rows are gate first then up, matching PreparedMLP's gate/up layout.
    expected_values, expected_scales = exl3.quantize_mul1_to_mxfp8_blocks(
        trellis, suh, svh, cache=exl3.Exl3DequantCache())
    assert torch.equal(entry["values"][:128].view(torch.uint8), expected_values.view(torch.uint8))
    assert torch.equal(entry["values"][128:].view(torch.uint8), expected_values.view(torch.uint8))
    assert torch.equal(entry["scales"][:128], expected_scales)
    assert torch.equal(entry["scales"][128:], expected_scales)
