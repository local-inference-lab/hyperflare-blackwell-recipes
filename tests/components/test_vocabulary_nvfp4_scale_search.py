# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for NVFP4 per-block E4M3 MSE scale search and norm-weight importance."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.vocabulary import (
    _E2M1_BOUNDS,
    _E2M1_LEVELS,
    _quantize_nvfp4_blocks,
    norm_channel_importance,
    nvfp4_draft_head,
    nvfp4_draft_projection,
)


def _dequantize_packed_nvfp4(values: torch.Tensor, scales: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    rows, half_cols = values.shape
    cols = half_cols * 2
    lo = values & 0x0F
    hi = (values >> 4) & 0x0F
    codes = torch.empty((rows, cols), dtype=torch.uint8, device=values.device)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi
    levels = torch.tensor(_E2M1_LEVELS, dtype=torch.float32, device=values.device)
    mag = levels[(codes & 0x07).long()]
    sign = torch.where((codes & 0x08) != 0, -1.0, 1.0)
    eff = scales.float() * gain.float()
    return (mag * sign).view(rows, cols // 16, 16) * eff.unsqueeze(-1)


def _rtn_dequantize_nvfp4(weight: torch.Tensor) -> torch.Tensor:
    rows, cols = weight.shape
    w = weight.float()
    global_scale = (6.0 * 448.0) / w.abs().amax().clamp_min(1e-8)
    bounds = torch.tensor(_E2M1_BOUNDS, dtype=torch.float32, device=weight.device)
    levels = torch.tensor(_E2M1_LEVELS, dtype=torch.float32, device=weight.device)
    blk = w.view(rows, cols // 16, 16)
    scale = (blk.abs().amax(-1) / 6.0 * global_scale).clamp(max=448.0).to(torch.float8_e4m3fn)
    eff = scale.float() / global_scale
    safe_eff = torch.where(eff > 0, eff, torch.ones_like(eff)).unsqueeze(-1)
    q = blk / safe_eff
    idx = torch.bucketize(q.abs(), bounds)
    return (levels[idx] * torch.where(q < 0, -1.0, 1.0) * eff.unsqueeze(-1)).view(rows, cols)


def test_norm_channel_importance_clamps_submedian_and_squares_outliers() -> None:
    norm_w = torch.tensor([-0.2, 0.5, 2.0, 2.0, 4.0, 6.0], dtype=torch.bfloat16)
    imp = norm_channel_importance(norm_w)
    assert imp.dtype == torch.float32
    assert imp.shape == norm_w.shape
    # Median of [0.2, 0.5, 2.0, 2.0, 4.0, 6.0] is 2.0 -> sub-median values clamp to 1.0,
    # 4.0 -> (4/2)^2 = 4.0, 6.0 -> (6/2)^2 = 9.0.
    torch.testing.assert_close(imp, torch.tensor([1.0, 1.0, 1.0, 1.0, 4.0, 9.0]))

    zeros = torch.zeros(16, dtype=torch.bfloat16)
    torch.testing.assert_close(norm_channel_importance(zeros), torch.ones(16))

    with pytest.raises(ValueError, match="non-empty 1D"):
        norm_channel_importance(torch.ones((2, 4)))
    with pytest.raises(ValueError, match="non-empty 1D"):
        norm_channel_importance(torch.empty(0))
    with pytest.raises(ValueError, match="finite"):
        norm_channel_importance(torch.tensor([1.0, float("nan")]))
    with pytest.raises(ValueError, match="finite"):
        norm_channel_importance(torch.tensor([1.0, float("inf")]))


def test_nvfp4_channel_importance_validation() -> None:
    w = torch.zeros((64, 128), dtype=torch.bfloat16)
    for fn in (nvfp4_draft_head, nvfp4_draft_projection):
        with pytest.raises(ValueError, match="1D tensor"):
            fn(w, channel_importance=torch.ones((1, 128)))
        with pytest.raises(ValueError, match="does not match columns"):
            fn(w, channel_importance=torch.ones(64))
        with pytest.raises(ValueError, match="strictly positive"):
            fn(w, channel_importance=torch.zeros(128))
        bad = torch.ones(128)
        bad[3] = -1.0
        with pytest.raises(ValueError, match="strictly positive"):
            fn(w, channel_importance=bad)
        nan_imp = torch.ones(128)
        nan_imp[5] = float("nan")
        with pytest.raises(ValueError, match="strictly positive"):
            fn(w, channel_importance=nan_imp)


def test_nvfp4_block_scale_search_beats_rtn_and_is_chunk_invariant(monkeypatch) -> None:
    """Per-block E4M3 MSE search strictly improves over RTN and respects channel_importance."""
    fake_blockscaled = types.ModuleType("b12x.gemm.blockscaled")
    fake_quant = types.ModuleType("b12x.quantization")

    def fake_pack_weight(values, scale_mma, *, recipe, global_scale, global_scale_kind, allocate):
        return SimpleNamespace(
            values=values,
            scales=scale_mma,
            global_scale=global_scale,
            recipe=recipe,
            global_scale_kind=global_scale_kind,
        )

    fake_blockscaled.pack_weight = fake_pack_weight
    fake_quant.swizzle_block_scale = lambda scales, *, allocate: scales.clone()
    monkeypatch.setitem(sys.modules, "b12x", types.ModuleType("b12x"))
    monkeypatch.setitem(sys.modules, "b12x.gemm", types.ModuleType("b12x.gemm"))
    monkeypatch.setitem(sys.modules, "b12x.gemm.blockscaled", fake_blockscaled)
    monkeypatch.setitem(sys.modules, "b12x.quantization", fake_quant)

    gen = torch.Generator().manual_seed(1234)
    rows, cols = 128, 256
    weight = (torch.randn((rows, cols), generator=gen) * 0.02).to(torch.bfloat16)
    # Inject sparse heavy-tailed weight outliers (mirrors output.weight).
    weight[:, 7] *= 8.0
    weight[:, 71] *= 6.0

    max_abs = weight.abs().amax()
    rtn_deq = _rtn_dequantize_nvfp4(weight)
    rtn_mse = (rtn_deq - weight.float()).pow(2).mean().item()

    opt_full = _quantize_nvfp4_blocks(
        rows, cols, device=weight.device, rows_per_chunk=rows, max_abs=max_abs,
        read_chunk=lambda s, e: weight[s:e].float(),
    )
    opt_chunked = _quantize_nvfp4_blocks(
        rows, cols, device=weight.device, rows_per_chunk=48, max_abs=max_abs,
        read_chunk=lambda s, e: weight[s:e].float(),
    )
    assert torch.equal(opt_full.values, opt_chunked.values)
    assert torch.equal(opt_full.scales.view(torch.uint8), opt_chunked.scales.view(torch.uint8))
    assert torch.equal(opt_full.global_scale, opt_chunked.global_scale)

    opt_deq = _dequantize_packed_nvfp4(opt_full.values, opt_full.scales, opt_full.global_scale).view(rows, cols)
    opt_mse = (opt_deq - weight.float()).pow(2).mean().item()
    assert opt_mse < rtn_mse * 0.85, f"Expected >=15% MSE reduction over RTN, got {opt_mse:.6e} vs {rtn_mse:.6e}"

    # Verify per-block guarantee: no block regresses vs RTN.
    rtn_blk_mse = (rtn_deq - weight.float()).pow(2).view(rows, cols // 16, 16).sum(-1)
    opt_blk_mse = (opt_deq - weight.float()).pow(2).view(rows, cols // 16, 16).sum(-1)
    assert bool((opt_blk_mse <= rtn_blk_mse + 1e-12).all())

    # Channel-weighted importance prioritizes outlier activation channels (e.g. cols 3, 19, 35).
    norm_w = torch.full((cols,), 2.0, dtype=torch.bfloat16)
    norm_w[[3, 19, 35, 67]] = 12.0
    imp = norm_channel_importance(norm_w)
    # Exercise non-contiguous 1D FP32 channel_importance slice (reshape, not view).
    imp_noncontig = torch.empty(cols * 2, dtype=torch.float32)
    imp_noncontig[0::2] = imp
    imp_noncontig[1::2] = 0.0
    imp_slice = imp_noncontig[::2]
    assert not imp_slice.is_contiguous()
    w_packed = _quantize_nvfp4_blocks(
        rows, cols, device=weight.device, rows_per_chunk=48, max_abs=max_abs,
        read_chunk=lambda s, e: weight[s:e].float(),
        channel_importance=imp_slice,
    )
    w_deq = _dequantize_packed_nvfp4(w_packed.values, w_packed.scales, w_packed.global_scale).view(rows, cols)
    weighted_mse_opt = ((opt_deq - weight.float()).pow(2) * imp.unsqueeze(0)).mean().item()
    weighted_mse_imp = ((w_deq - weight.float()).pow(2) * imp.unsqueeze(0)).mean().item()
    assert weighted_mse_imp < weighted_mse_opt * 0.85, (
        f"Expected weighted search to cut importance-weighted MSE by >=15%: {weighted_mse_imp:.6e} vs {weighted_mse_opt:.6e}"
    )


def test_mistral5_quantize_draft_head_forwards_norm_importance(monkeypatch) -> None:
    """Mistral5Weights.load forwards mtp.norm into _quantize_draft_head -> nvfp4_draft_head."""
    from hyperflare_recipes.components import vocabulary as vocab_mod
    from hyperflare_recipes.recipes.mistral5 import weights as m5_weights

    captured: dict[str, object] = {}

    def fake_nvfp4(weight, *, rows_per_chunk=1024, channel_importance=None):
        captured["weight"] = weight
        captured["channel_importance"] = channel_importance
        return "fake-nvfp4-head"

    monkeypatch.setattr(vocab_mod, "nvfp4_draft_head", fake_nvfp4)
    lm_head = torch.zeros((64, 128), dtype=torch.bfloat16)
    norm_w = torch.full((128,), 2.0, dtype=torch.bfloat16)
    norm_w[5] = 6.0

    result = m5_weights._quantize_draft_head(lm_head, "nvfp4", norm_weight=norm_w)
    assert result == "fake-nvfp4-head"
    assert captured["weight"] is lm_head
    expected_imp = norm_channel_importance(norm_w)
    torch.testing.assert_close(captured["channel_importance"], expected_imp)

    # Verify Mistral5Weights.load wires loader.load_mtp().norm into _quantize_draft_head.
    load_calls: list[tuple[torch.Tensor, str | None, torch.Tensor | None]] = []

    def fake_qdh(head, fmt, *, norm_weight=None):
        load_calls.append((head, fmt, norm_weight))
        return "quantized-draft-head"

    fake_mtp = m5_weights.MTPWeights(
        norm_e=None,
        norm_h=None,
        linear=torch.zeros(1),
        norm=norm_w,
        attention_norm=torch.zeros(1),
        attention=SimpleNamespace(),
        ffn_norm=torch.zeros(1),
        ffn=SimpleNamespace(),
        draft_head=None,
    )

    class _FakeLoader:
        def __init__(
            self,
            manifest,
            device,
            *,
            shard,
            include_mtp,
            progress,
            host_allocator=None,
            mtp_overlay=None,
            load_mtp_indexer=True,
        ):
            self.mapped_host_bytes = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_embeddings(self):
            return torch.zeros(1)

        def load_readout(self):
            return torch.zeros(1), torch.zeros(1)

        def load_lm_head(self):
            return lm_head

        def load_block(self, *args, **kwargs):
            return SimpleNamespace()

        def load_mtp(
            self,
            layer_idx=0,
            *,
            prepare_b12x=True,
            tiered_packer=None,
            moe_layer_idx=None,
            load_indexer=True,
        ):
            return fake_mtp

    monkeypatch.setattr(m5_weights, "Mistral5WeightLoader", _FakeLoader)
    monkeypatch.setattr(m5_weights, "_quantize_draft_head", fake_qdh)
    monkeypatch.setattr(m5_weights, "allocated_tensor_bytes", lambda _dev: 0)
    fake_manifest = SimpleNamespace(config=SimpleNamespace(mtp=SimpleNamespace(n_layers=1, is_moe=False), blocks=()))

    loaded = m5_weights.Mistral5Weights.load(
        fake_manifest,
        "cpu",
        include_mtp=True,
        draft_head_quantization="nvfp4",
    )
    assert len(load_calls) == 1
    assert load_calls[0][0] is lm_head
    assert load_calls[0][1] == "nvfp4"
    assert load_calls[0][2] is norm_w
    assert loaded.mtp is not None and loaded.mtp.draft_head == "quantized-draft-head"


def test_nvfp4_draft_projection_tensor_fp8_recovers_weight_scale_and_validates(monkeypatch) -> None:
    """nvfp4_draft_projection dequantizes TensorFP8Weight via output_scale / input_scale without BF16 materialization."""
    import b12x.gemm.blockscaled as bs
    import b12x.quantization as bq
    from hyperflare_recipes.components.tensor_fp8 import TensorFP8Weight
    from hyperflare_recipes.components.vocabulary import nvfp4_draft_projection

    monkeypatch.setattr(bq, "swizzle_block_scale", lambda scales, allocate=None: scales.clone())
    monkeypatch.setattr(
        bs,
        "pack_weight",
        lambda values, scales, *, recipe, global_scale, global_scale_kind, allocate=None: SimpleNamespace(
            values=values,
            scales=scales,
            global_scale=global_scale,
            recipe=recipe,
            out_features=values.shape[0],
            in_features=values.shape[1] * 2,
        ),
    )

    rows, cols = 64, 128
    gen = torch.Generator().manual_seed(17)
    vals_fp8 = (torch.randn((rows, cols), generator=gen) * 1.5).clamp(-6.0, 6.0).to(torch.float8_e4m3fn)
    weight_scale = 0.00488
    input_scale = 0.145
    output_scale = torch.tensor([weight_scale * input_scale], dtype=torch.float32)
    packed = SimpleNamespace(
        values=vals_fp8,
        output_scale=output_scale,
        in_features=cols,
        padded_in_features=cols,
        out_features=rows,
    )
    weight = TensorFP8Weight(packed=packed, input_scale=torch.tensor(input_scale, dtype=torch.float32))

    # Quantize with channel importance and verify scale recovery against true W = vals_fp8 * weight_scale.
    norm_w = torch.full((cols,), 2.0, dtype=torch.bfloat16)
    norm_w[[3, 19, 35, 67]] = 12.0
    imp = norm_channel_importance(norm_w)

    q_uniform = nvfp4_draft_projection(weight, rows_per_chunk=32)
    q_weighted = nvfp4_draft_projection(weight, rows_per_chunk=32, channel_importance=imp)
    ref = vals_fp8.float() * weight_scale

    deq_uniform = _dequantize_packed_nvfp4(q_uniform.values, q_uniform.scales, q_uniform.global_scale).view(rows, cols)
    deq_weighted = _dequantize_packed_nvfp4(q_weighted.values, q_weighted.scales, q_weighted.global_scale).view(rows, cols)

    # Confirm weight_scale (not combined output_scale) was recovered: cosine and relative norm match closely.
    cos = torch.nn.functional.cosine_similarity(deq_uniform.flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.99
    assert abs(deq_uniform.norm().item() / ref.norm().item() - 1.0) < 0.05
    # Importance-weighted MSE does not worsen weighted error vs uniform search.
    wmse_u = ((deq_uniform - ref).pow(2) * imp.unsqueeze(0)).mean().item()
    wmse_w = ((deq_weighted - ref).pow(2) * imp.unsqueeze(0)).mean().item()
    assert wmse_w <= wmse_u

    # Negative validation checks: unsupported weight type, non-64 rows, and non-positive scales.
    with pytest.raises(ValueError, match="BF16, MXFP8LinearWeight, BlockFP8Weight, or TensorFP8Weight"):
        nvfp4_draft_projection(SimpleNamespace(out_features=rows, in_features=cols))
    bad_rows = TensorFP8Weight(
        packed=SimpleNamespace(
            values=torch.zeros((32, cols), dtype=torch.float8_e4m3fn),
            output_scale=output_scale,
            in_features=cols,
            padded_in_features=cols,
            out_features=32,
        ),
        input_scale=torch.tensor(input_scale, dtype=torch.float32),
    )
    with pytest.raises(ValueError, match="64-aligned rows"):
        nvfp4_draft_projection(bad_rows)

    bad_scale = TensorFP8Weight(
        packed=packed,
        input_scale=torch.tensor(0.0, dtype=torch.float32),
    )
    with pytest.raises(ValueError, match="finite positive tensor-FP8 scales"):
        nvfp4_draft_projection(bad_scale)
