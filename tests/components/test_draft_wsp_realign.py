# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU calibration, TP streaming NVFP4 head packing, and held-out W4A16 logits."""

import hashlib
import math
from dataclasses import replace
from pathlib import Path
from statistics import mean, median

import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from hyperflare_recipes.components.draft_wsp_realign import (
    channel_absmax,
    compute_smoothquant_scales,
    fit_wsp_alignment,
    fold_norm_scale,
    load_draft_head_calibration,
    realign_nvfp4_draft_head,
    transform_weight_chunk,
)
from hyperflare_recipes.components.vocabulary import (
    _nvfp4_draft_head_tensors,
    _quantize_nvfp4_tensors,
)


def _relative_l2(actual, expected):
    return ((actual - expected).norm() / expected.norm()).item()


@pytest.mark.parametrize("ridge", [0.0, 0.125])
def test_rank_deficient_ridge_matches_augmented_least_squares(ridge):
    x = torch.tensor([[1, 2, 0, 1], [2, 4, 0, 2], [3, 1, 0, 3]], dtype=torch.float64)
    y = torch.tensor([[2, 3, 1, 0], [0, 1, 4, 3], [1, 1, 3, 2]], dtype=x.dtype)
    identity = torch.eye(4, dtype=x.dtype)
    augmented = torch.cat((x, math.sqrt(len(x) * ridge) * identity))
    residual = torch.cat((y - x, torch.zeros_like(identity)))
    expected = (
        identity + torch.linalg.lstsq(augmented, residual, driver="gelsd").solution
    )
    result = fit_wsp_alignment(x, y, ridge=ridge)
    torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(result[2], identity[2])
    torch.testing.assert_close(fit_wsp_alignment(x * 0, y, ridge=ridge), identity)


def test_ill_conditioned_and_unobserved_channels():
    x = torch.diag(torch.tensor([1.0, 1e-10, 0.0], dtype=torch.float64))
    result = fit_wsp_alignment(x, 2 * x, ridge=1e-20)
    expected = torch.diag(torch.tensor([2.0, 1.25, 1.0], dtype=x.dtype))
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("taps", [3, 5])
def test_concatenated_fc_matches_accumulated_taps(taps):
    rng = torch.Generator().manual_seed(11)
    weight = torch.randn(19, taps * 16, generator=rng)
    hidden = torch.randn(37, taps * 16, generator=rng)
    maps = [torch.randn(16, 16, generator=rng) for _ in range(taps)]
    joint = torch.block_diag(*maps)
    expected = F.linear(hidden @ joint, weight)
    fused = F.linear(hidden, transform_weight_chunk(weight, alignment_t=joint.double().T))
    split = sum(
        F.linear(x, transform_weight_chunk(w, alignment_t=a.double().T))
        for x, w, a in zip(
            hidden.chunk(taps, 1), weight.chunk(taps, 1), maps, strict=True
        )
    )
    assert _relative_l2(fused, expected) < 1e-5
    assert _relative_l2(split, expected) < 1e-5


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_eh_projection_changes_only_hidden_branch(alpha):
    rng = torch.Generator().manual_seed(23)
    embedded, hidden = torch.randn(2, 31, 16, generator=rng)
    weight = torch.randn(24, 32, generator=rng)
    gain = torch.randn(16, generator=rng)
    alignment = torch.randn(16, 16, generator=rng)
    normalized = F.rms_norm(hidden, (16,))
    x = normalized * gain
    branch = weight[:, 16:]
    maximum = channel_absmax(branch, alignment=alignment)
    scale = compute_smoothquant_scales(x, maximum, alpha=alpha)
    folded_gain = fold_norm_scale(gain, scale)
    folded = transform_weight_chunk(branch, alignment_t=alignment.double().T, channel_scale=scale)
    aligned = (branch.double() @ alignment.double().T).float()
    expected_scale = x.abs().amax(0) ** alpha / aligned.abs().amax(0) ** (1 - alpha)
    torch.testing.assert_close(folded_gain, gain / expected_scale)
    torch.testing.assert_close(folded, aligned * expected_scale)
    expected = F.linear(torch.cat((embedded, x @ alignment), 1), weight)
    actual = F.linear(
        torch.cat((embedded, normalized * folded_gain), 1),
        torch.cat((weight[:, :16], folded), 1),
    )
    assert _relative_l2(actual, expected) < 1e-5


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_zero_centered_rmsnorm_fold_preserves_projection(dtype):
    rng = torch.Generator().manual_seed(31)
    hidden = torch.randn(32, 16, generator=rng).to(dtype)
    normalized = F.rms_norm(hidden.float(), (16,), eps=1e-6).to(dtype)
    norm_weight = (0.25 * torch.randn(16, generator=rng)).to(dtype)
    weight = torch.randn(24, 16, generator=rng).to(dtype)
    activations = normalized * (1.0 + norm_weight.float()).to(dtype)
    scale = compute_smoothquant_scales(
        activations, channel_absmax(weight, rows_per_chunk=7), alpha=0.5
    )
    folded_gain = fold_norm_scale(norm_weight, scale, zero_centered=True)
    folded_weight = transform_weight_chunk(weight, channel_scale=scale)
    assert folded_gain.dtype == dtype and folded_weight.dtype == torch.float32
    expected = F.linear(
        (normalized.double() * (1.0 + norm_weight.double())), weight.double()
    )
    actual = F.linear(
        (normalized.double() * (1.0 + folded_gain.double())), folded_weight.double()
    )
    assert _relative_l2(actual, expected) < 1e-5


@pytest.mark.parametrize("low_dtype", [torch.bfloat16, torch.float16])
def test_zero_centered_rmsnorm_rejects_low_precision_and_preserves_outlier_scales(
    low_dtype,
):
    scales = torch.tensor([1.0, 100.0, 500.0, 1000.0], dtype=torch.float64)
    low_norm = torch.zeros(4, dtype=low_dtype)
    with pytest.raises(ValueError, match="FP32 or FP64"):
        fold_norm_scale(low_norm, scales, zero_centered=True)
    for high_dtype in (torch.float32, torch.float64):
        norm = torch.zeros(4, dtype=high_dtype)
        folded = fold_norm_scale(norm, scales, zero_centered=True)
        assert folded.dtype == high_dtype
        served_gain = 1.0 + folded.double()
        expected_gain = (1.0 + norm.double()) / scales
        torch.testing.assert_close(served_gain, expected_gain, rtol=1e-4, atol=0.0)


@pytest.mark.parametrize("world_size", [2, 4])
def test_tp_sharded_weight_max_matches_unsharded_smoothquant(world_size):
    rng = torch.Generator().manual_seed(41)
    rows, hidden = 256, 128
    full_weight = torch.randn(rows, hidden, generator=rng, dtype=torch.bfloat16)
    norm_weight = (0.5 + torch.rand(hidden, generator=rng)).bfloat16()
    activations = torch.randn(64, hidden, generator=rng, dtype=torch.bfloat16)
    alignment = torch.eye(hidden, dtype=torch.float64) + 0.05 * torch.randn(
        hidden, hidden, generator=rng, dtype=torch.float64
    )

    dense_aligned = full_weight.double() @ alignment.T
    full_max = channel_absmax(full_weight, alignment=alignment, rows_per_chunk=37)
    torch.testing.assert_close(
        full_max, dense_aligned.abs().amax(0), rtol=1e-12, atol=1e-12
    )

    shards = full_weight.chunk(world_size, dim=0)
    shard_maxes = [
        channel_absmax(shard.contiguous(), alignment=alignment, rows_per_chunk=19)
        for shard in shards
    ]
    reduced_max = shard_maxes[0]
    for other in shard_maxes[1:]:
        reduced_max = torch.maximum(reduced_max, other)
    torch.testing.assert_close(reduced_max, full_max, rtol=1e-12, atol=1e-12)

    full_scale = compute_smoothquant_scales(activations, full_max, alpha=0.5)
    shard_scale = compute_smoothquant_scales(activations, reduced_max, alpha=0.5)
    assert torch.equal(
        fold_norm_scale(norm_weight, shard_scale), fold_norm_scale(norm_weight, full_scale)
    )
    shard_folded = [
        transform_weight_chunk(shard, alignment_t=alignment.T, channel_scale=shard_scale)
        for shard in shards
    ]
    torch.testing.assert_close(
        torch.cat(shard_folded), (dense_aligned * full_scale).float(), rtol=0, atol=0
    )


class _Operations(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls.append(
            (
                func,
                tuple((v.shape, v.dtype) for v in args if isinstance(v, torch.Tensor)),
            )
        )
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_folded_head_uses_existing_norm_and_linear_operations(dtype):
    rng = torch.Generator().manual_seed(19)
    x = torch.randn(32, 16, generator=rng).to(dtype)
    norm = torch.nn.RMSNorm(16, eps=1e-6, dtype=dtype)
    with torch.random.fork_rng(devices=[]):
        head = torch.nn.Linear(16, 1025, bias=False, dtype=dtype)
    draft = torch.nn.Sequential(norm, head)
    target = torch.randn(1025, 16, generator=rng).to(dtype).requires_grad_()
    original = target.detach().clone()
    source = norm(x)
    reference = source.roll(1, 1).detach()
    alignment = fit_wsp_alignment(source, reference, ridge=0)
    aligned = transform_weight_chunk(target, alignment_t=alignment.T).to(dtype)
    scale = compute_smoothquant_scales(
        source, channel_absmax(target, alignment=alignment), alpha=0.5
    )
    gain = fold_norm_scale(norm.weight, scale)
    weight = transform_weight_chunk(target, alignment_t=alignment.T, channel_scale=scale).to(dtype)
    assert not any(t.requires_grad for t in (alignment, aligned, gain, weight))
    assert weight.dtype == gain.dtype == dtype and weight.is_contiguous()
    assert (
        weight.data_ptr() != target.data_ptr()
        and gain.data_ptr() != norm.weight.data_ptr()
    )
    assert torch.equal(target, original) and torch.equal(
        norm.weight, torch.ones_like(gain)
    )
    assert torch.equal(aligned, original.roll(-1, 1))
    with torch.no_grad(), _Operations() as before:
        draft(x)
    draft.load_state_dict({"0.weight": gain, "1.weight": weight}, strict=True)
    with torch.no_grad(), _Operations() as after:
        actual = draft(x)
    assert before.calls and before.calls == after.calls
    expected = F.linear(reference.float(), original.float())
    error = _relative_l2(actual.float(), expected)
    print(f"{dtype} folded head relative L2: {error:.8g}")
    assert error < (1e-5 if dtype == torch.float32 else 1e-2)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_inactive_channels_keep_original_gain_and_weights(alpha):
    x = torch.tensor([[0, 2, 1e-30, 1, 4.0]])
    weight = torch.tensor([[3, 0, 1, 1e-30, 0.5]])
    gain = torch.ones(5)
    scale = compute_smoothquant_scales(x, channel_absmax(weight), alpha=alpha)
    adjusted = fold_norm_scale(gain, scale)
    folded = transform_weight_chunk(weight, channel_scale=scale)
    assert torch.equal(adjusted[:4], gain[:4])
    assert torch.equal(folded[:, :4], weight[:, :4])
    torch.testing.assert_close(adjusted * folded, gain * weight)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_nonfinite_inputs_are_rejected_without_mutation(bad):
    matrix = torch.eye(3)
    corrupt = matrix.clone()
    corrupt[1, 0] = bad
    for left, right in ((matrix, corrupt), (corrupt, matrix)):
        with pytest.raises(ValueError, match="finite"):
            fit_wsp_alignment(left, right, ridge=0.1)
        with pytest.raises(ValueError, match="finite"):
            channel_absmax(left, alignment=right)
        with pytest.raises(ValueError, match="finite"):
            compute_smoothquant_scales(right, channel_absmax(left), alpha=0.5)
    with pytest.raises(ValueError, match="finite"):
        fold_norm_scale(corrupt[1], torch.ones(3))
    assert torch.equal(matrix, torch.eye(3))


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -0.1, 1.1, True, False])
def test_invalid_alpha(bad):
    x = torch.eye(3)
    with pytest.raises(ValueError, match="alpha"):
        compute_smoothquant_scales(x, channel_absmax(x), alpha=bad)


@pytest.mark.parametrize(
    "bad", [math.nan, math.inf, -math.inf, -0.1, True, False, 1e308]
)
def test_invalid_ridge(bad):
    x = torch.eye(3)
    with pytest.raises(ValueError, match="ridge"):
        fit_wsp_alignment(x, x, ridge=bad)


def test_rejects_mismatched_or_packed_inputs_and_overflow():
    x = torch.eye(3)
    for invalid in (x[:0], x[0], x[:2], x[:, :2], x.byte()):
        with pytest.raises(ValueError):
            fit_wsp_alignment(x, invalid, ridge=0.1)
        with pytest.raises(ValueError):
            channel_absmax(x, alignment=invalid)
    large = torch.full((64, 128), torch.finfo(torch.bfloat16).max, dtype=torch.bfloat16)
    for bad_chunk in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="rows_per_chunk"):
            channel_absmax(x, rows_per_chunk=bad_chunk)
        with pytest.raises(ValueError, match="chunk size"):
            _nvfp4_draft_head_tensors(large, rows_per_chunk=bad_chunk)
    with pytest.raises(ValueError, match="zero_centered"):
        fold_norm_scale(x[0], torch.ones(3), zero_centered=1)
    with pytest.raises(ValueError, match="positive"):
        fold_norm_scale(x[0], torch.tensor([1.0, 0.0, 1.0]))
    with pytest.raises(ValueError, match="nonnegative"):
        compute_smoothquant_scales(x, torch.tensor([1.0, -0.1, 1.0]), alpha=0.5)
    with pytest.raises(ValueError, match="channels"):
        compute_smoothquant_scales(x[:, :2], channel_absmax(x), alpha=0.5)
    with pytest.raises(ValueError, match="channels"):
        fold_norm_scale(x[0, :1], torch.ones(3))
    with pytest.raises(ValueError, match="finite"):
        _nvfp4_draft_head_tensors(large, alignment=2 * torch.eye(128))
    with pytest.raises(ValueError, match="finite"):
        _nvfp4_draft_head_tensors(large, channel_scale=torch.full((128,), 2.0))


def _nvfp4_rtn(weight):
    """CPU round trip for vocabulary._quantize_nvfp4_blocks, without packing.

    One FP32 inverse gain per matrix, one rounded E4M3 scale per row block,
    E2M1 nearest magnitudes with exact midpoints assigned to the lower code.
    """
    blocks = weight.float().reshape(len(weight), -1, 16)
    maximum = blocks.abs().amax(-1, keepdim=True)
    inverse = (6 * 448) / maximum.amax().clamp_min(1e-8)
    scales = (maximum / 6 * inverse).clamp_max(448).to(torch.float8_e4m3fn).float()
    step = scales / inverse
    magnitude = blocks.abs() / torch.where(step > 0, step, 1)
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    codes = torch.bucketize(magnitude, (levels[1:] + levels[:-1]) / 2)
    return (blocks.sign() * levels[codes] * scales * (1 / inverse)).view_as(weight)


def _dequantize_nvfp4_tensors(values, scales, gain):
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
    low = values & 0x0F
    high = (values >> 4) & 0x0F
    codes = torch.stack((low, high), dim=-1).reshape(values.size(0), -1)
    magnitudes = levels[(codes & 0x07).to(torch.int64)]
    signs = torch.where((codes & 0x08) != 0, -1.0, 1.0)
    signed = (signs * magnitudes).reshape(values.size(0), -1, 16)
    return (signed * scales.float().unsqueeze(-1) * gain.item()).reshape(
        values.size(0), -1
    )


def _assert_matches_dense_nvfp4_and_beats_rtn(packed, dense_target):
    """Streaming/realigned NVFP4 packing must match dense MSE-searched packing bit-for-bit and beat RTN."""
    target_f = dense_target.float()
    expected = _quantize_nvfp4_tensors(
        target_f.size(0),
        target_f.size(1),
        device=target_f.device,
        rows_per_chunk=target_f.size(0),
        max_abs=target_f.abs().amax(),
        read_chunk=lambda start, end: target_f[start:end],
    )
    actual_deq = _dequantize_nvfp4_tensors(*packed)
    expected_deq = _dequantize_nvfp4_tensors(*expected)
    torch.testing.assert_close(actual_deq, expected_deq, rtol=0, atol=0)
    actual_mse = (actual_deq - target_f).pow(2).reshape(target_f.size(0), -1, 16).mean(-1)
    rtn_mse = (_nvfp4_rtn(target_f) - target_f).pow(2).reshape(target_f.size(0), -1, 16).mean(-1)
    assert bool((actual_mse <= rtn_mse + 1e-6).all())


def test_nvfp4_global_gain_block_rounding_and_saturation():
    weight = torch.zeros(2, 32)
    weight[0, 0] = 2688
    # 6.375 / 6 is halfway between 1 and 1.125 in E4M3. It rounds to 1.
    weight[1, :6] = torch.tensor([6.375, -5.0, 0.25, 0.75, 0.76, -1.8])
    weight[1, 16] = 1e-5
    expected = torch.zeros_like(weight)
    expected[0, 0] = 2688
    expected[1, :6] = torch.tensor([6, -4, 0, 0.5, 1, -2])
    for divisor in (1, 128):
        assert torch.equal(_nvfp4_rtn(weight / divisor), expected / divisor)
    assert torch.equal(_nvfp4_rtn(weight * 0), weight * 0)


def test_vocabulary_streaming_nvfp4_draft_head_matches_dense_and_tp_shards():
    rng = torch.Generator().manual_seed(53)
    weight = torch.randn(128, 128, generator=rng, dtype=torch.bfloat16)
    original = weight.clone()
    activations = torch.randn(64, 128, generator=rng, dtype=torch.bfloat16)
    norm_weight = (0.5 + torch.rand(128, generator=rng)).bfloat16()
    alignment = torch.eye(128, dtype=torch.float64) + 0.03 * torch.randn(
        128, 128, generator=rng, dtype=torch.float64
    )

    # Default unaligned path matches across chunk sizes and stays at or below RTN MSE.
    v1, s1, g1 = _nvfp4_draft_head_tensors(weight, rows_per_chunk=19)
    v2, s2, g2 = _nvfp4_draft_head_tensors(weight, rows_per_chunk=128)
    assert torch.equal(v1, v2) and torch.equal(s1, s2) and torch.equal(g1, g2)
    _assert_matches_dense_nvfp4_and_beats_rtn((v1, s1, g1), weight)

    # TP-sharded calibration feeds streaming transform into vocabulary.nvfp4_draft_head.
    shards = [part.contiguous() for part in weight.chunk(2, dim=0)]
    global_max = torch.maximum(
        channel_absmax(shards[0], alignment=alignment, rows_per_chunk=17),
        channel_absmax(shards[1], alignment=alignment, rows_per_chunk=17),
    )
    scale = compute_smoothquant_scales(activations, global_max, alpha=0.5)
    folded_norm = fold_norm_scale(norm_weight, scale)
    assert folded_norm.dtype == norm_weight.dtype

    rv1, rs1, rg1 = _nvfp4_draft_head_tensors(
        weight, rows_per_chunk=17, alignment=alignment, channel_scale=scale
    )
    rv2, rs2, rg2 = _nvfp4_draft_head_tensors(
        weight, rows_per_chunk=128, alignment=alignment, channel_scale=scale
    )
    assert torch.equal(rv1, rv2) and torch.equal(rs1, rs2) and torch.equal(rg1, rg2)
    dense_transformed = (
        weight.double() @ alignment.double().T * scale.double()
    ).float()
    _assert_matches_dense_nvfp4_and_beats_rtn((rv1, rs1, rg1), dense_transformed)

    # Each TP shard streams independently with the shared scale and leaves weight untouched.
    for shard in shards:
        sv, ss, sg = _nvfp4_draft_head_tensors(
            shard, rows_per_chunk=23, alignment=alignment, channel_scale=scale
        )
        _assert_matches_dense_nvfp4_and_beats_rtn(
            (sv, ss, sg),
            (shard.double() @ alignment.double().T * scale.double()).float(),
        )
    av, as_, ag = _nvfp4_draft_head_tensors(
        shards[0], rows_per_chunk=23, alignment=alignment
    )
    _assert_matches_dense_nvfp4_and_beats_rtn(
        (av, as_, ag), (shards[0].double() @ alignment.double().T).float()
    )
    cv, cs, cg = _nvfp4_draft_head_tensors(
        shards[0], rows_per_chunk=23, channel_scale=scale
    )
    _assert_matches_dense_nvfp4_and_beats_rtn(
        (cv, cs, cg), (shards[0].double() * scale.double()).float()
    )
    assert torch.equal(weight, original)

    with pytest.raises(ValueError, match="chunk size"):
        _nvfp4_draft_head_tensors(weight, rows_per_chunk=True)
    with pytest.raises(ValueError, match="alignment"):
        _nvfp4_draft_head_tensors(weight, alignment=torch.eye(64))
    with pytest.raises(ValueError, match="positive"):
        _nvfp4_draft_head_tensors(weight, channel_scale=torch.zeros(128))
    for bad in (float("nan"), float("inf")):
        corrupt = weight.clone()
        corrupt[7, 3] = bad
        with pytest.raises(ValueError, match="finite"):
            _nvfp4_draft_head_tensors(
                corrupt, rows_per_chunk=16, alignment=alignment, channel_scale=scale
            )


def test_load_calibration_and_realign_nvfp4_draft_head_tp_reduction(
    tmp_path, monkeypatch
):
    rng = torch.Generator().manual_seed(71)
    quantized = torch.randn(32, 128, generator=rng, dtype=torch.bfloat16)
    reference = quantized.roll(1, dims=1)
    artifact = tmp_path / "draft_cal.safetensors"
    save_file(
        {
            "quantized_states": quantized,
            "reference_states": reference,
            "ridge": torch.tensor(0.02, dtype=torch.float32),
            "alpha": torch.tensor(0.5, dtype=torch.float32),
        },
        str(artifact),
    )
    cal = load_draft_head_calibration(artifact)
    assert cal.ridge == pytest.approx(0.02)
    assert cal.alpha == pytest.approx(0.5)
    assert len(cal.sha256) == 64
    assert torch.equal(cal.quantized, quantized) and torch.equal(
        cal.reference, reference
    )

    bad_key = tmp_path / "bad_key.safetensors"
    save_file(
        {
            "quantized_states": quantized,
            "reference_states": reference,
            "extra": torch.zeros(1),
        },
        str(bad_key),
    )
    with pytest.raises(ValueError, match="unexpected"):
        load_draft_head_calibration(bad_key)

    with pytest.raises(ValueError, match="does not exist"):
        load_draft_head_calibration(tmp_path / "missing.safetensors")

    # Exercise realign_nvfp4_draft_head with a simulated TP all_reduce MAX group.
    import hyperflare_recipes.components.draft_wsp_realign as mod
    import hyperflare_recipes.components.vocabulary as vocab_mod

    full_head = torch.randn(128, 128, generator=rng, dtype=torch.bfloat16)
    shard0, shard1 = [part.contiguous() for part in full_head.chunk(2, dim=0)]
    norm_weight = (0.5 + torch.rand(128, generator=rng)).bfloat16()
    alignment = fit_wsp_alignment(cal.quantized, cal.reference, ridge=cal.ridge)
    true_global_max = torch.maximum(
        channel_absmax(shard0, alignment=alignment, rows_per_chunk=32),
        channel_absmax(shard1, alignment=alignment, rows_per_chunk=32),
    )
    reduced_calls = []

    def fake_all_reduce(tensor, op, group):
        reduced_calls.append((op, group))
        tensor.copy_(true_global_max)

    packed_calls = []

    def fake_nvfp4_draft_head(
        weight, *, rows_per_chunk=1024, alignment=None, channel_scale=None, max_abs=None
    ):
        packed_calls.append(
            (weight.shape, rows_per_chunk, alignment, channel_scale, max_abs)
        )
        return _nvfp4_draft_head_tensors(
            weight,
            rows_per_chunk=rows_per_chunk,
            alignment=alignment,
            channel_scale=channel_scale,
            max_abs=max_abs,
        )

    monkeypatch.setattr(mod.dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(vocab_mod, "nvfp4_draft_head", fake_nvfp4_draft_head)

    folded_norm0, packed0 = realign_nvfp4_draft_head(
        norm_weight, shard0, cal, group="tp-group", rows_per_chunk=32
    )
    folded_norm1, packed1 = realign_nvfp4_draft_head(
        norm_weight, shard1, cal, group="tp-group", rows_per_chunk=32
    )
    assert len(reduced_calls) == 2 and all(
        op == mod.dist.ReduceOp.MAX and grp == "tp-group" for op, grp in reduced_calls
    )
    assert torch.equal(folded_norm0, folded_norm1)
    expected_scale = compute_smoothquant_scales(
        cal.quantized, true_global_max, alpha=cal.alpha
    )
    assert torch.equal(folded_norm0, fold_norm_scale(norm_weight, expected_scale))
    assert packed_calls[0][0] == shard0.shape and packed_calls[1][0] == shard1.shape
    assert packed_calls[0][4] is not None and packed_calls[1][4] is not None
    # Precomputed max_abs skips pass-1 GEMM while remaining bit-identical to full 2-pass quantization.
    recomputed0 = _nvfp4_draft_head_tensors(
        shard0, rows_per_chunk=32, alignment=alignment, channel_scale=expected_scale
    )
    recomputed1 = _nvfp4_draft_head_tensors(
        shard1, rows_per_chunk=32, alignment=alignment, channel_scale=expected_scale
    )
    for actual, expected in ((packed0, recomputed0), (packed1, recomputed1)):
        for a, b in zip(actual, expected, strict=True):
            assert torch.equal(a, b)
    _assert_matches_dense_nvfp4_and_beats_rtn(
        packed0, (shard0.double() @ alignment.double().T * expected_scale).float()
    )
    _assert_matches_dense_nvfp4_and_beats_rtn(
        packed1, (shard1.double() @ alignment.double().T * expected_scale).float()
    )


def _check_gloo_calibration_errors(rank, group, cal_path, out_dir):
    from types import SimpleNamespace

    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek4.weights import ModelWeights

    # No checkpoint is present. Both ranks must reject the calibration first.
    for peer_file, message in (
        ("different.safetensors", "SHA-256 mismatch"),
        ("missing.safetensors", "failed on rank 1: .*does not exist"),
        ("malformed.safetensors", "failed on rank 1: SafetensorError"),
    ):
        with pytest.raises(ValueError, match=message):
            ModelWeights.load(
                SimpleNamespace(metadata_path=out_dir),
                torch.device("cpu"),
                shard=TensorParallelShard(rank, 2),
                draft_head_quantization="nvfp4",
                draft_head_calibration=cal_path if rank == 0 else out_dir / peer_file,
                group=group,
            )


def _gloo_realign_worker(
    rank: int, store_path: str, cal_path: str, out_dir: str
) -> None:
    from datetime import timedelta

    import torch.distributed as dist

    import hyperflare_recipes.components.vocabulary as vocab_mod
    from hyperflare_recipes.recipes.deepseek4.weights import (
        _load_draft_head_calibration,
    )

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=15),
    )
    try:
        _check_gloo_calibration_errors(rank, dist.group.WORLD, cal_path, Path(out_dir))
        orig_pack = vocab_mod.nvfp4_draft_head
        vocab_mod.nvfp4_draft_head = _nvfp4_draft_head_tensors
        try:
            payload = torch.load(f"{out_dir}/inputs.pt", weights_only=True)
            cal = _load_draft_head_calibration(
                cal_path if rank == 0 else Path(out_dir) / "mirror.safetensors",
                device=torch.device("cpu"),
                group=dist.group.WORLD,
            )
            folded_norm, packed = realign_nvfp4_draft_head(
                payload["norm"],
                payload[f"shard{rank}"],
                cal,
                group=dist.group.WORLD,
                rows_per_chunk=32,
            )
            torch.save(
                {"folded_norm": folded_norm, "packed": packed},
                f"{out_dir}/rank{rank}.pt",
            )
        finally:
            vocab_mod.nvfp4_draft_head = orig_pack
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_load_calibration_metadata_ridge_alpha_roundtrip_and_rejection(tmp_path):
    from safetensors.torch import save_file

    rng = torch.Generator().manual_seed(77)
    quantized = torch.randn(32, 16, generator=rng, dtype=torch.bfloat16)
    reference = quantized.roll(1, dims=1)

    meta_path = tmp_path / "meta_cal.safetensors"
    save_file(
        {"quantized_states": quantized, "reference_states": reference},
        str(meta_path),
        metadata={"ridge": "0.02", "alpha": "0.35"},
    )
    cal = load_draft_head_calibration(meta_path, device=torch.device("cpu"))
    assert cal.ridge == pytest.approx(0.02)
    assert cal.alpha == pytest.approx(0.35)

    conflict_path = tmp_path / "conflict_cal.safetensors"
    save_file(
        {
            "quantized_states": quantized,
            "reference_states": reference,
            "ridge": torch.tensor(0.05, dtype=torch.float32),
        },
        str(conflict_path),
        metadata={"ridge": "0.02"},
    )
    with pytest.raises(ValueError, match="both tensors and __metadata__"):
        load_draft_head_calibration(conflict_path, device=torch.device("cpu"))

    for name, bad_meta in (
        ("bad_nan", {"ridge": "nan"}),
        ("bad_neg", {"ridge": "-0.1"}),
        ("bad_str", {"ridge": "not-a-float"}),
        ("bad_empty", {"alpha": "   "}),
        ("bad_alpha_hi", {"alpha": "1.5"}),
    ):
        bad_path = tmp_path / f"{name}.safetensors"
        save_file(
            {"quantized_states": quantized, "reference_states": reference},
            str(bad_path),
            metadata=bad_meta,
        )
        with pytest.raises(ValueError):
            load_draft_head_calibration(bad_path, device=torch.device("cpu"))


def test_two_rank_gloo_calibration_failures_and_nvfp4_all_reduce(tmp_path):
    """Both ranks reject different or unreadable files, then reduce matching calibration."""
    import os
    import subprocess
    import sys

    from safetensors.torch import save_file

    rng = torch.Generator().manual_seed(91)
    hidden = 128
    quantized = torch.randn(192, hidden, generator=rng, dtype=torch.bfloat16)
    reference = quantized.roll(1, dims=1)
    cal_path = tmp_path / "gloo_cal.safetensors"
    save_file(
        {"quantized_states": quantized, "reference_states": reference},
        str(cal_path),
        metadata={"ridge": "0.02", "alpha": "0.5"},
    )
    (tmp_path / "mirror.safetensors").write_bytes(cal_path.read_bytes())
    (tmp_path / "malformed.safetensors").write_bytes(b"invalid header")
    save_file(
        {"quantized_states": quantized, "reference_states": reference},
        str(tmp_path / "different.safetensors"),
        metadata={"ridge": "0.02", "alpha": "0.3"},
    )
    norm_weight = (0.5 + torch.rand(hidden, generator=rng)).bfloat16()
    shard0 = torch.randn(64, hidden, generator=rng, dtype=torch.bfloat16) * 0.1
    shard1 = torch.randn(64, hidden, generator=rng, dtype=torch.bfloat16) * 0.1
    # Asymmetric channel outliers force genuine cross-rank MAX reduction.
    shard0[0, 0] = 24.0
    shard1[0, 1] = 32.0
    torch.save(
        {"norm": norm_weight, "shard0": shard0, "shard1": shard1},
        str(tmp_path / "inputs.pt"),
    )

    store_path = tmp_path / "gloo_store"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    processes = [
        subprocess.Popen(
            [
                sys.executable,
                __file__,
                "--gloo-worker",
                str(rank),
                str(store_path),
                str(cal_path),
                str(tmp_path),
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for rank in range(2)
    ]
    try:
        for rank, proc in enumerate(processes):
            out, err = proc.communicate(timeout=30)
            assert proc.returncode == 0, f"rank {rank} failed:\n{out}\n{err}"
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)

    out0 = torch.load(str(tmp_path / "rank0.pt"), weights_only=True)
    out1 = torch.load(str(tmp_path / "rank1.pt"), weights_only=True)
    assert torch.equal(out0["folded_norm"], out1["folded_norm"])

    cal = load_draft_head_calibration(cal_path, device=torch.device("cpu"))
    assert cal.ridge == pytest.approx(0.02)
    assert cal.alpha == pytest.approx(0.5)
    alignment = fit_wsp_alignment(cal.quantized, cal.reference, ridge=cal.ridge)
    local_max0 = channel_absmax(shard0, alignment=alignment, rows_per_chunk=32)
    local_max1 = channel_absmax(shard1, alignment=alignment, rows_per_chunk=32)
    assert not torch.allclose(local_max0, local_max1)
    global_max = torch.maximum(local_max0, local_max1)
    expected_scale = compute_smoothquant_scales(
        cal.quantized, global_max, alpha=cal.alpha
    )
    expected_norm = fold_norm_scale(norm_weight, expected_scale)
    assert torch.equal(out0["folded_norm"], expected_norm)
    _assert_matches_dense_nvfp4_and_beats_rtn(
        out0["packed"], (shard0.double() @ alignment.double().T * expected_scale).float()
    )
    _assert_matches_dense_nvfp4_and_beats_rtn(
        out1["packed"], (shard1.double() @ alignment.double().T * expected_scale).float()
    )


def test_deepseek4_tp_calibration_requires_process_group(tmp_path):
    from types import SimpleNamespace

    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek4.weights import ModelWeights

    with pytest.raises(ValueError, match="requires a process group"):
        ModelWeights.load(
            SimpleNamespace(metadata_path=tmp_path),
            torch.device("cpu"),
            shard=TensorParallelShard(0, 2),
            draft_head_quantization="nvfp4",
            draft_head_calibration=tmp_path / "calibration.safetensors",
            group=None,
        )


def test_deepseek4_model_weights_load_calibration_provenance_and_identity(
    tmp_path, monkeypatch
):
    """Exercise ModelWeights.load calibration, norm provenance clearing, and export identity."""
    import json
    from types import SimpleNamespace

    from ignition.preparation import provenance
    from safetensors.torch import save_file

    import hyperflare_recipes.components.vocabulary as vocab_mod
    import hyperflare_recipes.recipes.deepseek4.bootstrap as ds4_bootstrap
    import hyperflare_recipes.recipes.deepseek4.weights as ds4_weights

    rng = torch.Generator().manual_seed(131)
    hidden = 128
    vocab = 128
    quantized = torch.randn(192, hidden, generator=rng, dtype=torch.bfloat16)
    reference = quantized.roll(1, dims=1)
    cal_path = tmp_path / "ds4_cal.safetensors"
    save_file(
        {"quantized_states": quantized, "reference_states": reference},
        str(cal_path),
        metadata={"ridge": "0.02", "alpha": "0.35"},
    )
    cal_path_alt = tmp_path / "ds4_cal_alt.safetensors"
    save_file(
        {"quantized_states": quantized * 1.25, "reference_states": reference},
        str(cal_path_alt),
        metadata={"ridge": "0.01", "alpha": "0.5"},
    )

    head_tensor = (
        (torch.randn(vocab, hidden, generator=rng) * 0.05).bfloat16().contiguous()
    )
    draft_norm_tensor = (
        (0.5 + torch.rand(hidden, generator=rng)).bfloat16().contiguous()
    )
    temp_flags: list[tuple[str, bool]] = []

    class _FakeLoader:
        def __init__(self, manifest, device, *, shard, progress=None, dspark=True):
            self.device = device
            self.shard = shard
            self.config = SimpleNamespace(layers=0, draft=SimpleNamespace(layers=1))
            self._sources = {}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_tensors(self, names):
            return tuple(self.load_tensor(n) for n in names)

        def load_tensor(self, name, *, extent=None, dtype=None, temporary=False):
            temp_flags.append((name, bool(temporary)))
            if name == "head.weight":
                t = head_tensor.clone()
            elif name == "mtp.0.norm.weight":
                t = draft_norm_tensor.clone()
            else:
                t = torch.zeros(hidden, dtype=torch.bfloat16)
            provenance.record(
                t,
                tensor_name=name,
                ranges=provenance.ranges_of(None, t.shape),
                packing="bfloat16",
            )
            return t

        def load_linear(self, prefix, **kwargs):
            return f"linear:{prefix}"

        def load_linear_group(self, prefixes, **kwargs):
            return f"group:{prefixes}"

        def load_head_mix(self, prefix):
            return {
                "fn": torch.zeros(1),
                "base": torch.zeros(1),
                "scale": torch.zeros(1),
            }

        def load_layer(self, index, *, draft=False):
            return f"layer:{draft}:{index}"

    monkeypatch.setattr(ds4_weights, "DeepSeekWeightLoader", _FakeLoader)
    monkeypatch.setattr(
        ds4_weights.ModelConfig,
        "load",
        staticmethod(
            lambda path: SimpleNamespace(layers=0, text={"hidden_size": hidden})
        ),
    )
    monkeypatch.setattr(vocab_mod, "nvfp4_draft_head", _nvfp4_draft_head_tensors)
    copy_calls = []

    def _recording_persistent_copy(tensor):
        copy_calls.append(tuple(tensor.shape))
        return tensor.clone()

    monkeypatch.setattr(ds4_weights, "persistent_copy", _recording_persistent_copy)
    monkeypatch.setattr(ds4_weights, "allocated_tensor_bytes", lambda device: 0)

    manifest = SimpleNamespace(metadata_path=tmp_path)
    shard = SimpleNamespace(partition=lambda n, alignment=1: (0, vocab))

    # Uncalibrated load retains checkpoint provenance on draft.norm.
    uncal = ds4_weights.ModelWeights.load(
        manifest,
        torch.device("cpu"),
        shard=shard,
        dspark=True,
        draft_head_quantization="nvfp4",
        draft_head_calibration=None,
    )
    assert ("mtp.0.norm.weight", False) in temp_flags
    assert uncal.draft_head_calibration_sha256 is None
    assert provenance.lookup(uncal.draft.norm) is not None
    assert torch.equal(uncal.draft.norm, draft_norm_tensor)
    assert copy_calls == []

    # Direct ModelWeights.load fails closed when calibration is paired with non-nvfp4 or dspark=False.
    with pytest.raises(ValueError, match="draft_head_calibration requires"):
        ds4_weights.ModelWeights.load(
            manifest,
            torch.device("cpu"),
            shard=shard,
            dspark=False,
            draft_head_quantization="nvfp4",
            draft_head_calibration=str(cal_path),
        )
    with pytest.raises(ValueError, match="draft_head_calibration requires"):
        ds4_weights.ModelWeights.load(
            manifest,
            torch.device("cpu"),
            shard=shard,
            dspark=True,
            draft_head_quantization=None,
            draft_head_calibration=str(cal_path),
        )

    temp_flags.clear()
    wrong_width = tmp_path / "wrong_width.safetensors"
    save_file({"quantized_states": torch.eye(2), "reference_states": torch.eye(2)}, wrong_width)
    with pytest.raises(ValueError, match="hidden size"):
        ds4_weights.ModelWeights.load(
            manifest,
            torch.device("cpu"),
            shard=shard,
            draft_head_quantization="nvfp4",
            draft_head_calibration=wrong_width,
        )
    assert not temp_flags

    # The calibrated norm replaces the temporary checkpoint tensor without its provenance.
    cal_weights = ds4_weights.ModelWeights.load(
        manifest,
        torch.device("cpu"),
        shard=shard,
        dspark=True,
        draft_head_quantization="nvfp4",
        draft_head_calibration=str(cal_path),
    )
    assert ("mtp.0.norm.weight", True) in temp_flags
    assert provenance.lookup(cal_weights.draft.norm) is None
    assert copy_calls == [(hidden,)]
    cal_obj = load_draft_head_calibration(cal_path, device=torch.device("cpu"))
    assert cal_obj.ridge == pytest.approx(0.02)
    assert cal_obj.alpha == pytest.approx(0.35)
    assert cal_weights.draft_head_calibration_sha256 == cal_obj.sha256
    expected_norm, expected_head = realign_nvfp4_draft_head(
        draft_norm_tensor, head_tensor, cal_obj
    )
    assert torch.equal(cal_weights.draft.norm, expected_norm)
    assert not torch.equal(cal_weights.draft.norm, draft_norm_tensor)
    for actual, expected in zip(
        cal_weights.draft.draft_head, expected_head, strict=True
    ):
        assert torch.equal(actual, expected)

    # Export identity stays byte-identical when uncalibrated and changes with calibration sha256.
    cfg_payload = {"model_type": "deepseek_v4"}
    headers = ["h0", "h1"]
    legacy_id = hashlib.sha256(
        json.dumps(
            {
                "config": cfg_payload,
                "headers": headers,
                "world_size": 2,
                "contract": "deepseek4.graph-inputs.v1",
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    id_uncal = ds4_bootstrap._export_identity(
        cfg_payload,
        headers,
        2,
        draft_head_quantization="nvfp4",
        draft_head_calibration_sha256=None,
    )
    id_cal = ds4_bootstrap._export_identity(
        cfg_payload,
        headers,
        2,
        draft_head_quantization="nvfp4",
        draft_head_calibration_sha256=cal_obj.sha256,
    )
    cal_alt = load_draft_head_calibration(cal_path_alt, device=torch.device("cpu"))
    id_cal_alt = ds4_bootstrap._export_identity(
        cfg_payload,
        headers,
        2,
        draft_head_quantization="nvfp4",
        draft_head_calibration_sha256=cal_alt.sha256,
    )
    assert id_uncal == legacy_id
    assert id_cal != id_uncal
    assert id_cal_alt != id_cal


def test_deepseek4_draft_head_calibration_manifest_and_reproduction(tmp_path):
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, ParameterScope

    from hyperflare_recipes.recipes.deepseek4.recipe import RECIPE

    path = tmp_path / "calibration.safetensors"
    states = {"quantized_states": torch.eye(4), "reference_states": torch.eye(4)}
    save_file(states, path, metadata={"alpha": "0.5"})
    params = replace(
        RECIPE.parameters,
        draft_quantization=replace(
            RECIPE.parameters.draft_quantization,
            draft_head_quantization="nvfp4",
            draft_head_calibration=str(path),
        ),
    )
    ctx = ParameterContext(recipe=RECIPE, root=params, defaults=RECIPE.parameters)
    key = "speculation.draft_head_calibration_sha256"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    entries = params.manifest_parameters(ctx)
    assert (key, ParameterScope.DRAFT_WEIGHT, digest) in entries
    assert not any(k == "speculation.draft_head_calibration" for k, _, _ in entries)
    args = params.reproduction_args(ctx)
    assert args[args.index("--draft-head-calibration") + 1] == path.name
    status = " ".join(params.status_parts(ctx))
    assert f"calibrated ({path.name})" in status
    assert str(tmp_path) not in str((entries, args, status, params.to_dict()))

    relocated = tmp_path / "copy.safetensors"
    relocated.write_bytes(path.read_bytes())
    moved = replace(
        params,
        draft_quantization=replace(params.draft_quantization, draft_head_calibration=str(relocated)),
    )
    assert moved.manifest_parameters(ctx) == entries

    save_file(states, path, metadata={"alpha": "0.7"})
    updated = hashlib.sha256(path.read_bytes()).hexdigest()
    assert updated != digest
    assert (key, ParameterScope.DRAFT_WEIGHT, updated) in params.manifest_parameters(ctx)

    path.unlink()
    with pytest.raises(UsageError, match="failed to read --draft-head-calibration"):
        params.manifest_parameters(ctx)
    inactive = replace(
        params,
        speculation=replace(params.speculation, draft_tokens=0, mtp_only=False, graph_budget=None),
    )
    assert not any(k == key for k, _, _ in inactive.manifest_parameters(ctx))
    assert "--draft-head-calibration" not in inactive.reproduction_args(ctx)


def test_deepseek4_draft_head_calibration_parameter_and_config_validation(tmp_path):
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext

    from hyperflare_recipes.recipes.deepseek4.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.deepseek4.recipe import RECIPE as DS4_RECIPE
    from hyperflare_recipes.recipes.qwen38_dense.recipe import RECIPE as Q38_RECIPE

    cal_file = tmp_path / "ds4_draft_cal.safetensors"
    save_file({"quantized_states": torch.eye(4), "reference_states": torch.eye(4)}, cal_file)
    cal_path = str(cal_file)

    ds4_params = DS4_RECIPE.parameters
    assert ds4_params.draft_quantization.draft_head_calibration is None
    assert ds4_params.draft_quantization.draft_head_calibration_enabled is True
    assert (
        Q38_RECIPE.parameters.draft_quantization.draft_head_calibration_enabled is False
    )

    # Valid opt-in on DeepSeek V4 with --draft-head-quantization nvfp4 and existing file.
    valid_params = replace(
        ds4_params,
        draft_quantization=replace(
            ds4_params.draft_quantization,
            draft_head_quantization="nvfp4",
            draft_head_calibration=cal_path,
        ),
    )
    valid_params.validate(ParameterContext(recipe=DS4_RECIPE, root=valid_params))
    assert valid_params.to_dict()["speculation"]["draft_head_calibration"] == cal_file.name
    cfg = PreparationConfig(devices=(0, 1), parameters=valid_params)
    assert cfg.draft_head_calibration == cal_path

    # Reject missing calibration file at CLI admission.
    missing_params = replace(
        ds4_params,
        draft_quantization=replace(
            ds4_params.draft_quantization,
            draft_head_quantization="nvfp4",
            draft_head_calibration=str(tmp_path / "does_not_exist.safetensors"),
        ),
    )
    with pytest.raises(UsageError, match="not found"):
        missing_params.validate(
            ParameterContext(recipe=DS4_RECIPE, root=missing_params)
        )

    # Reject calibration without --draft-head-quantization nvfp4.
    no_nvfp4 = replace(
        ds4_params,
        draft_quantization=replace(
            ds4_params.draft_quantization,
            draft_head_quantization=None,
            draft_head_calibration=cal_path,
        ),
    )
    with pytest.raises(UsageError, match="--draft-head-quantization nvfp4"):
        no_nvfp4.validate(ParameterContext(recipe=DS4_RECIPE, root=no_nvfp4))
    with pytest.raises(ValueError, match="nvfp4"):
        PreparationConfig(devices=(0, 1), parameters=no_nvfp4)

    # Reject calibration on recipes without single-consumer opt-in (e.g. qwen38_dense).
    unwired = replace(
        Q38_RECIPE.parameters,
        draft_quantization=replace(
            Q38_RECIPE.parameters.draft_quantization,
            draft_head_quantization="nvfp4",
            draft_head_calibration=cal_path,
        ),
    )
    with pytest.raises(UsageError, match="not supported"):
        unwired.validate(ParameterContext(recipe=Q38_RECIPE, root=unwired))
    assert "draft_head_calibration" not in unwired.to_dict()["speculation"]


def _metrics(reference, logits):
    log_p = reference.log_softmax(1)
    kl = (log_p.exp() * (log_p - logits.log_softmax(1))).sum(1).mean()
    # Stable sorting breaks BF16 ties by increasing vocabulary ID.
    target = reference.argsort(dim=1, descending=True, stable=True)[:, :5]
    actual = logits.argsort(dim=1, descending=True, stable=True)[:, :5]
    top1 = (target[:, 0] == actual[:, 0]).float().mean()
    top5 = (target[:, :, None] == actual[:, None, :]).any(2).float().mean()
    return kl.item(), top1.item(), top5.item()


def _paired_logits(seed):
    rng = torch.Generator().manual_seed(seed)
    width = 128
    upstream = (torch.randn(width, width, generator=rng) / math.sqrt(width)).bfloat16()
    head = (torch.randn(width, width, generator=rng) / math.sqrt(width)).bfloat16()
    # Lognormal channel gains give persistent outliers after RMS normalization.
    gains = (1.25 * torch.randn(width, generator=rng)).exp()
    gains = (gains / gains.square().mean().sqrt()).bfloat16()
    inputs = torch.randn(2048, width, generator=rng).bfloat16()

    def hidden(weight):
        projected = F.linear(inputs.float(), weight.float()).bfloat16()
        return F.rms_norm(projected.float(), (width,), eps=1e-6).bfloat16()

    reference, held_out = (hidden(upstream) * gains).chunk(2)
    calibration, evaluation = hidden(_nvfp4_rtn(upstream)).chunk(2)
    observed = calibration * gains
    alignment = fit_wsp_alignment(observed, reference, ridge=0.01)
    aligned = transform_weight_chunk(head, alignment_t=alignment.T)
    target = F.linear(held_out.float(), head.float())

    def score(gain, weight):
        logits = F.linear((evaluation * gain).float(), _nvfp4_rtn(weight.bfloat16()))
        return _metrics(target, logits.bfloat16().float())

    def smoothed(mapping=None):
        maximum = channel_absmax(head, alignment=mapping)
        scale = compute_smoothquant_scales(observed, maximum, alpha=0.5)
        weight = transform_weight_chunk(
            head, alignment_t=None if mapping is None else mapping.T, channel_scale=scale
        )
        return score(fold_norm_scale(gains, scale), weight)

    return score(gains, head), score(gains, aligned), smoothed(), smoothed(alignment)


def _sign_test(deltas):
    wins = sum(d > 0 for d in deltas)
    losses = sum(d < 0 for d in deltas)
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return wins, losses, min(1.0, 2 * tail / 2**n)


def test_held_out_nvfp4_logit_agreement():
    """Pair by model, not token. Test the combined fold against RTN only."""
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        trials = [_paired_logits(seed) for seed in range(16)]
    finally:
        torch.set_num_threads(threads)
    for name, scores in zip(
        ("RTN", "WSP", "SmoothQuant", "both"), zip(*trials), strict=True
    ):
        print(name, "mean KL, top-1, top-5 overlap:", tuple(map(mean, zip(*scores))))

    comparisons = []
    for index, name in enumerate(("KL reduction", "top-1 gain", "top-5 overlap gain")):
        direction = -1 if index == 0 else 1
        deltas = [
            direction * (both[index] - baseline[index])
            for baseline, _, _, both in trials
        ]
        wins, losses, p = _sign_test(deltas)
        # For 16 independent models, order statistics 4 and 13 cover the
        # population median with probability at least 1 - 2 * P(Bin(16,.5) <= 3).
        ordered = sorted(deltas)
        low, high = ordered[3], ordered[12]
        print(name, "paired deltas:", deltas)
        print(
            f"median={median(deltas):.8g} 97.87% CI=[{low:.8g}, {high:.8g}] {wins=} {losses=} {p=}"
        )
        comparisons.append((wins, losses, p))
    assert all(wins > losses and p < 0.05 / 3 for wins, losses, p in comparisons), comparisons


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 6 and sys.argv[1] == "--gloo-worker":
        _gloo_realign_worker(int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5])
