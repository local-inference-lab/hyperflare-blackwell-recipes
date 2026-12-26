# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for PreparedGatedRMSNorm tiling, MXFP8 scale math, and PDL wiring."""

from __future__ import annotations

import math
import struct

import pytest
import torch

from hyperflare_recipes.components import gated_norm, gated_norm_preparation


def _ieee_mxfp8_e8m0(amax: float) -> tuple[int, float]:
    """Reference CPU mirror of the IEEE-754 UE8M0 scale extraction in _gated_rms_norm_mxfp8."""
    if amax == 0.0:
        return 127, 0.0
    scaled_max = struct.unpack("<f", struct.pack("<f", amax / 448.0))[0]
    bits = struct.unpack("<I", struct.pack("<f", scaled_max))[0]
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = int((mantissa != 0) and ((exponent != 0) or (mantissa > 0x400000)))
    e8m0 = min(exponent + round_up, 254)
    inv_bits = 0x00400000 if e8m0 == 254 else (254 - e8m0) << 23
    inv_scale = struct.unpack("<f", struct.pack("<I", inv_bits))[0]
    return e8m0, inv_scale


def test_canonical_ieee_mxfp8_exponent_handles_zero_and_exact_power_of_two_boundaries() -> None:
    """IEEE-754 bit extraction keeps exact 448 * 2^k exponents without log2-approx overshoot."""
    e8m0_zero, inv_zero = _ieee_mxfp8_e8m0(0.0)
    assert e8m0_zero == 127
    assert inv_zero == 0.0

    for k in range(-30, 31):
        amax = math.ldexp(448.0, k)
        e8m0, inv_scale = _ieee_mxfp8_e8m0(amax)
        assert e8m0 == 127 + k
        assert inv_scale == math.ldexp(1.0, -k)
        assert amax * inv_scale == 448.0

        # Slightly above the FP32 boundary must round up to the next power of two.
        above_bits = struct.unpack("<I", struct.pack("<f", amax))[0] + 1
        above = struct.unpack("<f", struct.pack("<I", above_bits))[0]
        e8m0_above, inv_above = _ieee_mxfp8_e8m0(above)
        assert e8m0_above == 127 + k + 1
        assert above * inv_above <= 448.0

    # Largest finite UE8M0 exponent (254 -> 2^127) uses the subnormal inverse scale 2^-127.
    e8m0_max, inv_max = _ieee_mxfp8_e8m0(math.ldexp(448.0, 127))
    assert e8m0_max == 254
    assert inv_max == math.ldexp(1.0, -127)


@pytest.mark.parametrize("heads", [3, 5, 6, 10, 12, 20, 24, 40])
@pytest.mark.parametrize("rows", [1, 8, 32, 256])
def test_gated_norm_head_block_selection_for_dim64(monkeypatch, heads: int, rows: int) -> None:
    """PreparedGatedRMSNorm chooses occupancy-balanced HEAD_BLOCK and warp counts for dim=64 without CTA inflation."""
    monkeypatch.setattr(gated_norm, "warmup_triton", lambda *args, **kwargs: object())
    monkeypatch.setattr(gated_norm, "supports_triton_pdl", lambda _device: False)

    hidden = torch.zeros((rows, heads, 64), dtype=torch.bfloat16)
    gate = torch.zeros_like(hidden)
    weight = torch.ones((heads, 64), dtype=torch.bfloat16)
    output = torch.empty_like(hidden)
    live = torch.tensor([rows], dtype=torch.int32)

    norm = gated_norm.PreparedGatedRMSNorm(
        hidden, gate, weight, output, live, eps=1e-5, activation="silu", norm_before_gate=False
    )

    if rows <= 32:
        expected_block = 2 if heads % 2 == 0 else 1
        expected_warps = 2 if expected_block == 2 else 1
    else:
        divisor = heads & -heads
        expected_block = min(8, divisor) if divisor >= 4 else min(8, 1 << (heads - 1).bit_length())
        expected_warps = 4
    expected_head_tiles = (heads + expected_block - 1) // expected_block
    assert norm.grid == (rows, expected_head_tiles, 1)
    assert norm.head_block == expected_block
    assert norm.options["HEAD_BLOCK"] == expected_block
    assert norm.options["num_warps"] == expected_warps


def test_gated_norm_head_block_selection_guards_zero_heads() -> None:
    """_select_head_block_and_warps returns a positive tile size when heads <= 0."""
    assert gated_norm._select_head_block_and_warps(256, 0, 64) == (1, 1)
    assert gated_norm._select_head_block_and_warps(1, 0, 64) == (1, 1)


def test_gated_norm_preserves_dim128_head_block_and_warps(monkeypatch) -> None:
    """Non-64 head dimensions retain the standard min(8, next_power_of_2(heads)) / 4-warp layout."""
    monkeypatch.setattr(gated_norm, "warmup_triton", lambda *args, **kwargs: object())
    monkeypatch.setattr(gated_norm, "supports_triton_pdl", lambda _device: False)

    for rows, heads, expected_block in ((1, 48, 8), (32, 4, 4), (256, 3, 4)):
        hidden = torch.zeros((rows, heads, 128), dtype=torch.bfloat16)
        gate = torch.zeros_like(hidden)
        weight = torch.ones((128,), dtype=torch.float32)
        output = torch.empty_like(hidden)
        live = torch.tensor([rows], dtype=torch.int32)
        norm = gated_norm.PreparedGatedRMSNorm(hidden, gate, weight, output, live, eps=1e-6)
        assert norm.head_block == expected_block
        assert norm.options["num_warps"] == 4


@pytest.mark.parametrize("pdl_supported", [False, True])
def test_gated_norm_pdl_options_follow_supports_triton_pdl(monkeypatch, pdl_supported: bool) -> None:
    """PreparedGatedRMSNorm enables ENABLE_PDL and launch_pdl only when supports_triton_pdl is True."""
    seen_kwargs: list[dict[str, object]] = []

    def fake_warmup(_kernel, _args, _grid, **kwargs):
        seen_kwargs.append(dict(kwargs))
        return object()

    monkeypatch.setattr(gated_norm, "warmup_triton", fake_warmup)
    monkeypatch.setattr(gated_norm, "supports_triton_pdl", lambda _device: pdl_supported)

    hidden = torch.zeros((4, 12, 64), dtype=torch.bfloat16)
    gate = torch.zeros_like(hidden)
    weight = torch.ones((12, 64), dtype=torch.bfloat16)
    output = torch.empty_like(hidden)
    live = torch.tensor([4], dtype=torch.int32)

    norm = gated_norm.PreparedGatedRMSNorm(hidden, gate, weight, output, live, eps=1e-5)
    assert norm.options["ENABLE_PDL"] is pdl_supported
    assert seen_kwargs[-1]["ENABLE_PDL"] is pdl_supported
    if pdl_supported:
        assert norm.options["launch_pdl"] is True
        assert seen_kwargs[-1]["launch_pdl"] is True
    else:
        assert "launch_pdl" not in norm.options
        assert "launch_pdl" not in seen_kwargs[-1]


def test_gated_norm_preparation_state_run_filters_compiler_options() -> None:
    """State.run passes kernel constexpr values including ENABLE_PDL while excluding num_warps and launch_pdl."""
    recorded: list[tuple[tuple[int, int, int], tuple[object, ...]]] = []

    class _FakeProgram:
        def __getitem__(self, grid):
            def _invoke(*call_args):
                recorded.append((grid, call_args))

            return _invoke

    hidden = torch.zeros((4, 8, 64), dtype=torch.bfloat16)
    gate = torch.zeros_like(hidden)
    weight = torch.ones((8, 64), dtype=torch.bfloat16)
    output = torch.empty_like(hidden)
    live = torch.tensor([4], dtype=torch.int32)
    tensors = (hidden, gate, weight, output, live)

    query = gated_norm_preparation.Query(
        operands=tuple((tuple(t.shape), tuple(t.stride()), str(t.dtype).removeprefix("torch.")) for t in tensors),
        options=(
            ("EPS", 1e-5),
            ("HEADS", 8),
            ("DIM", 64),
            ("HEAD_BLOCK", 2),
            ("ROUND_NORMALIZED", False),
            ("BF16_WEIGHT", True),
            ("SILU_GATE", True),
            ("NORM_BEFORE_GATE", False),
            ("WEIGHT_PER_HEAD", True),
            ("ENABLE_PDL", True),
            ("launch_pdl", True),
        ),
    )
    state = gated_norm_preparation.State(query=query, warps=2, program=_FakeProgram())
    state.run(tensors)

    assert len(recorded) == 1
    grid, call_args = recorded[0]
    assert grid == (4, 4, 1)
    # 5 tensors + gate_row_stride + 10 constexpr parameters (excluding num_warps and launch_pdl).
    assert len(call_args) == 6 + 10
    assert call_args[-1] is True
