# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA tests for row-sharded MXFP8 attention and A4 MoE route AllGather packing."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.row_shard_pack import (
    pack_a4_routes,
    packed_a4_route_columns,
    packed_mxfp8_columns,
    unpack_a4_routes,
    unpack_mxfp8_to_encoded_bases,
    write_extra_into_packed_mxfp8,
)


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    return torch.device("cuda", 0)


def _require_sm120() -> torch.device:
    dev = _require_cuda()
    if torch.cuda.get_device_capability(dev) != (12, 0):
        pytest.skip("requires SM120 (compute capability 12.0)")
    return dev


def _populate_packed_mxfp8(
    a_vals: torch.Tensor,
    a_scales: torch.Tensor,
    *,
    extra_cols: int = 0,
    fill_byte: int = 0,
) -> torch.Tensor:
    """Build a 64B-aligned packed MXFP8 buffer matching _hc_gate_bptr_4acc_mxfp8_packed output."""
    rows, hidden = a_vals.shape
    total_cols = packed_mxfp8_columns(hidden, extra_bf16_cols=extra_cols)
    packed_u8 = torch.full((rows, total_cols * 2), fill_byte, dtype=torch.uint8, device=a_vals.device)
    packed_u8[:, :hidden].copy_(a_vals.view(torch.uint8))
    packed_u8[:, hidden : hidden + hidden // 32].copy_(a_scales)
    return packed_u8.view(torch.bfloat16)


def test_packed_mxfp8_columns_validation():
    assert packed_mxfp8_columns(2560) == 1344
    assert packed_mxfp8_columns(2560, extra_bf16_cols=96) == 1440
    assert packed_mxfp8_columns(2048) == 1056
    assert packed_mxfp8_columns(2048, extra_bf16_cols=64) == 1120
    assert packed_mxfp8_columns(128) == 96
    for hidden, extra in ((0, 0), (64, 0), (2560, -2), (2560, 3)):
        with pytest.raises(ValueError):
            packed_mxfp8_columns(hidden, extra_bf16_cols=extra)


@pytest.mark.parametrize(
    "hidden,extra_cols,expected_cols,expected_extra_cols",
    [(2560, 96, 1344, 1440), (2048, 64, 1056, 1120)],
)
@pytest.mark.parametrize("rows", [0, 128, 130, 256])
def test_pack_unpack_mxfp8_and_extra_cpu_bit_exact(
    rows, hidden, extra_cols, expected_cols, expected_extra_cols
):
    from hyperflare_recipes.components.mhc_overlap import pack_mxfp8_scale_mma

    gen = torch.Generator(device="cpu").manual_seed(77 + rows + hidden)
    slice_cols = extra_cols // 2
    a_vals = (torch.randn((rows, hidden), generator=gen) * 3.0).to(torch.float8_e4m3fn)
    a_scales = torch.randint(100, 150, (rows, hidden // 32), generator=gen, dtype=torch.uint8)
    expected_mma = (
        torch.empty((1, 0, hidden // 128, 32, 4, 4), dtype=torch.uint8)
        if rows == 0
        else pack_mxfp8_scale_mma(a_scales, hidden)
    )

    packed = _populate_packed_mxfp8(a_vals, a_scales)
    assert packed.shape == (rows, expected_cols)
    assert packed.dtype is torch.bfloat16
    out_vals, out_sc_rows, out_sc_mma = unpack_mxfp8_to_encoded_bases(packed, hidden=hidden)
    assert torch.equal(out_vals.view(torch.uint8), a_vals.view(torch.uint8))
    assert torch.equal(out_sc_rows, a_scales.view(1, rows, hidden // 32))
    assert torch.equal(out_sc_mma, expected_mma)

    extra = (torch.randn((rows, extra_cols), generator=gen) * 0.5).bfloat16()
    packed_ip = _populate_packed_mxfp8(a_vals, a_scales, extra_cols=extra_cols, fill_byte=0xA5)
    assert packed_ip.shape == (rows, expected_extra_cols)
    write_extra_into_packed_mxfp8(packed_ip, extra, hidden=hidden)
    ex_end = hidden + hidden // 32 + extra_cols * 2
    if ex_end < expected_extra_cols * 2:
        assert torch.equal(
            packed_ip.view(torch.uint8)[:, ex_end:],
            torch.zeros((rows, expected_extra_cols * 2 - ex_end), dtype=torch.uint8),
        )

    for rank in (0, 1):
        off = torch.tensor([rank * (slice_cols // 2)], dtype=torch.int32)
        (v, sr, sm), ba_slice = unpack_mxfp8_to_encoded_bases(
            packed_ip,
            hidden=hidden,
            extra_bf16_cols=extra_cols,
            extra_slice_cols=slice_cols,
            extra_col_offset_i32=off,
        )
        assert torch.equal(v.view(torch.uint8), a_vals.view(torch.uint8))
        assert torch.equal(sr, a_scales.view(1, rows, hidden // 32))
        assert torch.equal(sm, expected_mma)
        assert torch.equal(
            ba_slice.view(torch.uint16),
            extra[:, rank * slice_cols : (rank + 1) * slice_cols].view(torch.uint16),
        )

    with pytest.raises(ValueError, match="extra_col_offset_i32"):
        unpack_mxfp8_to_encoded_bases(
            packed_ip,
            hidden=hidden,
            extra_bf16_cols=extra_cols,
            extra_slice_cols=slice_cols,
            extra_col_offset_i32=torch.tensor([0], dtype=torch.int64),
        )
    for bad_off in (-1, (extra_cols - slice_cols) // 2 + 1):
        with pytest.raises(ValueError, match="out of bounds"):
            unpack_mxfp8_to_encoded_bases(
                packed_ip,
                hidden=hidden,
                extra_bf16_cols=extra_cols,
                extra_slice_cols=slice_cols,
                extra_col_offset_i32=torch.tensor([bad_off], dtype=torch.int32),
            )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize("hidden,extra_cols", [(2560, 96), (2048, 64)])
@pytest.mark.parametrize("rows", [0, 130, 2048])
def test_pack_unpack_mxfp8_and_extra_cuda_bit_exact(rows, hidden, extra_cols):
    from hyperflare_recipes.components.mhc_overlap import pack_mxfp8_scale_mma

    dev = _require_cuda()
    gen = torch.Generator(device="cpu").manual_seed(321 + rows + hidden)
    slice_cols = extra_cols // 2
    a_vals = (torch.randn((rows, hidden), generator=gen) * 3.0).to(torch.float8_e4m3fn).to(dev)
    a_scales = torch.randint(100, 150, (rows, hidden // 32), generator=gen, dtype=torch.uint8).to(dev)
    expected_mma = (
        torch.empty((1, 0, hidden // 128, 32, 4, 4), dtype=torch.uint8, device=dev)
        if rows == 0
        else pack_mxfp8_scale_mma(a_scales, hidden)
    )

    packed = _populate_packed_mxfp8(a_vals, a_scales)
    out_vals, out_sc_rows, out_sc_mma = unpack_mxfp8_to_encoded_bases(packed, hidden=hidden)
    assert torch.equal(out_vals.view(torch.uint8), a_vals.view(torch.uint8))
    assert torch.equal(out_sc_rows, a_scales.view(1, rows, hidden // 32))
    assert torch.equal(out_sc_mma, expected_mma)

    extra = (torch.randn((rows, extra_cols), generator=gen) * 0.5).bfloat16().to(dev)
    packed_ip = _populate_packed_mxfp8(a_vals, a_scales, extra_cols=extra_cols, fill_byte=0xA5)
    write_extra_into_packed_mxfp8(packed_ip, extra, hidden=hidden)
    ex_end = hidden + hidden // 32 + extra_cols * 2
    total_bytes = packed_mxfp8_columns(hidden, extra_bf16_cols=extra_cols) * 2
    if ex_end < total_bytes:
        assert torch.equal(
            packed_ip.view(torch.uint8)[:, ex_end:],
            torch.zeros((rows, total_bytes - ex_end), dtype=torch.uint8, device=dev),
        )

    for rank in (0, 1):
        off = torch.tensor([rank * (slice_cols // 2)], dtype=torch.int32, device=dev)
        (v, sr, sm), ba_slice = unpack_mxfp8_to_encoded_bases(
            packed_ip,
            hidden=hidden,
            extra_bf16_cols=extra_cols,
            extra_slice_cols=slice_cols,
            extra_col_offset_i32=off,
        )
        assert torch.equal(v.view(torch.uint8), a_vals.view(torch.uint8))
        assert torch.equal(sr, a_scales.view(1, rows, hidden // 32))
        assert torch.equal(sm, expected_mma)
        assert torch.equal(
            ba_slice.view(torch.uint16),
            extra[:, rank * slice_cols : (rank + 1) * slice_cols].view(torch.uint16),
        )

    with pytest.raises(ValueError, match="extra_col_offset_i32"):
        unpack_mxfp8_to_encoded_bases(
            packed_ip,
            hidden=hidden,
            extra_bf16_cols=extra_cols,
            extra_slice_cols=slice_cols,
            extra_col_offset_i32=torch.tensor([0], dtype=torch.int64, device=dev),
        )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize("hidden,extra_cols", [(2560, 96), (2048, 64)])
def test_unpack_mxfp8_extra_cuda_oob_offset_bounds(hidden, extra_cols):
    from hyperflare_recipes.components.mhc_overlap import pack_mxfp8_scale_mma
    from hyperflare_recipes.components.row_shard_pack import warmup_mxfp8_pack

    dev = _require_cuda()
    rows = 130
    slice_cols = extra_cols // 2
    gen = torch.Generator(device="cpu").manual_seed(613 + hidden + extra_cols)
    a_vals = (torch.randn((rows, hidden), generator=gen) * 3.0).to(torch.float8_e4m3fn).to(dev)
    a_scales = torch.randint(100, 150, (rows, hidden // 32), generator=gen, dtype=torch.uint8).to(dev)
    extra = (torch.randn((rows, extra_cols), generator=gen) * 0.5).bfloat16().to(dev)
    # Avoid accidental zero words in source extra columns so valid vs. zero-masked lanes are distinct.
    extra = torch.where(extra == 0, torch.ones_like(extra), extra)
    expected_mma = pack_mxfp8_scale_mma(a_scales, hidden)

    packed_ip = _populate_packed_mxfp8(a_vals, a_scales, extra_cols=extra_cols)
    write_extra_into_packed_mxfp8(packed_ip, extra, hidden=hidden)
    # Poison alignment tail (when present, e.g., 48 B on 2560/96) to verify OOB loads never read tail bytes.
    ex_end = hidden + hidden // 32 + extra_cols * 2
    total_bytes = packed_mxfp8_columns(hidden, extra_bf16_cols=extra_cols) * 2
    if ex_end < total_bytes:
        packed_ip.view(torch.uint8)[:, ex_end:].fill_(0xA5)

    warmup_mxfp8_pack(
        rows // 2,
        rows,
        hidden=hidden,
        extra_bf16_cols=extra_cols,
        extra_slice_cols=slice_cols,
        device=dev,
    )

    zero_slice = torch.zeros((rows, slice_cols), dtype=torch.bfloat16, device=dev).view(torch.uint16)
    partial_off_i32 = (extra_cols - slice_cols) // 2 + 1
    expected_partial_bf16 = torch.zeros((rows, slice_cols), dtype=torch.bfloat16, device=dev)
    expected_partial_bf16[:, :-2].copy_(extra[:, partial_off_i32 * 2 : extra_cols])
    expected_partial = expected_partial_bf16.view(torch.uint16)

    oob_cases = [
        (-1, zero_slice),
        (-(slice_cols // 2), zero_slice),
        (partial_off_i32, expected_partial),
        (extra_cols // 2, zero_slice),
        (1_000_000, zero_slice),
    ]
    for bad_off, expected_u16 in oob_cases:
        # Poison a matching cached allocation so deterministic zeroing is checked against dirty memory.
        poison = torch.full((rows, slice_cols * 2), 0xA5, dtype=torch.uint8, device=dev)
        del poison
        off = torch.tensor([bad_off], dtype=torch.int32, device=dev)
        (v, sr, sm), ba_slice = unpack_mxfp8_to_encoded_bases(
            packed_ip,
            hidden=hidden,
            extra_bf16_cols=extra_cols,
            extra_slice_cols=slice_cols,
            extra_col_offset_i32=off,
        )
        assert torch.equal(v.view(torch.uint8), a_vals.view(torch.uint8))
        assert torch.equal(sr, a_scales.view(1, rows, hidden // 32))
        assert torch.equal(sm, expected_mma)
        assert torch.equal(ba_slice.view(torch.uint16), expected_u16), f"mismatch for offset={bad_off}"

    # Verify torch.compile(fullgraph=True) + CUDA graph capture/replay with in-place offset mutations
    # across valid and OOB offsets (zero host sync, zero steady-state allocations).
    def unpack_fn(buf, off_t):
        (v, sr, sm), ba = unpack_mxfp8_to_encoded_bases(
            buf,
            hidden=hidden,
            extra_bf16_cols=extra_cols,
            extra_slice_cols=slice_cols,
            extra_col_offset_i32=off_t,
        )
        return v, sr, sm, ba

    compiled = torch.compile(unpack_fn, fullgraph=True)
    off_buf = torch.tensor([0], dtype=torch.int32, device=dev)
    stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(stream):
        _ = compiled(packed_ip, off_buf)
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                g_v, g_sr, g_sm, g_ba = compiled(packed_ip, off_buf)
        stream.synchronize()

        replay_cases = [
            (0, extra[:, :slice_cols].view(torch.uint16)),
            (slice_cols // 2, extra[:, slice_cols:extra_cols].view(torch.uint16)),
            (partial_off_i32, expected_partial),
            (-1, zero_slice),
        ]
        for off_val, expected_u16 in replay_cases:
            off_buf.fill_(off_val)
            g_ba.view(torch.uint8).fill_(0xA5)
            torch.cuda.synchronize(dev)
            mem_before = torch.cuda.memory_allocated(dev)
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            assert torch.cuda.memory_allocated(dev) == mem_before
            assert torch.equal(g_v.view(torch.uint8), a_vals.view(torch.uint8))
            assert torch.equal(g_sr, a_scales.view(1, rows, hidden // 32))
            assert torch.equal(g_sm, expected_mma)
            assert torch.equal(g_ba.view(torch.uint16), expected_u16), f"graph replay mismatch for offset={off_val}"
    finally:
        stream.synchronize()
        graph.reset()


def test_hc_gate_mxfp8_fail_closed_validation(monkeypatch):
    from hyperflare_recipes.components import hyperconnection_gate as hc_gate_mod
    from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate

    rows, rank, hidden = 64, 320, 2560
    src = torch.zeros((rows, rank), dtype=torch.bfloat16)
    weight = torch.zeros((4 * hidden, rank), dtype=torch.bfloat16)
    norm = torch.zeros((rows, 4 * hidden), dtype=torch.bfloat16)
    out = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    ws = torch.zeros((rows, 4 * hidden), dtype=torch.bfloat16)
    pack_cols = packed_mxfp8_columns(hidden)

    # allow_triton_gate=False rejected.
    with pytest.raises(ValueError, match="allow_triton_gate"):
        PreparedHyperconnectionGate(
            src, weight, norm, out, ws, session=None, name="hc_disallowed",
            allow_triton_gate=False, emit_mxfp8=True, mxfp8_pack_bf16_cols=pack_cols,
            emit_bf16_with_mxfp8=False,
        )
    # Non-SM120 (CPU) rejected.
    with pytest.raises(ValueError, match="SM120"):
        PreparedHyperconnectionGate(
            src, weight, norm, out, ws, session=None, name="hc_cpu",
            allow_triton_gate=True, emit_mxfp8=True, mxfp8_pack_bf16_cols=pack_cols,
            emit_bf16_with_mxfp8=False,
        )
    # hidden % 32 != 0 rejected.
    bad_h = 2564
    with pytest.raises(ValueError, match="hidden % 32"):
        PreparedHyperconnectionGate(
            src,
            torch.zeros((4 * bad_h, rank), dtype=torch.bfloat16),
            torch.zeros((rows, 4 * bad_h), dtype=torch.bfloat16),
            torch.zeros((rows, bad_h), dtype=torch.bfloat16),
            torch.zeros((rows, 4 * bad_h), dtype=torch.bfloat16),
            session=None, name="hc_bad_h", allow_triton_gate=True, emit_mxfp8=True,
            mxfp8_pack_bf16_cols=bad_h, emit_bf16_with_mxfp8=False,
        )
    # Undersized mxfp8_pack_bf16_cols rejected.
    with pytest.raises(ValueError, match="too small"):
        PreparedHyperconnectionGate(
            src, weight, norm, out, ws, session=None, name="hc_small_pack",
            allow_triton_gate=True, emit_mxfp8=True, mxfp8_pack_bf16_cols=hidden // 2,
            emit_bf16_with_mxfp8=False,
        )
    # Stub SM120 capability so rank % 32 != 0 and rank == 0 genuinely trip the rank guard
    # rather than failing on CPU _is_sm120.
    monkeypatch.setattr(hc_gate_mod, "_is_sm120", lambda _dev: True)
    for bad_r in (0, 30):
        with pytest.raises(ValueError, match="rank % 32"):
            PreparedHyperconnectionGate(
                torch.zeros((rows, bad_r), dtype=torch.bfloat16),
                torch.zeros((4 * hidden, bad_r), dtype=torch.bfloat16),
                norm, out, ws, session=None, name=f"hc_bad_r_{bad_r}",
                allow_triton_gate=True, emit_mxfp8=True, mxfp8_pack_bf16_cols=pack_cols,
                emit_bf16_with_mxfp8=False,
            )

    # __call__ rejects an MXFP8-packed gate.
    gate = object.__new__(PreparedHyperconnectionGate)
    gate.implementation = "triton_bptr_4acc_mxfp8_packed"
    gate._mxfp8_pack_bf16_cols = pack_cols
    gate.rows, gate.rank, gate.hidden, gate.streams = rows, rank, hidden, 4
    with pytest.raises(RuntimeError, match="call_mxfp8_packed"):
        gate(src, norm)

    # call_mxfp8_packed rejects non-MXFP8 gate, mismatched pack_bf16_cols, bad shape/dtype/contiguity.
    plain_gate = object.__new__(PreparedHyperconnectionGate)
    plain_gate.implementation = None
    with pytest.raises(RuntimeError, match="not prepared for MXFP8-packed"):
        plain_gate.call_mxfp8_packed(src, norm, pack_bf16_cols=pack_cols)

    with pytest.raises(ValueError, match="pack_bf16_cols"):
        gate.call_mxfp8_packed(src, norm, pack_bf16_cols=pack_cols + 32)
    with pytest.raises(ValueError, match="source"):
        gate.call_mxfp8_packed(src.float(), norm, pack_bf16_cols=pack_cols)
    with pytest.raises(ValueError, match="source"):
        gate.call_mxfp8_packed(src.t().contiguous().t(), norm, pack_bf16_cols=pack_cols)
    with pytest.raises(ValueError, match="source"):
        gate.call_mxfp8_packed(src[:-1], norm, pack_bf16_cols=pack_cols)
    with pytest.raises(ValueError, match="normalized"):
        gate.call_mxfp8_packed(src, norm.float(), pack_bf16_cols=pack_cols)
    with pytest.raises(ValueError, match="normalized"):
        gate.call_mxfp8_packed(src, norm.t().contiguous().t(), pack_bf16_cols=pack_cols)
    with pytest.raises(ValueError, match="normalized"):
        gate.call_mxfp8_packed(src, norm[:-1], pack_bf16_cols=pack_cols)

    # enable_bf16_with_mxfp8 rejects non-MXFP8 and post-functional gates, is idempotent when already enabled,
    # and preserves _zero_mxfp8_tail when enabling BF16 emission before functional conversion.
    with pytest.raises(RuntimeError, match="not prepared for MXFP8-packed"):
        plain_gate.enable_bf16_with_mxfp8()
    gate._emit_bf16_with_mxfp8 = True
    gate.output = None
    gate.enable_bf16_with_mxfp8()
    gate._emit_bf16_with_mxfp8 = False
    with pytest.raises(RuntimeError, match="after functional conversion"):
        gate.enable_bf16_with_mxfp8()
    gate.output = out
    gate._zero_mxfp8_tail = True
    warmup_calls = []
    gate._warmup_mxfp8_packed = lambda s, n, o, *, emit_bf16: warmup_calls.append(
        (tuple(s.shape), tuple(n.shape), tuple(o.shape), emit_bf16, o is not out)
    )
    gate.enable_bf16_with_mxfp8()
    assert gate._emit_bf16_with_mxfp8 is True
    assert gate._zero_mxfp8_tail is True
    assert warmup_calls == [((rows, rank), (rows, 4 * hidden), (rows, hidden), True, True)]


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize(
    "rows,hidden,rank,pack_cols",
    [
        (130, 2560, 320, 1344),
        (130, 2048, 256, 1056),
    ],
)
def test_hc_gate_enable_bf16_with_mxfp8_preserves_tail_zeroing(rows, hidden, rank, pack_cols):
    from b12x.preparation import PreparationSession
    from b12x.quantization import mxfp8

    from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate

    dev = _require_sm120()
    streams = 4
    gen = torch.Generator(device="cpu").manual_seed(1400 + rows + hidden)
    src = (torch.randn((rows, rank), generator=gen) * 0.25).bfloat16().to(dev)
    weight = (torch.randn((streams * hidden, rank), generator=gen) * 0.05).bfloat16().to(dev)
    norm = (torch.randn((rows, streams * hidden), generator=gen) * 0.5).bfloat16().to(dev)
    out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
    ws = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=dev)
    out_ref = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
    ws_ref = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=dev)

    with PreparationSession(device=dev, autotune=False, compile_workers=1) as session:
        gate = PreparedHyperconnectionGate(
            src, weight, norm, out, ws, session=session, name="hc_tap",
            allow_triton_gate=True, emit_mxfp8=True, mxfp8_pack_bf16_cols=pack_cols,
            emit_bf16_with_mxfp8=False,
        )
        gate_ref = PreparedHyperconnectionGate(
            src, weight, norm, out_ref, ws_ref, session=session, name="hc_tap_ref",
            allow_triton_gate=True, emit_mxfp8=True, mxfp8_pack_bf16_cols=pack_cols,
            emit_bf16_with_mxfp8=True,
        )
        gate.enable_bf16_with_mxfp8()
        gate.functional(session=session)
        gate_ref.functional(session=session)

    ref_bf16, _ = gate_ref.call_mxfp8_packed(src, norm, pack_bf16_cols=pack_cols)
    poison = torch.full((rows, pack_cols * 2), 0xA5, dtype=torch.uint8, device=dev)
    del poison
    mixed, packed = gate.call_mxfp8_packed(src, norm, pack_bf16_cols=pack_cols)
    assert mixed is not None
    assert torch.equal(mixed.view(torch.uint16), ref_bf16.view(torch.uint16))
    expected_mxfp8 = mxfp8.quantize_mxfp8_rows_torch(ref_bf16)
    vals, sc_rows, sc_mma = unpack_mxfp8_to_encoded_bases(packed, hidden=hidden)
    assert torch.equal(vals.view(torch.uint8), expected_mxfp8.values.view(torch.uint8))
    assert torch.equal(sc_rows, expected_mxfp8.scale_rows.view(torch.uint8))
    assert torch.equal(sc_mma, mxfp8.dense_scale_storage(expected_mxfp8.scale_mma))
    tail_start = hidden + hidden // 32
    if pack_cols * 2 > tail_start:
        assert torch.equal(
            packed.view(torch.uint8)[:, tail_start:],
            torch.zeros((rows, pack_cols * 2 - tail_start), dtype=torch.uint8, device=dev),
        )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize(
    "rows,hidden,rank,extra_cols,pack_cols,emit_bf16",
    [
        (130, 2560, 320, 96, 1344, False),
        (130, 2560, 320, 96, 1440, True),
        (1024, 2560, 320, 96, 1344, False),
        (1024, 2560, 320, 96, 1440, True),
        (130, 2048, 256, 64, 1056, False),
        (130, 2048, 256, 64, 1120, True),
        (1024, 2048, 256, 64, 1056, False),
        (1024, 2048, 256, 64, 1120, True),
    ],
)
def test_hc_gate_mxfp8_packed_bit_exact_and_fullgraph_compile(
    rows, hidden, rank, extra_cols, pack_cols, emit_bf16
):
    from b12x.preparation import PreparationSession
    from b12x.quantization import mxfp8

    from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate

    dev = _require_sm120()
    streams = 4
    slice_cols = extra_cols // 2
    gen = torch.Generator(device="cpu").manual_seed(900 + rows + pack_cols + hidden)
    src = (torch.randn((rows, rank), generator=gen) * 0.25).bfloat16().to(dev)
    weight = (torch.randn((streams * hidden, rank), generator=gen) * 0.05).bfloat16().to(dev)
    norm = (torch.randn((rows, streams * hidden), generator=gen) * 0.5).bfloat16().to(dev)
    extra = (torch.randn((rows, extra_cols), generator=gen) * 0.2).bfloat16().to(dev)
    off = torch.tensor([slice_cols // 2], dtype=torch.int32, device=dev)

    out_ref = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
    ws_ref = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=dev)
    out_pack = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
    ws_pack = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=dev)
    out_bf16_pack = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
    ws_bf16_pack = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=dev)

    with PreparationSession(device=dev, autotune=False, compile_workers=1) as session:
        gate_bf16 = PreparedHyperconnectionGate(
            src, weight, norm, out_ref, ws_ref, session=session, name="hc_ref", allow_triton_gate=True
        )
        gate_pack = PreparedHyperconnectionGate(
            src,
            weight,
            norm,
            out_pack,
            ws_pack,
            session=session,
            name="hc_pack",
            allow_triton_gate=True,
            emit_mxfp8=True,
            mxfp8_pack_bf16_cols=pack_cols,
            emit_bf16_with_mxfp8=emit_bf16,
        )
        gate_triton_bf16 = PreparedHyperconnectionGate(
            src,
            weight,
            norm,
            out_bf16_pack,
            ws_bf16_pack,
            session=session,
            name="hc_pack_bf16",
            allow_triton_gate=True,
            emit_mxfp8=True,
            mxfp8_pack_bf16_cols=pack_cols,
            emit_bf16_with_mxfp8=True,
        )
        gate_bf16.functional(session=session)
        gate_pack.functional(session=session)
        gate_triton_bf16.functional(session=session)

    def _ref_triton_bf16(x, n):
        expected_bf16 = gate_bf16(x, n)
        triton_bf16, _ = gate_triton_bf16.call_mxfp8_packed(x, n, pack_bf16_cols=pack_cols)
        if gate_bf16.implementation == "triton_bptr_4acc":
            assert torch.equal(triton_bf16.view(torch.uint16), expected_bf16.view(torch.uint16))
        else:
            torch.testing.assert_close(triton_bf16, expected_bf16, atol=1e-2, rtol=1e-2)
        return triton_bf16

    def run_pipeline(x, n, ex):
        mixed, packed = gate_pack.call_mxfp8_packed(x, n, pack_bf16_cols=pack_cols)
        if emit_bf16:
            packed = write_extra_into_packed_mxfp8(packed, ex, hidden=hidden)
            bases, ex_slice = unpack_mxfp8_to_encoded_bases(
                packed,
                hidden=hidden,
                extra_bf16_cols=extra_cols,
                extra_slice_cols=slice_cols,
                extra_col_offset_i32=off,
            )
            return mixed, bases[0], bases[1], bases[2], ex_slice
        bases = unpack_mxfp8_to_encoded_bases(packed, hidden=hidden)
        return bases[0], bases[1], bases[2]

    def _assert_matches(res, expected_bf16, expected_extra):
        expected_mxfp8 = mxfp8.quantize_mxfp8_rows_torch(expected_bf16)
        expected_mma = mxfp8.dense_scale_storage(expected_mxfp8.scale_mma)
        if emit_bf16:
            mixed, vals, sc_rows, sc_mma, ex_slice = res
            assert torch.equal(mixed.view(torch.uint16), expected_bf16.view(torch.uint16))
            assert torch.equal(
                ex_slice.view(torch.uint16), expected_extra[:, slice_cols:extra_cols].view(torch.uint16)
            )
        else:
            vals, sc_rows, sc_mma = res
        assert torch.equal(vals.view(torch.uint8), expected_mxfp8.values.view(torch.uint8))
        assert torch.equal(sc_rows, expected_mxfp8.scale_rows.view(torch.uint8))
        assert torch.equal(sc_mma, expected_mma)

    if not emit_bf16 and pack_cols * 2 > hidden + hidden // 32:
        # Poison a matching-size cached allocation so deterministic alignment-tail zeroing is
        # verified against dirty memory (emit_bf16_with_mxfp8=False enables ZERO_TAIL=True;
        # emit_bf16_with_mxfp8=True delegates tail zeroing to write_extra_into_packed_mxfp8).
        poison = torch.full((rows, pack_cols * 2), 0xA5, dtype=torch.uint8, device=dev)
        del poison
        _, raw_packed = gate_pack.call_mxfp8_packed(src, norm, pack_bf16_cols=pack_cols)
        tail_start = hidden + hidden // 32
        assert torch.equal(
            raw_packed.view(torch.uint8)[:, tail_start:],
            torch.zeros((rows, pack_cols * 2 - tail_start), dtype=torch.uint8, device=dev),
        )

    if rows == 130 and hidden == 2560 and not emit_bf16:
        # Verify +/-Inf overflow saturates to +/-448.0 with ue8m0==254 (no 0.0f inv_scale NaN),
        # and NaN does not wrap exponent to ue8m0==1. Gate g0 = sigmoid(src @ weight[:32].T) is
        # strictly positive so g0 * (+/-Inf) preserves sign without 0 * Inf = NaN underflow.
        g0 = torch.sigmoid((src[:2].float() @ weight[:32].float().T).bfloat16().float()).bfloat16()
        assert (g0 > 0).all()
        norm_edge = norm.clone()
        norm_edge[0, :32] = float("inf")
        norm_edge[1, :32] = float("-inf")
        norm_edge[2, :32] = float("nan")
        _, edge_packed = gate_pack.call_mxfp8_packed(src, norm_edge, pack_bf16_cols=pack_cols)
        edge_vals, edge_sc, _ = unpack_mxfp8_to_encoded_bases(edge_packed, hidden=hidden)
        assert int(edge_sc[0, 0, 0].item()) == 254
        assert int(edge_sc[0, 1, 0].item()) == 254
        assert int(edge_sc[0, 2, 0].item()) == 254
        assert torch.equal(edge_vals[0, :32].float(), torch.full((32,), 448.0, device=dev))
        assert torch.equal(edge_vals[1, :32].float(), torch.full((32,), -448.0, device=dev))

    compiled = torch.compile(run_pipeline, fullgraph=True)
    _assert_matches(compiled(src, norm, extra), _ref_triton_bf16(src, norm), extra)

    # Verify CUDA graph capture + 2x replay with mutated inputs, poisoned outputs, and zero steady-state allocs.
    src_buf = src.clone()
    norm_buf = norm.clone()
    extra_buf = extra.clone()
    stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(stream):
        _ = compiled(src_buf, norm_buf, extra_buf)
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                g_res = compiled(src_buf, norm_buf, extra_buf)
        stream.synchronize()

        for step in range(2):
            step_gen = torch.Generator(device="cpu").manual_seed(1700 + rows + pack_cols + hidden + step * 37)
            src_buf.copy_((torch.randn((rows, rank), generator=step_gen) * 0.3).bfloat16().to(dev))
            norm_buf.copy_((torch.randn((rows, streams * hidden), generator=step_gen) * 0.4).bfloat16().to(dev))
            extra_buf.copy_((torch.randn((rows, extra_cols), generator=step_gen) * 0.25).bfloat16().to(dev))
            for tensor in g_res:
                tensor.view(torch.uint8).zero_()
            torch.cuda.synchronize(dev)
            mem_before = torch.cuda.memory_allocated(dev)
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            assert torch.cuda.memory_allocated(dev) == mem_before
            _assert_matches(g_res, _ref_triton_bf16(src_buf, norm_buf), extra_buf)
    finally:
        stream.synchronize()
        graph.reset()


def test_packed_a4_route_columns_validation():
    assert packed_a4_route_columns(2560, 10) == 768
    assert packed_a4_route_columns(2048, 8) == 608
    assert packed_a4_route_columns(2560, 9) == 768
    assert packed_a4_route_columns(2560, 1) == 736
    for hidden, top_k in ((0, 10), (32, 10), (2560, 0), (2560, -2), (2560, True), (True, 8)):
        with pytest.raises(ValueError):
            packed_a4_route_columns(hidden, top_k)


def test_row_shard_pack_fail_closed_validation():
    rows, hidden, extra_cols, top_k = 8, 2560, 96, 10
    total_mxfp8 = packed_mxfp8_columns(hidden, extra_bf16_cols=extra_cols)
    packed = torch.zeros((rows, total_mxfp8), dtype=torch.bfloat16)
    extra = torch.zeros((rows, extra_cols), dtype=torch.bfloat16)

    # write_extra_into_packed_mxfp8 rejections.
    with pytest.raises(ValueError):
        write_extra_into_packed_mxfp8(packed[0], extra, hidden=hidden)
    with pytest.raises(ValueError):
        write_extra_into_packed_mxfp8(packed, torch.zeros((rows, 0), dtype=torch.bfloat16), hidden=hidden)
    with pytest.raises(ValueError):
        write_extra_into_packed_mxfp8(packed.t().contiguous().t(), extra, hidden=hidden)
    with pytest.raises(ValueError):
        write_extra_into_packed_mxfp8(packed.float(), extra, hidden=hidden)
    with pytest.raises(ValueError):
        write_extra_into_packed_mxfp8(packed, extra.t().contiguous().t(), hidden=hidden)
    with pytest.raises(ValueError):
        write_extra_into_packed_mxfp8(packed, extra.float(), hidden=hidden)
    with pytest.raises(ValueError):
        write_extra_into_packed_mxfp8(packed, extra[:-1], hidden=hidden)

    # unpack_mxfp8_to_encoded_bases rejections.
    with pytest.raises(ValueError):
        unpack_mxfp8_to_encoded_bases(packed.t().contiguous().t(), hidden=hidden, extra_bf16_cols=extra_cols)
    with pytest.raises(ValueError):
        unpack_mxfp8_to_encoded_bases(packed.float(), hidden=hidden, extra_bf16_cols=extra_cols)
    with pytest.raises(ValueError):
        unpack_mxfp8_to_encoded_bases(
            packed, hidden=hidden, extra_bf16_cols=extra_cols, extra_slice_cols=3,
            extra_col_offset_i32=torch.tensor([0], dtype=torch.int32),
        )
    with pytest.raises(ValueError):
        unpack_mxfp8_to_encoded_bases(
            packed, hidden=hidden, extra_bf16_cols=extra_cols, extra_slice_cols=extra_cols + 2,
            extra_col_offset_i32=torch.tensor([0], dtype=torch.int32),
        )
    with pytest.raises(ValueError):
        unpack_mxfp8_to_encoded_bases(
            packed, hidden=hidden, extra_bf16_cols=extra_cols, extra_slice_cols=48,
            extra_col_offset_i32=None,
        )

    # pack_a4_routes / unpack_a4_routes rejections.
    x_q = torch.zeros((rows, hidden // 8), dtype=torch.int32)
    x_sf = torch.zeros((rows, hidden // 64), dtype=torch.int32)
    ids = torch.zeros((rows, top_k), dtype=torch.int32)
    wts = torch.zeros((rows, top_k), dtype=torch.float32)
    with pytest.raises(ValueError):
        pack_a4_routes(x_q.t().contiguous().t(), x_sf, ids, wts)
    with pytest.raises(ValueError):
        pack_a4_routes(x_q.long(), x_sf, ids, wts)
    with pytest.raises(ValueError):
        pack_a4_routes(x_q, x_sf.t().contiguous().t(), ids, wts)
    with pytest.raises(ValueError):
        pack_a4_routes(x_q, x_sf[:, :-1].contiguous(), ids, wts)
    with pytest.raises(ValueError):
        pack_a4_routes(x_q, x_sf, ids.long(), wts)
    with pytest.raises(ValueError):
        pack_a4_routes(x_q, x_sf, ids[:-1], wts)
    with pytest.raises(ValueError):
        pack_a4_routes(x_q, x_sf, ids, wts.bfloat16())
    with pytest.raises(ValueError):
        pack_a4_routes(x_q, x_sf, ids, wts.t().contiguous().t())

    a4_packed = pack_a4_routes(x_q, x_sf, ids, wts)
    with pytest.raises(ValueError):
        unpack_a4_routes(a4_packed.t().contiguous().t(), hidden=hidden, top_k=top_k)
    with pytest.raises(ValueError):
        unpack_a4_routes(a4_packed.float(), hidden=hidden, top_k=top_k)
    with pytest.raises(ValueError):
        unpack_a4_routes(a4_packed[:, :-2].contiguous(), hidden=hidden, top_k=top_k)


def test_routed_experts_a4_prequant_fail_closed_validation():
    from hyperflare_recipes.components.moe import PreparedRoutedExperts

    rows, hidden, top_k = 16, 2560, 10
    src = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    x_q = torch.zeros((rows, hidden // 8), dtype=torch.int32)
    x_sf = torch.zeros((rows, hidden // 64), dtype=torch.int32)
    ids = torch.zeros((rows, top_k), dtype=torch.int32)
    wts = torch.zeros((rows, top_k), dtype=torch.float32)

    def make_stub(*, output=None, accepts=True):
        stub = object.__new__(PreparedRoutedExperts)
        stub.output = output
        stub.accepts_prequant_a4 = accepts
        stub.hidden_size = hidden
        stub.top_k = top_k
        stub.output_layout = ((rows, hidden), (hidden, 1), torch.bfloat16)
        stub.workspace_nbytes = 64
        stub.scale_inputs = []
        stub.scale_layouts = ()
        stub.plan = SimpleNamespace(handle=0)
        return stub

    # accepts_prequant_a4=False or non-functional output is not None raises RuntimeError.
    for stub in (make_stub(accepts=False), make_stub(output=src)):
        with pytest.raises(RuntimeError):
            stub.a4_quant_shard(src)
        with pytest.raises(RuntimeError):
            stub.call_a4_prequant(x_q, x_sf, ids, wts)

    # a4_quant_shard input validation.
    stub = make_stub()
    with pytest.raises(ValueError):
        stub.a4_quant_shard(src.float())
    with pytest.raises(ValueError):
        stub.a4_quant_shard(src[:, :-64].contiguous())
    with pytest.raises(ValueError):
        stub.a4_quant_shard(src.t().contiguous().t())

    # call_a4_prequant input validation (shape, dtype, contiguity, cross-device).
    with pytest.raises(ValueError):
        stub.call_a4_prequant(x_q.long(), x_sf, ids, wts)
    with pytest.raises(ValueError):
        stub.call_a4_prequant(x_q.t().contiguous().t(), x_sf, ids, wts)
    with pytest.raises(ValueError):
        stub.call_a4_prequant(x_q, x_sf.long(), ids, wts)
    with pytest.raises(ValueError):
        stub.call_a4_prequant(x_q, x_sf.to("meta"), ids, wts)
    with pytest.raises(ValueError):
        stub.call_a4_prequant(x_q, x_sf, ids.long(), wts)
    with pytest.raises(ValueError):
        stub.call_a4_prequant(x_q, x_sf, ids[:, :-1].contiguous(), wts[:, :-1].contiguous())
    with pytest.raises(ValueError):
        stub.call_a4_prequant(x_q, x_sf, ids.to("meta"), wts)
    with pytest.raises(ValueError):
        stub.call_a4_prequant(x_q, x_sf, ids, wts.bfloat16())
    with pytest.raises(ValueError):
        stub.call_a4_prequant(x_q, x_sf, ids, wts.t().contiguous().t())
    with pytest.raises(ValueError):
        stub.call_a4_prequant(x_q, x_sf, ids, wts.to("meta"))


@pytest.mark.parametrize(
    "hidden,top_k,expected_cols,num_experts",
    [(2560, 10, 768, 512), (2048, 8, 608, 256), (2560, 9, 768, 512)],
)
@pytest.mark.parametrize("rows", [0, 37, 130])
def test_pack_unpack_a4_routes_cpu_bit_exact(rows, hidden, top_k, expected_cols, num_experts):
    gen = torch.Generator(device="cpu").manual_seed(777 + rows + hidden + top_k)
    x_q = torch.randint(-2**31, 2**31 - 1, (rows, hidden // 8), generator=gen, dtype=torch.int32)
    x_sf = torch.randint(-2**31, 2**31 - 1, (rows, hidden // 64), generator=gen, dtype=torch.int32)
    ids = torch.randint(0, num_experts, (rows, top_k), generator=gen, dtype=torch.int32)
    if rows > 0:
        ids[-1].fill_(-1)
    wts = torch.randn((rows, top_k), generator=gen, dtype=torch.float32)

    packed = pack_a4_routes(x_q, x_sf, ids, wts)
    assert packed.shape == (rows, expected_cols)
    assert packed.dtype is torch.bfloat16
    assert packed.is_contiguous()
    used_i32 = hidden // 8 + hidden // 64 + 2 * top_k
    total_i32 = expected_cols // 2
    if rows > 0 and total_i32 > used_i32:
        # Trailing alignment words are deterministically zeroed.
        assert torch.equal(
            packed.view(torch.int32)[:, used_i32:],
            torch.zeros((rows, total_i32 - used_i32), dtype=torch.int32),
        )
    out_q, out_sf, out_ids, out_wts = unpack_a4_routes(packed, hidden=hidden, top_k=top_k)
    assert torch.equal(out_q, x_q)
    assert torch.equal(out_sf, x_sf)
    assert torch.equal(out_ids, ids)
    assert torch.equal(out_wts.view(torch.int32), wts.view(torch.int32))


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize(
    "hidden,top_k,expected_cols,num_experts",
    [(2560, 10, 768, 512), (2048, 8, 608, 256)],
)
@pytest.mark.parametrize("rows", [0, 130, 1024, 2048])
def test_pack_unpack_a4_routes_cuda_bit_exact_and_graph_replay(
    rows, hidden, top_k, expected_cols, num_experts
):
    dev = _require_cuda()
    gen = torch.Generator(device="cpu").manual_seed(888 + rows + hidden)
    x_q_cpu = torch.randint(-2**31, 2**31 - 1, (rows, hidden // 8), generator=gen, dtype=torch.int32)
    x_sf_cpu = torch.randint(-2**31, 2**31 - 1, (rows, hidden // 64), generator=gen, dtype=torch.int32)
    ids_cpu = torch.randint(0, num_experts, (rows, top_k), generator=gen, dtype=torch.int32)
    wts_cpu = torch.randn((rows, top_k), generator=gen, dtype=torch.float32)
    if rows > 0:
        ids_cpu[0, 0] = -1
        wts_cpu[0, 0] = -0.0

    ref_packed = pack_a4_routes(x_q_cpu, x_sf_cpu, ids_cpu, wts_cpu)
    x_q, x_sf, ids, wts = x_q_cpu.to(dev), x_sf_cpu.to(dev), ids_cpu.to(dev), wts_cpu.to(dev)

    if rows == 0:
        packed_empty = pack_a4_routes(x_q, x_sf, ids, wts)
        assert packed_empty.shape == (0, expected_cols)
        eq, esf, ei, ew = unpack_a4_routes(packed_empty, hidden=hidden, top_k=top_k)
        assert (eq.shape, esf.shape, ei.shape, ew.shape) == (
            (0, hidden // 8),
            (0, hidden // 64),
            (0, top_k),
            (0, top_k),
        )
        return

    # Verify odd-row contiguous slices (e.g. top_k=10 -> 40B stride -> 8B pointer offset).
    if rows == 130:
        p_slice = pack_a4_routes(x_q[1:], x_sf[1:], ids[1:], wts[1:])
        uq, usf, ui, uw = unpack_a4_routes(p_slice, hidden=hidden, top_k=top_k)
        assert torch.equal(uq, x_q[1:])
        assert torch.equal(usf, x_sf[1:])
        assert torch.equal(ui, ids[1:])
        assert torch.equal(uw.view(torch.int32), wts[1:].view(torch.int32))

    def roundtrip(q, sf, i, w):
        packed = pack_a4_routes(q, sf, i, w)
        return (packed, *unpack_a4_routes(packed, hidden=hidden, top_k=top_k))

    compiled = torch.compile(roundtrip, fullgraph=True)
    packed, out_q, out_sf, out_ids, out_wts = compiled(x_q, x_sf, ids, wts)
    assert packed.shape == (rows, expected_cols)
    assert torch.equal(packed.cpu().view(torch.uint16), ref_packed.view(torch.uint16))
    assert torch.equal(out_q, x_q)
    assert torch.equal(out_sf, x_sf)
    assert torch.equal(out_ids, ids)
    assert torch.equal(out_wts.view(torch.int32), wts.view(torch.int32))

    # Verify CUDA graph capture + 2x replay with mutated inputs, poisoned outputs, and zero steady-state allocs.
    q_buf, sf_buf, ids_buf, wts_buf = x_q.clone(), x_sf.clone(), ids.clone(), wts.clone()
    stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(stream):
        _ = compiled(q_buf, sf_buf, ids_buf, wts_buf)
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                g_packed, g_q, g_sf, g_ids, g_wts = compiled(q_buf, sf_buf, ids_buf, wts_buf)
        stream.synchronize()

        for step in range(2):
            sg = torch.Generator(device="cpu").manual_seed(2100 + rows + hidden + step * 53)
            nq = torch.randint(-2**31, 2**31 - 1, (rows, hidden // 8), generator=sg, dtype=torch.int32)
            nsf = torch.randint(-2**31, 2**31 - 1, (rows, hidden // 64), generator=sg, dtype=torch.int32)
            ni = torch.randint(0, num_experts, (rows, top_k), generator=sg, dtype=torch.int32)
            nw = torch.randn((rows, top_k), generator=sg, dtype=torch.float32)
            q_buf.copy_(nq.to(dev))
            sf_buf.copy_(nsf.to(dev))
            ids_buf.copy_(ni.to(dev))
            wts_buf.copy_(nw.to(dev))
            for tensor in (g_packed, g_q, g_sf, g_ids, g_wts):
                tensor.view(torch.uint8).zero_()
            torch.cuda.synchronize(dev)
            mem_before = torch.cuda.memory_allocated(dev)
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            assert torch.cuda.memory_allocated(dev) == mem_before
            expected_packed = pack_a4_routes(nq, nsf, ni, nw)
            assert torch.equal(g_packed.cpu().view(torch.uint16), expected_packed.view(torch.uint16))
            assert torch.equal(g_q, q_buf)
            assert torch.equal(g_sf, sf_buf)
            assert torch.equal(g_ids, ids_buf)
            assert torch.equal(g_wts.view(torch.int32), wts_buf.view(torch.int32))
    finally:
        stream.synchronize()
        graph.reset()


def test_unpack_mxfp8_kernels_sm120_ptx_v4_and_evict_first():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile
    from hyperflare_recipes.components import row_shard_pack as rsp

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    target = GPUTarget("cuda", 120, 32)
    hidden = 2560
    h_i32 = hidden // 4
    k_tiles = hidden // 128
    kt_pow2 = triton.next_power_of_2(k_tiles)

    div16_attrs = {
        (0,): [["tt.divisibility", 16]],
        (1,): [["tt.divisibility", 16]],
        (2,): [["tt.divisibility", 16]],
        (3,): [["tt.divisibility", 16]],
    }
    base_total_i32 = packed_mxfp8_columns(hidden) // 2
    base_ptx = triton_compile(
        ASTSource(
            fn=rsp._unpack_mxfp8_to_bases_kernel.fn,
            signature={
                "PACKED": "*i32",
                "A_VALUES": "*i32",
                "SCALE_ROWS": "*i32",
                "SCALE_MMA": "*i32",
            },
            constexprs={
                "ROWS": 130,
                "H_I32": h_i32,
                "K_TILES": k_tiles,
                "K_TILES_POW2": kt_pow2,
                "TOTAL_I32": base_total_i32,
            },
            attrs=div16_attrs,
        ),
        target=target,
        options={"num_warps": 4},
    ).asm["ptx"]

    extra_cols, slice_cols = 96, 48
    extra_total_i32 = packed_mxfp8_columns(hidden, extra_bf16_cols=extra_cols) // 2
    extra_ptx = triton_compile(
        ASTSource(
            fn=rsp._unpack_mxfp8_extra_to_bases_kernel.fn,
            signature={
                "PACKED": "*i32",
                "A_VALUES": "*i32",
                "SCALE_ROWS": "*i32",
                "SCALE_MMA": "*i32",
                "EXTRA_OUT": "*i32",
                "EXTRA_COL_OFF_I32_PTR": "*i32",
            },
            constexprs={
                "ROWS": 130,
                "H_I32": h_i32,
                "K_TILES": k_tiles,
                "K_TILES_POW2": kt_pow2,
                "EXTRA_BF16_I32": extra_cols // 2,
                "EXTRA_SLICE_I32": slice_cols // 2,
                "EXTRA_SLICE_POW2": triton.next_power_of_2(slice_cols // 2),
                "TOTAL_I32": extra_total_i32,
            },
            attrs=div16_attrs,
        ),
        target=target,
        options={"num_warps": 4},
    ).asm["ptx"]

    for tag, ptx in (("base", base_ptx), ("extra", extra_ptx)):
        lines = ptx.splitlines()
        v4_evict_loads = [
            line
            for line in lines
            if "ld.global" in line
            and "v4." in line
            and ("evict_first" in line or "L2::cache_hint" in line or ".cs" in line)
        ]
        v4_wb_stores = [
            line
            for line in lines
            if "st.global" in line
            and "v4." in line
            and "evict_first" not in line
            and "L2::cache_hint" not in line
            and ".cs" not in line
        ]
        v4_evict_stores = [
            line
            for line in lines
            if "st.global" in line
            and "v4." in line
            and ("evict_first" in line or "L2::cache_hint" in line or ".cs" in line)
        ]
        assert len(v4_evict_loads) >= 1, f"{tag}: expected 128-bit streaming PACKED loads"
        assert len(v4_wb_stores) >= 1, f"{tag}: expected 128-bit write-back A_VALUES stores"
        assert len(v4_evict_stores) == 0, f"{tag}: live 128-bit A_VALUES stores must stay write-back"
        assert any(
            "st.global" in line and ("evict_first" in line or "L2::cache_hint" in line or ".cs" in line)
            for line in lines
        ), f"{tag}: expected evict_first on dead pad-row 0x7F7F7F7F SCALE_MMA store"


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1",
)
def test_unpack_mxfp8_kernels_cuda_sass_128bit_evict_first_and_parity():
    from pathlib import Path
    import re
    import shutil
    import subprocess
    import tempfile
    import triton
    from hyperflare_recipes.components import row_shard_pack as rsp

    dev = _require_cuda()
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        for cand in sorted(Path("/usr/local").glob("cuda*/bin/cuobjdump"), reverse=True):
            if cand.is_file():
                cuobjdump = str(cand)
                break

    hidden, rows = 2560, 130
    padded_rows = ((rows + 127) // 128) * 128
    h_i32 = hidden // 4
    k_tiles = hidden // 128
    kt_pow2 = triton.next_power_of_2(k_tiles)
    gen = torch.Generator(device="cpu").manual_seed(2701)
    a_vals = (torch.randn((rows, hidden), generator=gen) * 2.0).to(torch.float8_e4m3fn)
    a_scales = torch.randint(100, 150, (rows, hidden // 32), generator=gen, dtype=torch.uint8)

    # 1. Base unpack kernel
    packed_cpu = _populate_packed_mxfp8(a_vals, a_scales)
    ref_v, ref_sr, ref_sm = unpack_mxfp8_to_encoded_bases(packed_cpu, hidden=hidden)
    packed_gpu = packed_cpu.to(dev)
    v_gpu, sr_gpu, sm_gpu = unpack_mxfp8_to_encoded_bases(packed_gpu, hidden=hidden)
    assert torch.equal(v_gpu.cpu().view(torch.uint8), ref_v.view(torch.uint8))
    assert torch.equal(sr_gpu.cpu(), ref_sr)
    assert torch.equal(sm_gpu.cpu(), ref_sm)

    # 2. Extra unpack kernel
    extra_cols, slice_cols = 96, 48
    extra_cpu = (torch.randn((rows, extra_cols), generator=gen) * 0.5).bfloat16()
    packed_ex_cpu = _populate_packed_mxfp8(a_vals, a_scales, extra_cols=extra_cols)
    write_extra_into_packed_mxfp8(packed_ex_cpu, extra_cpu, hidden=hidden)
    off_cpu = torch.tensor([slice_cols // 2], dtype=torch.int32)
    (ref_ev, ref_esr, ref_esm), ref_ex = unpack_mxfp8_to_encoded_bases(
        packed_ex_cpu,
        hidden=hidden,
        extra_bf16_cols=extra_cols,
        extra_slice_cols=slice_cols,
        extra_col_offset_i32=off_cpu,
    )
    (ev_gpu, esr_gpu, esm_gpu), ex_gpu = unpack_mxfp8_to_encoded_bases(
        packed_ex_cpu.to(dev),
        hidden=hidden,
        extra_bf16_cols=extra_cols,
        extra_slice_cols=slice_cols,
        extra_col_offset_i32=off_cpu.to(dev),
    )
    assert torch.equal(ev_gpu.cpu().view(torch.uint8), ref_ev.view(torch.uint8))
    assert torch.equal(esr_gpu.cpu(), ref_esr)
    assert torch.equal(esm_gpu.cpu(), ref_esm)
    assert torch.equal(ex_gpu.cpu().view(torch.uint16), ref_ex.view(torch.uint16))

    if cuobjdump is None:
        return

    c_base = rsp._unpack_mxfp8_to_bases_kernel.fn[(padded_rows,)](
        packed_gpu.view(torch.int32),
        v_gpu.view(torch.int32),
        sr_gpu.view(torch.int32),
        sm_gpu.view(torch.int32),
        rows,
        h_i32,
        k_tiles,
        kt_pow2,
        packed_gpu.shape[1] // 2,
        num_warps=4,
    )
    c_extra = rsp._unpack_mxfp8_extra_to_bases_kernel.fn[(padded_rows,)](
        packed_ex_cpu.to(dev).view(torch.int32),
        ev_gpu.view(torch.int32),
        esr_gpu.view(torch.int32),
        esm_gpu.view(torch.int32),
        ex_gpu.view(torch.int32),
        off_cpu.to(dev),
        rows,
        h_i32,
        k_tiles,
        kt_pow2,
        extra_cols // 2,
        slice_cols // 2,
        triton.next_power_of_2(slice_cols // 2),
        packed_ex_cpu.shape[1] // 2,
        num_warps=4,
    )
    torch.cuda.synchronize(dev)

    for tag, compiled in (("base", c_base), ("extra", c_extra)):
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
            tf.write(compiled.asm["cubin"])
            cpath = tf.name
        try:
            res = subprocess.check_output([cuobjdump, "--dump-resource-usage", cpath], text=True)
            sass = subprocess.check_output([cuobjdump, "--dump-sass", cpath], text=True)
        finally:
            Path(cpath).unlink(missing_ok=True)
        stack = int(re.search(r"STACK:(\d+)", res).group(1))
        opcodes = [m.group(1) for line in sass.splitlines() if (m := re.search(r"\*/\s*([A-Z0-9_.]+)", line))]
        ldg128_ef = sum(op.startswith("LDG.E") and ".128" in op and ".EF" in op for op in opcodes)
        stg128_wb = sum(op.startswith("STG.E") and ".128" in op and ".EF" not in op for op in opcodes)
        stg128_ef = sum(op.startswith("STG.E") and ".128" in op and ".EF" in op for op in opcodes)
        assert stack == 0, f"{tag}: {res}"
        assert ldg128_ef > 0, f"{tag}: expected 128-bit streaming LDG.E*.EF"
        assert stg128_wb > 0, f"{tag}: expected 128-bit write-back STG.E*.128"
        assert stg128_ef == 0, f"{tag}: live 128-bit A_VALUES stores must stay write-back"
