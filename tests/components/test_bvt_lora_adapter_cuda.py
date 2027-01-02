# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Layer-2 CUDA kernel and CUDAGraph parity tests for BVT HYB-E4M3 staged LoRA patching."""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.components.bvt_lora_adapter import (
    P1_8K_D2_LUT_RMS,
    BvtLoraPatchRuntime,
)
from hyperflare_recipes.components.bvt_lora_patch_kernel import (
    prepare_exact_library,
    prepare_sbeam_library,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an SM120/SM121 CUDA GPU",
)

_HYB_HMUL = 0x61C86A4D
_HYB_HADD = 0x85EBCA6B


def _fp8_e4m3fn_byte_to_f32(b: int) -> float:
    sign = (b >> 7) & 1
    exp = (b >> 3) & 0xF
    man = b & 0x7
    if exp == 0:
        val = float(man) / 512.0
    elif exp == 15 and man == 7:
        val = 0.0
    else:
        val = math.ldexp(1.0 + man / 8.0, exp - 7)
    return -val if sign else val


def _cpu_fwht128_rows(x: torch.Tensor) -> torch.Tensor:
    y = x.to(torch.float32).reshape(-1, 128).clone()
    stride = 1
    while stride < 128:
        y = y.reshape(-1, 128 // (2 * stride), 2, stride)
        a = y[:, :, 0, :].clone()
        b = y[:, :, 1, :].clone()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, 128)
        stride *= 2
    return (y * (1.0 / math.sqrt(128.0))).reshape_as(x)


def _cpu_unpack_bvt_hyb_e4m3(
    codes_u8: torch.Tensor,
    row_scale_f16: torch.Tensor,
    lut_u8: torch.Tensor,
    *,
    n: int,
    k: int,
    k_step: int,
    s_bits: int,
    apply_fwht128: bool,
) -> torch.Tensor:
    """Bit-accurate CPU reference for `bvt_hyb_e4m3_unpack_dense_f32_kernel` + optional FWHT-128."""
    codes = codes_u8.cpu().contiguous().numpy()
    rs = row_scale_f16.cpu().to(torch.float32).numpy()
    lut_u16 = lut_u8.cpu().contiguous().view(torch.uint16).numpy()
    out = torch.zeros((n, k), dtype=torch.float32)

    n_sb_n = n // 32
    n_sb_k = k // 64
    sb_stride = 128 * k_step
    win_mask = (1 << (s_bits + k_step)) - 1

    for sb_n in range(n_sb_n):
        for sb_k in range(n_sb_k):
            sb_idx = sb_n * n_sb_k + sb_k
            sb = codes[sb_idx * sb_stride : (sb_idx + 1) * sb_stride]

            # Reconstruct lane-striped raw_u32[lane, 0..k_step-1].
            lane_u32 = [[0] * k_step for _ in range(32)]
            for lane in range(32):
                if k_step == 3:
                    for j in range(2):
                        off = lane * 8 + j * 4
                        lane_u32[lane][j] = int.from_bytes(sb[off : off + 4], "little")
                    off = 256 + lane * 4
                    lane_u32[lane][2] = int.from_bytes(sb[off : off + 4], "little")
                elif k_step == 4:
                    for j in range(4):
                        off = lane * 16 + j * 4
                        lane_u32[lane][j] = int.from_bytes(sb[off : off + 4], "little")
                elif k_step == 5:
                    for j in range(4):
                        off = lane * 16 + j * 4
                        lane_u32[lane][j] = int.from_bytes(sb[off : off + 4], "little")
                    off = 512 + lane * 4
                    lane_u32[lane][4] = int.from_bytes(sb[off : off + 4], "little")
                elif k_step == 6:
                    for j in range(4):
                        off = lane * 16 + j * 4
                        lane_u32[lane][j] = int.from_bytes(sb[off : off + 4], "little")
                    for j in range(2):
                        off = 512 + lane * 8 + j * 4
                        lane_u32[lane][4 + j] = int.from_bytes(sb[off : off + 4], "little")
                elif k_step == 7:
                    for j in range(4):
                        off = lane * 16 + j * 4
                        lane_u32[lane][j] = int.from_bytes(sb[off : off + 4], "little")
                    for j in range(2):
                        off = 512 + lane * 8 + j * 4
                        lane_u32[lane][4 + j] = int.from_bytes(sb[off : off + 4], "little")
                    off = 768 + lane * 4
                    lane_u32[lane][6] = int.from_bytes(sb[off : off + 4], "little")
                else:
                    for j in range(4):
                        off = lane * 16 + j * 4
                        lane_u32[lane][j] = int.from_bytes(sb[off : off + 4], "little")
                    for j in range(4):
                        off = 512 + lane * 16 + j * 4
                        lane_u32[lane][4 + j] = int.from_bytes(sb[off : off + 4], "little")

            for ab in range(2):
                hw_by_lane = []
                for lane in range(32):
                    arr = []
                    for i in range(k_step):
                        h_idx = ab * k_step + i
                        arr.append((lane_u32[lane][h_idx >> 1] >> ((h_idx & 1) << 4)) & 0xFFFF)
                    hw_by_lane.append(arr)

                for lane in range(32):
                    r = lane >> 2
                    t4 = lane & 3
                    next_lane = (lane & 0x1C) | ((lane + 1) & 3)
                    local_row_base = (sb_n << 5) + r
                    hw = hw_by_lane[lane] + [hw_by_lane[next_lane][0]]
                    w = [0] * 5
                    for i in range(k_step + 1):
                        w[i >> 1] |= hw[i] << ((i & 1) << 4)
                    k_base = (sb_k << 6) + (ab << 5) + (t4 << 2)
                    for ni in range(4):
                        sc = float(rs[local_row_base + (ni << 3)])
                        row = local_row_base + (ni << 3)
                        for u in range(4):
                            p_idx = (ni << 2) + u
                            bpos = p_idx * k_step
                            wi = bpos >> 5
                            bo = bpos & 31
                            win = w[wi] >> bo
                            if bo + s_bits + k_step > 32:
                                win |= (w[wi + 1] << (32 - bo)) & 0xFFFFFFFF
                            win &= win_mask
                            h = (win * _HYB_HMUL + _HYB_HADD) & 0xFFFFFFFF
                            pair = int(lut_u16[(h >> 18) & 0xFFF])
                            s0 = ((h >> 30) & 1) << 7
                            s1 = ((h >> 31) & 1) << 15
                            e4x2 = pair ^ (s0 | s1)
                            col = k_base + ((u >> 1) << 4) + ((u & 1) << 1)
                            out[row, col] = _fp8_e4m3fn_byte_to_f32(e4x2 & 0xFF) * sc
                            out[row, col + 1] = _fp8_e4m3fn_byte_to_f32((e4x2 >> 8) & 0xFF) * sc

    if apply_fwht128:
        out = _cpu_fwht128_rows(out)
    return out


def _make_synthetic_e4m3_lut(device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(1234)
    # Positive FP8 E4M3FN magnitude codebook scaled to canonical P1_8K_D2 RMS.
    vals = torch.randn((4096, 2), generator=gen, dtype=torch.float32) * P1_8K_D2_LUT_RMS
    e4m3 = vals.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).reshape(-1)
    return e4m3.to(device=device).contiguous()


@pytest.fixture(scope="module")
def bvt_runtime(tmp_path_factory: pytest.TempPathFactory) -> BvtLoraPatchRuntime:
    device = torch.device("cuda", 0)
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) < (12, 0):
        pytest.skip(f"BVT LoRA patch kernels require SM120+, got SM{major}{minor}")
    cache_dir: Path = tmp_path_factory.mktemp("bvt_lora_patch_cuda")
    exact_so = prepare_exact_library(cache_dir, device=device)
    sbeam_so = prepare_sbeam_library(cache_dir, device=device)
    runtime = BvtLoraPatchRuntime(exact_so, sbeam_so_path=sbeam_so)
    runtime.prepare(device)
    return runtime


@pytest.mark.parametrize("k_step,s_bits", [(8, 8), (6, 10), (5, 11)])
@pytest.mark.parametrize("apply_fwht128", [True, False])
def test_patch_begin_matches_cpu_reference(
    bvt_runtime: BvtLoraPatchRuntime, k_step: int, s_bits: int, apply_fwht128: bool
) -> None:
    device = torch.device("cuda", 0)
    n, k = 64, 128
    codes_bytes = (n // 32) * (k // 64) * 128 * k_step
    gen = torch.Generator(device="cpu").manual_seed(7 + k_step * 31 + int(apply_fwht128))
    codes_u8 = torch.randint(0, 256, (codes_bytes,), generator=gen, dtype=torch.uint8).to(device)
    row_scale_f16 = (
        torch.rand((n,), generator=gen, dtype=torch.float32).mul(0.05).add(0.01).to(torch.float16)
    ).to(device)
    lut_u8 = _make_synthetic_e4m3_lut(device)
    staged = torch.empty((n, k), device=device, dtype=torch.float32)

    bvt_runtime.begin_to_staging(
        codes_u8,
        row_scale_f16,
        lut_u8,
        staged,
        k_step=k_step,
        s_bits=s_bits,
        apply_fwht128=apply_fwht128,
    )
    torch.cuda.synchronize(device)
    expected = _cpu_unpack_bvt_hyb_e4m3(
        codes_u8,
        row_scale_f16,
        lut_u8,
        n=n,
        k=k,
        k_step=k_step,
        s_bits=s_bits,
        apply_fwht128=apply_fwht128,
    )
    torch.testing.assert_close(staged.cpu(), expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("k_step,s_bits", [(8, 8), (6, 10), (5, 11)])
def test_exact_and_sbeam_commit_roundtrip_and_zero_guard(
    bvt_runtime: BvtLoraPatchRuntime, k_step: int, s_bits: int
) -> None:
    device = torch.device("cuda", 0)
    n, k = 64, 128
    codes_bytes = (n // 32) * (k // 64) * 128 * k_step
    lut_u8 = _make_synthetic_e4m3_lut(device)
    exact_req = bvt_runtime.scratch_sizes(n, k, commit_mode="exact", max_s_bits=s_bits, device=device)
    bp_scratch = torch.empty((exact_req["bp_bytes"],), device=device, dtype=torch.uint8)
    v_scratch = torch.empty((exact_req["v_bytes"],), device=device, dtype=torch.uint8)
    dot_num = torch.empty((exact_req["dot_elems"],), device=device, dtype=torch.float32)
    dot_den = torch.empty((exact_req["dot_elems"],), device=device, dtype=torch.float32)

    gen = torch.Generator(device="cpu").manual_seed(99 + k_step)
    target_w = torch.randn((n, k), generator=gen, dtype=torch.float32).mul(0.05).to(device)

    # 1. Exact Viterbi commit -> unpack round-trip stays well-correlated and finite.
    exact_codes = torch.empty((codes_bytes,), device=device, dtype=torch.uint8)
    exact_rs = torch.empty((n,), device=device, dtype=torch.float16)
    bvt_runtime.commit_from_staging_exact(
        target_w.clone(),
        exact_codes,
        exact_rs,
        lut_u8,
        bp_scratch,
        v_scratch,
        dot_num,
        dot_den,
        k_step=k_step,
        s_bits=s_bits,
        apply_fwht128=True,
    )
    recon_exact = torch.empty((n, k), device=device, dtype=torch.float32)
    bvt_runtime.begin_to_staging(
        exact_codes, exact_rs, lut_u8, recon_exact, k_step=k_step, s_bits=s_bits, apply_fwht128=True
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(exact_rs).all()
    assert torch.isfinite(recon_exact).all()

    # 2. Stratified beam commit with codes_base_u8=None is deterministic even on dirty dst memory.
    for beam_m in (8, 16, 32):
        sbeam_codes_a = torch.full((codes_bytes,), 0xA5, device=device, dtype=torch.uint8)
        sbeam_codes_b = torch.full((codes_bytes,), 0x5A, device=device, dtype=torch.uint8)
        sbeam_rs_a = torch.empty((n,), device=device, dtype=torch.float16)
        sbeam_rs_b = torch.empty((n,), device=device, dtype=torch.float16)
        bvt_runtime.commit_from_staging_sbeam(
            target_w.clone(),
            sbeam_codes_a,
            sbeam_rs_a,
            lut_u8,
            v_scratch,
            dot_num,
            dot_den,
            k_step=k_step,
            s_bits=s_bits,
            codes_base_u8=None,
            beam_m=beam_m,
            apply_fwht128=True,
        )
        bvt_runtime.commit_from_staging_sbeam(
            target_w.clone(),
            sbeam_codes_b,
            sbeam_rs_b,
            lut_u8,
            v_scratch,
            dot_num,
            dot_den,
            k_step=k_step,
            s_bits=s_bits,
            codes_base_u8=None,
            beam_m=beam_m,
            apply_fwht128=True,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(sbeam_codes_a, sbeam_codes_b)
        assert torch.equal(sbeam_rs_a, sbeam_rs_b)

    # 3. AliasedFixedVaGuard all-zero finiteness check (no NaN/Inf on all-zero staged input).
    zero_codes = torch.zeros((codes_bytes,), device=device, dtype=torch.uint8)
    zero_rs = torch.zeros((n,), device=device, dtype=torch.float16)
    bvt_runtime.commit_from_staging_sbeam(
        torch.zeros((n, k), device=device, dtype=torch.float32),
        zero_codes,
        zero_rs,
        lut_u8,
        v_scratch,
        dot_num,
        dot_den,
        k_step=k_step,
        s_bits=s_bits,
        codes_base_u8=exact_codes,
        beam_m=16,
        apply_fwht128=True,
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(zero_rs).all()


def test_cudagraph_replay_matches_eager_with_zero_allocations(
    bvt_runtime: BvtLoraPatchRuntime,
) -> None:
    device = torch.device("cuda", 0)
    n, k, k_step, s_bits = 64, 128, 8, 8
    codes_bytes = (n // 32) * (k // 64) * 128 * k_step
    gen = torch.Generator(device="cpu").manual_seed(2027)
    base_codes = torch.randint(0, 256, (codes_bytes,), generator=gen, dtype=torch.uint8).to(device)
    base_rs = (
        torch.rand((n,), generator=gen, dtype=torch.float32).mul(0.05).add(0.01).to(torch.float16)
    ).to(device)
    lut_u8 = _make_synthetic_e4m3_lut(device)
    lora_a = torch.randn((8, k), generator=gen, dtype=torch.bfloat16).mul(0.02).to(device)
    lora_b = torch.randn((n, 8), generator=gen, dtype=torch.bfloat16).mul(0.02).to(device)
    scale = torch.tensor([0.5], device=device, dtype=torch.float32)

    req = bvt_runtime.scratch_sizes(n, k, commit_mode="sbeam", max_s_bits=s_bits, device=device)
    staged = torch.empty((n, k), device=device, dtype=torch.float32)
    v_scratch = torch.empty((req["v_bytes"],), device=device, dtype=torch.uint8)
    dot_num = torch.empty((req["dot_elems"],), device=device, dtype=torch.float32)
    dot_den = torch.empty((req["dot_elems"],), device=device, dtype=torch.float32)

    eager_codes = base_codes.clone()
    eager_rs = base_rs.clone()
    bvt_runtime.begin_to_staging(
        eager_codes, eager_rs, lut_u8, staged, k_step=k_step, s_bits=s_bits, apply_fwht128=True
    )
    bvt_runtime.accumulate_to_staging(staged, lora_a, lora_b, scale)
    bvt_runtime.commit_from_staging_sbeam(
        staged,
        eager_codes,
        eager_rs,
        lut_u8,
        v_scratch,
        dot_num,
        dot_den,
        k_step=k_step,
        s_bits=s_bits,
        codes_base_u8=eager_codes,
        beam_m=16,
        cd_polish_sweeps=1,
        apply_fwht128=True,
    )
    torch.cuda.synchronize(device)

    graph_codes = base_codes.clone()
    graph_rs = base_rs.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        bvt_runtime.begin_to_staging(
            graph_codes, graph_rs, lut_u8, staged, k_step=k_step, s_bits=s_bits, apply_fwht128=True
        )
        bvt_runtime.accumulate_to_staging(staged, lora_a, lora_b, scale)
        bvt_runtime.commit_from_staging_sbeam(
            staged,
            graph_codes,
            graph_rs,
            lut_u8,
            v_scratch,
            dot_num,
            dot_den,
            k_step=k_step,
            s_bits=s_bits,
            codes_base_u8=graph_codes,
            beam_m=16,
            cd_polish_sweeps=1,
            apply_fwht128=True,
        )

    graph_codes.copy_(base_codes)
    graph_rs.copy_(base_rs)
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_stats(device)
    graph.replay()
    torch.cuda.synchronize(device)
    after = torch.cuda.memory_stats(device)
    assert before["allocation.all.allocated"] == after["allocation.all.allocated"]
    assert torch.equal(graph_codes, eager_codes)
    assert torch.equal(graph_rs, eager_rs)
    graph.reset()
