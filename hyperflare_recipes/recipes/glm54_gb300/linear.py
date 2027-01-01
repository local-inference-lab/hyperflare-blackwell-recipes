# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 MXFP8 and BF16 linear projection wrappers for GLM-5.4.

Quantizes BF16 weights at load time to 128-row-padded Blackwell MXFP8 (E4M3FN weights +
128x4 swizzled E8M0 scales) and dispatches zero-allocation GEMMs through FlashInfer's
low-latency CuTe-DSL and CUTLASS MXFP8 runners across decode (M=1..8) and prefill (M=64..8192).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
import flashinfer
from flashinfer import SfLayout
from flashinfer.gemm import gemm_base, mm_bf16, mm_mxfp8
from flashinfer.quantization.fp8_quantization import gen_mxfp8_quantization_sm100_module

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor


def swizzled_mxfp8_scale_bytes(rows: int, cols: int) -> int:
    """Return total swizzled 128x4 MXFP8 activation scale bytes for ``[rows, cols]``."""
    if cols % 32 != 0:
        raise ValueError(f"MXFP8 requires cols divisible by 32, got {cols}")
    return ((rows + 127) // 128) * (((cols // 32) + 3) // 4) * 512


@lru_cache(maxsize=4)
def _mxfp8_quant_module():
    return gen_mxfp8_quantization_sm100_module().build_and_load()


@lru_cache(maxsize=8)
def _ll_mxfp8_runner(device_index: int):
    major, minor = torch.cuda.get_device_capability(device_index)
    return gemm_base._cutedsl_low_latency_blockscaled_gemm_runner(major * 10 + minor, True)


@lru_cache(maxsize=8)
def _cd_mxfp8_runner(device_index: int):
    major, minor = torch.cuda.get_device_capability(device_index)
    return gemm_base._cute_dsl_gemm_mxfp8_runner(major, minor, True, torch.bfloat16)


@lru_cache(maxsize=8)
def _cutlass_mxfp8_runner(device_index: int):
    major, _ = torch.cuda.get_device_capability(device_index)
    return gemm_base.get_cutlass_mxfp8_gemm_module(major).cutlass_mxfp8_gemm_runner()


_CUTLASS_TACTIC_CACHE: dict[tuple[int, int, int, int], int] = {}


def _select_cutlass_mxfp8_tactic(
    runner,
    inputs: list,
    dev_idx: int,
    m: int,
    n_pad: int,
    k: int,
) -> int:
    """Select and cache the fastest CUTLASS MXFP8 tactic per ``(M, N, K)`` during pre-capture warmup."""
    key = (dev_idx, m, n_pad, k)
    cached = _CUTLASS_TACTIC_CACHE.get(key)
    if cached is not None:
        return cached
    if m < 256 or torch.cuda.is_current_stream_capturing():
        return -1
    try:
        tactics = runner.get_valid_tactics(inputs, None)
    except Exception:
        _CUTLASS_TACTIC_CACHE[key] = -1
        return -1
    if not tactics:
        _CUTLASS_TACTIC_CACHE[key] = -1
        return -1
    stream = torch.cuda.current_stream(dev_idx)
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    best_tac = -1
    best_ms = float("inf")
    for tac in (-1, *tactics[:24]):
        try:
            runner(inputs=inputs, tactic=tac)
            stream.synchronize()
            s_ev.record(stream)
            for _ in range(3):
                runner(inputs=inputs, tactic=tac)
            e_ev.record(stream)
            stream.synchronize()
            ms = s_ev.elapsed_time(e_ev) / 3.0
            if ms < best_ms:
                best_ms = ms
                best_tac = int(tac)
        except Exception:
            pass
    _CUTLASS_TACTIC_CACHE[key] = best_tac
    return best_tac


@weight_container(("weight", "scale"))
@dataclass(frozen=True)
class Mxfp8Weight:
    """128-row-padded SM103 MXFP8 linear weight (``[out_padded, in_features]`` E4M3FN + swizzled E8M0)."""

    weight: torch.Tensor  # [out_padded, in_features] float8_e4m3fn
    scale: torch.Tensor  # flat uint8 swizzled 128x4 scales
    out_features: int
    in_features: int

    @property
    def out_padded(self) -> int:
        return int(self.weight.shape[0])

    @property
    def device(self) -> torch.device:
        return self.weight.device

    @classmethod
    def from_bf16(
        cls,
        weight_bf16: torch.Tensor,
        *,
        use_persistent: bool = False,
    ) -> Mxfp8Weight:
        if weight_bf16.ndim != 2 or weight_bf16.shape[1] % 32 != 0:
            raise ValueError(f"Mxfp8Weight requires 2D weight with K % 32 == 0, got {tuple(weight_bf16.shape)}")
        n, k = int(weight_bf16.shape[0]), int(weight_bf16.shape[1])
        n_pad = ((n + 127) // 128) * 128
        if n_pad != n:
            padded = torch.zeros((n_pad, k), dtype=torch.bfloat16, device=weight_bf16.device)
            padded[:n].copy_(weight_bf16)
            src = padded
        else:
            src = weight_bf16.contiguous()
        w_q, w_sf = flashinfer.mxfp8_quantize(src, is_sf_swizzled_layout=True)
        w_q = w_q.contiguous()
        w_sf_u8 = w_sf.view(torch.uint8).contiguous()
        if use_persistent:
            w_q = persistent_copy(w_q)
            w_sf_u8 = persistent_copy(w_sf_u8)
            record_numeric_tensor(w_q)
            record_numeric_tensor(w_sf_u8)
        return cls(weight=w_q, scale=w_sf_u8, out_features=n, in_features=k)


LinearWeight = Mxfp8Weight | torch.Tensor


def quantize_activation_mxfp8_into(
    x_bf16: torch.Tensor,
    act_q: torch.Tensor,
    act_sf: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``x_bf16 [M, K]`` into caller-owned ``act_q [M, K]`` FP8 + ``act_sf`` swizzled uint8."""
    m, k = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    sf_bytes = swizzled_mxfp8_scale_bytes(m, k)
    aq = act_q[: m * k].view(torch.float8_e4m3fn).view(m, k)
    asf = act_sf[:sf_bytes]
    _mxfp8_quant_module().mxfp8_quantize(x_bf16, aq, asf, SfLayout.layout_128x4.value, 32, True)
    return aq, asf


def run_mxfp8_gemm_prequant(
    aq: torch.Tensor,
    asf: torch.Tensor,
    weight: Mxfp8Weight,
    out_padded: torch.Tensor,
    workspace: torch.Tensor,
) -> torch.Tensor:
    """Run zero-alloc SM103 MXFP8 GEMM from pre-quantized ``(aq, asf)`` into ``out_padded [M, out_padded]``."""
    m, k = int(aq.shape[0]), int(aq.shape[1])
    n_pad = weight.out_padded
    dev_idx = aq.device.index or 0
    out_view = out_padded[: m * n_pad].view(m, n_pad)
    w_t = weight.weight.T

    if m <= 64:
        # SM103 CuTe-DSL blockscaled MXFP8 runner beats low-latency (1.2x-3.8x) at M<=8
        # and beats CUTLASS (1.5x-4.1x) across M=16..64 on all GLM-5.4 and DFlash2 shapes.
        cd = _cd_mxfp8_runner(dev_idx)
        inputs = [aq, w_t, asf, weight.scale, torch.bfloat16, out_view, workspace]
        try:
            cd(inputs=inputs, tactic=-1)
            return out_view[:, : weight.out_features]
        except Exception:
            pass
        if m <= 8:
            ll = _ll_mxfp8_runner(dev_idx)
            try:
                ll(inputs=inputs, tactic=-1)
                return out_view[:, : weight.out_features]
            except Exception:
                pass

    # Larger M (prefill M > 64): CUTLASS / FlashInfer mm_mxfp8 with cached pre-capture tactic selection
    runner = _cutlass_mxfp8_runner(dev_idx)
    inputs = [aq, w_t, asf, weight.scale, torch.bfloat16, out_view, workspace]
    tactic = _select_cutlass_mxfp8_tactic(runner, inputs, dev_idx, m, n_pad, k)
    try:
        runner(inputs=inputs, tactic=tactic)
    except Exception:
        mm_mxfp8(aq, w_t, asf, weight.scale, out=out_view, out_dtype=torch.bfloat16)
    return out_view[:, : weight.out_features]


def run_linear_into(
    x_bf16: torch.Tensor,
    weight: LinearWeight,
    out: torch.Tensor,
    *,
    act_q: torch.Tensor,
    act_sf: torch.Tensor,
    out_pad_buf: torch.Tensor,
    workspace: torch.Tensor,
) -> torch.Tensor:
    """Project ``x_bf16 [M, K]`` through MXFP8 or BF16 ``weight`` into ``out [M, N]``."""
    m = int(x_bf16.shape[0])
    if isinstance(weight, Mxfp8Weight):
        aq, asf = quantize_activation_mxfp8_into(x_bf16, act_q, act_sf)
        if weight.out_padded == weight.out_features and out.is_contiguous():
            run_mxfp8_gemm_prequant(aq, asf, weight, out.view(-1), workspace)
            return out
        res = run_mxfp8_gemm_prequant(aq, asf, weight, out_pad_buf, workspace)
        out.copy_(res)
        return out

    # BF16 fallback path
    if m <= 8 and weight.shape[1] % 128 == 0 and weight.shape[0] % 16 == 0 and workspace.nbytes >= gemm_base.DEFAULT_WORKSPACE_SIZE:
        try:
            mm_bf16(x_bf16, weight.T, out=out, out_dtype=out.dtype, backend="cute-dsl", workspace_buffer=workspace, pdl=True)
            return out
        except Exception:
            pass
    torch.matmul(x_bf16, weight.T, out=out)
    return out
