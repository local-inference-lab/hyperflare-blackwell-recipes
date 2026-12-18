# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 per-shape autotuned BF16, MXFP8, and NVFP4 linear dispatchers for NemoChonk.

Caches the fastest measured backend/tactic per ``(rows, n, k, device_index)`` so
both low-M decode GEMVs and large-M prefill GEMMs hit GB300 hardware rooflines
without per-call heuristic mismatches or GPU allocations during CUDA graph replay.
"""

from __future__ import annotations

from functools import lru_cache

import torch
import triton
import triton.language as tl
from flashinfer.gemm import gemm_base, mm_bf16, mm_mxfp8
from triton.language.extra.cuda import libdevice

from ignition.preparation.triton import launch_triton, warmup_triton

from .weights import LinearWeight, swizzled_mxfp8_scale_shape


def _measure_us(fn, *, warmup: int = 3, iters: int = 12) -> float:
    """Measure pure GPU execution latency inside a CUDA graph (eliminating Python dispatch overhead)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    for _ in range(2):
        graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    del graph
    return start.elapsed_time(end) * 1000.0 / iters


@lru_cache(maxsize=8)
def _ws_bf16_runner(device_index: int):
    major, minor = torch.cuda.get_device_capability(device_index)
    return gemm_base._cute_dsl_warp_splitk_bf16_gemm_runner(major * 10 + minor, False)


@lru_cache(maxsize=8)
def _direct_bf16_runner(device_index: int):
    major, minor = torch.cuda.get_device_capability(device_index)
    return gemm_base._cute_dsl_direct_bf16_gemm_runner(major * 10 + minor, False)


@lru_cache(maxsize=8)
def _ll_mxfp8_runner(device_index: int):
    major, minor = torch.cuda.get_device_capability(device_index)
    return gemm_base._cutedsl_low_latency_blockscaled_gemm_runner(major * 10 + minor, True)


@lru_cache(maxsize=8)
def _cd_mxfp8_runner(device_index: int):
    major, minor = torch.cuda.get_device_capability(device_index)
    return gemm_base._cute_dsl_gemm_mxfp8_runner(major, minor, True, torch.bfloat16)


@lru_cache(maxsize=8)
def _cudnn_mxfp8_runner():
    return gemm_base._cudnn_mm_mxfp8_runner()


_BF16_BACKEND_CACHE: dict[tuple[int, int, int, int, torch.dtype], str] = {}
_BF16_SM103_PLAN_CACHE: dict[tuple[int, int, int, int], tuple[str, object] | None] = {}
_MXFP8_LL_TACTIC_CACHE: dict[tuple[int, int, int, int], object] = {}
_MXFP8_CD_TACTIC_CACHE: dict[tuple[int, int, int, int], object] = {}


def clear_dispatch_caches() -> None:
    """Clear cached backend/tactic selections (for tests)."""
    _BF16_BACKEND_CACHE.clear()
    _BF16_SM103_PLAN_CACHE.clear()
    _MXFP8_LL_TACTIC_CACHE.clear()
    _MXFP8_CD_TACTIC_CACHE.clear()


def _select_sm103_low_m_bf16_plan(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor | None,
) -> tuple[str, object] | None:
    """Select an SM100/SM103 cold-HBM-optimal CuTe-DSL sub-runner and tactic for ``1 <= rows <= 8``.

    Eliminates 152-SM wave quantization caused by FlashInfer's default ``tile_n = 32`` /
    ``target_residency = 2`` heuristic on ``N in {3072, 4608, 5632, 7168}`` by dispatching
    ``warp_splitk`` with ``select_sm103_tactic`` (3 CTAs/SM residency on ``tile_n = 16``) and
    using ``direct`` for large-N ``M = 1`` projections (``N >= 16384``).
    """
    rows, k = int(x.shape[0]), int(x.shape[1])
    n = int(weight.shape[0])
    if (
        not (1 <= rows <= 8)
        or out.dtype != torch.bfloat16
        or workspace is None
        or not workspace.is_contiguous()
        or workspace.nbytes < gemm_base.DEFAULT_WORKSPACE_SIZE
        or k % 128 != 0
        or n % 16 != 0
    ):
        return None
    dev_idx = x.device.index or 0
    key = (rows, n, k, dev_idx)
    if key in _BF16_SM103_PLAN_CACHE:
        return _BF16_SM103_PLAN_CACHE[key]

    major, _ = torch.cuda.get_device_capability(dev_idx)
    if major < 10:
        _BF16_SM103_PLAN_CACHE[key] = None
        return None

    w_t = weight.T
    inputs = [x, w_t, None, True, out, workspace]

    # For large-N M=1 GEMVs (e.g. GDP in_proj N=18528/30880, Dense w1 N=22528), direct beats warp_splitk.
    if rows == 1 and n >= 16384:
        try:
            runner = _direct_bf16_runner(dev_idx)
            if not hasattr(runner, "supports_inputs") or runner.supports_inputs(inputs):
                valid = set(runner.get_valid_tactics(inputs, None))
                cands = (
                    ((96, 4, 1), (64, 1, 1), (32, 2, 1), -1)
                    if k < 4096
                    else ((64, 1, 1), (96, 4, 1), (32, 2, 1), -1)
                )
                for cand in cands:
                    if cand == -1 or cand in valid:
                        plan = ("direct", cand)
                        if not torch.cuda.is_current_stream_capturing():
                            _BF16_SM103_PLAN_CACHE[key] = plan
                        return plan
        except Exception:
            pass

    # For K <= 16384, warp_splitk with SM103 multi-wave tactic eliminates tail waves on 152 SMs.
    if k <= 16384:
        try:
            from hyperflare_recipes.components.sm103_fused_epilogue_gemm import (
                select_sm103_tactic,
            )

            tac = select_sm103_tactic(rows, n, k, device_index=dev_idx)
            t_tuple = (
                tac.output_tile,
                tac.token_tile,
                tac.k_tile,
                tac.stages,
                tac.b_loader_warps,
            )
            runner = _ws_bf16_runner(dev_idx)
            if not hasattr(runner, "supports_inputs") or runner.supports_inputs(inputs):
                valid = set(runner.get_valid_tactics(inputs, None))
                chosen = t_tuple if t_tuple in valid else -1
                if chosen != -1:
                    plan = ("warp_splitk", chosen)
                    if not torch.cuda.is_current_stream_capturing():
                        _BF16_SM103_PLAN_CACHE[key] = plan
                    return plan
        except Exception:
            pass

    if not torch.cuda.is_current_stream_capturing():
        _BF16_SM103_PLAN_CACHE[key] = None
    return None


def _select_bf16_backend(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor | None,
) -> str:
    rows, k = int(x.shape[0]), int(x.shape[1])
    n = int(weight.shape[0])
    dev_idx = x.device.index or 0
    key = (rows, n, k, dev_idx, out.dtype)
    cached = _BF16_BACKEND_CACHE.get(key)
    if cached is not None:
        return cached

    has_fi_ws = (
        workspace is not None
        and workspace.is_contiguous()
        and workspace.nbytes >= gemm_base.DEFAULT_WORKSPACE_SIZE
    )
    can_cutedsl = (
        has_fi_ws
        and 1 <= rows <= 64
        and k % 128 == 0
        and n % 4 == 0
        and out.dtype == torch.bfloat16
    )

    # Never benchmark while capturing a CUDA graph.
    if torch.cuda.is_current_stream_capturing():
        if can_cutedsl and rows <= 32:
            return "cute-dsl"
        return "torch_mm"

    # On SM100/SM103, solo microbenchmarking <=128 MiB weights hits warm L2 and mis-selects
    # non-PDL torch_mm/cudnn over cold-HBM-optimal TMA+tcgen05 PDL kernels (cute-dsl / tgv).
    major, _ = torch.cuda.get_device_capability(dev_idx)
    if major >= 10 and can_cutedsl and rows <= 8:
        preferred = ("tgv", "cute-dsl") if (k >= 16384 and n < k) else ("cute-dsl",)
        for cand in preferred:
            try:
                mm_bf16(
                    x,
                    weight.T,
                    out=out,
                    out_dtype=out.dtype,
                    backend=cand,
                    workspace_buffer=workspace,
                    pdl=True,
                )
                _BF16_BACKEND_CACHE[key] = cand
                return cand
            except Exception:
                continue

    candidates: list[str] = []
    if can_cutedsl:
        candidates.append("cute-dsl")
    if has_fi_ws and k % 16 == 0 and n % 16 == 0:
        candidates.extend(("cublaslt", "cudnn"))
    candidates.append("torch_mm")

    best_backend = "torch_mm"
    best_us = float("inf")
    for cand in candidates:
        try:
            if cand == "torch_mm":
                fn = lambda: torch.matmul(x, weight.T, out=out)
            elif cand == "cute-dsl":
                fn = lambda: mm_bf16(
                    x,
                    weight.T,
                    out=out,
                    out_dtype=out.dtype,
                    backend="cute-dsl",
                    workspace_buffer=workspace,
                    pdl=True,
                )
            else:
                fn = lambda b=cand: mm_bf16(
                    x,
                    weight.T,
                    out=out,
                    out_dtype=out.dtype,
                    backend=b,
                    workspace_buffer=workspace,
                )
            us = _measure_us(fn, warmup=2, iters=6 if rows >= 1024 else 10)
            if us < best_us:
                best_us = us
                best_backend = cand
        except Exception:
            continue

    _BF16_BACKEND_CACHE[key] = best_backend
    return best_backend


def _select_ll_mxfp8_tactic(
    xq: torch.Tensor,
    w_t: torch.Tensor,
    x_sf: torch.Tensor,
    w_sf: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
):
    rows, k = int(xq.shape[0]), int(xq.shape[1])
    n = int(w_t.shape[1])
    dev_idx = xq.device.index or 0
    key = (rows, n, k, dev_idx)
    if key in _MXFP8_LL_TACTIC_CACHE:
        return _MXFP8_LL_TACTIC_CACHE[key]

    runner = _ll_mxfp8_runner(dev_idx)
    inputs = [xq, w_t, x_sf, w_sf, torch.bfloat16, out, workspace]
    valid = set(runner.get_valid_tactics(inputs, None))
    if not valid:
        _MXFP8_LL_TACTIC_CACHE[key] = None
        return None

    sm_count = torch.cuda.get_device_properties(dev_idx).multi_processor_count
    n_tiles = (n + 127) // 128

    if torch.cuda.is_current_stream_capturing():
        sk_order = (4, 2, 1) if n_tiles * 4 <= sm_count else ((2, 1) if n_tiles * 2 <= sm_count + 40 else (1,))
        for sk in sk_order:
            for stages in (6, 4, 5):
                cand = (128, stages, 1, sk)
                if cand in valid:
                    return cand
        return -1

    cands = []
    for sk in (1, 2, 4, 8):
        if n_tiles * sk > sm_count * 2:
            continue
        for stages in (6, 4, 5):
            cand = (128, stages, 1, sk)
            if cand in valid:
                cands.append(cand)
                break
    if not cands:
        cands = [-1]

    best_tac = cands[0]
    best_us = float("inf")
    for tac in cands:
        try:
            us = _measure_us(lambda t=tac: runner(inputs=inputs, tactic=t), warmup=2, iters=10)
            if us < best_us:
                best_us = us
                best_tac = tac
        except Exception:
            continue

    _MXFP8_LL_TACTIC_CACHE[key] = best_tac
    return best_tac


def _select_cd_mxfp8_tactic(
    xq: torch.Tensor,
    w_t: torch.Tensor,
    x_sf: torch.Tensor,
    w_sf: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
):
    rows, k = int(xq.shape[0]), int(xq.shape[1])
    n = int(w_t.shape[1])
    dev_idx = xq.device.index or 0
    key = (rows, n, k, dev_idx)
    if key in _MXFP8_CD_TACTIC_CACHE:
        return _MXFP8_CD_TACTIC_CACHE[key]

    if rows > 32:
        _MXFP8_CD_TACTIC_CACHE[key] = -1
        return -1

    import cutlass
    from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100_splitk import (
        Sm100BlockScaledSplitKGemmKernel as splitk_kernel,
    )

    if not splitk_kernel.supports_m(rows):
        _MXFP8_CD_TACTIC_CACHE[key] = -1
        return -1

    sm_count = torch.cuda.get_device_properties(dev_idx).multi_processor_count
    n_tiles = (n + 127) // 128
    cands: list[object] = [-1]
    if n_tiles < sm_count:
        for slices in (4, 2):
            if n_tiles * slices <= sm_count and splitk_kernel.is_valid_tactic(
                rows, k, cutlass.Float8E4M3FN, slices
            ):
                cands.append((splitk_kernel.mma_tiler_mn_for_m(rows), (1, 1), True, False, slices))

    if torch.cuda.is_current_stream_capturing() or len(cands) == 1:
        tac = cands[-1] if len(cands) > 1 else -1
        if not torch.cuda.is_current_stream_capturing():
            _MXFP8_CD_TACTIC_CACHE[key] = tac
        return tac

    runner = _cd_mxfp8_runner(dev_idx)
    inputs = [xq, w_t, x_sf, w_sf, torch.bfloat16, out, workspace]
    best_tac = -1
    best_us = float("inf")
    for tac in cands:
        try:
            us = _measure_us(lambda t=tac: runner(inputs=inputs, tactic=t), warmup=2, iters=8)
            if us < best_us:
                best_us = us
                best_tac = tac
        except Exception:
            continue
    _MXFP8_CD_TACTIC_CACHE[key] = best_tac
    return best_tac


def run_bf16_linear_into(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    *,
    workspace: torch.Tensor | None = None,
) -> None:
    """Execute BF16 ``x @ weight.T -> out`` using the fastest cached SM103 backend."""
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        torch.matmul(x, weight.T, out=out)
        return
    plan = _select_sm103_low_m_bf16_plan(x, weight, out, workspace)
    if plan is not None:
        runner_kind, tactic = plan
        dev_idx = x.device.index or 0
        runner = _direct_bf16_runner(dev_idx) if runner_kind == "direct" else _ws_bf16_runner(dev_idx)
        runner(inputs=[x, weight.T, None, True, out, workspace], tactic=tactic)
        return
    backend = _select_bf16_backend(x, weight, out, workspace)
    if backend in ("cute-dsl", "tgv"):
        mm_bf16(
            x,
            weight.T,
            out=out,
            out_dtype=out.dtype,
            backend=backend,
            workspace_buffer=workspace,
            pdl=True,
        )
    elif backend in ("cublaslt", "cudnn"):
        mm_bf16(
            x,
            weight.T,
            out=out,
            out_dtype=out.dtype,
            backend=backend,
            workspace_buffer=workspace,
        )
    else:
        torch.matmul(x, weight.T, out=out)


def run_linear_into(
    x: torch.Tensor,
    lw: LinearWeight,
    out: torch.Tensor,
    *,
    x_fp8: torch.Tensor | None = None,
    x_sf: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
) -> None:
    """Execute BF16 or checkpoint-exact MXFP8 linear projection into pre-allocated ``out``."""
    if not out.is_contiguous():
        raise ValueError(
            f"run_linear_into requires contiguous output tensor, "
            f"got shape={tuple(out.shape)} stride={out.stride()}"
        )
    if lw.is_mxfp8:
        if x_fp8 is None or x_sf is None:
            from flashinfer import mxfp8_quantize

            xq, xsf = mxfp8_quantize(x, is_sf_swizzled_layout=True)
            x_sf_flat = xsf.view(torch.uint8).flatten()
        else:
            xq = x_fp8
            x_sf_flat = x_sf.flatten()
        rows, k = int(xq.shape[0]), int(xq.shape[1])
        n = int(lw.weight.shape[0])
        if workspace is not None and k % 128 == 0 and n >= 128 and out.dtype == torch.bfloat16:
            dev_idx = xq.device.index or 0
            w_t = lw.weight.T
            if rows <= 8:
                tactic = _select_ll_mxfp8_tactic(xq, w_t, x_sf_flat, lw.scale, out, workspace)
                if tactic is not None:
                    _ll_mxfp8_runner(dev_idx)(
                        inputs=[xq, w_t, x_sf_flat, lw.scale, torch.bfloat16, out, workspace],
                        tactic=tactic,
                    )
                    return
            elif rows <= 32:
                tactic = _select_cd_mxfp8_tactic(xq, w_t, x_sf_flat, lw.scale, out, workspace)
                _cd_mxfp8_runner(dev_idx)(
                    inputs=[xq, w_t, x_sf_flat, lw.scale, torch.bfloat16, out, workspace],
                    tactic=tactic,
                )
                return
            major, _ = torch.cuda.get_device_capability(dev_idx)
            if major >= 10:
                _cudnn_mxfp8_runner()(
                    inputs=[xq, w_t, x_sf_flat, lw.scale, torch.bfloat16, out, workspace],
                    tactic=-1,
                )
                return
            _cd_mxfp8_runner(dev_idx)(
                inputs=[xq, w_t, x_sf_flat, lw.scale, torch.bfloat16, out, workspace],
                tactic=-1,
            )
            return
        mm_mxfp8(xq, lw.weight.T, x_sf_flat, lw.scale, out=out, out_dtype=out.dtype)
    else:
        run_bf16_linear_into(x, lw.weight, out, workspace=workspace)


@triton.jit
def _mxfp8_quantize_swizzled_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    x_stride,
    num_tokens,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Quantize BF16 ``x [num_tokens, WIDTH]`` into FP8 E4M3 + 128x4 swizzled UE8M0 scales."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = row < num_tokens
    mask = (cols < WIDTH) & valid
    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    groups = tl.arange(0, BLOCK // 32)
    offs = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    y = tl.reshape(x, (BLOCK // 32, 32))
    bits = (tl.max(tl.abs(y), axis=1) * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    e8m0 = tl.minimum(exponent + round_up.to(tl.int32), 254)
    inv_scale = tl.where(e8m0 == 0, 0.0, ((254 - e8m0) << 23).to(tl.float32, bitcast=True))
    quant = tl.maximum(tl.minimum(y * inv_scale[:, None], 448.0), -448.0)
    tl.store(
        q_ptr + row * WIDTH + offs,
        quant.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
        mask=(offs < WIDTH) & valid,
    )
    sf_offs = (
        (groups % 4)
        + (groups // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + (row // 128) * 128 * (WIDTH // 32)
    )
    e8m0 = tl.where(valid, e8m0, 0)
    tl.store(scale_ptr + sf_offs, e8m0.to(tl.uint8), mask=groups < (WIDTH // 32))


class PreparedMxfp8DraftHead:
    """Zero-allocation CUDA-graph-capturable MXFP8 draft LM head for MTP proposal steps.

    Quantizes normalized BF16 ``h_normed [batch, dim]`` into pre-allocated FP8 E4M3 +
    128x4 swizzled UE8M0 scales in one Triton launch and invokes FlashInfer's CuTe-DSL
    MXFP8 GEMM runner directly with a caller-owned workspace (zero allocations during
    CUDA graph capture on any stream).
    """

    def __init__(
        self,
        draft_weight: LinearWeight,
        batch: int,
        dim: int,
        device: torch.device,
        *,
        workspace: torch.Tensor,
    ) -> None:
        if not draft_weight.is_mxfp8 or draft_weight.scale is None:
            raise ValueError("PreparedMxfp8DraftHead requires an MXFP8 LinearWeight")
        if dim % 128 != 0:
            raise ValueError(f"PreparedMxfp8DraftHead requires dim % 128 == 0, got {dim}")

        self.draft_weight = draft_weight
        self.batch = int(batch)
        self.dim = int(dim)
        self.device = device
        self._workspace = workspace
        dev_idx = device.index or 0
        self._cd_runner = _cd_mxfp8_runner(dev_idx)
        self._ll_runner = _ll_mxfp8_runner(dev_idx) if self.batch <= 8 else None
        self._ll_tactic: object | None = None

        pad_m, pad_c = swizzled_mxfp8_scale_shape(self.batch, self.dim)
        self._pad_m = pad_m
        self._x_q = torch.empty((self.batch, self.dim), dtype=torch.float8_e4m3fn, device=device)
        self._x_sf = torch.empty((pad_m * pad_c,), dtype=torch.uint8, device=device)

        self._block = triton.next_power_of_2(self.dim)
        self._num_warps = 4 if self._block <= 4096 else 8
        self._quant_grid = (pad_m, 1, 1)
        self._quant_opts = {"WIDTH": self.dim, "BLOCK": self._block}
        dummy_x = torch.zeros((self.batch, self.dim), dtype=torch.bfloat16, device=device)
        self._quant_compiled = warmup_triton(
            _mxfp8_quantize_swizzled_kernel,
            (dummy_x, self._x_q, self._x_sf, dummy_x.stride(0), self.batch),
            self._quant_grid,
            num_warps=self._num_warps,
            **self._quant_opts,
        )

        # Warm CuTe-DSL MXFP8 runner outside capture so compiled kernels are cached.
        dummy_out = torch.empty(
            (self.batch, int(draft_weight.weight.shape[0])), dtype=torch.bfloat16, device=device
        )
        warm_inputs = [
            self._x_q,
            self.draft_weight.weight.T,
            self._x_sf,
            self.draft_weight.scale,
            torch.bfloat16,
            dummy_out,
            self._workspace,
        ]
        if self._ll_runner is not None:
            try:
                valid = set(self._ll_runner.get_valid_tactics(warm_inputs, None))
                for cand in ((128, 6, 1, 4), (128, 4, 1, 4), (128, 5, 1, 4)):
                    if cand in valid:
                        self._ll_runner(inputs=warm_inputs, tactic=cand)
                        self._ll_tactic = cand
                        break
            except Exception:
                self._ll_tactic = None
        if self._ll_tactic is None:
            self._cd_runner(inputs=warm_inputs, tactic=-1)
        del dummy_x, dummy_out

    def run_into(self, h_normed: torch.Tensor, out_bf16: torch.Tensor) -> torch.Tensor:
        """Quantize normalized ``h_normed [batch, dim]`` to MXFP8 and compute BF16 draft logits."""
        launch_triton(
            _mxfp8_quantize_swizzled_kernel,
            self._quant_compiled,
            (h_normed, self._x_q, self._x_sf, h_normed.stride(0), self.batch),
            self._quant_grid,
            num_warps=self._num_warps,
            **self._quant_opts,
        )
        inputs = [
            self._x_q,
            self.draft_weight.weight.T,
            self._x_sf,
            self.draft_weight.scale,
            torch.bfloat16,
            out_bf16,
            self._workspace,
        ]
        if self._ll_runner is not None and self._ll_tactic is not None:
            self._ll_runner(inputs=inputs, tactic=self._ll_tactic)
        else:
            self._cd_runner(inputs=inputs, tactic=-1)
        return out_bf16
