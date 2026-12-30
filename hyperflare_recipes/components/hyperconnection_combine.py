# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 token-major Triton hyperconnection combine-norm kernel for prefill."""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode
import triton
import triton.language as tl

from b12x.preparation import (
    get_active_sm_count,
    CandidateResourceIneligibleError,
    CompileJob,
    Knob,
    MemoryRequirements,
    Plan,
    PreparedCall,
    TuningContract,
    align_up,
    attach_programs,
    compile_only_launches,
    custom_plan,
    launch_triton,
    load_programs,
    program_cache,
    scratch_buffer_spec,
)
from b12x.preparation.types import DeviceIdentity, plan_from_handle, require_prepared
from hyperflare_recipes.components._cuda_device import cuda_device_context
from hyperflare_recipes.components.native_operator import NativeConfig
from ignition.preparation.triton import warmup_triton

# Bind fixed SM120 launch configurations to each kernel via single-Config autotune decorators
# so warmup_triton and wrapped whole-forward launches share identical specialization options.
_COMBINE_NORM_CONFIG = triton.Config({}, num_warps=4, num_stages=2)
_TILED_DOWN_CONFIG = triton.Config({}, num_warps=8, num_stages=3)
_TILED_DOWN_NO_NORM_CONFIG = triton.Config({}, num_warps=4, num_stages=3)
_PLE_COMBINE_DOWN_STAGES2_CONFIG = triton.Config({}, num_warps=4, num_stages=2)
_TILED_REDUCE_CONFIG = triton.Config({}, num_warps=4, num_stages=2)
_EMBED_INIT_CONFIG = triton.Config({}, num_warps=4, num_stages=3)
_COMBINE_ONLY_MLP_CONFIG = triton.Config({}, num_warps=4, num_stages=2)


@triton.autotune(configs=[_COMBINE_NORM_CONFIG], key=[])
@triton.jit(do_not_specialize=["INJ_STRIDE", "SHARED_GATE_STRIDE"])
def _combine_norm_512(
    STATE,
    BLOCK,
    PROJ_SHARED,
    SHARED_GATE,
    INJ,
    GAIN,
    COMBINED,
    NORMALIZED,
    INJ_STRIDE,
    SHARED_GATE_STRIDE,
    EPS: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    EVICT_RES: tl.constexpr,
    FUSE_MLP: tl.constexpr,
):
    """Token-major 4-CTA-per-token combine_norm over unmasked 512-element chunks.

    Scheduling ``pid = token * 4 + stream`` keeps ``block_output[token]`` hot in L2 across
    all four streams instead of sweeping all tokens of stream 0 before touching stream 1.
    When ``FUSE_MLP`` is enabled, computes ``routed + shared_projected * sigmoid(shared_gate)``
    with BF16 rounding in registers, avoiding materializing the intermediate MLP sum.
    Specializes H=2560 (5x512) and H=2048 (4x512) as single-pass register-resident paths and
    supports any other positive multiple of 512 via an L2-resident two-pass static loop.
    """
    pid = tl.program_id(0).to(tl.int64)
    tok = pid // S
    stream = pid % S
    k = tl.arange(0, 512)
    b_base = tok * H
    s_base = (tok * S + stream) * H
    g_base = stream * H

    logit = tl.load(INJ + tok * INJ_STRIDE + stream).to(tl.float32)
    scale = 2.0 * tl.sigmoid(logit * (1.0 / S))

    if H == 2560:
        if FUSE_MLP:
            sg = tl.sigmoid(tl.load(SHARED_GATE + tok * SHARED_GATE_STRIDE).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            b0 = (
                tl.load(BLOCK + b_base + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b1 = (
                tl.load(BLOCK + b_base + 512 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 512 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b2 = (
                tl.load(BLOCK + b_base + 1024 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 1024 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b3 = (
                tl.load(BLOCK + b_base + 1536 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 1536 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b4 = (
                tl.load(BLOCK + b_base + 2048 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 2048 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
        else:
            b0 = tl.load(BLOCK + b_base + k).to(tl.float32)
            b1 = tl.load(BLOCK + b_base + 512 + k).to(tl.float32)
            b2 = tl.load(BLOCK + b_base + 1024 + k).to(tl.float32)
            b3 = tl.load(BLOCK + b_base + 1536 + k).to(tl.float32)
            b4 = tl.load(BLOCK + b_base + 2048 + k).to(tl.float32)

        if EVICT_RES:
            c0 = tl.fma(scale, b0, tl.load(STATE + s_base + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c1 = tl.fma(scale, b1, tl.load(STATE + s_base + 512 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c2 = tl.fma(scale, b2, tl.load(STATE + s_base + 1024 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c3 = tl.fma(scale, b3, tl.load(STATE + s_base + 1536 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c4 = tl.fma(scale, b4, tl.load(STATE + s_base + 2048 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            tl.store(COMBINED + s_base + k, c0, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 512 + k, c1, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 1024 + k, c2, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 1536 + k, c3, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 2048 + k, c4, eviction_policy="evict_first")
        else:
            c0 = tl.fma(scale, b0, tl.load(STATE + s_base + k).to(tl.float32)).to(tl.bfloat16)
            c1 = tl.fma(scale, b1, tl.load(STATE + s_base + 512 + k).to(tl.float32)).to(tl.bfloat16)
            c2 = tl.fma(scale, b2, tl.load(STATE + s_base + 1024 + k).to(tl.float32)).to(tl.bfloat16)
            c3 = tl.fma(scale, b3, tl.load(STATE + s_base + 1536 + k).to(tl.float32)).to(tl.bfloat16)
            c4 = tl.fma(scale, b4, tl.load(STATE + s_base + 2048 + k).to(tl.float32)).to(tl.bfloat16)
            tl.store(COMBINED + s_base + k, c0)
            tl.store(COMBINED + s_base + 512 + k, c1)
            tl.store(COMBINED + s_base + 1024 + k, c2)
            tl.store(COMBINED + s_base + 1536 + k, c3)
            tl.store(COMBINED + s_base + 2048 + k, c4)

        f0, f1, f2, f3, f4 = (
            c0.to(tl.float32),
            c1.to(tl.float32),
            c2.to(tl.float32),
            c3.to(tl.float32),
            c4.to(tl.float32),
        )
        sq = tl.sum(tl.fma(f4, f4, tl.fma(f3, f3, tl.fma(f2, f2, tl.fma(f1, f1, f0 * f0)))), axis=0)
        inv_rms = tl.rsqrt(tl.fma(sq, 1.0 / H, EPS))

        tl.store(NORMALIZED + s_base + k, (f0 * inv_rms * tl.load(GAIN + g_base + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 512 + k, (f1 * inv_rms * tl.load(GAIN + g_base + 512 + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 1024 + k, (f2 * inv_rms * tl.load(GAIN + g_base + 1024 + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 1536 + k, (f3 * inv_rms * tl.load(GAIN + g_base + 1536 + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 2048 + k, (f4 * inv_rms * tl.load(GAIN + g_base + 2048 + k).to(tl.float32)).to(tl.bfloat16))
    elif H == 2048:
        if FUSE_MLP:
            sg = tl.sigmoid(tl.load(SHARED_GATE + tok * SHARED_GATE_STRIDE).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            b0 = (
                tl.load(BLOCK + b_base + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b1 = (
                tl.load(BLOCK + b_base + 512 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 512 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b2 = (
                tl.load(BLOCK + b_base + 1024 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 1024 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            b3 = (
                tl.load(BLOCK + b_base + 1536 + k).to(tl.float32)
                + (tl.load(PROJ_SHARED + b_base + 1536 + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
        else:
            b0 = tl.load(BLOCK + b_base + k).to(tl.float32)
            b1 = tl.load(BLOCK + b_base + 512 + k).to(tl.float32)
            b2 = tl.load(BLOCK + b_base + 1024 + k).to(tl.float32)
            b3 = tl.load(BLOCK + b_base + 1536 + k).to(tl.float32)

        if EVICT_RES:
            c0 = tl.fma(scale, b0, tl.load(STATE + s_base + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c1 = tl.fma(scale, b1, tl.load(STATE + s_base + 512 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c2 = tl.fma(scale, b2, tl.load(STATE + s_base + 1024 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            c3 = tl.fma(scale, b3, tl.load(STATE + s_base + 1536 + k, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16)
            tl.store(COMBINED + s_base + k, c0, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 512 + k, c1, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 1024 + k, c2, eviction_policy="evict_first")
            tl.store(COMBINED + s_base + 1536 + k, c3, eviction_policy="evict_first")
        else:
            c0 = tl.fma(scale, b0, tl.load(STATE + s_base + k).to(tl.float32)).to(tl.bfloat16)
            c1 = tl.fma(scale, b1, tl.load(STATE + s_base + 512 + k).to(tl.float32)).to(tl.bfloat16)
            c2 = tl.fma(scale, b2, tl.load(STATE + s_base + 1024 + k).to(tl.float32)).to(tl.bfloat16)
            c3 = tl.fma(scale, b3, tl.load(STATE + s_base + 1536 + k).to(tl.float32)).to(tl.bfloat16)
            tl.store(COMBINED + s_base + k, c0)
            tl.store(COMBINED + s_base + 512 + k, c1)
            tl.store(COMBINED + s_base + 1024 + k, c2)
            tl.store(COMBINED + s_base + 1536 + k, c3)

        f0, f1, f2, f3 = (
            c0.to(tl.float32),
            c1.to(tl.float32),
            c2.to(tl.float32),
            c3.to(tl.float32),
        )
        sq = tl.sum(tl.fma(f3, f3, tl.fma(f2, f2, tl.fma(f1, f1, f0 * f0))), axis=0)
        inv_rms = tl.rsqrt(tl.fma(sq, 1.0 / H, EPS))

        tl.store(NORMALIZED + s_base + k, (f0 * inv_rms * tl.load(GAIN + g_base + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 512 + k, (f1 * inv_rms * tl.load(GAIN + g_base + 512 + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 1024 + k, (f2 * inv_rms * tl.load(GAIN + g_base + 1024 + k).to(tl.float32)).to(tl.bfloat16))
        tl.store(NORMALIZED + s_base + 1536 + k, (f3 * inv_rms * tl.load(GAIN + g_base + 1536 + k).to(tl.float32)).to(tl.bfloat16))
    else:
        if FUSE_MLP:
            sg = tl.sigmoid(tl.load(SHARED_GATE + tok * SHARED_GATE_STRIDE).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        sq_vec = tl.zeros((512,), dtype=tl.float32)
        for off in tl.static_range(0, H, 512):
            if FUSE_MLP:
                b = (
                    tl.load(BLOCK + b_base + off + k).to(tl.float32)
                    + (tl.load(PROJ_SHARED + b_base + off + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
                ).to(tl.bfloat16).to(tl.float32)
            else:
                b = tl.load(BLOCK + b_base + off + k).to(tl.float32)
            if EVICT_RES:
                st = tl.load(STATE + s_base + off + k, eviction_policy="evict_first").to(tl.float32)
            else:
                st = tl.load(STATE + s_base + off + k).to(tl.float32)
            c = tl.fma(scale, b, st).to(tl.bfloat16)
            tl.store(COMBINED + s_base + off + k, c)
            cf = c.to(tl.float32)
            sq_vec = tl.fma(cf, cf, sq_vec)
        sq = tl.sum(sq_vec, axis=0)
        inv_rms = tl.rsqrt(tl.fma(sq, 1.0 / H, EPS))
        for off in tl.static_range(0, H, 512):
            if EVICT_RES:
                cf = tl.load(COMBINED + s_base + off + k, eviction_policy="evict_first").to(tl.float32)
            else:
                cf = tl.load(COMBINED + s_base + off + k).to(tl.float32)
            tl.store(
                NORMALIZED + s_base + off + k,
                (cf * inv_rms * tl.load(GAIN + g_base + off + k).to(tl.float32)).to(tl.bfloat16),
            )


SM121_NO_NORM_RANKS: tuple[int, ...] = (256, 320)


def supports_triton_combine_norm(
    tokens: int,
    device: torch.device,
    *,
    hidden: int = 2560,
    streams: int = 4,
    fuse_mlp: bool = False,
) -> bool:
    if device.type != "cuda":
        return False
    cap = torch.cuda.get_device_capability(device)
    if cap == (12, 0):
        # 4 CTAs/token at 4 warps/CTA reaches full SM120 occupancy at 64 tokens (256 CTAs);
        # below 64 tokens tuned b12x _PackedCombineNorm (10 warps/CTA) + Inductor add wins,
        # and without MLP fusion b12x remains competitive when L2-hot below 1024 tokens.
        min_tokens = 64 if fuse_mlp else 1024
    elif cap == (12, 1):
        # On 48-SM GB10 (SM121), Triton combine_norm beats b12x _PackedCombineNorm from
        # 1024 tokens when fuse_mlp=True at H>=2560 (-7.3% to -33.1%) and from 2048 tokens
        # across H=2048..2560 with or without MLP fusion (-5.7% to -30.6%).
        min_tokens = 1024 if (fuse_mlp and hidden >= 2560) else 2048
    else:
        return False
    return (
        hidden > 0
        and hidden % 512 == 0
        and (cap != (12, 1) or hidden in (2048, 2560))
        and streams == 4
        and tokens >= min_tokens
    )


def warmup_combine_norm(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    combined: torch.Tensor,
    normalized: torch.Tensor,
    *,
    eps: float,
    fuse_mlp: bool = False,
) -> tuple[tuple[int, int, int], dict]:
    if state.ndim != 2 or block_output.ndim != 2:
        raise ValueError("combine_norm requires 2D state and block_output tensors")
    tokens, residual_width = state.shape
    hidden = block_output.shape[1]
    if hidden <= 0 or hidden % 512 != 0 or residual_width != 4 * hidden:
        raise ValueError(
            f"combine_norm requires positive multiple-of-512 hidden with state width 4*H, "
            f"got state {tuple(state.shape)} and block_output {tuple(block_output.shape)}"
        )
    if block_output.shape != (tokens, hidden):
        raise ValueError(
            f"combine_norm requires [{tokens}, {hidden}] block_output, got {tuple(block_output.shape)}"
        )
    if norm_gain.shape != (residual_width,):
        raise ValueError(
            f"combine_norm requires [{residual_width}] norm_gain, got {tuple(norm_gain.shape)}"
        )
    if combined.shape != state.shape or normalized.shape != state.shape:
        raise ValueError("combine_norm outputs must match state shape")
    if injection_logits.stride(1) != 1:
        raise ValueError("combine_norm requires row-contiguous injection logits")
    evict_res = 2048 < tokens <= 4096
    grid = (tokens * 4, 1, 1)
    options = {
        "EPS": float(eps),
        "H": hidden,
        "S": 4,
        "EVICT_RES": evict_res,
        "FUSE_MLP": bool(fuse_mlp),
        "enable_fp_fusion": False,
    }
    shared_gate = torch.zeros((tokens, 1), dtype=state.dtype, device=state.device)
    warmup_triton(
        _combine_norm_512.fn,
        (
            state,
            block_output,
            block_output,
            shared_gate,
            injection_logits,
            norm_gain,
            combined,
            normalized,
            injection_logits.stride(0),
            shared_gate.stride(0),
        ),
        grid,
        num_warps=_COMBINE_NORM_CONFIG.num_warps,
        num_stages=_COMBINE_NORM_CONFIG.num_stages,
        **options,
    )
    return grid, options


def launch_combine_norm(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    *,
    grid: tuple[int, int, int],
    options: dict,
    shared_projected: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    out_combined: torch.Tensor | None = None,
    out_normalized: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    hidden = options.get("H", 2560)
    streams = options.get("S", 4)
    if streams != 4 or hidden <= 0 or hidden % 512 != 0:
        raise ValueError(
            f"combine_norm requires S=4 and positive multiple-of-512 H, got S={streams}, H={hidden}"
        )
    residual_width = streams * hidden
    if grid[0] <= 0 or grid[0] % streams != 0:
        raise ValueError(f"combine_norm requires a positive multiple-of-4 grid, got {grid[0]}")
    expected_tokens = grid[0] // streams
    if state.shape != (expected_tokens, residual_width) or state.dtype != torch.bfloat16 or not state.is_contiguous():
        raise ValueError(
            f"combine_norm requires contiguous BF16 [{expected_tokens}, {residual_width}] state, "
            f"got {tuple(state.shape)} {state.dtype}"
        )
    if (
        block_output.shape != (expected_tokens, hidden)
        or block_output.dtype != torch.bfloat16
        or not block_output.is_contiguous()
    ):
        raise ValueError(
            f"combine_norm requires contiguous BF16 [{expected_tokens}, {hidden}] block_output, "
            f"got {tuple(block_output.shape)} {block_output.dtype}"
        )
    if (
        injection_logits.ndim != 2
        or injection_logits.shape != (expected_tokens, streams)
        or injection_logits.dtype != torch.bfloat16
        or injection_logits.stride(1) != 1
    ):
        raise ValueError(
            f"combine_norm requires row-contiguous BF16 [{expected_tokens}, {streams}] injection logits, "
            f"got {tuple(injection_logits.shape)} {injection_logits.dtype}"
        )
    if norm_gain.shape != (residual_width,) or norm_gain.dtype != torch.float32 or not norm_gain.is_contiguous():
        raise ValueError(
            f"combine_norm requires contiguous FP32 [{residual_width}] norm_gain, "
            f"got {tuple(norm_gain.shape)} {norm_gain.dtype}"
        )
    if options["FUSE_MLP"]:
        if shared_projected is None or shared_gate is None:
            raise ValueError("fused MLP combine_norm requires shared_projected and shared_gate")
        if (
            shared_projected.shape != block_output.shape
            or shared_projected.dtype != torch.bfloat16
            or not shared_projected.is_contiguous()
        ):
            raise ValueError(
                f"fused MLP combine_norm requires contiguous BF16 [{expected_tokens}, {hidden}] shared_projected"
            )
        if (
            shared_gate.ndim != 2
            or shared_gate.shape != (expected_tokens, 1)
            or shared_gate.dtype != torch.bfloat16
            or shared_gate.stride(1) != 1
        ):
            raise ValueError("fused MLP combine_norm requires row-contiguous BF16 [tokens, 1] shared_gate")
    combined = torch.empty_like(state) if out_combined is None else out_combined
    normalized = torch.empty_like(state) if out_normalized is None else out_normalized
    proj = block_output if shared_projected is None else shared_projected
    gate = injection_logits if shared_gate is None else shared_gate
    torch.library.wrap_triton(_combine_norm_512)[grid](
        state,
        block_output,
        proj,
        gate,
        injection_logits,
        norm_gain,
        combined,
        normalized,
        injection_logits.stride(0),
        gate.stride(0),
        **options,
    )
    return combined, normalized


@triton.autotune(configs=[_TILED_DOWN_CONFIG], key=[])
@triton.jit(do_not_specialize=["ROWS", "INJ_STRIDE", "SHARED_GATE_STRIDE"])
def _combine_norm_down_tiled_split4(
    STATE,
    BLOCK,
    PROJ_SHARED,
    SHARED_GATE,
    INJ,
    GAIN,
    DOWN_W,
    COMBINED,
    NORMALIZED,
    PARTIAL,
    ROWS,
    INJ_STRIDE,
    SHARED_GATE_STRIDE,
    EPS: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    DOWN_ROWS: tl.constexpr,
    OUT_ROWS: tl.constexpr,
    FUSE_MLP: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BK_P1: tl.constexpr,
    CHECK_M: tl.constexpr,
    BN0: tl.constexpr,
):
    """Fused large-batch combine_norm + hyperconnection down projection over one stream per CTA."""
    pid = tl.program_id(0)
    num_m = tl.cdiv(ROWS, BM)
    pid_m = (num_m - 1) - (pid // S)
    stream = pid % S
    m0 = pid_m * BM
    ms = m0 + tl.arange(0, BM)
    mm = (ms >= 0) & (ms < ROWS)
    ms64 = ms.to(tl.int64)

    logit = tl.load(INJ + ms64 * INJ_STRIDE + stream, mask=mm, other=0.0).to(tl.float32)
    scale = 2.0 * tl.sigmoid(logit * (1.0 / S))
    if FUSE_MLP:
        sg = (
            tl.sigmoid(tl.load(SHARED_GATE + ms64 * SHARED_GATE_STRIDE, mask=mm, other=0.0).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
    else:
        sg = tl.zeros((BM,), dtype=tl.float32)
    g_base = stream * H

    # Pass 1: combine residual stream into L2-hot COMBINED and accumulate FP32 sum of squares.
    st_ptr = tl.make_block_ptr(STATE + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK_P1), (1, 0))
    blk_ptr = tl.make_block_ptr(BLOCK, (ROWS, H), (H, 1), (m0, 0), (BM, BK_P1), (1, 0))
    cb_ptr = tl.make_block_ptr(COMBINED + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK_P1), (1, 0))
    if FUSE_MLP:
        sh_ptr = tl.make_block_ptr(PROJ_SHARED, (ROWS, H), (H, 1), (m0, 0), (BM, BK_P1), (1, 0))
    sq = tl.zeros((BM,), dtype=tl.float32)
    for _ in range(0, H, BK_P1):
        if CHECK_M:
            bl = tl.load(blk_ptr, boundary_check=(0,), padding_option="zero").to(tl.float32)
            st = tl.load(st_ptr, boundary_check=(0,), padding_option="zero", eviction_policy="evict_first").to(tl.float32)
            if FUSE_MLP:
                sh = tl.load(sh_ptr, boundary_check=(0,), padding_option="zero").to(tl.float32)
                b = (bl + (sh * sg[:, None]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            else:
                b = bl
            c = tl.fma(scale[:, None], b, st).to(tl.bfloat16)
            tl.store(cb_ptr, c, boundary_check=(0,))
        else:
            bl = tl.load(blk_ptr).to(tl.float32)
            st = tl.load(st_ptr, eviction_policy="evict_first").to(tl.float32)
            if FUSE_MLP:
                sh = tl.load(sh_ptr).to(tl.float32)
                b = (bl + (sh * sg[:, None]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            else:
                b = bl
            c = tl.fma(scale[:, None], b, st).to(tl.bfloat16)
            tl.store(cb_ptr, c)
        cf = c.to(tl.float32)
        sq += tl.sum(cf * cf, axis=1)
        st_ptr = tl.advance(st_ptr, (0, BK_P1))
        blk_ptr = tl.advance(blk_ptr, (0, BK_P1))
        cb_ptr = tl.advance(cb_ptr, (0, BK_P1))
        if FUSE_MLP:
            sh_ptr = tl.advance(sh_ptr, (0, BK_P1))
    inv_rms = tl.rsqrt(tl.fma(sq, 1.0 / H, EPS))

    pbase = (ms64 * S + stream)[:, None] * OUT_ROWS

    # Pass 2: normalize from L2-hot COMBINED, store NORMALIZED, and compute columns 0..BN0.
    c_ptr = tl.make_block_ptr(COMBINED + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK), (1, 0))
    n_store_ptr = tl.make_block_ptr(NORMALIZED + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK), (1, 0))
    w0_ptr = tl.make_block_ptr(DOWN_W, (S * H, DOWN_ROWS), (1, S * H), (stream * H, 0), (BK, BN0), (0, 1))
    acc0 = tl.zeros((BM, BN0), dtype=tl.float32)
    k = tl.arange(0, BK)
    for k0 in range(0, H, BK):
        if CHECK_M:
            c = tl.load(c_ptr, boundary_check=(0,), padding_option="zero", eviction_policy="evict_first").to(tl.float32)
        else:
            c = tl.load(c_ptr, eviction_policy="evict_first").to(tl.float32)
        g = tl.load(GAIN + g_base + k0 + k).to(tl.float32)
        n = (c * inv_rms[:, None] * g[None, :]).to(tl.bfloat16)
        if CHECK_M:
            tl.store(n_store_ptr, n, boundary_check=(0,))
        else:
            tl.store(n_store_ptr, n)
        n_store_ptr = tl.advance(n_store_ptr, (0, BK))
        acc0 = tl.dot(n, tl.load(w0_ptr), acc0)
        c_ptr = tl.advance(c_ptr, (0, BK))
        w0_ptr = tl.advance(w0_ptr, (BK, 0))
    tl.store(PARTIAL + pbase + tl.arange(0, BN0)[None, :], acc0, mask=mm[:, None])

    if OUT_ROWS > BN0:
        c1 = tl.arange(0, 128)
        for col0 in tl.static_range(BN0, OUT_ROWS, 128):
            n_ptr = tl.make_block_ptr(NORMALIZED + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK), (1, 0))
            w1_ptr = tl.make_block_ptr(DOWN_W, (S * H, DOWN_ROWS), (1, S * H), (stream * H, col0), (BK, 128), (0, 1))
            acc1 = tl.zeros((BM, 128), dtype=tl.float32)
            for k0 in range(0, H, BK):
                if CHECK_M:
                    n = tl.load(n_ptr, boundary_check=(0,), padding_option="zero")
                else:
                    n = tl.load(n_ptr)
                n_ptr = tl.advance(n_ptr, (0, BK))
                acc1 = tl.dot(n, tl.load(w1_ptr, boundary_check=(1,), padding_option="zero"), acc1)
                w1_ptr = tl.advance(w1_ptr, (BK, 0))
            tl.store(
                PARTIAL + pbase + (col0 + c1)[None, :],
                acc1,
                mask=mm[:, None] & (c1[None, :] < (OUT_ROWS - col0)),
            )


@triton.autotune(configs=[_TILED_REDUCE_CONFIG], key=[])
@triton.jit(do_not_specialize=["ROWS"])
def _reduce_down_partial_silu(
    PARTIAL,
    BOTTLENECK,
    INJ_OUT,
    ROWS,
    OUT_ROWS: tl.constexpr,
    R: tl.constexpr,
    S: tl.constexpr,
    HAS_NEXT_INJ: tl.constexpr,
    BM: tl.constexpr,
):
    """Sum token-major FP32 stream partials [ROWS, 4, OUT_ROWS] and apply BF16-rounded ScaledSilu."""
    pid = tl.program_id(0)
    ms = pid * BM + tl.arange(0, BM)
    mm = ms < ROWS
    ms64 = ms.to(tl.int64)
    r0 = (ms64 * S + 0)[:, None] * OUT_ROWS
    r1 = (ms64 * S + 1)[:, None] * OUT_ROWS
    r2 = (ms64 * S + 2)[:, None] * OUT_ROWS
    r3 = (ms64 * S + 3)[:, None] * OUT_ROWS

    full256: tl.constexpr = (R // 256) * 256
    for col0 in tl.static_range(0, full256, 256):
        c0 = col0 + tl.arange(0, 256)
        a0 = (
            tl.load(PARTIAL + r0 + c0[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r1 + c0[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r2 + c0[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r3 + c0[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
        )
        s0 = (a0.to(tl.bfloat16).to(tl.float32) * (1.0 / S)).to(tl.bfloat16).to(tl.float32)
        tl.store(BOTTLENECK + ms64[:, None] * R + c0[None, :], (s0 * tl.sigmoid(s0)).to(tl.bfloat16), mask=mm[:, None])
    for col1 in tl.static_range(full256, R, 64):
        c1 = col1 + tl.arange(0, 64)
        a1 = (
            tl.load(PARTIAL + r0 + c1[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r1 + c1[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r2 + c1[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r3 + c1[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
        )
        s1 = (a1.to(tl.bfloat16).to(tl.float32) * (1.0 / S)).to(tl.bfloat16).to(tl.float32)
        tl.store(BOTTLENECK + ms64[:, None] * R + c1[None, :], (s1 * tl.sigmoid(s1)).to(tl.bfloat16), mask=mm[:, None])
    if HAS_NEXT_INJ:
        j = tl.arange(0, 4)
        ai = (
            tl.load(PARTIAL + r0 + (R + j)[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r1 + (R + j)[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r2 + (R + j)[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
            + tl.load(PARTIAL + r3 + (R + j)[None, :], mask=mm[:, None], other=0.0, eviction_policy="evict_first")
        )
        tl.store(INJ_OUT + ms64[:, None] * 4 + j[None, :], ai.to(tl.bfloat16), mask=mm[:, None])


@triton.autotune(configs=[_TILED_DOWN_NO_NORM_CONFIG], key=[])
@triton.jit(do_not_specialize=["SHARED_GATE", "INJ", "ROWS", "INJ_STRIDE", "SHARED_GATE_STRIDE"])
def _combine_norm_down_tiled_split4_no_norm(
    STATE,
    BLOCK,
    PROJ_SHARED,
    SHARED_GATE,
    INJ,
    GAIN,
    DOWN_W,
    COMBINED,
    INV_RMS,
    PARTIAL,
    ROWS,
    INJ_STRIDE,
    SHARED_GATE_STRIDE,
    EPS: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    DOWN_ROWS: tl.constexpr,
    OUT_ROWS: tl.constexpr,
    FUSE_MLP: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BK_P1: tl.constexpr,
    CHECK_M: tl.constexpr,
    BN0: tl.constexpr,
):
    """Fused combine_norm + down projection without materializing NORMALIZED.

    Dedicated body (without NORMALIZED pointer/store branches) keeps register pressure low
    on SM121 while preserving bit-exact normalization rounding and FP32 cross-stream partials.
    """
    pid = tl.program_id(0)
    num_m = tl.cdiv(ROWS, BM)
    pid_m = (num_m - 1) - (pid // S)
    stream = pid % S
    m0 = pid_m * BM
    ms = m0 + tl.arange(0, BM)
    mm = (ms >= 0) & (ms < ROWS)
    ms64 = ms.to(tl.int64)

    logit = tl.load(INJ + ms64 * INJ_STRIDE + stream, mask=mm, other=0.0).to(tl.float32)
    scale = 2.0 * tl.sigmoid(logit * (1.0 / S))
    if FUSE_MLP:
        sg = (
            tl.sigmoid(tl.load(SHARED_GATE + ms64 * SHARED_GATE_STRIDE, mask=mm, other=0.0).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
    else:
        sg = tl.zeros((BM,), dtype=tl.float32)
    g_base = stream * H

    # Pass 1: combine residual stream into L2-hot COMBINED and accumulate FP32 sum of squares.
    st_ptr = tl.make_block_ptr(STATE + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK_P1), (1, 0))
    blk_ptr = tl.make_block_ptr(BLOCK, (ROWS, H), (H, 1), (m0, 0), (BM, BK_P1), (1, 0))
    cb_ptr = tl.make_block_ptr(COMBINED + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK_P1), (1, 0))
    if FUSE_MLP:
        sh_ptr = tl.make_block_ptr(PROJ_SHARED, (ROWS, H), (H, 1), (m0, 0), (BM, BK_P1), (1, 0))
    sq = tl.zeros((BM,), dtype=tl.float32)
    for _ in range(0, H, BK_P1):
        if CHECK_M:
            bl = tl.load(blk_ptr, boundary_check=(0,), padding_option="zero").to(tl.float32)
            st = tl.load(st_ptr, boundary_check=(0,), padding_option="zero", eviction_policy="evict_first").to(tl.float32)
            if FUSE_MLP:
                sh = tl.load(sh_ptr, boundary_check=(0,), padding_option="zero").to(tl.float32)
                b = (bl + (sh * sg[:, None]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            else:
                b = bl
            c = tl.fma(scale[:, None], b, st).to(tl.bfloat16)
            tl.store(cb_ptr, c, boundary_check=(0,))
        else:
            bl = tl.load(blk_ptr).to(tl.float32)
            st = tl.load(st_ptr, eviction_policy="evict_first").to(tl.float32)
            if FUSE_MLP:
                sh = tl.load(sh_ptr).to(tl.float32)
                b = (bl + (sh * sg[:, None]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            else:
                b = bl
            c = tl.fma(scale[:, None], b, st).to(tl.bfloat16)
            tl.store(cb_ptr, c)
        cf = c.to(tl.float32)
        sq += tl.sum(cf * cf, axis=1)
        st_ptr = tl.advance(st_ptr, (0, BK_P1))
        blk_ptr = tl.advance(blk_ptr, (0, BK_P1))
        cb_ptr = tl.advance(cb_ptr, (0, BK_P1))
        if FUSE_MLP:
            sh_ptr = tl.advance(sh_ptr, (0, BK_P1))
    inv_rms = tl.rsqrt(tl.fma(sq, 1.0 / H, EPS))
    tl.store(INV_RMS + ms64 * S + stream, inv_rms, mask=mm)

    pbase = (ms64 * S + stream)[:, None] * OUT_ROWS
    k = tl.arange(0, BK)
    cols = tl.arange(0, BN0)
    for col0 in tl.static_range(0, OUT_ROWS, BN0):
        c_ptr = tl.make_block_ptr(COMBINED + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK), (1, 0))
        w_ptr = tl.make_block_ptr(DOWN_W, (S * H, DOWN_ROWS), (1, S * H), (stream * H, col0), (BK, BN0), (0, 1))
        acc = tl.zeros((BM, BN0), dtype=tl.float32)
        for k0 in range(0, H, BK):
            if CHECK_M:
                c = tl.load(c_ptr, boundary_check=(0,), padding_option="zero").to(tl.float32)
            else:
                c = tl.load(c_ptr).to(tl.float32)
            g = tl.load(GAIN + g_base + k0 + k).to(tl.float32)
            n = (c * inv_rms[:, None] * g[None, :]).to(tl.bfloat16)
            acc = tl.dot(n, tl.load(w_ptr, boundary_check=(1,), padding_option="zero", eviction_policy="evict_last"), acc)
            c_ptr = tl.advance(c_ptr, (0, BK))
            w_ptr = tl.advance(w_ptr, (BK, 0))
        tl.store(PARTIAL + pbase + (col0 + cols)[None, :], acc, mask=mm[:, None] & ((col0 + cols)[None, :] < OUT_ROWS))


# SM121 (GB10) producer-consumer schedules for no-norm combine-down, keyed by
# (hidden, lowrank) -> (prod_num, prod_den, n_split, window).
# Cooperative launches size grid.x to active_sms * blocks_per_sm and partition producer
# vs consumer CTAs at runtime from tl.num_programs(0). Recording cooperative_grid_policy
# as "clamp_largest_axis" with min_compute_sms = 1 + n_split lets Helios resize exported
# graphs down to any SM121 variant or Green Context partition with >= 1 + n_split SMs.
_SM121_PC_SCHEDULE: dict[tuple[int, int], tuple[int, int, int, int]] = {
    (2560, 320): (3, 16, 3, 36),
    (2048, 256): (1, 4, 2, 48),
}
for (_sched_hidden, _sched_lowrank), (_prod_num, _prod_den, _n_split, _window) in _SM121_PC_SCHEDULE.items():
    if not (0 < _prod_num < _prod_den) or _n_split < 1 or _window < 1:
        raise ValueError(
            f"SM121 PC schedule ({_sched_hidden}, {_sched_lowrank}) has invalid parameters "
            f"({_prod_num}, {_prod_den}, {_n_split}, {_window})"
        )
    if _sched_lowrank + 4 > 512:
        raise ValueError(
            f"SM121 PC schedule ({_sched_hidden}, {_sched_lowrank}) exceeds _reduce_down_partial_silu_row1 BN=512 limit"
        )
    if _sched_lowrank + 4 > _n_split * 128 + (16 if _n_split == 2 else 0):
        raise ValueError(
            f"SM121 PC schedule ({_sched_hidden}, {_sched_lowrank}) leaves PARTIAL tail columns unwritten"
        )
_SM121_PC_MIN_TOKENS = 1024
_SM121_PC_MAX_TOKENS = 16384
_PC_SPIN_TIMEOUT_NS = tl.constexpr(5_000_000_000)


def _sm121_pc_combine_down_config(
    tokens: int,
    hidden: int,
    lowrank: int,
    device: torch.device,
) -> tuple[int, int, int, int, int] | None:
    if device.type != "cuda":
        return None
    if torch.cuda.get_device_capability(device) != (12, 1):
        return None
    if not (_SM121_PC_MIN_TOKENS <= tokens <= _SM121_PC_MAX_TOKENS):
        return None
    cfg = _SM121_PC_SCHEDULE.get((hidden, lowrank))
    if cfg is None:
        return None
    _prod_num, _prod_den, n_split, _window = cfg
    active_sms = int(get_active_sm_count(device))
    if active_sms < 1 + n_split:
        return None
    return (*cfg, active_sms)


try:
    from triton.runtime.errors import OutOfResources as _TritonOutOfResources
except ImportError:
    _TritonOutOfResources = RuntimeError


def _pc_compiled_blocks_per_sm(compiled: object) -> int:
    """Query actual resident CTAs/SM for a compiled Triton kernel without launching it."""
    from cuda.bindings import driver as cuda

    try:
        init_handles = getattr(compiled, "_init_handles", None)
        if callable(init_handles):
            init_handles()
        function = int(getattr(compiled, "function", 0) or 0)
        if function <= 0:
            return 0
        metadata = compiled.metadata
        err, blocks_per_sm = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            cuda.CUfunction(function),
            int(metadata.num_warps) * 32,
            int(metadata.shared),
        )
    except (_TritonOutOfResources, RuntimeError, AttributeError):
        return 0
    if err != cuda.CUresult.CUDA_SUCCESS or int(blocks_per_sm) <= 0:
        return 0
    return int(blocks_per_sm)


def _record_pc_cooperative_capture(
    compiled: object,
    total_ctas: int,
    *,
    n_split: int,
    blocks_per_sm: int | None = None,
) -> None:
    """Record cooperative grid policy and minimum SM floor during graph capture."""
    from b12x._lib.utils import device as b12x_device

    min_sms_local = getattr(b12x_device, "_CAPTURE_MIN_COMPUTE_SMS_LOCAL", None)
    min_sms_active = bool(getattr(min_sms_local, "stack", None))
    record_policy = None
    policy_active = False
    try:
        from ignition.runtime_patches import static_triton as _static_triton

        policy_local = getattr(_static_triton, "_CAPTURE_COOPERATIVE_POLICIES_LOCAL", None)
        policy_active = bool(getattr(policy_local, "stack", None))
        record_policy = getattr(_static_triton, "record_cooperative_grid_policy", None)
    except ImportError:
        pass
    can_record_policy = policy_active and callable(record_policy)
    if not min_sms_active and not can_record_policy:
        return
    init_handles = getattr(compiled, "_init_handles", None)
    if callable(init_handles):
        init_handles()
    if can_record_policy:
        function = int(getattr(compiled, "function", 0) or 0)
        if function <= 0:
            raise ValueError(f"cooperative function handle must be a positive integer, got {function!r}")
        record_policy(function, "clamp_largest_axis")
        if min_sms_active:
            # 1 + n_split guarantees blocks_per_sm * avail_sms >= 1 + n_split even at 1 block/SM,
            # so runtime clamping can never shrink grid.x below 1 producer + 1 consumer group.
            b12x_device.record_min_compute_sms(1 + int(n_split))
    elif min_sms_active:
        # Without cooperative policy tracking, keep the conservative grid-derived SM floor so
        # consumers that do not clamp unannotated cooperative grids cannot understate SM needs.
        if blocks_per_sm is None:
            blocks_per_sm = _pc_compiled_blocks_per_sm(compiled)
        if blocks_per_sm <= 0:
            raise RuntimeError(
                f"cooperative combine-down kernel has invalid occupancy blocks_per_sm={blocks_per_sm}"
            )
        required_sms = (int(total_ctas) + blocks_per_sm - 1) // blocks_per_sm
        b12x_device.record_min_compute_sms(required_sms)


@triton.jit
def _ld_acquire_i32(ptr):
    return tl.inline_asm_elementwise(
        asm="ld.acquire.gpu.global.u32 $0, [$1];",
        constraints="=r,l",
        args=[ptr],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _read_globaltimer_u64(dummy):
    return tl.inline_asm_elementwise(
        asm="mov.u64 $0, %globaltimer;",
        constraints="=l,r",
        args=[dummy],
        dtype=tl.uint64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _ld_acquire_sleep_or_trap_i32(ptr, start_ns, timeout_ns, want_min):
    return tl.inline_asm_elementwise(
        asm=(
            "{ .reg .u64 %now, %dt; .reg .pred %to, %do_trap; "
            "mov.u64 %now, %globaltimer; "
            "sub.u64 %dt, %now, $2; "
            "setp.gt.u64 %to, %dt, $3; "
            "@!%to nanosleep.u32 64; "
            "ld.acquire.gpu.global.u32 $0, [$1]; "
            "setp.lt.and.s32 %do_trap, $0, $4, %to; "
            "@%do_trap trap; }"
        ),
        constraints="=r,l,l,l,r",
        args=[ptr, start_ns, timeout_ns, want_min],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.autotune(configs=[_TILED_DOWN_NO_NORM_CONFIG], key=[])
@triton.jit(do_not_specialize=["SHARED_GATE", "INJ", "ROWS", "INJ_STRIDE", "SHARED_GATE_STRIDE"])
def _combine_norm_down_pc_splitn_no_norm(
    STATE,
    BLOCK,
    PROJ_SHARED,
    SHARED_GATE,
    INJ,
    GAIN,
    DOWN_W,
    COMBINED,
    INV_RMS,
    PARTIAL,
    FLAGS,
    ROWS,
    INJ_STRIDE,
    SHARED_GATE_STRIDE,
    EPS: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    DOWN_ROWS: tl.constexpr,
    OUT_ROWS: tl.constexpr,
    FUSE_MLP: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BK_P1: tl.constexpr,
    CHECK_M: tl.constexpr,
    BN0: tl.constexpr,
    PROD_NUM: tl.constexpr,
    PROD_DEN: tl.constexpr,
    N_SPLIT: tl.constexpr,
    WINDOW: tl.constexpr,
):
    """Producer-consumer SM-partitioned no-norm combine_norm + down projection for SM121.

    Partitions the launched cooperative grid (total_ctas = tl.num_programs(0) >= 1 + N_SPLIT)
    into n_prod producer CTAs and n_cons_groups * N_SPLIT consumer CTAs with zero idle CTAs.
    Producer CTAs run Pass 1 (residual combine + RMS) into L2-hot COMBINED while consumer
    CTAs run Pass 2 (down projection) concurrently across disjoint BN0-column slices of each
    tile. A bounded WINDOW-slot monotonic counter ring in FLAGS prevents producers from
    evicting unconsumed COMBINED tiles from L2 while preserving bit-exact Pass 1/Pass 2
    rounding and FP32 partial accumulation order for any total_ctas >= 1 + N_SPLIT.
    """
    raw_pid = tl.program_id(0)
    total_ctas = tl.num_programs(0)
    target_prod = tl.maximum(1, (total_ctas * PROD_NUM) // PROD_DEN)
    n_cons_groups = tl.maximum(
        1,
        tl.minimum(
            (total_ctas - target_prod + N_SPLIT // 2) // N_SPLIT,
            (total_ctas - 1) // N_SPLIT,
        ),
    )
    n_prod = total_ctas - n_cons_groups * N_SPLIT
    num_m = tl.cdiv(ROWS, BM)
    total_tiles = num_m * S
    STRIDE_GEN: tl.constexpr = N_SPLIT + 1

    if raw_pid < n_prod:
        for t in range(raw_pid, total_tiles, n_prod):
            slot = t % WINDOW
            base = (t // WINDOW) * STRIDE_GEN
            if t >= WINDOW:
                v = _ld_acquire_i32(FLAGS + slot)
                if v < base:
                    t0 = _read_globaltimer_u64(raw_pid)
                    timeout = tl.full((), _PC_SPIN_TIMEOUT_NS, dtype=tl.uint64)
                    while v < base:
                        v = _ld_acquire_sleep_or_trap_i32(FLAGS + slot, t0, timeout, base)
            pid_m = (num_m - 1) - (t // S)
            stream = t % S
            m0 = pid_m * BM
            ms = m0 + tl.arange(0, BM)
            mm = (ms >= 0) & (ms < ROWS)
            ms64 = ms.to(tl.int64)

            logit = tl.load(INJ + ms64 * INJ_STRIDE + stream, mask=mm, other=0.0).to(tl.float32)
            scale = 2.0 * tl.sigmoid(logit * (1.0 / S))
            if FUSE_MLP:
                sg = (
                    tl.sigmoid(tl.load(SHARED_GATE + ms64 * SHARED_GATE_STRIDE, mask=mm, other=0.0).to(tl.float32))
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
            else:
                sg = tl.zeros((BM,), dtype=tl.float32)

            st_ptr = tl.make_block_ptr(STATE + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK_P1), (1, 0))
            blk_ptr = tl.make_block_ptr(BLOCK, (ROWS, H), (H, 1), (m0, 0), (BM, BK_P1), (1, 0))
            cb_ptr = tl.make_block_ptr(COMBINED + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK_P1), (1, 0))
            if FUSE_MLP:
                sh_ptr = tl.make_block_ptr(PROJ_SHARED, (ROWS, H), (H, 1), (m0, 0), (BM, BK_P1), (1, 0))
            sq = tl.zeros((BM,), dtype=tl.float32)
            for _ in range(0, H, BK_P1):
                if CHECK_M:
                    bl = tl.load(blk_ptr, boundary_check=(0,), padding_option="zero").to(tl.float32)
                    st = tl.load(
                        st_ptr, boundary_check=(0,), padding_option="zero", eviction_policy="evict_first"
                    ).to(tl.float32)
                    if FUSE_MLP:
                        sh = tl.load(sh_ptr, boundary_check=(0,), padding_option="zero").to(tl.float32)
                        b = (bl + (sh * sg[:, None]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
                    else:
                        b = bl
                    c = tl.fma(scale[:, None], b, st).to(tl.bfloat16)
                    tl.store(cb_ptr, c, boundary_check=(0,))
                else:
                    bl = tl.load(blk_ptr).to(tl.float32)
                    st = tl.load(st_ptr, eviction_policy="evict_first").to(tl.float32)
                    if FUSE_MLP:
                        sh = tl.load(sh_ptr).to(tl.float32)
                        b = (bl + (sh * sg[:, None]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
                    else:
                        b = bl
                    c = tl.fma(scale[:, None], b, st).to(tl.bfloat16)
                    tl.store(cb_ptr, c)
                cf = c.to(tl.float32)
                sq += tl.sum(cf * cf, axis=1)
                st_ptr = tl.advance(st_ptr, (0, BK_P1))
                blk_ptr = tl.advance(blk_ptr, (0, BK_P1))
                cb_ptr = tl.advance(cb_ptr, (0, BK_P1))
                if FUSE_MLP:
                    sh_ptr = tl.advance(sh_ptr, (0, BK_P1))
            inv_rms = tl.rsqrt(tl.fma(sq, 1.0 / H, EPS))
            tl.store(INV_RMS + ms64 * S + stream, inv_rms, mask=mm)
            # Ensure all threads finish COMBINED and INV_RMS stores before thread 0 releases the slot.
            tl.debug_barrier()
            tl.atomic_add(FLAGS + slot, 1, sem="release")
    else:
        cid = raw_pid - n_prod
        group_id = cid // N_SPLIT
        col_slice = cid % N_SPLIT
        col0 = col_slice * BN0
        k = tl.arange(0, BK)
        cols = tl.arange(0, BN0)
        for t in range(group_id, total_tiles, n_cons_groups):
            slot = t % WINDOW
            base = (t // WINDOW) * STRIDE_GEN
            want_min = base + 1
            v = _ld_acquire_i32(FLAGS + slot)
            if v < want_min:
                t0 = _read_globaltimer_u64(raw_pid)
                timeout = tl.full((), _PC_SPIN_TIMEOUT_NS, dtype=tl.uint64)
                while v < want_min:
                    v = _ld_acquire_sleep_or_trap_i32(FLAGS + slot, t0, timeout, want_min)
            pid_m = (num_m - 1) - (t // S)
            stream = t % S
            m0 = pid_m * BM
            ms = m0 + tl.arange(0, BM)
            mm = (ms >= 0) & (ms < ROWS)
            ms64 = ms.to(tl.int64)
            g_base = stream * H
            inv_rms = tl.load(INV_RMS + ms64 * S + stream, mask=mm, other=0.0)
            pbase = (ms64 * S + stream)[:, None] * OUT_ROWS

            c_ptr = tl.make_block_ptr(COMBINED + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK), (1, 0))
            w_ptr = tl.make_block_ptr(DOWN_W, (S * H, DOWN_ROWS), (1, S * H), (stream * H, col0), (BK, BN0), (0, 1))
            acc = tl.zeros((BM, BN0), dtype=tl.float32)
            for k0 in range(0, H, BK):
                if CHECK_M:
                    c = tl.load(c_ptr, boundary_check=(0,), padding_option="zero").to(tl.float32)
                else:
                    c = tl.load(c_ptr).to(tl.float32)
                g = tl.load(GAIN + g_base + k0 + k).to(tl.float32)
                n = (c * inv_rms[:, None] * g[None, :]).to(tl.bfloat16)
                acc = tl.dot(
                    n,
                    tl.load(w_ptr, boundary_check=(1,), padding_option="zero", eviction_policy="evict_last"),
                    acc,
                )
                c_ptr = tl.advance(c_ptr, (0, BK))
                w_ptr = tl.advance(w_ptr, (BK, 0))
            tl.store(
                PARTIAL + pbase + (col0 + cols)[None, :],
                acc,
                mask=mm[:, None] & ((col0 + cols)[None, :] < OUT_ROWS),
            )
            # When N_SPLIT == 2 and OUT_ROWS includes the 4 next-injection rows past 2 * BN0
            # (R=256, OUT_ROWS=260), slice 1 folds that narrow tail with a 16-column dot tile.
            if (N_SPLIT == 2) and (OUT_ROWS > 2 * BN0):
                if col_slice == 1:
                    c_ptr = tl.make_block_ptr(COMBINED + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK), (1, 0))
                    wt_ptr = tl.make_block_ptr(
                        DOWN_W, (S * H, DOWN_ROWS), (1, S * H), (stream * H, 2 * BN0), (BK, 16), (0, 1)
                    )
                    acct = tl.zeros((BM, 16), dtype=tl.float32)
                    for k0 in range(0, H, BK):
                        if CHECK_M:
                            c = tl.load(c_ptr, boundary_check=(0,), padding_option="zero").to(tl.float32)
                        else:
                            c = tl.load(c_ptr).to(tl.float32)
                        g = tl.load(GAIN + g_base + k0 + k).to(tl.float32)
                        n = (c * inv_rms[:, None] * g[None, :]).to(tl.bfloat16)
                        acct = tl.dot(
                            n,
                            tl.load(wt_ptr, boundary_check=(1,), padding_option="zero", eviction_policy="evict_last"),
                            acct,
                        )
                        c_ptr = tl.advance(c_ptr, (0, BK))
                        wt_ptr = tl.advance(wt_ptr, (BK, 0))
                    ct = tl.arange(0, 16)
                    tl.store(
                        PARTIAL + pbase + (2 * BN0 + ct)[None, :],
                        acct,
                        mask=mm[:, None] & ((2 * BN0 + ct)[None, :] < OUT_ROWS),
                    )
            tl.debug_barrier()
            tl.atomic_add(FLAGS + slot, 1, sem="release")


@triton.autotune(configs=[_TILED_REDUCE_CONFIG], key=[])
@triton.jit(do_not_specialize=["ROWS"])
def _reduce_down_partial_silu_row1(
    PARTIAL,
    BOTTLENECK,
    INJ_OUT,
    ROWS,
    OUT_ROWS: tl.constexpr,
    R: tl.constexpr,
    S: tl.constexpr,
    HAS_NEXT_INJ: tl.constexpr,
    BM: tl.constexpr,
):
    """Single-pass row-wise cross-stream FP32 partial reduction + BF16-rounded ScaledSilu."""
    tl.static_assert(OUT_ROWS <= 512)
    pid = tl.program_id(0)
    ms = pid * BM + tl.arange(0, BM)
    mm = ms < ROWS
    ms64 = ms.to(tl.int64)
    r0 = (ms64 * S + 0)[:, None] * OUT_ROWS
    r1 = (ms64 * S + 1)[:, None] * OUT_ROWS
    r2 = (ms64 * S + 2)[:, None] * OUT_ROWS
    r3 = (ms64 * S + 3)[:, None] * OUT_ROWS
    BN: tl.constexpr = 512 if OUT_ROWS > 256 else 256
    c = tl.arange(0, BN)
    m2 = mm[:, None] & (c[None, :] < OUT_ROWS)
    a = (
        tl.load(PARTIAL + r0 + c[None, :], mask=m2, other=0.0, eviction_policy="evict_first")
        + tl.load(PARTIAL + r1 + c[None, :], mask=m2, other=0.0, eviction_policy="evict_first")
        + tl.load(PARTIAL + r2 + c[None, :], mask=m2, other=0.0, eviction_policy="evict_first")
        + tl.load(PARTIAL + r3 + c[None, :], mask=m2, other=0.0, eviction_policy="evict_first")
    )
    s0 = (a.to(tl.bfloat16).to(tl.float32) * (1.0 / S)).to(tl.bfloat16).to(tl.float32)
    tl.store(
        BOTTLENECK + ms64[:, None] * R + c[None, :],
        (s0 * tl.sigmoid(s0)).to(tl.bfloat16),
        mask=mm[:, None] & (c[None, :] < R),
        eviction_policy="evict_first",
    )
    if HAS_NEXT_INJ:
        j = c - R
        mj = mm[:, None] & (c[None, :] >= R) & (c[None, :] < OUT_ROWS)
        tl.store(
            INJ_OUT + ms64[:, None] * 4 + j[None, :],
            a.to(tl.bfloat16),
            mask=mj,
            eviction_policy="evict_first",
        )

def _validate_tiled_combine_down_warmup(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    combined: torch.Tensor,
    bottleneck: torch.Tensor,
    *,
    has_next_injection: bool,
    normalized: torch.Tensor | None = None,
) -> tuple[int, int, int, int]:
    if state.ndim != 2 or block_output.ndim != 2 or bottleneck.ndim != 2 or down_weight.ndim != 2:
        raise ValueError("tiled combine_down requires 2D state, block_output, bottleneck, and down_weight tensors")
    tokens, residual_width = state.shape
    hidden = block_output.shape[1]
    lowrank = bottleneck.shape[1]
    if hidden <= 0 or hidden % 512 != 0 or residual_width != 4 * hidden:
        raise ValueError(
            f"tiled combine_down requires positive multiple-of-512 hidden with state width 4*H, "
            f"got state {tuple(state.shape)} and block_output {tuple(block_output.shape)}"
        )
    if block_output.shape != (tokens, hidden):
        raise ValueError(
            f"tiled combine_down requires [{tokens}, {hidden}] block_output, got {tuple(block_output.shape)}"
        )
    if lowrank < 64 or lowrank % 64 != 0 or bottleneck.shape != (tokens, lowrank):
        raise ValueError(
            f"tiled combine_down requires multiple-of-64 lowrank >= 64 and [{tokens}, {lowrank}] bottleneck, "
            f"got {tuple(bottleneck.shape)}"
        )
    out_rows = lowrank + (4 if has_next_injection else 0)
    if down_weight.shape[1] != residual_width or down_weight.shape[0] < out_rows:
        raise ValueError(
            f"tiled combine_down requires [>={out_rows}, {residual_width}] down_weight, "
            f"got {tuple(down_weight.shape)}"
        )
    if norm_gain.shape != (residual_width,):
        raise ValueError(
            f"tiled combine_down requires [{residual_width}] norm_gain, got {tuple(norm_gain.shape)}"
        )
    if combined.shape != state.shape or (normalized is not None and normalized.shape != state.shape):
        raise ValueError("tiled combine_down outputs must match state shape")
    if injection_logits.ndim != 2 or injection_logits.shape != (tokens, 4) or injection_logits.stride(1) != 1:
        raise ValueError("tiled combine_down requires row-contiguous injection logits")
    return tokens, hidden, lowrank, out_rows


def _validate_tiled_combine_down_launch(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    cn_options: dict,
    red_options: dict,
    out_rows: int,
    expected_tokens: int,
    shared_projected: torch.Tensor | None,
    shared_gate: torch.Tensor | None,
) -> tuple[int, int, int, int]:
    hidden = cn_options.get("H", 2560)
    streams = cn_options.get("S", 4)
    lowrank = red_options.get("R", 320)
    if streams != 4 or hidden <= 0 or hidden % 512 != 0:
        raise ValueError(
            f"tiled combine_down requires S=4 and positive multiple-of-512 H, got S={streams}, H={hidden}"
        )
    if lowrank < 64 or lowrank % 64 != 0:
        raise ValueError(f"tiled combine_down requires multiple-of-64 R >= 64, got R={lowrank}")
    if out_rows not in (lowrank, lowrank + streams):
        raise ValueError(
            f"tiled combine_down requires out_rows in ({lowrank}, {lowrank + streams}), got {out_rows}"
        )
    residual_width = streams * hidden
    if state.shape != (expected_tokens, residual_width) or state.dtype != torch.bfloat16 or not state.is_contiguous():
        raise ValueError(
            f"tiled combine_down requires contiguous BF16 [{expected_tokens}, {residual_width}] state, "
            f"got {tuple(state.shape)} {state.dtype}"
        )
    if (
        block_output.shape != (expected_tokens, hidden)
        or block_output.dtype != torch.bfloat16
        or not block_output.is_contiguous()
    ):
        raise ValueError(
            f"tiled combine_down requires contiguous BF16 [{expected_tokens}, {hidden}] block_output, "
            f"got {tuple(block_output.shape)} {block_output.dtype}"
        )
    tokens = state.shape[0]
    if (
        injection_logits.ndim != 2
        or injection_logits.shape != (expected_tokens, streams)
        or injection_logits.dtype != torch.bfloat16
        or injection_logits.stride(1) != 1
    ):
        raise ValueError(
            f"tiled combine_down requires row-contiguous BF16 [{expected_tokens}, {streams}] injection logits, "
            f"got {tuple(injection_logits.shape)} {injection_logits.dtype}"
        )
    if norm_gain.shape != (residual_width,) or norm_gain.dtype != torch.float32 or not norm_gain.is_contiguous():
        raise ValueError(
            f"tiled combine_down requires contiguous FP32 [{residual_width}] norm_gain, "
            f"got {tuple(norm_gain.shape)} {norm_gain.dtype}"
        )
    expected_down_rows = cn_options.get("DOWN_ROWS", out_rows)
    if (
        down_weight.ndim != 2
        or tuple(down_weight.shape) != (expected_down_rows, residual_width)
        or down_weight.dtype != torch.bfloat16
        or not down_weight.is_contiguous()
    ):
        raise ValueError(
            f"tiled combine_down requires contiguous BF16 [{expected_down_rows}, {residual_width}] down_weight, "
            f"got {tuple(down_weight.shape)} {down_weight.dtype}"
        )
    if cn_options["FUSE_MLP"]:
        if shared_projected is None or shared_gate is None:
            raise ValueError("fused MLP tiled combine_down requires shared_projected and shared_gate")
        if (
            shared_projected.shape != block_output.shape
            or shared_projected.dtype != torch.bfloat16
            or not shared_projected.is_contiguous()
        ):
            raise ValueError(
                f"fused MLP tiled combine_down requires contiguous BF16 [{expected_tokens}, {hidden}] shared_projected"
            )
        _check_shared_projected_alignment(shared_projected)
        if (
            shared_gate.ndim != 2
            or shared_gate.shape != (tokens, 1)
            or shared_gate.dtype != torch.bfloat16
            or shared_gate.stride(1) != 1
        ):
            raise ValueError("fused MLP tiled combine_down requires row-contiguous BF16 [tokens, 1] shared_gate")
    return tokens, hidden, streams, lowrank


def warmup_tiled_combine_down_no_norm(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    combined: torch.Tensor,
    bottleneck: torch.Tensor,
    *,
    eps: float,
    has_next_injection: bool,
    fuse_mlp: bool = False,
) -> tuple[tuple[int, int, int], dict, tuple[int, int, int], dict, int, int]:
    return warmup_tiled_combine_down(
        state,
        block_output,
        injection_logits,
        norm_gain,
        down_weight,
        combined,
        None,
        bottleneck,
        eps=eps,
        has_next_injection=has_next_injection,
        fuse_mlp=fuse_mlp,
        write_normalized=False,
    )





def _check_shared_projected_alignment(shared_projected: torch.Tensor) -> None:
    if (
        not torch.compiler.is_compiling()
        and get_proxy_mode() is None
        and not isinstance(shared_projected, FakeTensor)
        and shared_projected.numel() > 0
        and shared_projected.data_ptr() % 16 != 0
    ):
        raise ValueError("fused MLP tiled combine_down requires 16-byte aligned shared_projected")


@torch.library.custom_op("flare::hc_assert_shared_projected_aligned", mutates_args=("combined",))
def _hc_assert_shared_projected_aligned(shared_projected: torch.Tensor, combined: torch.Tensor) -> None:
    del combined
    _check_shared_projected_alignment(shared_projected)


@_hc_assert_shared_projected_aligned.register_fake
def _fake_hc_assert_shared_projected_aligned(shared_projected: torch.Tensor, combined: torch.Tensor) -> None:
    del shared_projected, combined
    return None


@torch.library.custom_op(
    "flare::hc_combine_down_pc_splitn",
    mutates_args=("combined", "inv_rms", "partial", "flags"),
)
def _hc_combine_down_pc_splitn(
    state: torch.Tensor,
    block_output: torch.Tensor,
    shared_projected: torch.Tensor,
    shared_gate: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    combined: torch.Tensor,
    inv_rms: torch.Tensor,
    partial: torch.Tensor,
    flags: torch.Tensor,
    tokens: int,
    inj_stride: int,
    shared_gate_stride: int,
    eps: float,
    hidden: int,
    streams: int,
    down_rows: int,
    out_rows: int,
    bn0: int,
    fuse_mlp: bool,
    bm: int,
    bk: int,
    bk_p1: int,
    check_m: bool,
    prod_num: int,
    prod_den: int,
    n_split: int,
    window: int,
) -> None:
    if fuse_mlp:
        _check_shared_projected_alignment(shared_projected)
    min_ctas = 1 + n_split
    active_sms = int(get_active_sm_count(state.device))
    pc_args = (
        state,
        block_output,
        shared_projected,
        shared_gate,
        injection_logits,
        norm_gain,
        down_weight,
        combined,
        inv_rms,
        partial,
        flags,
        tokens,
        inj_stride,
        shared_gate_stride,
    )
    compiled = None
    blocks_per_sm = 0
    if active_sms >= min_ctas:
        try:
            compiled = warmup_triton(
                _combine_norm_down_pc_splitn_no_norm.fn,
                pc_args,
                (min_ctas, 1, 1),
                num_warps=_TILED_DOWN_NO_NORM_CONFIG.num_warps,
                num_stages=_TILED_DOWN_NO_NORM_CONFIG.num_stages,
                EPS=eps,
                H=hidden,
                S=streams,
                DOWN_ROWS=down_rows,
                OUT_ROWS=out_rows,
                BN0=bn0,
                FUSE_MLP=fuse_mlp,
                BM=bm,
                BK=bk,
                BK_P1=bk_p1,
                CHECK_M=check_m,
                enable_fp_fusion=False,
                PROD_NUM=prod_num,
                PROD_DEN=prod_den,
                N_SPLIT=n_split,
                WINDOW=window,
                launch_cooperative_grid=True,
            )
            blocks_per_sm = _pc_compiled_blocks_per_sm(compiled)
        except (_TritonOutOfResources, RuntimeError, KeyError):
            compiled = None
            blocks_per_sm = 0
    total_ctas = active_sms * blocks_per_sm
    if compiled is not None and blocks_per_sm > 0 and total_ctas >= min_ctas:
        compiled[(total_ctas, 1, 1)](*pc_args)
        _record_pc_cooperative_capture(compiled, total_ctas, n_split=n_split, blocks_per_sm=blocks_per_sm)
        return
    # Active SM count on the current stream/context or compiled occupancy of this
    # specialization cannot hold all cooperative CTAs concurrently; fall back to
    # the non-cooperative lockstep kernel (same combined/inv_rms/partial layout).
    _combine_norm_down_tiled_split4_no_norm[(triton.cdiv(tokens, bm) * streams,)](
        state,
        block_output,
        shared_projected,
        shared_gate,
        injection_logits,
        norm_gain,
        down_weight,
        combined,
        inv_rms,
        partial,
        tokens,
        inj_stride,
        shared_gate_stride,
        EPS=eps,
        H=hidden,
        S=streams,
        DOWN_ROWS=down_rows,
        OUT_ROWS=out_rows,
        BN0=bn0,
        FUSE_MLP=fuse_mlp,
        BM=bm,
        BK=bk,
        BK_P1=bk_p1,
        CHECK_M=check_m,
        enable_fp_fusion=False,
    )


@_hc_combine_down_pc_splitn.register_fake
def _fake_hc_combine_down_pc_splitn(*args, **kwargs) -> None:
    return None


def launch_tiled_combine_down_no_norm(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    spec: tuple[tuple[int, int, int], dict, tuple[int, int, int], dict, int, int],
    shared_projected: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    cn_grid, cn_options, red_grid, red_options, out_rows, expected_tokens = spec
    tokens, _hidden, streams, lowrank = _validate_tiled_combine_down_launch(
        state,
        block_output,
        injection_logits,
        norm_gain,
        down_weight,
        cn_options=cn_options,
        red_options=red_options,
        out_rows=out_rows,
        expected_tokens=expected_tokens,
        shared_projected=shared_projected,
        shared_gate=shared_gate,
    )
    device = state.device
    combined = torch.empty_like(state)
    inv_rms = torch.empty((tokens, streams), dtype=torch.float32, device=device)
    partial = torch.empty((tokens, streams, out_rows), dtype=torch.float32, device=device)
    bottleneck = torch.empty((tokens, lowrank), dtype=torch.bfloat16, device=device)
    next_injection = torch.empty((tokens, streams), dtype=torch.bfloat16, device=device) if out_rows > lowrank else None
    proj = block_output if shared_projected is None else shared_projected
    gate = injection_logits if shared_gate is None else shared_gate
    use_pc = "PROD_NUM" in cn_options
    red_kernel = _reduce_down_partial_silu_row1 if use_pc else _reduce_down_partial_silu
    cn_head_args = (
        state,
        block_output,
        proj,
        gate,
        injection_logits,
        norm_gain,
        down_weight,
        combined,
        inv_rms,
        partial,
    )
    cn_tail_args = (tokens, injection_logits.stride(0), gate.stride(0))
    if use_pc:
        flags = torch.zeros((cn_options["WINDOW"],), dtype=torch.int32, device=device)
        _hc_combine_down_pc_splitn(
            *cn_head_args,
            flags,
            *cn_tail_args,
            float(cn_options["EPS"]),
            int(cn_options["H"]),
            int(cn_options["S"]),
            int(cn_options["DOWN_ROWS"]),
            int(cn_options["OUT_ROWS"]),
            int(cn_options["BN0"]),
            bool(cn_options["FUSE_MLP"]),
            int(cn_options["BM"]),
            int(cn_options["BK"]),
            int(cn_options["BK_P1"]),
            bool(cn_options["CHECK_M"]),
            int(cn_options["PROD_NUM"]),
            int(cn_options["PROD_DEN"]),
            int(cn_options["N_SPLIT"]),
            int(cn_options["WINDOW"]),
        )
    else:
        if cn_options["FUSE_MLP"]:
            _hc_assert_shared_projected_aligned(proj, combined)
        torch.library.wrap_triton(_combine_norm_down_tiled_split4_no_norm)[cn_grid](
            *cn_head_args,
            *cn_tail_args,
            **cn_options,
        )
    inj_out_arg = (
        torch.empty((1,), dtype=bottleneck.dtype, device=bottleneck.device)
        if next_injection is None
        else next_injection
    )
    torch.library.wrap_triton(red_kernel)[red_grid](
        partial,
        bottleneck,
        inj_out_arg,
        tokens,
        **red_options,
    )
    return combined, inv_rms, bottleneck, next_injection

def supports_tiled_combine_down(
    tokens: int,
    following_tokens: int,
    following_lowrank: int,
    down_weight: torch.Tensor,
    device: torch.device,
    *,
    has_next_injection: bool = False,
    hidden: int | None = None,
    streams: int = 4,
) -> bool:
    if streams != 4 or down_weight.ndim != 2 or device.type != "cuda":
        return False
    cap = torch.cuda.get_device_capability(device)
    if cap == (12, 1):
        if following_lowrank not in SM121_NO_NORM_RANKS:
            return False
        min_tokens = 4096
    elif cap == (12, 0):
        min_tokens = 4097
    else:
        return False
    if hidden is None:
        if down_weight.shape[1] <= 0 or down_weight.shape[1] % streams != 0:
            return False
        hidden = down_weight.shape[1] // streams
    residual_width = streams * hidden
    min_down_rows = following_lowrank + (streams if has_next_injection else 0)
    return (
        tokens >= min_tokens
        and following_tokens == tokens
        and hidden > 0
        and hidden % 512 == 0
        and following_lowrank >= 64
        and following_lowrank % 64 == 0
        and down_weight.dtype == torch.bfloat16
        and down_weight.is_contiguous()
        and down_weight.shape[1] == residual_width
        and down_weight.shape[0] >= min_down_rows
    )


def warmup_tiled_combine_down(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    combined: torch.Tensor,
    normalized: torch.Tensor | None,
    bottleneck: torch.Tensor,
    *,
    eps: float,
    has_next_injection: bool,
    fuse_mlp: bool = False,
    write_normalized: bool = True,
) -> tuple[tuple[int, int, int], dict, tuple[int, int, int], dict, int, int]:
    if write_normalized and normalized is None:
        raise ValueError("tiled combine_down with write_normalized=True requires normalized tensor")
    tokens, hidden, lowrank, out_rows = _validate_tiled_combine_down_warmup(
        state,
        block_output,
        injection_logits,
        norm_gain,
        down_weight,
        combined,
        bottleneck,
        has_next_injection=has_next_injection,
        normalized=normalized if write_normalized else None,
    )
    pc_cfg = None if write_normalized else _sm121_pc_combine_down_config(tokens, hidden, lowrank, state.device)
    if not write_normalized and lowrank >= 128:
        # BN0=128 keeps register usage within the 2-CTA/SM SM121 occupancy budget
        # (<=45.6 KB SMEM -> 2 * active_sms resident CTAs for R=256 and R=320).
        bn0 = 128
    else:
        bn0 = 256 if lowrank >= 256 else (128 if lowrank >= 128 else 64)
    bm = 64 if write_normalized else 32
    cn_options = {
        "EPS": float(eps),
        "H": hidden,
        "S": 4,
        "DOWN_ROWS": down_weight.shape[0],
        "OUT_ROWS": out_rows,
        "BN0": bn0,
        "FUSE_MLP": bool(fuse_mlp),
        "BM": bm,
        "BK": 64,
        "BK_P1": 128,
        "CHECK_M": tokens % bm != 0,
        "enable_fp_fusion": False,
    }
    cn_cfg = _TILED_DOWN_CONFIG if write_normalized else _TILED_DOWN_NO_NORM_CONFIG
    aux_out = (
        normalized
        if write_normalized
        else torch.empty((tokens, 4), dtype=torch.float32, device=state.device)
    )
    partial = torch.empty((tokens, 4, out_rows), dtype=torch.float32, device=state.device)
    inj_out = torch.empty((tokens, 4), dtype=torch.bfloat16, device=state.device)
    proj_shared_arg = torch.empty_like(block_output) if fuse_mlp else block_output
    gate_arg = torch.zeros((tokens, 1), dtype=state.dtype, device=state.device) if fuse_mlp else injection_logits
    cn_head_args = (
        state,
        block_output,
        proj_shared_arg,
        gate_arg,
        injection_logits,
        norm_gain,
        down_weight,
        combined,
        aux_out,
        partial,
    )
    cn_tail_args = (tokens, injection_logits.stride(0), gate_arg.stride(0))
    lockstep_grid = (triton.cdiv(tokens, bm) * 4, 1, 1)
    lockstep_kernel = (
        _combine_norm_down_tiled_split4 if write_normalized else _combine_norm_down_tiled_split4_no_norm
    )
    lockstep_options = cn_options
    use_pc = False
    if pc_cfg is not None:
        prod_num, prod_den, n_split, window, active_sms = pc_cfg
        min_ctas = 1 + n_split
        pc_options = {
            **cn_options,
            "PROD_NUM": prod_num,
            "PROD_DEN": prod_den,
            "N_SPLIT": n_split,
            "WINDOW": window,
            "launch_cooperative_grid": True,
        }
        flags = torch.zeros((window,), dtype=torch.int32, device=state.device)
        try:
            compiled_pc = warmup_triton(
                _combine_norm_down_pc_splitn_no_norm.fn,
                (*cn_head_args, flags, *cn_tail_args),
                (min_ctas, 1, 1),
                num_warps=cn_cfg.num_warps,
                num_stages=cn_cfg.num_stages,
                **pc_options,
            )
            pc_bps = _pc_compiled_blocks_per_sm(compiled_pc)
        except (_TritonOutOfResources, RuntimeError, KeyError):
            pc_bps = 0
        pc_total_ctas = pc_bps * active_sms
        if pc_bps > 0 and pc_total_ctas >= min_ctas:
            cn_grid = (pc_total_ctas, 1, 1)
            cn_options = pc_options
            red_bm = 1
            red_kernel = _reduce_down_partial_silu_row1
            use_pc = True
    # Prewarm and load handles for the lockstep kernel unconditionally (including when
    # cooperative PC is selected) so a late capture-time residency drop in
    # _hc_combine_down_pc_splitn never first-compiles or loads a module during capture.
    compiled_lockstep = warmup_triton(
        lockstep_kernel.fn,
        (*cn_head_args, *cn_tail_args),
        lockstep_grid,
        num_warps=cn_cfg.num_warps,
        num_stages=cn_cfg.num_stages,
        **lockstep_options,
    )
    init_lockstep_handles = getattr(compiled_lockstep, "_init_handles", None)
    if callable(init_lockstep_handles):
        init_lockstep_handles()
    if not use_pc:
        cn_grid = lockstep_grid
        red_bm = 8
        red_kernel = _reduce_down_partial_silu
    red_grid = (triton.cdiv(tokens, red_bm), 1, 1)
    red_options = {
        "OUT_ROWS": out_rows,
        "R": lowrank,
        "S": 4,
        "HAS_NEXT_INJ": bool(has_next_injection),
        "BM": red_bm,
        "enable_fp_fusion": False,
    }
    warmup_triton(
        red_kernel.fn,
        (partial, bottleneck, inj_out, tokens),
        red_grid,
        num_warps=_TILED_REDUCE_CONFIG.num_warps,
        num_stages=_TILED_REDUCE_CONFIG.num_stages,
        **red_options,
    )
    return cn_grid, cn_options, red_grid, red_options, out_rows, tokens


def launch_tiled_combine_down(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    spec: tuple[tuple[int, int, int], dict, tuple[int, int, int], dict, int, int],
    shared_projected: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    cn_grid, cn_options, red_grid, red_options, out_rows, expected_tokens = spec
    tokens, _hidden, streams, lowrank = _validate_tiled_combine_down_launch(
        state,
        block_output,
        injection_logits,
        norm_gain,
        down_weight,
        cn_options=cn_options,
        red_options=red_options,
        out_rows=out_rows,
        expected_tokens=expected_tokens,
        shared_projected=shared_projected,
        shared_gate=shared_gate,
    )
    device = state.device
    combined = torch.empty_like(state)
    normalized = torch.empty_like(state)
    partial = torch.empty((tokens, streams, out_rows), dtype=torch.float32, device=device)
    bottleneck = torch.empty((tokens, lowrank), dtype=torch.bfloat16, device=device)
    next_injection = torch.empty((tokens, streams), dtype=torch.bfloat16, device=device) if out_rows > lowrank else None
    proj = block_output if shared_projected is None else shared_projected
    gate = injection_logits if shared_gate is None else shared_gate
    if cn_options["FUSE_MLP"]:
        _hc_assert_shared_projected_aligned(proj, combined)
    torch.library.wrap_triton(_combine_norm_down_tiled_split4)[cn_grid](
        state,
        block_output,
        proj,
        gate,
        injection_logits,
        norm_gain,
        down_weight,
        combined,
        normalized,
        partial,
        tokens,
        injection_logits.stride(0),
        gate.stride(0),
        **cn_options,
    )
    inj_out_arg = (
        torch.empty((1,), dtype=bottleneck.dtype, device=bottleneck.device)
        if next_injection is None
        else next_injection
    )
    torch.library.wrap_triton(_reduce_down_partial_silu)[red_grid](
        partial,
        bottleneck,
        inj_out_arg,
        tokens,
        **red_options,
    )
    return combined, normalized, bottleneck, next_injection


@triton.autotune(configs=[_EMBED_INIT_CONFIG], key=[])
@triton.jit(do_not_specialize=["ROWS"])
def _embed_broadcast_down_weff(
    EMBED,
    W_EFF,
    RESIDUAL,
    INV_RMS,
    BOTTLENECK,
    INJ_OUT,
    ROWS,
    EPS: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    DOWN_ROWS: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    CHECK_M: tl.constexpr,
    R: tl.constexpr = 256,
):
    """Single-pass Layer 0 embedding 4-stream broadcast + factored down projection + ScaledSilu.

    Supports R in (256, 320) with DOWN_ROWS = R + 4 (R bottleneck rows followed by 4 injection rows).
    """
    pid_m = tl.program_id(0)
    m0 = pid_m * BM
    ms = m0 + tl.arange(0, BM)
    mm = ms < ROWS
    ms64 = ms.to(tl.int64)

    e_ptr = tl.make_block_ptr(EMBED, (ROWS, H), (H, 1), (m0, 0), (BM, BK), (1, 0))
    r0_ptr = tl.make_block_ptr(RESIDUAL + 0 * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK), (1, 0))
    r1_ptr = tl.make_block_ptr(RESIDUAL + 1 * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK), (1, 0))
    r2_ptr = tl.make_block_ptr(RESIDUAL + 2 * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK), (1, 0))
    r3_ptr = tl.make_block_ptr(RESIDUAL + 3 * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK), (1, 0))
    w_ptr = tl.make_block_ptr(W_EFF, (H, DOWN_ROWS), (1, H), (0, 0), (BK, 256), (0, 1))
    if R > 256:
        w1_ptr = tl.make_block_ptr(W_EFF, (H, DOWN_ROWS), (1, H), (0, 256), (BK, 64), (0, 1))
        acc1 = tl.zeros((BM, 64), dtype=tl.float32)

    acc = tl.zeros((BM, 256), dtype=tl.float32)
    inj0 = tl.zeros((BM,), dtype=tl.float32)
    inj1 = tl.zeros((BM,), dtype=tl.float32)
    inj2 = tl.zeros((BM,), dtype=tl.float32)
    inj3 = tl.zeros((BM,), dtype=tl.float32)
    sq = tl.zeros((BM,), dtype=tl.float32)
    k = tl.arange(0, BK)
    for k0 in range(0, H, BK):
        if CHECK_M:
            e = tl.load(e_ptr, boundary_check=(0,), padding_option="zero")
            tl.store(r0_ptr, e, boundary_check=(0,), eviction_policy="evict_first")
            tl.store(r1_ptr, e, boundary_check=(0,), eviction_policy="evict_first")
            tl.store(r2_ptr, e, boundary_check=(0,), eviction_policy="evict_first")
            tl.store(r3_ptr, e, boundary_check=(0,), eviction_policy="evict_first")
        else:
            e = tl.load(e_ptr)
            tl.store(r0_ptr, e, eviction_policy="evict_first")
            tl.store(r1_ptr, e, eviction_policy="evict_first")
            tl.store(r2_ptr, e, eviction_policy="evict_first")
            tl.store(r3_ptr, e, eviction_policy="evict_first")
        ef = e.to(tl.float32)
        sq += tl.sum(ef * ef, axis=1)
        acc = tl.dot(e, tl.load(w_ptr, eviction_policy="evict_last"), acc)
        if R > 256:
            acc1 = tl.dot(e, tl.load(w1_ptr, eviction_policy="evict_last"), acc1)
            w1_ptr = tl.advance(w1_ptr, (BK, 0))
        wb = R * H + k0 + k
        inj0 += tl.sum(ef * tl.load(W_EFF + wb + 0 * H).to(tl.float32)[None, :], axis=1)
        inj1 += tl.sum(ef * tl.load(W_EFF + wb + 1 * H).to(tl.float32)[None, :], axis=1)
        inj2 += tl.sum(ef * tl.load(W_EFF + wb + 2 * H).to(tl.float32)[None, :], axis=1)
        inj3 += tl.sum(ef * tl.load(W_EFF + wb + 3 * H).to(tl.float32)[None, :], axis=1)
        e_ptr = tl.advance(e_ptr, (0, BK))
        r0_ptr = tl.advance(r0_ptr, (0, BK))
        r1_ptr = tl.advance(r1_ptr, (0, BK))
        r2_ptr = tl.advance(r2_ptr, (0, BK))
        r3_ptr = tl.advance(r3_ptr, (0, BK))
        w_ptr = tl.advance(w_ptr, (BK, 0))

    inv_rms = tl.rsqrt(tl.fma(sq, 1.0 / H, EPS))
    tl.store(INV_RMS + ms64, inv_rms, mask=mm)
    c256 = tl.arange(0, 256)
    a0 = (acc * inv_rms[:, None]).to(tl.bfloat16).to(tl.float32)
    s0 = (a0 * (1.0 / S)).to(tl.bfloat16).to(tl.float32)
    tl.store(BOTTLENECK + ms64[:, None] * R + c256[None, :], (s0 * tl.sigmoid(s0)).to(tl.bfloat16), mask=mm[:, None])
    if R > 256:
        c64 = 256 + tl.arange(0, 64)
        a1 = (acc1 * inv_rms[:, None]).to(tl.bfloat16).to(tl.float32)
        s1 = (a1 * (1.0 / S)).to(tl.bfloat16).to(tl.float32)
        tl.store(BOTTLENECK + ms64[:, None] * R + c64[None, :], (s1 * tl.sigmoid(s1)).to(tl.bfloat16), mask=mm[:, None])
    tl.store(INJ_OUT + ms64 * 4 + 0, (inj0 * inv_rms).to(tl.bfloat16), mask=mm)
    tl.store(INJ_OUT + ms64 * 4 + 1, (inj1 * inv_rms).to(tl.bfloat16), mask=mm)
    tl.store(INJ_OUT + ms64 * 4 + 2, (inj2 * inv_rms).to(tl.bfloat16), mask=mm)
    tl.store(INJ_OUT + ms64 * 4 + 3, (inj3 * inv_rms).to(tl.bfloat16), mask=mm)


def warmup_embed_broadcast_down_weff(
    tokens: int,
    hidden: int,
    w_eff: torch.Tensor,
    *,
    eps: float,
    device: torch.device,
) -> tuple[tuple[int, int, int], dict, int]:
    if tokens <= 0 or hidden <= 0 or hidden % 64 != 0:
        raise ValueError(f"embed_broadcast_down_weff requires positive tokens and hidden % 64 == 0, got {tokens}, {hidden}")
    valid_down_rows = tuple(r + 4 for r in SM121_NO_NORM_RANKS)
    if (
        w_eff.ndim != 2
        or int(w_eff.shape[0]) not in valid_down_rows
        or int(w_eff.shape[1]) != hidden
        or w_eff.dtype != torch.bfloat16
        or not w_eff.is_contiguous()
    ):
        raise ValueError(
            f"embed_broadcast_down_weff requires contiguous BF16 [R+4 in {valid_down_rows}, {hidden}] w_eff, "
            f"got {tuple(w_eff.shape)} {w_eff.dtype}"
        )
    lowrank = int(w_eff.shape[0]) - 4
    bm, bk = 32, 64
    grid = (triton.cdiv(tokens, bm), 1, 1)
    options = {
        "EPS": float(eps),
        "H": hidden,
        "S": 4,
        "DOWN_ROWS": int(w_eff.shape[0]),
        "R": lowrank,
        "BM": bm,
        "BK": bk,
        "CHECK_M": tokens % bm != 0,
    }
    emb = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    res = torch.empty((tokens, 4 * hidden), dtype=torch.bfloat16, device=device)
    ir = torch.empty((tokens,), dtype=torch.float32, device=device)
    bn = torch.empty((tokens, lowrank), dtype=torch.bfloat16, device=device)
    inj = torch.empty((tokens, 4), dtype=torch.bfloat16, device=device)
    warmup_triton(
        _embed_broadcast_down_weff.fn,
        (emb, w_eff, res, ir, bn, inj, tokens),
        grid,
        num_warps=_EMBED_INIT_CONFIG.num_warps,
        num_stages=_EMBED_INIT_CONFIG.num_stages,
        **options,
    )
    return grid, options, int(tokens)


def launch_embed_broadcast_down_weff(
    embedding: torch.Tensor,
    w_eff: torch.Tensor,
    *,
    spec: tuple[tuple[int, int, int], dict, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    grid, options, expected_tokens = spec
    hidden = options["H"]
    down_rows = options["DOWN_ROWS"]
    lowrank = int(options.get("R", down_rows - 4))
    if (
        embedding.ndim != 2
        or tuple(embedding.shape) != (expected_tokens, hidden)
        or embedding.dtype != torch.bfloat16
        or not embedding.is_contiguous()
    ):
        raise ValueError(
            f"embed_broadcast_down_weff requires contiguous BF16 [{expected_tokens}, {hidden}] embedding, "
            f"got {tuple(embedding.shape)} {embedding.dtype}"
        )
    if (
        w_eff.ndim != 2
        or tuple(w_eff.shape) != (down_rows, hidden)
        or w_eff.dtype != torch.bfloat16
        or not w_eff.is_contiguous()
        or w_eff.device != embedding.device
    ):
        raise ValueError(
            f"embed_broadcast_down_weff requires contiguous BF16 [{down_rows}, {hidden}] w_eff on {embedding.device}, "
            f"got {tuple(w_eff.shape)} {w_eff.dtype} on {w_eff.device}"
        )
    dev = embedding.device
    residual = torch.empty((expected_tokens, 4 * hidden), dtype=embedding.dtype, device=dev)
    inv_rms = torch.empty((expected_tokens,), dtype=torch.float32, device=dev)
    bottleneck = torch.empty((expected_tokens, lowrank), dtype=embedding.dtype, device=dev)
    injection = torch.empty((expected_tokens, 4), dtype=embedding.dtype, device=dev)
    torch.library.wrap_triton(_embed_broadcast_down_weff)[grid](
        embedding, w_eff, residual, inv_rms, bottleneck, injection, expected_tokens, **options,
    )
    return residual, inv_rms, bottleneck, injection


@triton.autotune(configs=[_COMBINE_ONLY_MLP_CONFIG], key=[])
@triton.jit(do_not_specialize=["INJ_STRIDE", "SHARED_GATE_STRIDE"])
def _combine_only_mlp_512(
    STATE,
    BLOCK,
    PROJ_SHARED,
    SHARED_GATE,
    INJ,
    COMBINED,
    INJ_STRIDE,
    SHARED_GATE_STRIDE,
    H: tl.constexpr,
    S: tl.constexpr,
):
    """Fused routed + sigmoid(gate)*shared residual injection without following norm."""
    pid = tl.program_id(0).to(tl.int64)
    tok = pid // S
    stream = pid % S
    logit = tl.load(INJ + tok * INJ_STRIDE + stream).to(tl.float32)
    scale = 2.0 * tl.sigmoid(logit * (1.0 / S))
    sg = tl.sigmoid(tl.load(SHARED_GATE + tok * SHARED_GATE_STRIDE).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    k = tl.arange(0, 512)
    b_base = tok * H
    s_base = (tok * S + stream) * H
    for off in tl.static_range(0, H, 512):
        b = (
            tl.load(BLOCK + b_base + off + k).to(tl.float32)
            + (tl.load(PROJ_SHARED + b_base + off + k).to(tl.float32) * sg).to(tl.bfloat16).to(tl.float32)
        ).to(tl.bfloat16).to(tl.float32)
        st = tl.load(STATE + s_base + off + k, eviction_policy="evict_first").to(tl.float32)
        tl.store(COMBINED + s_base + off + k, tl.fma(scale, b, st).to(tl.bfloat16), eviction_policy="evict_first")


def warmup_combine_only_mlp(
    tokens: int,
    hidden: int,
    *,
    device: torch.device,
) -> tuple[tuple[int, int, int], dict, int]:
    if tokens <= 0 or hidden <= 0 or hidden % 512 != 0:
        raise ValueError(f"combine_only_mlp requires positive tokens and hidden % 512 == 0, got {tokens}, {hidden}")
    grid = (tokens * 4, 1, 1)
    options = {"H": hidden, "S": 4, "enable_fp_fusion": False}
    st = torch.empty((tokens, 4 * hidden), dtype=torch.bfloat16, device=device)
    blk = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    sg = torch.empty((tokens, 1), dtype=torch.bfloat16, device=device)
    inj = torch.empty((tokens, 4), dtype=torch.bfloat16, device=device)
    out = torch.empty_like(st)
    warmup_triton(
        _combine_only_mlp_512.fn,
        (st, blk, blk, sg, inj, out, 4, 1),
        grid,
        num_warps=_COMBINE_ONLY_MLP_CONFIG.num_warps,
        num_stages=_COMBINE_ONLY_MLP_CONFIG.num_stages,
        **options,
    )
    return grid, options, int(tokens)


def launch_combine_only_mlp(
    state: torch.Tensor,
    routed: torch.Tensor,
    shared_projected: torch.Tensor,
    shared_gate: torch.Tensor,
    injection_logits: torch.Tensor,
    *,
    spec: tuple[tuple[int, int, int], dict, int],
) -> torch.Tensor:
    grid, options, expected_tokens = spec
    hidden = options["H"]
    if (
        state.ndim != 2
        or tuple(state.shape) != (expected_tokens, 4 * hidden)
        or state.dtype != torch.bfloat16
        or not state.is_contiguous()
    ):
        raise ValueError(
            f"combine_only_mlp requires contiguous BF16 [{expected_tokens}, {4 * hidden}] state, "
            f"got {tuple(state.shape)} {state.dtype}"
        )
    dev = state.device
    if (
        routed.shape != (expected_tokens, hidden)
        or routed.dtype != torch.bfloat16
        or not routed.is_contiguous()
        or routed.device != dev
        or shared_projected.shape != (expected_tokens, hidden)
        or shared_projected.dtype != torch.bfloat16
        or not shared_projected.is_contiguous()
        or shared_projected.device != dev
    ):
        raise ValueError(
            f"combine_only_mlp requires contiguous BF16 [{expected_tokens}, {hidden}] routed and shared_projected on {dev}"
        )
    if shared_gate.shape != (expected_tokens, 1) or shared_gate.dtype != torch.bfloat16 or shared_gate.device != dev:
        raise ValueError(
            f"combine_only_mlp requires BF16 [{expected_tokens}, 1] shared_gate on {dev}, "
            f"got {tuple(shared_gate.shape)} {shared_gate.dtype} on {shared_gate.device}"
        )
    if (
        injection_logits.ndim != 2
        or tuple(injection_logits.shape) != (expected_tokens, 4)
        or injection_logits.dtype != torch.bfloat16
        or injection_logits.stride(1) != 1
        or injection_logits.device != dev
    ):
        raise ValueError(
            f"combine_only_mlp requires row-contiguous BF16 [{expected_tokens}, 4] injection_logits on {dev}"
        )
    combined = torch.empty_like(state)
    torch.library.wrap_triton(_combine_only_mlp_512)[grid](
        state, routed, shared_projected, shared_gate, injection_logits, combined,
        injection_logits.stride(0), shared_gate.stride(0), **options,
    )
    return combined


@triton.jit(do_not_specialize=["ROWS"])
def _ple_combine_down_factored_split4_kernel(
    RESIDUAL,
    CONVOLVED,
    VALUE,
    SIG_GATE,
    GAIN,
    DOWN_W,
    OUT,
    INV_RMS,
    PARTIAL,
    ROWS,
    EPS: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    DOWN_ROWS: tl.constexpr,
    OUT_ROWS: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    CHECK_M: tl.constexpr,
    R: tl.constexpr = 256,
):
    """Single-pass PLE residual combine + factored layer-1 down projection without writing NEXT_NORM.

    Specialized for S=4 and R in (256, 320), OUT_ROWS = R + 4 (accepting DOWN_ROWS >= R + 4,
    including 16-row padded packed_down_projection). Rounds ``(cf * g).to(bf16)`` before
    ``tl.dot`` and applies ``inv_rms`` to the FP32 accumulator, matching the factored no-norm
    HC combine-down contract.
    """
    pid = tl.program_id(0)
    num_m = tl.cdiv(ROWS, BM)
    pid_m = (num_m - 1) - (pid // S)
    stream = pid % S
    m0 = pid_m * BM
    ms = m0 + tl.arange(0, BM)
    mm = (ms >= 0) & (ms < ROWS)
    ms64 = ms.to(tl.int64)
    sig = tl.load(SIG_GATE + ms64 * S + stream, mask=mm, other=-1.0).to(tl.float32)
    live_sig = sig != -1.0
    g_base = stream * H

    res_ptr = tl.make_block_ptr(RESIDUAL + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK), (1, 0))
    cnv_ptr = tl.make_block_ptr(CONVOLVED + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK), (1, 0))
    val_ptr = tl.make_block_ptr(VALUE, (ROWS, H), (H, 1), (m0, 0), (BM, BK), (1, 0))
    out_ptr = tl.make_block_ptr(OUT + stream * H, (ROWS, H), (S * H, 1), (m0, 0), (BM, BK), (1, 0))
    w_ptr = tl.make_block_ptr(DOWN_W, (S * H, DOWN_ROWS), (1, S * H), (stream * H, 0), (BK, 256), (0, 1))
    if R > 256:
        w1_ptr = tl.make_block_ptr(DOWN_W, (S * H, DOWN_ROWS), (1, S * H), (stream * H, 256), (BK, 64), (0, 1))
        acc1 = tl.zeros((BM, 64), dtype=tl.float32)

    acc = tl.zeros((BM, 256), dtype=tl.float32)
    inj0 = tl.zeros((BM,), dtype=tl.float32)
    inj1 = tl.zeros((BM,), dtype=tl.float32)
    inj2 = tl.zeros((BM,), dtype=tl.float32)
    inj3 = tl.zeros((BM,), dtype=tl.float32)
    sq = tl.zeros((BM,), dtype=tl.float32)
    k = tl.arange(0, BK)
    row_stride_w = S * H

    for k0 in range(0, H, BK):
        if CHECK_M:
            v = tl.load(val_ptr, boundary_check=(0,), padding_option="zero").to(tl.float32)
            gv = tl.where(live_sig[:, None], (sig[:, None] * v).to(tl.bfloat16).to(tl.float32), 0.0)
            cv = tl.load(cnv_ptr, boundary_check=(0,), padding_option="zero", eviction_policy="evict_first").to(tl.float32)
            pv = (gv + cv).to(tl.bfloat16).to(tl.float32)
            rv = tl.load(res_ptr, boundary_check=(0,), padding_option="zero", eviction_policy="evict_first").to(tl.float32)
            c = (rv + pv).to(tl.bfloat16)
            tl.store(out_ptr, c, boundary_check=(0,), eviction_policy="evict_first")
        else:
            v = tl.load(val_ptr).to(tl.float32)
            gv = tl.where(live_sig[:, None], (sig[:, None] * v).to(tl.bfloat16).to(tl.float32), 0.0)
            cv = tl.load(cnv_ptr, eviction_policy="evict_first").to(tl.float32)
            pv = (gv + cv).to(tl.bfloat16).to(tl.float32)
            rv = tl.load(res_ptr, eviction_policy="evict_first").to(tl.float32)
            c = (rv + pv).to(tl.bfloat16)
            tl.store(out_ptr, c, eviction_policy="evict_first")
        cf = c.to(tl.float32)
        sq += tl.sum(cf * cf, axis=1)
        g = tl.load(GAIN + g_base + k0 + k).to(tl.float32)
        cg = (cf * g[None, :]).to(tl.bfloat16)
        acc = tl.dot(cg, tl.load(w_ptr, eviction_policy="evict_last"), acc)
        w_ptr = tl.advance(w_ptr, (BK, 0))
        if R > 256:
            acc1 = tl.dot(cg, tl.load(w1_ptr, eviction_policy="evict_last"), acc1)
            w1_ptr = tl.advance(w1_ptr, (BK, 0))
        cgf = cg.to(tl.float32)
        wb = R * row_stride_w + g_base + k0 + k
        inj0 += tl.sum(cgf * tl.load(DOWN_W + wb + 0 * row_stride_w).to(tl.float32)[None, :], axis=1)
        inj1 += tl.sum(cgf * tl.load(DOWN_W + wb + 1 * row_stride_w).to(tl.float32)[None, :], axis=1)
        inj2 += tl.sum(cgf * tl.load(DOWN_W + wb + 2 * row_stride_w).to(tl.float32)[None, :], axis=1)
        inj3 += tl.sum(cgf * tl.load(DOWN_W + wb + 3 * row_stride_w).to(tl.float32)[None, :], axis=1)
        res_ptr = tl.advance(res_ptr, (0, BK))
        cnv_ptr = tl.advance(cnv_ptr, (0, BK))
        val_ptr = tl.advance(val_ptr, (0, BK))
        out_ptr = tl.advance(out_ptr, (0, BK))

    inv_rms = tl.rsqrt(tl.fma(sq, 1.0 / H, EPS))
    tl.store(INV_RMS + ms64 * S + stream, inv_rms, mask=mm)
    pbase = (ms64 * S + stream)[:, None] * OUT_ROWS
    c256 = tl.arange(0, 256)
    tl.store(PARTIAL + pbase + c256[None, :], acc * inv_rms[:, None], mask=mm[:, None])
    if R > 256:
        c64 = 256 + tl.arange(0, 64)
        tl.store(PARTIAL + pbase + c64[None, :], acc1 * inv_rms[:, None], mask=mm[:, None])
    pbase_i = (ms64 * S + stream) * OUT_ROWS + R
    tl.store(PARTIAL + pbase_i + 0, inj0 * inv_rms, mask=mm)
    tl.store(PARTIAL + pbase_i + 1, inj1 * inv_rms, mask=mm)
    tl.store(PARTIAL + pbase_i + 2, inj2 * inv_rms, mask=mm)
    tl.store(PARTIAL + pbase_i + 3, inj3 * inv_rms, mask=mm)


_ple_combine_down_factored_split4 = triton.autotune(
    configs=[_TILED_DOWN_NO_NORM_CONFIG], key=[]
)(_ple_combine_down_factored_split4_kernel)
_ple_combine_down_factored_split4_s2 = triton.autotune(
    configs=[_PLE_COMBINE_DOWN_STAGES2_CONFIG], key=[]
)(_ple_combine_down_factored_split4_kernel)
_PLE_COMBINE_DOWN_KERNELS: dict[int, tuple[object, triton.Config]] = {
    3: (_ple_combine_down_factored_split4, _TILED_DOWN_NO_NORM_CONFIG),
    2: (_ple_combine_down_factored_split4_s2, _PLE_COMBINE_DOWN_STAGES2_CONFIG),
}


def _device_max_shared_memory_optin(device: torch.device) -> int | None:
    """Return the CUDA device's opt-in per-block shared memory limit in bytes, or None on CPU."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    if dev.index is not None and not (0 <= dev.index < torch.cuda.device_count()):
        return None
    try:
        props = torch.cuda.get_device_properties(dev)
    except (AssertionError, RuntimeError):
        return None
    limit = getattr(props, "shared_memory_per_block_optin", None)
    if limit is None or int(limit) <= 0:
        limit = getattr(props, "shared_memory_per_block", 0)
    return int(limit) if int(limit) > 0 else None


def _ple_combine_down_block_m(lowrank: int) -> int:
    """Return ``BM`` for ``_ple_combine_down_factored_split4``.

    At ``R > 256`` (``R=320``), ``BM=32`` holds a 32x320 FP32 accumulator tile
    that spills to local memory (255 regs, 120 B stack on SM121) and exceeds
    SM120/SM121's 99 KiB per-block shared-memory limit at ``num_stages=3``
    (111,104 B). Halving ``BM`` to 16 keeps registers spill-free (144 regs, 0 B
    stack) and reduces 3-stage shared memory to 96,768 B (within 99 KiB).
    """
    return 16 if lowrank > 256 else 32


def _ple_combine_down_stage_candidates(
    lowrank: int,
    max_shared_bytes: int | None,
) -> tuple[int, ...]:
    """Return candidate pipeline stages for ``_ple_combine_down_factored_split4``.

    With ``_ple_combine_down_block_m(lowrank)`` (``BM=16`` for ``R > 256``,
    ``BM=32`` for ``R <= 256``), ``num_stages=3`` fits within SM120/SM121's
    99 KiB (101,376 B) per-block shared-memory limit, so warmup tries
    ``(3, 2)`` and relies on the ``shared > hw_smem`` / ``_init_handles()``
    fallback if a compiler build exceeds the device limit.
    """
    del lowrank, max_shared_bytes
    return (3, 2)


def warmup_ple_combine_down_no_norm(
    tokens: int,
    hidden: int,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    eps: float,
    device: torch.device,
    lowrank: int = 256,
) -> tuple[tuple[int, int, int], dict, tuple[int, int, int], dict, int, int]:
    if tokens <= 0 or hidden <= 0 or hidden % 64 != 0:
        raise ValueError(f"ple_combine_down_no_norm requires positive tokens and hidden % 64 == 0, got {tokens}, {hidden}")
    if lowrank not in SM121_NO_NORM_RANKS:
        raise ValueError(f"ple_combine_down_no_norm requires lowrank in {SM121_NO_NORM_RANKS}, got {lowrank}")
    out_rows = lowrank + 4
    if (
        norm_gain.shape != (4 * hidden,)
        or norm_gain.dtype != torch.float32
        or not norm_gain.is_contiguous()
    ):
        raise ValueError(f"ple_combine_down_no_norm requires contiguous FP32 [{4 * hidden}] norm_gain")
    if (
        down_weight.ndim != 2
        or down_weight.shape[0] < out_rows
        or down_weight.shape[1] != 4 * hidden
        or down_weight.dtype != torch.bfloat16
        or not down_weight.is_contiguous()
    ):
        raise ValueError(f"ple_combine_down_no_norm requires contiguous BF16 [>={out_rows}, {4 * hidden}] down_weight")
    bm, bk = _ple_combine_down_block_m(lowrank), 64
    cn_grid = (triton.cdiv(tokens, bm) * 4, 1, 1)
    cn_options = {
        "EPS": float(eps),
        "H": hidden,
        "S": 4,
        "DOWN_ROWS": int(down_weight.shape[0]),
        "OUT_ROWS": out_rows,
        "R": lowrank,
        "BM": bm,
        "BK": bk,
        "CHECK_M": tokens % bm != 0,
    }
    red_bm = 32
    red_grid = (triton.cdiv(tokens, red_bm), 1, 1)
    red_options = {"OUT_ROWS": out_rows, "R": lowrank, "S": 4, "HAS_NEXT_INJ": True, "BM": red_bm}
    res = torch.empty((tokens, 4 * hidden), dtype=torch.bfloat16, device=device)
    cnv = torch.empty_like(res)
    val = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    sig = torch.empty((tokens, 4), dtype=torch.bfloat16, device=device)
    out = torch.empty_like(res)
    ir = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    part = torch.empty((tokens, 4, out_rows), dtype=torch.float32, device=device)
    bn = torch.empty((tokens, lowrank), dtype=torch.bfloat16, device=device)
    inj = torch.empty((tokens, 4), dtype=torch.bfloat16, device=device)
    hw_smem = _device_max_shared_memory_optin(device)
    selected_stages: int | None = None
    last_oom: Exception | None = None
    with cuda_device_context(device):
        for stages in _ple_combine_down_stage_candidates(lowrank, hw_smem):
            ple_kernel, ple_cfg = _PLE_COMBINE_DOWN_KERNELS[stages]
            try:
                compiled = warmup_triton(
                    ple_kernel.fn,
                    (res, cnv, val, sig, norm_gain, down_weight, out, ir, part, tokens),
                    cn_grid,
                    num_warps=ple_cfg.num_warps,
                    num_stages=ple_cfg.num_stages,
                    **cn_options,
                )
            except _TritonOutOfResources as exc:
                last_oom = exc
                continue
            shared = int(getattr(getattr(compiled, "metadata", None), "shared", 0) or 0)
            if hw_smem is not None and shared > hw_smem:
                last_oom = _TritonOutOfResources(shared, hw_smem, "shared memory")
                continue
            init_handles = getattr(compiled, "_init_handles", None)
            if callable(init_handles):
                try:
                    init_handles()
                except _TritonOutOfResources as exc:
                    last_oom = exc
                    continue
            selected_stages = stages
            break
        if selected_stages is None:
            if last_oom is not None:
                raise last_oom
            raise RuntimeError("ple_combine_down_no_norm found no runnable pipeline stage configuration")
        warmup_triton(
            _reduce_down_partial_silu.fn,
            (part, bn, inj, tokens),
            red_grid,
            num_warps=_TILED_REDUCE_CONFIG.num_warps,
            num_stages=_TILED_REDUCE_CONFIG.num_stages,
            **red_options,
        )
    return cn_grid, cn_options, red_grid, red_options, int(tokens), int(selected_stages)


def launch_ple_combine_down_no_norm(
    residual: torch.Tensor,
    convolved: torch.Tensor,
    value: torch.Tensor,
    sig_gate: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    spec: (
        tuple[tuple[int, int, int], dict, tuple[int, int, int], dict, int]
        | tuple[tuple[int, int, int], dict, tuple[int, int, int], dict, int, int]
    ),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if len(spec) == 5:
        cn_grid, cn_options, red_grid, red_options, expected_tokens = spec
        cn_stages = (
            2
            if int(cn_options.get("R", red_options["R"])) > 256 and int(cn_options.get("BM", 32)) > 16
            else _TILED_DOWN_NO_NORM_CONFIG.num_stages
        )
    elif len(spec) == 6:
        cn_grid, cn_options, red_grid, red_options, expected_tokens, cn_stages = spec
    else:
        raise ValueError(f"ple_combine_down_no_norm requires a 5- or 6-element spec, got {len(spec)}")
    if type(cn_stages) is not int or cn_stages not in _PLE_COMBINE_DOWN_KERNELS:
        raise ValueError(
            f"ple_combine_down_no_norm requires num_stages in {sorted(_PLE_COMBINE_DOWN_KERNELS)}, got {cn_stages!r}"
        )
    hidden = cn_options["H"]
    residual_width = 4 * hidden
    expected_down_rows = cn_options["DOWN_ROWS"]
    lowrank = int(red_options["R"])
    dev = residual.device
    if (
        residual.ndim != 2
        or tuple(residual.shape) != (expected_tokens, residual_width)
        or convolved.ndim != 2
        or tuple(convolved.shape) != (expected_tokens, residual_width)
        or value.ndim != 2
        or tuple(value.shape) != (expected_tokens, hidden)
        or sig_gate.ndim != 2
        or tuple(sig_gate.shape) != (expected_tokens, 4)
        or residual.dtype != torch.bfloat16
        or convolved.dtype != torch.bfloat16
        or value.dtype != torch.bfloat16
        or sig_gate.dtype != torch.bfloat16
        or not residual.is_contiguous()
        or not convolved.is_contiguous()
        or not value.is_contiguous()
        or not sig_gate.is_contiguous()
        or convolved.device != dev
        or value.device != dev
        or sig_gate.device != dev
    ):
        raise ValueError(
            f"ple_combine_down_no_norm requires contiguous BF16 inputs matching [{expected_tokens}, {hidden}] on {dev}"
        )
    if (
        norm_gain.ndim != 1
        or tuple(norm_gain.shape) != (residual_width,)
        or norm_gain.dtype != torch.float32
        or not norm_gain.is_contiguous()
        or norm_gain.device != dev
    ):
        raise ValueError(
            f"ple_combine_down_no_norm requires contiguous FP32 [{residual_width}] norm_gain on {dev}, "
            f"got {tuple(norm_gain.shape)} {norm_gain.dtype} on {norm_gain.device}"
        )
    if (
        down_weight.ndim != 2
        or tuple(down_weight.shape) != (expected_down_rows, residual_width)
        or down_weight.dtype != torch.bfloat16
        or not down_weight.is_contiguous()
        or down_weight.device != dev
    ):
        raise ValueError(
            f"ple_combine_down_no_norm requires contiguous BF16 [{expected_down_rows}, {residual_width}] down_weight on {dev}, "
            f"got {tuple(down_weight.shape)} {down_weight.dtype} on {down_weight.device}"
        )
    out = torch.empty_like(residual)
    inv_rms = torch.empty((expected_tokens, 4), dtype=torch.float32, device=dev)
    partial = torch.empty((expected_tokens, 4, cn_options["OUT_ROWS"]), dtype=torch.float32, device=dev)
    bottleneck = torch.empty((expected_tokens, lowrank), dtype=torch.bfloat16, device=dev)
    next_inj = torch.empty((expected_tokens, 4), dtype=torch.bfloat16, device=dev)
    ple_kernel = _ple_combine_down_factored_split4_s2 if cn_stages == 2 else _ple_combine_down_factored_split4
    torch.library.wrap_triton(ple_kernel)[cn_grid](
        residual, convolved, value, sig_gate, norm_gain, down_weight, out, inv_rms, partial, expected_tokens, **cn_options,
    )
    torch.library.wrap_triton(_reduce_down_partial_silu)[red_grid](
        partial, bottleneck, next_inj, expected_tokens, **red_options,
    )
    return out, inv_rms, bottleneck, next_inj


# ---------------------------------------------------------------------------
# Preparation-time TuningContracts for combine_norm and tiled combine-down
# ---------------------------------------------------------------------------

_SCRATCH_ALIGN = 256


def _device_identity_for_combine(device: torch.device) -> DeviceIdentity | None:
    if device.type != "cuda":
        return None
    cap = tuple(int(v) for v in torch.cuda.get_device_capability(device))
    try:
        sm_count = max(1, int(get_active_sm_count(device)))
    except Exception:
        sm_count = 1
    return DeviceIdentity("nvidia", cap, sm_count, "cuda")


def supports_tunable_combine_norm(
    tokens: int,
    device: torch.device,
    *,
    hidden: int = 2560,
    streams: int = 4,
) -> bool:
    if device.type != "cuda":
        return False
    cap = torch.cuda.get_device_capability(device)
    if cap not in ((12, 0), (12, 1)):
        return False
    return hidden > 0 and hidden % 512 == 0 and streams == 4 and tokens >= 64


@dataclass(frozen=True)
class CombineNormQuery:
    """Problem geometry for preparation-time hyperconnection combine-norm selection."""

    tokens: int
    hidden: int
    streams: int = 4
    fuse_mlp: bool = False
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if isinstance(self.eps, (int, float)) and not isinstance(self.eps, bool):
            object.__setattr__(self, "eps", float(self.eps))


def _validate_combine_norm_query(query, device) -> None:
    del device
    if not isinstance(query, CombineNormQuery):
        raise TypeError("flare.hyperconnection_combine_norm queries must be CombineNormQuery")
    for field_name in ("tokens", "hidden", "streams"):
        value = getattr(query, field_name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"combine_norm {field_name} must be a positive integer")
    if query.streams != 4:
        raise ValueError("flare.hyperconnection_combine_norm requires streams == 4")
    if query.hidden % 512 != 0:
        raise ValueError("flare.hyperconnection_combine_norm requires hidden divisible by 512")
    if type(query.fuse_mlp) is not bool:
        raise TypeError("flare.hyperconnection_combine_norm fuse_mlp must be a bool")
    if type(query.eps) is not float or not (0.0 < query.eps < float("inf")):
        raise ValueError("flare.hyperconnection_combine_norm eps must be a positive finite float")


_COMBINE_NORM_LEGAL_TACTICS: tuple[tuple, ...] = (
    ("triton", False),
    ("triton", True),
    ("b12x",),
)


def _combine_norm_default_tactic(query: CombineNormQuery, device: DeviceIdentity | None) -> tuple:
    cap = None if device is None else device.compute_capability
    if cap == (12, 0):
        min_tokens = 64 if query.fuse_mlp else 1024
        if query.tokens >= min_tokens:
            return ("triton", 2048 < query.tokens <= 4096)
        return ("b12x",)
    if cap == (12, 1):
        min_tokens = 1024 if (query.fuse_mlp and query.hidden >= 2560) else 2048
        if query.hidden in (2048, 2560) and query.tokens >= min_tokens:
            return ("triton", 2048 < query.tokens <= 4096)
        return ("b12x",)
    return ("b12x",)


def _combine_norm_tactics(query: CombineNormQuery, device: DeviceIdentity | None) -> tuple[tuple, ...]:
    default = _combine_norm_default_tactic(query, device)
    return (default, *(tactic for tactic in _COMBINE_NORM_LEGAL_TACTICS if tactic != default))


def _validate_combine_norm_config(query, config, device) -> None:
    del query, device
    if not isinstance(config, NativeConfig):
        raise TypeError("flare.hyperconnection_combine_norm configs must be NativeConfig")
    if config.tactic not in _COMBINE_NORM_LEGAL_TACTICS:
        raise ValueError(f"{config.tactic!r} is not a legal flare.hyperconnection_combine_norm tactic")


_COMBINE_NORM_QUERY_FIELDS = frozenset(field.name for field in fields(CombineNormQuery))

COMBINE_NORM_CONTRACT = TuningContract(
    component_id="flare.hyperconnection_combine_norm",
    query_schema_version=1,
    config_schema_version=1,
    query_fields=_COMBINE_NORM_QUERY_FIELDS,
    config_fields=frozenset({"tactic"}),
    encode_query=lambda query: {name: getattr(query, name) for name in _COMBINE_NORM_QUERY_FIELDS},
    encode_config=NativeConfig.to_dict,
    decode_config=NativeConfig.from_config,
    validate_query=_validate_combine_norm_query,
    validate_config=_validate_combine_norm_config,
    default_config=lambda query, device: NativeConfig(_combine_norm_default_tactic(query, device)),
    knobs=(Knob(name="tactic", values=None),),
    parameters=lambda query, device: {"tactic": _combine_norm_tactics(query, device)},
    semantic_version=1,
)


def _mlp_fold_scratch_layout(tokens: int, hidden: int) -> tuple[int, int, int, int]:
    blk_bytes = tokens * hidden * 2
    sg_f32_off = align_up(blk_bytes, _SCRATCH_ALIGN)
    sg_bf16_off = align_up(sg_f32_off + tokens * 4, _SCRATCH_ALIGN)
    total = align_up(sg_bf16_off + tokens * 2, _SCRATCH_ALIGN)
    return 0, sg_f32_off, sg_bf16_off, total


def _mlp_fold_scratch_views(
    scratch: torch.Tensor, tokens: int, hidden: int, base_offset: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    blk_off, sg_f32_off, sg_bf16_off, _ = _mlp_fold_scratch_layout(tokens, hidden)
    b0 = base_offset + blk_off
    b1 = base_offset + sg_f32_off
    b2 = base_offset + sg_bf16_off
    blk = scratch[b0 : b0 + tokens * hidden * 2].view(torch.bfloat16).view(tokens, hidden)
    sg_f32 = scratch[b1 : b1 + tokens * 4].view(torch.float32).view(tokens, 1)
    sg_bf16 = scratch[b2 : b2 + tokens * 2].view(torch.bfloat16).view(tokens, 1)
    return blk, sg_f32, sg_bf16


def _fold_mlp_into_scratch(
    block_output: torch.Tensor,
    shared_projected: torch.Tensor,
    shared_gate: torch.Tensor,
    scratch: torch.Tensor,
    *,
    tokens: int,
    hidden: int,
    base_offset: int = 0,
) -> torch.Tensor:
    blk, sg_f32, sg_bf16 = _mlp_fold_scratch_views(scratch, tokens, hidden, base_offset=base_offset)
    sg_f32.copy_(shared_gate)
    torch.sigmoid(sg_f32, out=sg_f32)
    sg_bf16.copy_(sg_f32)
    torch.mul(shared_projected, sg_bf16, out=blk)
    torch.add(blk, block_output, out=blk)
    return blk


def _combine_norm_scratch_bytes(query: CombineNormQuery, tactic: tuple) -> int:
    if tactic[0] == "b12x" and query.fuse_mlp:
        return _mlp_fold_scratch_layout(query.tokens, query.hidden)[3]
    return 0


def _b12x_combine_norm_query_and_config(query: CombineNormQuery, device: DeviceIdentity | None):
    from b12x.norm.hyperconnection._preparation import _program_query_payload
    from b12x.norm.hyperconnection._tuning import HyperConnectionQuery
    from b12x.norm.hyperconnection._tuning import TUNING as HC_TUNING

    hc_query = HyperConnectionQuery(
        operation="combine_norm",
        dtype="bfloat16",
        max_tokens=query.tokens,
        hidden_size=query.hidden,
        streams=query.streams,
        lowrank=256,
        eps=query.eps,
        zero_centered=False,
        weight_dtype="float32",
        output_mode="provided",
    )
    hc_config = HC_TUNING.default_config(hc_query, device)
    program_query = _program_query_payload(HC_TUNING.encode_query(hc_query))
    return hc_query, hc_config, program_query


def _triton_combine_norm_spec(query: CombineNormQuery, evict_res: bool) -> tuple[tuple[int, int, int], dict]:
    grid = (query.tokens * query.streams, 1, 1)
    options = {
        "EPS": float(query.eps),
        "H": query.hidden,
        "S": query.streams,
        "EVICT_RES": bool(evict_res),
        "FUSE_MLP": bool(query.fuse_mlp),
        "enable_fp_fusion": False,
    }
    return grid, options


@program_cache(scope="preparation")
def compile_combine_norm_triton(payload, tactic, ordinal):
    query = CombineNormQuery(**dict(payload))
    _, evict_res = tactic
    grid, options = _triton_combine_norm_spec(query, bool(evict_res))
    state = torch.empty((query.tokens, query.streams * query.hidden), dtype=torch.bfloat16, device="meta")
    block = torch.empty((query.tokens, query.hidden), dtype=torch.bfloat16, device="meta")
    shared_gate = torch.empty((query.tokens, 1), dtype=torch.bfloat16, device="meta")
    inj = torch.empty((query.tokens, query.streams), dtype=torch.bfloat16, device="meta")
    gain = torch.empty((query.streams * query.hidden,), dtype=torch.float32, device="meta")
    combined = torch.empty_like(state)
    normalized = torch.empty_like(state)
    with torch.cuda.device(ordinal), compile_only_launches():
        prog = launch_triton(
            _combine_norm_512.fn,
            grid,
            state,
            block,
            block,
            shared_gate,
            inj,
            gain,
            combined,
            normalized,
            query.streams,
            1,
            num_warps=_COMBINE_NORM_CONFIG.num_warps,
            num_stages=_COMBINE_NORM_CONFIG.num_stages,
            **options,
        )
    return {"combine_norm": prog}


@dataclass(frozen=True)
class CombineNormState:
    query: CombineNormQuery
    tactic: tuple
    grid: tuple[int, int, int] | None = None
    programs: dict | None = None
    b12x_launch: object | None = None

    def run(
        self,
        state: torch.Tensor,
        block_output: torch.Tensor,
        shared_projected: torch.Tensor,
        shared_gate: torch.Tensor,
        injection_logits: torch.Tensor,
        norm_gain: torch.Tensor,
        combined: torch.Tensor,
        normalized: torch.Tensor,
        scratch: torch.Tensor,
        apply_mlp_fuse: bool,
    ) -> None:
        if self.tactic[0] == "triton":
            self.programs["combine_norm"][self.grid](
                state,
                block_output,
                shared_projected,
                shared_gate,
                injection_logits,
                norm_gain,
                combined,
                normalized,
                injection_logits.stride(0),
                shared_gate.stride(0),
            )
            return
        if apply_mlp_fuse:
            blk = _fold_mlp_into_scratch(
                block_output,
                shared_projected,
                shared_gate,
                scratch,
                tokens=self.query.tokens,
                hidden=self.query.hidden,
            )
        else:
            blk = block_output
        self.b12x_launch(state, blk, injection_logits, norm_gain, combined, normalized)


def plan_combine_norm(query: CombineNormQuery, *, device: torch.device) -> Plan:
    _validate_combine_norm_query(query, None)
    payload = COMBINE_NORM_CONTRACT.encode_query(query)
    device = torch.device(device)

    def compile_jobs(config, detected):
        tactic = config.tactic
        if tactic[0] == "triton":
            return (
                CompileJob.create(
                    f"{__name__}:compile_combine_norm_triton",
                    payload,
                    tactic,
                    CompileJob.DEVICE_ORDINAL,
                ),
            )
        _hc_query, hc_config, program_query = _b12x_combine_norm_query_and_config(query, detected.identity)
        return (
            CompileJob.create(
                "b12x.norm.hyperconnection._preparation:_compile_hyperconnection",
                program_query,
                hc_config.to_dict(),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, detected):
        nbytes = _combine_norm_scratch_bytes(query, config.tactic)
        if nbytes <= 0:
            return MemoryRequirements()
        return MemoryRequirements(
            scratch=(
                scratch_buffer_spec(
                    COMBINE_NORM_CONTRACT.component_id,
                    nbytes=nbytes,
                    device=torch.device("cuda", detected.ordinal),
                ),
            )
        )

    def materialize(selection, detected):
        tactic = selection.config.tactic
        if tactic[0] == "triton":
            grid, _ = _triton_combine_norm_spec(query, bool(tactic[1]))
            programs = compile_combine_norm_triton(payload, tactic, detected.ordinal)
            load_programs(programs)
            state = CombineNormState(query=query, tactic=tactic, grid=grid, programs=programs)
            return attach_programs(state, *programs.values())
        from b12x.norm.hyperconnection._preparation import _compile_hyperconnection, _launcher

        hc_query, hc_config, program_query = _b12x_combine_norm_query_and_config(query, detected.identity)
        compiled = _compile_hyperconnection(program_query, hc_config.to_dict(), detected.ordinal)
        load_programs(compiled)
        launch = _launcher(hc_query, hc_config, compiled)
        state = CombineNormState(query=query, tactic=tactic, b12x_launch=launch)
        return attach_programs(state, compiled)

    return custom_plan(
        contract=COMBINE_NORM_CONTRACT,
        query=query,
        compile_jobs=compile_jobs,
        memory_requirements=memory,
        materialize=materialize,
        device=device,
    )


@torch.library.custom_op(
    "flare::hc_combine_norm_tuned",
    mutates_args=("combined", "normalized", "scratch"),
)
def _execute_combine_norm_tuned(
    state: torch.Tensor,
    block_output: torch.Tensor,
    shared_projected: torch.Tensor,
    shared_gate: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    combined: torch.Tensor,
    normalized: torch.Tensor,
    scratch: torch.Tensor,
    apply_mlp_fuse: bool,
    handle: int,
) -> None:
    plan = plan_from_handle(handle)
    prepared_state = require_prepared(plan, plan.component_id, state.device)
    prepared_state.run(
        state,
        block_output,
        shared_projected,
        shared_gate,
        injection_logits,
        norm_gain,
        combined,
        normalized,
        scratch,
        apply_mlp_fuse,
    )


@_execute_combine_norm_tuned.register_fake
def _fake_combine_norm_tuned(
    state: torch.Tensor,
    block_output: torch.Tensor,
    shared_projected: torch.Tensor,
    shared_gate: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    combined: torch.Tensor,
    normalized: torch.Tensor,
    scratch: torch.Tensor,
    apply_mlp_fuse: bool,
    handle: int,
) -> None:
    del (
        state,
        block_output,
        shared_projected,
        shared_gate,
        injection_logits,
        norm_gain,
        combined,
        normalized,
        scratch,
        apply_mlp_fuse,
        handle,
    )


def launch_combine_norm_plan(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    *,
    plan: Plan,
    query: CombineNormQuery,
    scratch_layout: tuple[tuple[tuple[int, ...], torch.dtype], ...],
    shared_projected: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    out_combined: torch.Tensor | None = None,
    out_normalized: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    expected_tokens = query.tokens
    hidden = query.hidden
    streams = query.streams
    residual_width = streams * hidden
    if state.shape != (expected_tokens, residual_width) or state.dtype != torch.bfloat16 or not state.is_contiguous():
        raise ValueError(
            f"combine_norm requires contiguous BF16 [{expected_tokens}, {residual_width}] state, "
            f"got {tuple(state.shape)} {state.dtype}"
        )
    if (
        block_output.shape != (expected_tokens, hidden)
        or block_output.dtype != torch.bfloat16
        or not block_output.is_contiguous()
    ):
        raise ValueError(
            f"combine_norm requires contiguous BF16 [{expected_tokens}, {hidden}] block_output, "
            f"got {tuple(block_output.shape)} {block_output.dtype}"
        )
    if (
        injection_logits.ndim != 2
        or injection_logits.shape != (expected_tokens, streams)
        or injection_logits.dtype != torch.bfloat16
        or injection_logits.stride(1) != 1
    ):
        raise ValueError(
            f"combine_norm requires row-contiguous BF16 [{expected_tokens}, {streams}] injection logits, "
            f"got {tuple(injection_logits.shape)} {injection_logits.dtype}"
        )
    if norm_gain.shape != (residual_width,) or norm_gain.dtype != torch.float32 or not norm_gain.is_contiguous():
        raise ValueError(
            f"combine_norm requires contiguous FP32 [{residual_width}] norm_gain, "
            f"got {tuple(norm_gain.shape)} {norm_gain.dtype}"
        )
    apply_mlp_fuse = shared_projected is not None or shared_gate is not None
    if apply_mlp_fuse:
        if shared_projected is None or shared_gate is None:
            raise ValueError("fused MLP combine_norm requires shared_projected and shared_gate")
        if (
            shared_projected.shape != block_output.shape
            or shared_projected.dtype != torch.bfloat16
            or not shared_projected.is_contiguous()
        ):
            raise ValueError(
                f"fused MLP combine_norm requires contiguous BF16 [{expected_tokens}, {hidden}] shared_projected"
            )
        if (
            shared_gate.ndim != 2
            or shared_gate.shape != (expected_tokens, 1)
            or shared_gate.dtype != torch.bfloat16
            or shared_gate.stride(1) != 1
        ):
            raise ValueError("fused MLP combine_norm requires row-contiguous BF16 [tokens, 1] shared_gate")
    elif (
        query.fuse_mlp
        and getattr(plan, "prepared", None) is not None
        and plan.prepared.selection.config.tactic[0] == "triton"
    ):
        raise ValueError("fused MLP combine_norm requires shared_projected and shared_gate")
    combined = torch.empty_like(state) if out_combined is None else out_combined
    normalized = torch.empty_like(state) if out_normalized is None else out_normalized
    proj = block_output if shared_projected is None else shared_projected
    gate = injection_logits if shared_gate is None else shared_gate
    if apply_mlp_fuse and scratch_layout:
        scratch_shape, scratch_dtype = scratch_layout[0]
        scratch = torch.empty(scratch_shape, dtype=scratch_dtype, device=state.device)
    else:
        scratch = torch.empty((1,), dtype=torch.uint8, device=state.device)
    _execute_combine_norm_tuned(
        state,
        block_output,
        proj,
        gate,
        injection_logits,
        norm_gain,
        combined,
        normalized,
        scratch,
        apply_mlp_fuse,
        plan.handle,
    )
    return combined, normalized


def _pc_n_split_for_out_rows(out_rows: int) -> int | None:
    if out_rows <= 128:
        return 1
    if out_rows <= 272:
        return 2
    if out_rows <= 384:
        return 3
    if out_rows <= 512:
        return 4
    return None


@dataclass(frozen=True)
class TiledCombineDownQuery:
    """Problem geometry for preparation-time tiled combine-down selection."""

    tokens: int
    hidden: int
    lowrank: int
    down_rows: int
    streams: int = 4
    has_next_injection: bool = False
    fuse_mlp: bool = False
    write_normalized: bool = False
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if isinstance(self.eps, (int, float)) and not isinstance(self.eps, bool):
            object.__setattr__(self, "eps", float(self.eps))

    @property
    def out_rows(self) -> int:
        return self.lowrank + (self.streams if self.has_next_injection else 0)


def _validate_tiled_combine_down_query(query, device) -> None:
    del device
    if not isinstance(query, TiledCombineDownQuery):
        raise TypeError("flare.hyperconnection_tiled_combine_down queries must be TiledCombineDownQuery")
    for field_name in ("tokens", "hidden", "lowrank", "down_rows", "streams"):
        value = getattr(query, field_name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"tiled combine_down {field_name} must be a positive integer")
    if query.streams != 4:
        raise ValueError("flare.hyperconnection_tiled_combine_down requires streams == 4")
    if query.hidden % 512 != 0:
        raise ValueError("flare.hyperconnection_tiled_combine_down requires hidden divisible by 512")
    if query.lowrank < 64 or query.lowrank % 64 != 0:
        raise ValueError("flare.hyperconnection_tiled_combine_down requires lowrank >= 64 divisible by 64")
    for flag_name in ("has_next_injection", "fuse_mlp", "write_normalized"):
        if type(getattr(query, flag_name)) is not bool:
            raise TypeError(f"flare.hyperconnection_tiled_combine_down {flag_name} must be a bool")
    if query.down_rows < query.out_rows:
        raise ValueError("flare.hyperconnection_tiled_combine_down down_rows must cover out_rows")
    if type(query.eps) is not float or not (0.0 < query.eps < float("inf")):
        raise ValueError("flare.hyperconnection_tiled_combine_down eps must be a positive finite float")


def _tiled_combine_down_legal_tactics(
    query: TiledCombineDownQuery, device: DeviceIdentity | None
) -> tuple[tuple, ...]:
    if not query.write_normalized:
        bn0 = 128 if query.lowrank >= 128 else 64
        tactics: list[tuple] = [("lockstep", 32, bn0)]
        n_split = _pc_n_split_for_out_rows(query.out_rows) if query.lowrank >= 128 else None
        if n_split is not None and (
            device is None
            or (device.compute_capability == (12, 1) and device.sm_count >= 1 + n_split)
        ):
            tactics.extend(
                (
                    ("pc", 3, 16, n_split, 36),
                    ("pc", 1, 4, n_split, 48),
                    ("pc", 1, 6, n_split, 32),
                )
            )
        return tuple(tactics)
    bn0_norm = 256 if query.lowrank >= 256 else (128 if query.lowrank >= 128 else 64)
    bn0_small = 128 if query.lowrank >= 128 else 64
    return (
        ("lockstep", 64, bn0_norm),
        ("lockstep", 32, bn0_small),
        ("b12x",),
    )


def _tiled_combine_down_default_tactic(
    query: TiledCombineDownQuery, device: DeviceIdentity | None
) -> tuple:
    cap = None if device is None else device.compute_capability
    if not query.write_normalized:
        bn0 = 128 if query.lowrank >= 128 else 64
        if cap == (12, 1) and _SM121_PC_MIN_TOKENS <= query.tokens <= _SM121_PC_MAX_TOKENS:
            sched = _SM121_PC_SCHEDULE.get((query.hidden, query.lowrank))
            if sched is not None:
                prod_num, prod_den, n_split, window = sched
                max_cols = 272 if n_split == 2 else n_split * 128
                if (
                    device.sm_count >= 1 + n_split
                    and query.out_rows <= 512
                    and query.out_rows <= max_cols
                ):
                    return ("pc", prod_num, prod_den, n_split, window)
        return ("lockstep", 32, bn0)
    bn0_norm = 256 if query.lowrank >= 256 else (128 if query.lowrank >= 128 else 64)
    if cap == (12, 0) and query.tokens >= 4097:
        return ("lockstep", 64, bn0_norm)
    if cap == (12, 1) and query.tokens >= 4096 and query.lowrank in SM121_NO_NORM_RANKS:
        return ("lockstep", 64, bn0_norm)
    return ("b12x",)


def _tiled_combine_down_tactics(
    query: TiledCombineDownQuery, device: DeviceIdentity | None
) -> tuple[tuple, ...]:
    legal = _tiled_combine_down_legal_tactics(query, device)
    default = _tiled_combine_down_default_tactic(query, device)
    return (default, *(tactic for tactic in legal if tactic != default))


def _validate_tiled_combine_down_config(query, config, device) -> None:
    if not isinstance(config, NativeConfig):
        raise TypeError("flare.hyperconnection_tiled_combine_down configs must be NativeConfig")
    if config.tactic not in _tiled_combine_down_legal_tactics(query, device):
        raise ValueError(f"{config.tactic!r} is not a legal flare.hyperconnection_tiled_combine_down tactic")


_TILED_COMBINE_DOWN_QUERY_FIELDS = frozenset(field.name for field in fields(TiledCombineDownQuery))

TILED_COMBINE_DOWN_CONTRACT = TuningContract(
    component_id="flare.hyperconnection_tiled_combine_down",
    query_schema_version=1,
    config_schema_version=1,
    query_fields=_TILED_COMBINE_DOWN_QUERY_FIELDS,
    config_fields=frozenset({"tactic"}),
    encode_query=lambda query: {name: getattr(query, name) for name in _TILED_COMBINE_DOWN_QUERY_FIELDS},
    encode_config=NativeConfig.to_dict,
    decode_config=NativeConfig.from_config,
    validate_query=_validate_tiled_combine_down_query,
    validate_config=_validate_tiled_combine_down_config,
    default_config=lambda query, device: NativeConfig(_tiled_combine_down_default_tactic(query, device)),
    knobs=(Knob(name="tactic", values=None),),
    parameters=lambda query, device: {"tactic": _tiled_combine_down_tactics(query, device)},
    semantic_version=1,
)


def _tiled_combine_down_scratch_bytes(query: TiledCombineDownQuery, tactic: tuple) -> int:
    if tactic[0] == "b12x":
        proj_bytes = align_up(query.tokens * query.out_rows * 2, _SCRATCH_ALIGN)
        if query.fuse_mlp:
            return proj_bytes + _mlp_fold_scratch_layout(query.tokens, query.hidden)[3]
        return proj_bytes
    return align_up(query.tokens * query.streams * query.out_rows * 4, _SCRATCH_ALIGN)


def _tiled_combine_down_triton_options(query: TiledCombineDownQuery, *, bm: int, bn0: int) -> dict:
    return {
        "EPS": float(query.eps),
        "H": query.hidden,
        "S": query.streams,
        "DOWN_ROWS": query.down_rows,
        "OUT_ROWS": query.out_rows,
        "BN0": int(bn0),
        "FUSE_MLP": bool(query.fuse_mlp),
        "BM": int(bm),
        "BK": 64,
        "BK_P1": 128,
        "CHECK_M": query.tokens % bm != 0,
        "enable_fp_fusion": False,
    }


def _tiled_combine_down_reduce_options(query: TiledCombineDownQuery, *, red_bm: int) -> dict:
    return {
        "OUT_ROWS": query.out_rows,
        "R": query.lowrank,
        "S": query.streams,
        "HAS_NEXT_INJ": bool(query.has_next_injection),
        "BM": int(red_bm),
        "enable_fp_fusion": False,
    }


def _b12x_tiled_queries_and_configs(query: TiledCombineDownQuery, device: DeviceIdentity | None):
    from b12x.norm.hyperconnection._preparation import _program_query_payload
    from b12x.norm.hyperconnection._tuning import HyperConnectionQuery
    from b12x.norm.hyperconnection._tuning import TUNING as HC_TUNING

    cn_query = HyperConnectionQuery(
        operation="combine_norm",
        dtype="bfloat16",
        max_tokens=query.tokens,
        hidden_size=query.hidden,
        streams=query.streams,
        lowrank=query.lowrank,
        eps=query.eps,
        zero_centered=False,
        weight_dtype="float32",
        output_mode="provided",
    )
    cn_config = HC_TUNING.default_config(cn_query, device)
    cn_prog_query = _program_query_payload(HC_TUNING.encode_query(cn_query))

    silu_query = HyperConnectionQuery(
        operation="scaled_silu",
        dtype="bfloat16",
        max_tokens=query.tokens,
        hidden_size=query.hidden,
        streams=query.streams,
        lowrank=query.lowrank,
    )
    silu_config = HC_TUNING.default_config(silu_query, device)
    silu_prog_query = _program_query_payload(HC_TUNING.encode_query(silu_query))
    return (cn_query, cn_config, cn_prog_query), (silu_query, silu_config, silu_prog_query)


def _tiled_combine_down_meta_args(query: TiledCombineDownQuery):
    state = torch.empty((query.tokens, query.streams * query.hidden), dtype=torch.bfloat16, device="meta")
    block = torch.empty((query.tokens, query.hidden), dtype=torch.bfloat16, device="meta")
    shared_gate = torch.empty((query.tokens, 1), dtype=torch.bfloat16, device="meta")
    inj = torch.empty((query.tokens, query.streams), dtype=torch.bfloat16, device="meta")
    gain = torch.empty((query.streams * query.hidden,), dtype=torch.float32, device="meta")
    down_w = torch.empty((query.down_rows, query.streams * query.hidden), dtype=torch.bfloat16, device="meta")
    combined = torch.empty_like(state)
    aux_out = (
        torch.empty_like(state)
        if query.write_normalized
        else torch.empty((query.tokens, query.streams), dtype=torch.float32, device="meta")
    )
    partial = torch.empty((query.tokens, query.streams, query.out_rows), dtype=torch.float32, device="meta")
    bottleneck = torch.empty((query.tokens, query.lowrank), dtype=torch.bfloat16, device="meta")
    inj_out = torch.empty((query.tokens, query.streams), dtype=torch.bfloat16, device="meta")
    cn_head_args = (state, block, block, shared_gate, inj, gain, down_w, combined, aux_out, partial)
    cn_tail_args = (query.tokens, query.streams, 1)
    return cn_head_args, cn_tail_args, partial, bottleneck, inj_out


@program_cache(scope="preparation")
def compile_tiled_combine_down_triton(payload, tactic, ordinal):
    query = TiledCombineDownQuery(**dict(payload))
    cn_head_args, cn_tail_args, partial, bottleneck, inj_out = _tiled_combine_down_meta_args(query)
    cn_cfg = _TILED_DOWN_CONFIG if query.write_normalized else _TILED_DOWN_NO_NORM_CONFIG
    _, bm, bn0 = tactic
    cn_options = _tiled_combine_down_triton_options(query, bm=int(bm), bn0=int(bn0))
    cn_grid = (triton.cdiv(query.tokens, int(bm)) * query.streams, 1, 1)
    kernel = (
        _combine_norm_down_tiled_split4
        if query.write_normalized
        else _combine_norm_down_tiled_split4_no_norm
    )
    red_options = _tiled_combine_down_reduce_options(query, red_bm=8)
    red_grid = (triton.cdiv(query.tokens, 8), 1, 1)

    with torch.cuda.device(ordinal), compile_only_launches():
        try:
            cn_prog = launch_triton(
                kernel.fn,
                cn_grid,
                *cn_head_args,
                *cn_tail_args,
                num_warps=cn_cfg.num_warps,
                num_stages=cn_cfg.num_stages,
                **cn_options,
            )
        except _TritonOutOfResources:
            return {"combine_down": None, "reduce": None}
        red_prog = launch_triton(
            _reduce_down_partial_silu.fn,
            red_grid,
            partial,
            bottleneck,
            inj_out,
            query.tokens,
            num_warps=_TILED_REDUCE_CONFIG.num_warps,
            num_stages=_TILED_REDUCE_CONFIG.num_stages,
            **red_options,
        )
        return {"combine_down": cn_prog, "reduce": red_prog}


@program_cache(scope="preparation")
def compile_tiled_combine_down_pc_triton(payload, tactic, ordinal):
    query = TiledCombineDownQuery(**dict(payload))
    cn_head_args, cn_tail_args, _partial, _bottleneck, _inj_out = _tiled_combine_down_meta_args(query)
    _, prod_num, prod_den, n_split, window = tactic
    pc_options = {
        **_tiled_combine_down_triton_options(query, bm=32, bn0=128),
        "PROD_NUM": int(prod_num),
        "PROD_DEN": int(prod_den),
        "N_SPLIT": int(n_split),
        "WINDOW": int(window),
        "launch_cooperative_grid": True,
    }
    flags = torch.empty((int(window),), dtype=torch.int32, device="meta")
    min_ctas = 1 + int(n_split)
    with torch.cuda.device(ordinal), compile_only_launches():
        try:
            pc_prog = launch_triton(
                _combine_norm_down_pc_splitn_no_norm.fn,
                (min_ctas, 1, 1),
                *cn_head_args,
                flags,
                *cn_tail_args,
                num_warps=_TILED_DOWN_NO_NORM_CONFIG.num_warps,
                num_stages=_TILED_DOWN_NO_NORM_CONFIG.num_stages,
                **pc_options,
            )
        except (_TritonOutOfResources, RuntimeError, KeyError):
            pc_prog = None
    return {"pc": pc_prog}


@program_cache(scope="preparation")
def compile_tiled_combine_down_pc_shared_triton(payload, ordinal):
    """Compile lockstep fallback and partial-reduction kernels shared by all PC tactics for one query."""
    query = TiledCombineDownQuery(**dict(payload))
    cn_head_args, cn_tail_args, partial, bottleneck, inj_out = _tiled_combine_down_meta_args(query)
    lockstep_options = _tiled_combine_down_triton_options(query, bm=32, bn0=128)
    lockstep_grid = (triton.cdiv(query.tokens, 32) * query.streams, 1, 1)
    with torch.cuda.device(ordinal), compile_only_launches():
        lockstep_prog = launch_triton(
            _combine_norm_down_tiled_split4_no_norm.fn,
            lockstep_grid,
            *cn_head_args,
            *cn_tail_args,
            num_warps=_TILED_DOWN_NO_NORM_CONFIG.num_warps,
            num_stages=_TILED_DOWN_NO_NORM_CONFIG.num_stages,
            **lockstep_options,
        )
        red_pc_prog = launch_triton(
            _reduce_down_partial_silu_row1.fn,
            (query.tokens, 1, 1),
            partial,
            bottleneck,
            inj_out,
            query.tokens,
            num_warps=_TILED_REDUCE_CONFIG.num_warps,
            num_stages=_TILED_REDUCE_CONFIG.num_stages,
            **_tiled_combine_down_reduce_options(query, red_bm=1),
        )
        red_fb_prog = launch_triton(
            _reduce_down_partial_silu.fn,
            (triton.cdiv(query.tokens, 8), 1, 1),
            partial,
            bottleneck,
            inj_out,
            query.tokens,
            num_warps=_TILED_REDUCE_CONFIG.num_warps,
            num_stages=_TILED_REDUCE_CONFIG.num_stages,
            **_tiled_combine_down_reduce_options(query, red_bm=8),
        )
    return {
        "lockstep": lockstep_prog,
        "reduce": red_pc_prog,
        "reduce_fallback": red_fb_prog,
    }


@dataclass(frozen=True)
class TiledCombineDownState:
    query: TiledCombineDownQuery
    tactic: tuple
    programs: dict | None = None
    pc_blocks_per_sm: int = 0
    b12x_combine_norm_launch: object | None = None
    b12x_silu_launch: object | None = None

    def run(
        self,
        state: torch.Tensor,
        block_output: torch.Tensor,
        shared_projected: torch.Tensor,
        shared_gate: torch.Tensor,
        injection_logits: torch.Tensor,
        norm_gain: torch.Tensor,
        down_weight: torch.Tensor,
        combined: torch.Tensor,
        aux_out: torch.Tensor,
        bottleneck: torch.Tensor,
        next_injection: torch.Tensor,
        scratch: torch.Tensor,
        flags: torch.Tensor,
    ) -> None:
        q = self.query
        if self.tactic[0] == "b12x":
            proj_bytes = align_up(q.tokens * q.out_rows * 2, _SCRATCH_ALIGN)
            projected = scratch[: q.tokens * q.out_rows * 2].view(torch.bfloat16).view(q.tokens, q.out_rows)
            if q.fuse_mlp:
                blk = _fold_mlp_into_scratch(
                    block_output,
                    shared_projected,
                    shared_gate,
                    scratch,
                    tokens=q.tokens,
                    hidden=q.hidden,
                    base_offset=proj_bytes,
                )
            else:
                blk = block_output
            self.b12x_combine_norm_launch(state, blk, injection_logits, norm_gain, combined, aux_out)
            torch.mm(aux_out, down_weight[: q.out_rows].t(), out=projected)
            self.b12x_silu_launch(projected[:, : q.lowrank], bottleneck)
            if q.has_next_injection:
                next_injection.copy_(projected[:, q.lowrank : q.lowrank + q.streams])
            return

        if q.fuse_mlp:
            _check_shared_projected_alignment(shared_projected)
        partial_bytes = q.tokens * q.streams * q.out_rows * 4
        partial = scratch[:partial_bytes].view(torch.float32).view(q.tokens, q.streams, q.out_rows)
        cn_head_args = (
            state,
            block_output,
            shared_projected,
            shared_gate,
            injection_logits,
            norm_gain,
            down_weight,
            combined,
            aux_out,
            partial,
        )
        cn_tail_args = (q.tokens, injection_logits.stride(0), shared_gate.stride(0))
        inj_out_arg = next_injection if q.has_next_injection else bottleneck

        if self.tactic[0] == "lockstep":
            _, bm, _bn0 = self.tactic
            cn_grid = (triton.cdiv(q.tokens, int(bm)) * q.streams, 1, 1)
            red_grid = (triton.cdiv(q.tokens, 8), 1, 1)
            self.programs["combine_down"][cn_grid](*cn_head_args, *cn_tail_args)
            self.programs["reduce"][red_grid](partial, bottleneck, inj_out_arg, q.tokens)
            return

        _, _prod_num, _prod_den, n_split, _window = self.tactic
        min_ctas = 1 + int(n_split)
        active_sms = int(get_active_sm_count(state.device))
        pc_prog = self.programs["pc"]
        total_ctas = active_sms * self.pc_blocks_per_sm
        if pc_prog is not None and self.pc_blocks_per_sm > 0 and total_ctas >= min_ctas:
            pc_prog[(total_ctas, 1, 1)](*cn_head_args, flags, *cn_tail_args)
            _record_pc_cooperative_capture(
                pc_prog, total_ctas, n_split=int(n_split), blocks_per_sm=self.pc_blocks_per_sm
            )
            self.programs["reduce"][(q.tokens, 1, 1)](partial, bottleneck, inj_out_arg, q.tokens)
            return
        lockstep_grid = (triton.cdiv(q.tokens, 32) * q.streams, 1, 1)
        red_fb_grid = (triton.cdiv(q.tokens, 8), 1, 1)
        self.programs["lockstep"][lockstep_grid](*cn_head_args, *cn_tail_args)
        self.programs["reduce_fallback"][red_fb_grid](partial, bottleneck, inj_out_arg, q.tokens)


def plan_tiled_combine_down(query: TiledCombineDownQuery, *, device: torch.device) -> Plan:
    _validate_tiled_combine_down_query(query, None)
    payload = TILED_COMBINE_DOWN_CONTRACT.encode_query(query)
    device = torch.device(device)

    def compile_jobs(config, detected):
        tactic = config.tactic
        if tactic[0] == "b12x":
            (_cn_q, cn_cfg, cn_prog_q), (_silu_q, silu_cfg, silu_prog_q) = _b12x_tiled_queries_and_configs(
                query, detected.identity
            )
            return (
                CompileJob.create(
                    "b12x.norm.hyperconnection._preparation:_compile_hyperconnection",
                    cn_prog_q,
                    cn_cfg.to_dict(),
                    CompileJob.DEVICE_ORDINAL,
                ),
                CompileJob.create(
                    "b12x.norm.hyperconnection._preparation:_compile_hyperconnection",
                    silu_prog_q,
                    silu_cfg.to_dict(),
                    CompileJob.DEVICE_ORDINAL,
                ),
            )
        if tactic[0] == "pc":
            return (
                CompileJob.create(
                    f"{__name__}:compile_tiled_combine_down_pc_triton",
                    payload,
                    tactic,
                    CompileJob.DEVICE_ORDINAL,
                ),
                CompileJob.create(
                    f"{__name__}:compile_tiled_combine_down_pc_shared_triton",
                    payload,
                    CompileJob.DEVICE_ORDINAL,
                ),
            )
        return (
            CompileJob.create(
                f"{__name__}:compile_tiled_combine_down_triton",
                payload,
                tactic,
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, detected):
        nbytes = _tiled_combine_down_scratch_bytes(query, config.tactic)
        return MemoryRequirements(
            scratch=(
                scratch_buffer_spec(
                    TILED_COMBINE_DOWN_CONTRACT.component_id,
                    nbytes=nbytes,
                    device=torch.device("cuda", detected.ordinal),
                ),
            )
        )

    def materialize(selection, detected):
        tactic = selection.config.tactic
        cuda_device = torch.device("cuda", detected.ordinal)
        default_cfg = TILED_COMBINE_DOWN_CONTRACT.default_config(query, detected.identity)
        if tactic[0] == "b12x":
            from b12x.norm.hyperconnection._preparation import _compile_hyperconnection, _launcher

            (cn_q, cn_cfg, cn_prog_q), (silu_q, silu_cfg, silu_prog_q) = _b12x_tiled_queries_and_configs(
                query, detected.identity
            )
            cn_compiled = _compile_hyperconnection(cn_prog_q, cn_cfg.to_dict(), detected.ordinal)
            silu_compiled = _compile_hyperconnection(silu_prog_q, silu_cfg.to_dict(), detected.ordinal)
            load_programs(cn_compiled)
            load_programs(silu_compiled)
            state = TiledCombineDownState(
                query=query,
                tactic=tactic,
                b12x_combine_norm_launch=_launcher(cn_q, cn_cfg, cn_compiled),
                b12x_silu_launch=_launcher(silu_q, silu_cfg, silu_compiled),
            )
            return attach_programs(state, cn_compiled, silu_compiled)

        if tactic[0] == "pc":
            programs = {
                **compile_tiled_combine_down_pc_triton(payload, tactic, detected.ordinal),
                **compile_tiled_combine_down_pc_shared_triton(payload, detected.ordinal),
            }
        else:
            programs = compile_tiled_combine_down_triton(payload, tactic, detected.ordinal)
        live_programs = {k: v for k, v in programs.items() if v is not None}
        if tactic[0] == "lockstep":
            if programs.get("combine_down") is None:
                raise CandidateResourceIneligibleError(
                    f"tiled combine_down lockstep tactic {tactic!r} exceeded CUDA resources"
                )
            load_programs(live_programs)
            state = TiledCombineDownState(query=query, tactic=tactic, programs=programs)
            return attach_programs(state, *live_programs.values())

        _, _prod_num, _prod_den, n_split, _window = tactic
        load_programs(live_programs)
        lockstep_prog = programs["lockstep"]
        init_lockstep = getattr(lockstep_prog, "_init_handles", None)
        if callable(init_lockstep):
            init_lockstep()
        pc_prog = programs["pc"]
        pc_bps = _pc_compiled_blocks_per_sm(pc_prog) if pc_prog is not None else 0
        active_sms = int(get_active_sm_count(cuda_device))
        min_ctas = 1 + int(n_split)
        if pc_bps <= 0 or active_sms * pc_bps < min_ctas:
            if selection.config != default_cfg:
                raise CandidateResourceIneligibleError(
                    f"cooperative combine_down PC tactic {tactic!r} cannot achieve residency "
                    f"(active_sms={active_sms}, blocks_per_sm={pc_bps}, min_ctas={min_ctas})"
                )
            pc_bps = 0
        state = TiledCombineDownState(
            query=query,
            tactic=tactic,
            programs=programs,
            pc_blocks_per_sm=pc_bps,
        )
        return attach_programs(state, *live_programs.values())

    return custom_plan(
        contract=TILED_COMBINE_DOWN_CONTRACT,
        query=query,
        compile_jobs=compile_jobs,
        memory_requirements=memory,
        materialize=materialize,
        device=device,
    )


@torch.library.custom_op(
    "flare::hc_tiled_combine_down_tuned",
    mutates_args=("combined", "aux_out", "bottleneck", "next_injection", "scratch", "flags"),
)
def _execute_tiled_combine_down_tuned(
    state: torch.Tensor,
    block_output: torch.Tensor,
    shared_projected: torch.Tensor,
    shared_gate: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    combined: torch.Tensor,
    aux_out: torch.Tensor,
    bottleneck: torch.Tensor,
    next_injection: torch.Tensor,
    scratch: torch.Tensor,
    flags: torch.Tensor,
    handle: int,
) -> None:
    plan = plan_from_handle(handle)
    prepared_state = require_prepared(plan, plan.component_id, state.device)
    prepared_state.run(
        state,
        block_output,
        shared_projected,
        shared_gate,
        injection_logits,
        norm_gain,
        down_weight,
        combined,
        aux_out,
        bottleneck,
        next_injection,
        scratch,
        flags,
    )


@_execute_tiled_combine_down_tuned.register_fake
def _fake_tiled_combine_down_tuned(
    state: torch.Tensor,
    block_output: torch.Tensor,
    shared_projected: torch.Tensor,
    shared_gate: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    combined: torch.Tensor,
    aux_out: torch.Tensor,
    bottleneck: torch.Tensor,
    next_injection: torch.Tensor,
    scratch: torch.Tensor,
    flags: torch.Tensor,
    handle: int,
) -> None:
    del (
        state,
        block_output,
        shared_projected,
        shared_gate,
        injection_logits,
        norm_gain,
        down_weight,
        combined,
        aux_out,
        bottleneck,
        next_injection,
        scratch,
        flags,
        handle,
    )


def launch_tiled_combine_down_plan(
    state: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    plan: Plan,
    query: TiledCombineDownQuery,
    scratch_layout: tuple[tuple[tuple[int, ...], torch.dtype], ...],
    tactic: tuple,
    shared_projected: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    cn_options = {
        "H": query.hidden,
        "S": query.streams,
        "DOWN_ROWS": query.down_rows,
        "FUSE_MLP": query.fuse_mlp,
    }
    red_options = {"R": query.lowrank}
    tokens, _hidden, streams, lowrank = _validate_tiled_combine_down_launch(
        state,
        block_output,
        injection_logits,
        norm_gain,
        down_weight,
        cn_options=cn_options,
        red_options=red_options,
        out_rows=query.out_rows,
        expected_tokens=query.tokens,
        shared_projected=shared_projected,
        shared_gate=shared_gate,
    )
    device = state.device
    combined = torch.empty_like(state)
    aux_out = (
        torch.empty_like(state)
        if query.write_normalized
        else torch.empty((tokens, streams), dtype=torch.float32, device=device)
    )
    bottleneck = torch.empty((tokens, lowrank), dtype=torch.bfloat16, device=device)
    next_injection = (
        torch.empty((tokens, streams), dtype=torch.bfloat16, device=device)
        if query.has_next_injection
        else torch.empty((1,), dtype=torch.bfloat16, device=device)
    )
    proj = block_output if shared_projected is None else shared_projected
    gate = injection_logits if shared_gate is None else shared_gate
    if query.fuse_mlp and tactic[0] != "b12x":
        _hc_assert_shared_projected_aligned(proj, combined)
    if not scratch_layout:
        raise RuntimeError("tiled combine_down requires finalized preparation")
    scratch_shape, scratch_dtype = scratch_layout[0]
    scratch = torch.empty(scratch_shape, dtype=scratch_dtype, device=device)
    if tactic[0] == "pc":
        flags = torch.zeros((int(tactic[4]),), dtype=torch.int32, device=device)
    else:
        flags = torch.empty((1,), dtype=torch.int32, device=device)
    _execute_tiled_combine_down_tuned(
        state,
        block_output,
        proj,
        gate,
        injection_logits,
        norm_gain,
        down_weight,
        combined,
        aux_out,
        bottleneck,
        next_injection,
        scratch,
        flags,
        plan.handle,
    )
    return combined, aux_out, bottleneck, (next_injection if query.has_next_injection else None)


class CombineNormBenchmarkInputs:
    """Private finite activations and outputs for combine_norm candidate races."""

    def __init__(self, query: CombineNormQuery, device: torch.device) -> None:
        self.query = query
        device = torch.device(device)
        gen = torch.Generator(device="cpu").manual_seed(65539)
        res_shape = (query.tokens, query.streams * query.hidden)
        blk_shape = (query.tokens, query.hidden)
        inj_shape = (query.tokens, query.streams)
        self.state_seed = (torch.randn(res_shape, generator=gen) * 0.2).bfloat16().to(device)
        self.block_seed = (torch.randn(blk_shape, generator=gen) * 0.2).bfloat16().to(device)
        self.inj_seed = (torch.randn(inj_shape, generator=gen) * 0.5).bfloat16().to(device)
        self.state = torch.empty_like(self.state_seed)
        self.block = torch.empty_like(self.block_seed)
        self.inj = torch.empty_like(self.inj_seed)
        if query.fuse_mlp:
            self.shared_proj_seed = (torch.randn(blk_shape, generator=gen) * 0.2).bfloat16().to(device)
            self.shared_gate_seed = (torch.randn((query.tokens, 1), generator=gen) * 0.5).bfloat16().to(device)
            self.shared_proj = torch.empty_like(self.shared_proj_seed)
            self.shared_gate = torch.empty_like(self.shared_gate_seed)
        else:
            self.shared_proj_seed = None
            self.shared_gate_seed = None
            self.shared_proj = self.block
            self.shared_gate = self.inj
        self.combined = torch.zeros_like(self.state)
        self.normalized = torch.zeros_like(self.state)
        max_scratch = max(1, _combine_norm_scratch_bytes(query, ("b12x",)))
        self.scratch = torch.empty((max_scratch,), dtype=torch.uint8, device=device)
        self.output = (self.combined, self.normalized)
        tensors = [
            self.state_seed,
            self.block_seed,
            self.inj_seed,
            self.state,
            self.block,
            self.inj,
            self.combined,
            self.normalized,
            self.scratch,
        ]
        if query.fuse_mlp:
            tensors.extend([self.shared_proj_seed, self.shared_gate_seed, self.shared_proj, self.shared_gate])
        self.nbytes = sum(t.nbytes for t in tensors)

    def produce(self) -> None:
        self.state.copy_(self.state_seed)
        self.block.copy_(self.block_seed)
        self.inj.copy_(self.inj_seed)
        if self.query.fuse_mlp:
            self.shared_proj.copy_(self.shared_proj_seed)
            self.shared_gate.copy_(self.shared_gate_seed)

    def call(self, state: CombineNormState, norm_gain: torch.Tensor) -> PreparedCall:
        return PreparedCall(
            run=lambda: state.run(
                self.state,
                self.block,
                self.shared_proj,
                self.shared_gate,
                self.inj,
                norm_gain,
                self.combined,
                self.normalized,
                self.scratch,
                self.query.fuse_mlp,
            ),
            produce=self.produce,
            output=self.output,
            owners=(self, norm_gain),
        )


class TiledCombineDownBenchmarkInputs:
    """Private finite activations and outputs for tiled combine-down candidate races."""

    def __init__(self, query: TiledCombineDownQuery, device: torch.device) -> None:
        self.query = query
        device = torch.device(device)
        dev_id = _device_identity_for_combine(device)
        legal_tactics = _tiled_combine_down_legal_tactics(query, dev_id)
        max_scratch = max(
            (_tiled_combine_down_scratch_bytes(query, tactic) for tactic in legal_tactics),
            default=1,
        )
        max_window = max(
            (int(tactic[4]) for tactic in legal_tactics if tactic[0] == "pc"),
            default=1,
        )
        gen = torch.Generator(device="cpu").manual_seed(65543)
        res_shape = (query.tokens, query.streams * query.hidden)
        blk_shape = (query.tokens, query.hidden)
        inj_shape = (query.tokens, query.streams)
        self.state_seed = (torch.randn(res_shape, generator=gen) * 0.2).bfloat16().to(device)
        self.block_seed = (torch.randn(blk_shape, generator=gen) * 0.2).bfloat16().to(device)
        self.inj_seed = (torch.randn(inj_shape, generator=gen) * 0.5).bfloat16().to(device)
        self.state = torch.empty_like(self.state_seed)
        self.block = torch.empty_like(self.block_seed)
        self.inj = torch.empty_like(self.inj_seed)
        if query.fuse_mlp:
            self.shared_proj_seed = (torch.randn(blk_shape, generator=gen) * 0.2).bfloat16().to(device)
            self.shared_gate_seed = (torch.randn((query.tokens, 1), generator=gen) * 0.5).bfloat16().to(device)
            self.shared_proj = torch.empty_like(self.shared_proj_seed)
            self.shared_gate = torch.empty_like(self.shared_gate_seed)
        else:
            self.shared_proj_seed = None
            self.shared_gate_seed = None
            self.shared_proj = self.block
            self.shared_gate = self.inj
        self.combined = torch.zeros_like(self.state)
        self.aux_out = (
            torch.zeros_like(self.state)
            if query.write_normalized
            else torch.zeros((query.tokens, query.streams), dtype=torch.float32, device=device)
        )
        self.bottleneck = torch.zeros((query.tokens, query.lowrank), dtype=torch.bfloat16, device=device)
        self.next_injection = (
            torch.zeros(inj_shape, dtype=torch.bfloat16, device=device)
            if query.has_next_injection
            else torch.zeros((1,), dtype=torch.bfloat16, device=device)
        )
        self.scratch = torch.empty((max_scratch,), dtype=torch.uint8, device=device)
        self.flags = torch.zeros((max_window,), dtype=torch.int32, device=device)
        self.output = (
            (self.combined, self.aux_out, self.bottleneck, self.next_injection)
            if query.has_next_injection
            else (self.combined, self.aux_out, self.bottleneck)
        )
        tensors = [
            self.state_seed,
            self.block_seed,
            self.inj_seed,
            self.state,
            self.block,
            self.inj,
            self.combined,
            self.aux_out,
            self.bottleneck,
            self.next_injection,
            self.scratch,
            self.flags,
        ]
        if query.fuse_mlp:
            tensors.extend([self.shared_proj_seed, self.shared_gate_seed, self.shared_proj, self.shared_gate])
        self.nbytes = sum(t.nbytes for t in tensors)

    def produce(self) -> None:
        self.state.copy_(self.state_seed)
        self.block.copy_(self.block_seed)
        self.inj.copy_(self.inj_seed)
        if self.query.fuse_mlp:
            self.shared_proj.copy_(self.shared_proj_seed)
            self.shared_gate.copy_(self.shared_gate_seed)

    def call(
        self,
        state: TiledCombineDownState,
        norm_gain: torch.Tensor,
        down_weight: torch.Tensor,
    ) -> PreparedCall:
        is_pc = state.tactic[0] == "pc"
        flags_view = self.flags[: int(state.tactic[4])] if is_pc else self.flags[:1]

        def run() -> None:
            if is_pc:
                flags_view.zero_()
            state.run(
                self.state,
                self.block,
                self.shared_proj,
                self.shared_gate,
                self.inj,
                norm_gain,
                down_weight,
                self.combined,
                self.aux_out,
                self.bottleneck,
                self.next_injection,
                self.scratch,
                flags_view,
            )

        return PreparedCall(
            run=run,
            produce=self.produce,
            output=self.output,
            owners=(self, norm_gain, down_weight),
        )
