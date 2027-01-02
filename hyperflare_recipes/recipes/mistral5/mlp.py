# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared ungated clamped squared-ReLU MLPs for Mistral 5 dense FFNs and shared experts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from hyperflare_recipes.components.dense_epilogues import uses_quantized_dense_activation
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.pdl_compile import supports_triton_pdl
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.triton import launch_triton, prepare_triton

from .wide_residual import MXFP8Activation, allocate_mxfp8_activation, weight_supports_fused_mxfp8

if TYPE_CHECKING:
    from b12x.gemm.blockscaled import Weight
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena


def _mxfp8_block_cols(width: int) -> int:
    """Select the widest supported column tile (1024, 512, 256, or 128) dividing ``width``."""
    for candidate in (1024, 512, 256):
        if width % candidate == 0:
            return candidate
    return 128


def _clamped_relu2_launch_config(num_elements: int) -> tuple[int, int]:
    """Select ``(BLOCK_SIZE, num_warps)`` for elementwise clamped squared-ReLU."""
    if num_elements <= 16384:
        return 256, 2
    return 1024, 4


@triton.jit
def _clamped_relu2_kernel(
    x_ptr,
    out_ptr,
    num_elements,
    clamp_scale,
    inv_clamp_scale,
    BLOCK_SIZE: tl.constexpr,
    ENABLE_PDL: tl.constexpr = False,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    clamped = clamp_scale * libdevice.tanh(x * inv_clamp_scale)
    relu = tl.maximum(0.0, clamped, tl.PropagateNan.ALL)
    tl.store(out_ptr + offsets, (relu * relu).to(out_ptr.dtype.element_ty), mask=mask)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _clamped_relu2_mxfp8_kernel(
    x_ptr,
    q_ptr,
    scale_rows_ptr,
    scale_mma_ptr,
    x_row_stride,
    num_tokens,
    clamp_scale,
    inv_clamp_scale,
    WIDTH: tl.constexpr,
    K_TILES: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    WRITE_SCALE_ROWS: tl.constexpr = True,
    ENABLE_PDL: tl.constexpr = False,
):
    """Fused clamped squared-ReLU + block-32 MXFP8 quantization (bit-exact to b12x)."""
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    sf_groups: tl.constexpr = BLOCK_COLS // 32
    groups_local = tl.arange(0, sf_groups)
    groups_global = col_block * sf_groups + groups_local
    sf_k: tl.constexpr = WIDTH // 32

    if row >= num_tokens:
        sf_offs = (
            (row // 128) * (K_TILES * 512)
            + (groups_global // 4) * 512
            + (row % 32) * 16
            + ((row % 128) // 32) * 4
            + (groups_global % 4)
        )
        pad_u8 = tl.full((sf_groups,), 127, dtype=tl.uint8)
        tl.store(scale_mma_ptr + sf_offs, pad_u8)
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    col_base = col_block * BLOCK_COLS
    offs_2d = groups_local[:, None] * 32 + tl.arange(0, 32)[None, :]
    cols_2d = col_base + offs_2d
    x = tl.load(x_ptr + row * x_row_stride + cols_2d).to(tl.float32)
    clamped = clamp_scale * libdevice.tanh(x * inv_clamp_scale)
    relu = tl.maximum(0.0, clamped, tl.PropagateNan.ALL)
    y_bf16 = (relu * relu).to(tl.bfloat16)
    y = y_bf16.to(tl.float32)

    amax = tl.max(tl.abs(y), axis=1)
    scaled_max = libdevice.div_rn(amax, 448.0)
    bits = scaled_max.to(tl.int32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    e8m0 = tl.where(amax == 0.0, 127, tl.minimum(exponent + round_up.to(tl.int32), 254))
    inv_bits = tl.where(e8m0 == 254, 0x00400000, (254 - e8m0) << 23)
    inv_scale = tl.where(amax == 0.0, 0.0, inv_bits.to(tl.float32, bitcast=True))
    q = tl.maximum(tl.minimum(y * inv_scale[:, None], 448.0), -448.0)
    tl.store(
        q_ptr + row * WIDTH + cols_2d,
        q.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
    )
    e8m0_u8 = e8m0.to(tl.uint8)
    if WRITE_SCALE_ROWS:
        tl.store(scale_rows_ptr + row * sf_k + groups_global, e8m0_u8)
    sf_offs = (
        (row // 128) * (K_TILES * 512)
        + (groups_global // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + (groups_global % 4)
    )
    tl.store(scale_mma_ptr + sf_offs, e8m0_u8)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


w2_weight_supports_fused_mxfp8 = weight_supports_fused_mxfp8


def clamped_relu2(
    x: torch.Tensor,
    clamp_scale: float = 16.0,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply ``relu(scale * tanh(x.float() / scale)).square().to(x.dtype)``.

    Matches Mistral's Triton ``ClampedReLU2FeedForward`` kernel rounding point
    (FP32 tanh, ReLU, and square with a single downcast to ``x.dtype``).
    """
    if not x.is_contiguous():
        raise ValueError("clamped_relu2 requires a contiguous input tensor")
    if clamp_scale <= 0.0:
        raise ValueError(f"clamp_scale must be positive, got {clamp_scale!r}")
    if out is None:
        out = torch.empty_like(x)
    else:
        if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device or not out.is_contiguous():
            raise ValueError("clamped_relu2 output must match input shape, dtype, device, and contiguity")
    num_elements = x.numel()
    if num_elements == 0:
        return out
    if not x.is_cuda:
        clamped = float(clamp_scale) * torch.tanh(x.float() * (1.0 / float(clamp_scale)))
        out.copy_(torch.relu(clamped).square().to(x.dtype))
        return out
    block_size, num_warps = _clamped_relu2_launch_config(num_elements)
    grid = (triton.cdiv(num_elements, block_size), 1, 1)
    args = (x, out, num_elements, float(clamp_scale), 1.0 / float(clamp_scale))
    use_pdl = supports_triton_pdl(x.device)
    options = dict(BLOCK_SIZE=block_size, ENABLE_PDL=use_pdl, num_warps=num_warps)
    if use_pdl:
        options["launch_pdl"] = True
    if torch.compiler.is_compiling():
        launch_triton(_clamped_relu2_kernel, None, args, grid, **options)
    else:
        _clamped_relu2_kernel[grid](*args, **options)
    return out


@weight_container(("w1", "w2"))
@dataclass(frozen=True)
class UngatedMLPWeights:
    """Rank-local weights for one Mistral 5 dense FFN or shared expert."""

    w1: Weight | torch.Tensor
    w2: Weight | torch.Tensor


@dataclass(frozen=True)
class UngatedMLPScratch:
    """Caller-owned scratch buffers for one ``PreparedUngatedMLP`` call."""

    projected: torch.Tensor
    intermediate: torch.Tensor | None
    output: torch.Tensor
    w2_mx: MXFP8Activation | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        hidden: int,
        intermediate: int,
        device: torch.device | str,
        *,
        buffers=None,
        allocate_w2_mx: bool = False,
        allocate_intermediate: bool | None = None,
        output: torch.Tensor | None = None,
    ) -> UngatedMLPScratch:
        if any(type(value) is not int or value <= 0 for value in (tokens, hidden, intermediate)):
            raise ValueError("UngatedMLPScratch dimensions must be positive integers")

        def make_tensor(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if buffers is None:
                return torch.zeros(shape, dtype=dtype, device=device)
            return buffers.zeros(shape, dtype)

        def make(width: int) -> torch.Tensor:
            return make_tensor((tokens, width), torch.bfloat16)

        if output is not None:
            target_dev = getattr(buffers, "device", None) if buffers is not None else None
            expected_device = torch.empty(0, device=device if target_dev is None else target_dev).device
            if (
                output.shape != (tokens, hidden)
                or output.dtype != torch.bfloat16
                or output.device != expected_device
                or not output.is_contiguous()
            ):
                raise ValueError(
                    f"UngatedMLPScratch output override must be contiguous BF16 {(tokens, hidden)} on {expected_device}, "
                    f"got {output.dtype} {tuple(output.shape)} on {output.device}"
                )
        w2_mx = (
            allocate_mxfp8_activation(tokens, intermediate, device, allocator=make_tensor)
            if allocate_w2_mx and intermediate % 128 == 0
            else None
        )
        need_inter = (w2_mx is None) if allocate_intermediate is None else bool(allocate_intermediate)
        inter = make(intermediate) if need_inter else None
        return cls(make(intermediate), inter, make(hidden) if output is None else output, w2_mx=w2_mx)

    def rows(self, tokens: int) -> UngatedMLPScratch:
        if type(tokens) is not int or not 0 < tokens <= self.output.shape[0]:
            raise ValueError("UngatedMLPScratch rows exceed allocated capacity")
        return UngatedMLPScratch(
            self.projected[:tokens],
            None if self.intermediate is None else self.intermediate[:tokens],
            self.output[:tokens],
            w2_mx=None if self.w2_mx is None else self.w2_mx.rows(tokens),
        )

    def slice_rows(self, start: int, end: int) -> UngatedMLPScratch:
        """Return a contiguous ``[start, end)`` row slice."""
        return UngatedMLPScratch(
            self.projected[start:end],
            None if self.intermediate is None else self.intermediate[start:end],
            self.output[start:end],
            w2_mx=None if self.w2_mx is None else self.w2_mx.slice_rows(start, end),
        )


class PreparedUngatedMLP:
    """Prepared non-gated clamped squared-ReLU MLP for dense FFNs and shared experts.

    Supports MXFP8 (``MXFP8LinearWeight``) and BF16 weights, optional pre-encoded
    MXFP8 activations on ``w1`` (which require ``workspace`` to be a
    ``ScratchArena``, matching ``QuantizedProjection``), and rank-local
    intermediate partitioning for TP1/TP2/TP4/TP8 (returning rank-local partial sums
    before the caller's collective all-reduce).
    """

    def __init__(
        self,
        source: torch.Tensor,
        w1_weight: Weight | torch.Tensor,
        w2_weight: Weight | torch.Tensor,
        projected: torch.Tensor,
        intermediate: torch.Tensor | None,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: ScratchArena | torch.Tensor | None,
        clamp_scale: float = 16.0,
        activation_mode: str = "auto",
        encoded=None,
        w2_mx: MXFP8Activation | None = None,
        enable_pdl: bool = True,
    ) -> None:
        if clamp_scale <= 0.0:
            raise ValueError(f"clamp_scale must be positive, got {clamp_scale!r}")
        if (
            source.ndim != 2
            or projected.ndim != 2
            or projected.shape[0] != source.shape[0]
            or output.shape != source.shape
            or (intermediate is not None and intermediate.shape != projected.shape)
            or any(
                t.dtype != torch.bfloat16 or t.device != source.device or not t.is_contiguous()
                for t in (source, projected, output, *((intermediate,) if intermediate is not None else ()))
            )
        ):
            raise ValueError("PreparedUngatedMLP buffers require matching contiguous BF16 rows")

        self.clamp_scale = float(clamp_scale)
        self.inv_clamp_scale = 1.0 / self.clamp_scale
        self.projected = projected
        self.output = output
        self._functional_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None

        def make_projection(x, weight, y, suffix, *, preencoded=None, rhs_prefetch_ready=False):
            if isinstance(weight, torch.Tensor):
                if preencoded is not None:
                    raise ValueError(f"{name}{suffix}: unquantized projection does not accept pre-encoded MXFP8 input")
                return UnquantizedProjection(x, weight, y, session=session, name=name + suffix)
            return QuantizedProjection(
                x,
                weight,
                y,
                session=session,
                name=name + suffix,
                workspace=workspace,
                activation_mode=activation_mode,
                encoded=preencoded,
                rhs_prefetch_ready=rhs_prefetch_ready,
            )

        tokens = int(source.shape[0])
        width = int(projected.shape[1])
        self._tokens = tokens
        self._width = width
        use_pdl = bool(enable_pdl) and supports_triton_pdl(source.device)
        self._fuse_w2_mxfp8 = (
            workspace is not None
            and tokens > 0
            and weight_supports_fused_mxfp8(w2_weight, source.device, width)
            and uses_quantized_dense_activation(
                tokens,
                activation_mode=activation_mode,
                session=session,
                device=source.device,
            )
        )
        if not self._fuse_w2_mxfp8 and intermediate is None:
            intermediate = torch.zeros_like(projected)
        self.intermediate = intermediate
        self.w2_mx: MXFP8Activation | None = None
        self.w1 = make_projection(
            source,
            w1_weight,
            projected,
            ".w1",
            preencoded=encoded,
            rhs_prefetch_ready=bool(enable_pdl) and (encoded is not None),
        )
        if self._fuse_w2_mxfp8:
            if w2_mx is not None and w2_mx.values.shape == (tokens, width):
                self.w2_mx = w2_mx
            else:
                self.w2_mx = allocate_mxfp8_activation(tokens, width, source.device)
            self.w2 = make_projection(
                projected,
                w2_weight,
                output,
                ".w2",
                preencoded=self.w2_mx.as_mxfp8_rows(),
                rhs_prefetch_ready=bool(enable_pdl),
            )
            block_cols = _mxfp8_block_cols(width)
            k_tiles = width // 128
            padded_rows = ((tokens + 127) // 128) * 128
            self._fused_grid = (padded_rows, width // block_cols, 1)
            self._fused_options = dict(
                WIDTH=width,
                K_TILES=k_tiles,
                BLOCK_COLS=block_cols,
                WRITE_SCALE_ROWS=False,
                ENABLE_PDL=use_pdl,
                num_warps=4,
            )
            if use_pdl:
                self._fused_options["launch_pdl"] = True
            self._fused_compiled = prepare_triton(
                _clamped_relu2_mxfp8_kernel,
                (
                    projected,
                    self.w2_mx.values,
                    self.w2_mx.scale_rows,
                    self.w2_mx.scale_mma,
                    int(projected.stride(0)),
                    tokens,
                    self.clamp_scale,
                    self.inv_clamp_scale,
                ),
                self._fused_grid,
                **self._fused_options,
            ).compiled
            self._act_compiled = None
        else:
            assert intermediate is not None
            self.w2 = make_projection(intermediate, w2_weight, output, ".w2")
            self._fused_compiled = None
            num_elements = projected.numel()
            self._act_block, act_warps = _clamped_relu2_launch_config(num_elements)
            self._act_grid = (triton.cdiv(num_elements, self._act_block), 1, 1) if num_elements > 0 else (0, 1, 1)
            self._act_options = dict(BLOCK_SIZE=self._act_block, ENABLE_PDL=use_pdl, num_warps=act_warps)
            if use_pdl:
                self._act_options["launch_pdl"] = True
            self._act_compiled = (
                prepare_triton(
                    _clamped_relu2_kernel,
                    (projected, intermediate, num_elements, self.clamp_scale, self.inv_clamp_scale),
                    self._act_grid,
                    **self._act_options,
                ).compiled
                if num_elements > 0 and source.is_cuda
                else None
            )

    def functional(self, *, session: PreparationSession) -> PreparedUngatedMLP:
        """Move intermediate and projection storage to invocation-local allocations."""
        if self._functional_layout is None:
            self._functional_layout = (
                tuple(self.projected.shape),
                self.projected.stride(),
                self.projected.dtype,
            )
            self.w1.functional(session=session)
            self.w2.functional(session=session)
            self.projected = self.intermediate = self.output = None
            self.w2_mx = None
        return self

    def __call__(
        self,
        source: torch.Tensor,
        *,
        encoded_bases=None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w1_kwargs = {} if encoded_bases is None else {"encoded_bases": encoded_bases, "prequantized": True}
        proj = self.w1(source, **w1_kwargs)
        if self._fuse_w2_mxfp8 and self._fused_compiled is not None:
            if self._functional_layout is not None:
                mx = allocate_mxfp8_activation(self._tokens, self._width, source.device)
            else:
                assert self.w2_mx is not None
                mx = self.w2_mx
            launch_triton(
                _clamped_relu2_mxfp8_kernel,
                self._fused_compiled,
                (
                    proj,
                    mx.values,
                    mx.scale_rows,
                    mx.scale_mma,
                    int(proj.stride(0)),
                    self._tokens,
                    self.clamp_scale,
                    self.inv_clamp_scale,
                ),
                self._fused_grid,
                **self._fused_options,
            )
            w2_kwargs = {"encoded_bases": mx.bases, "prequantized": True}
            return self.w2(proj, **w2_kwargs) if output is None else self.w2(proj, output=output, **w2_kwargs)
        if self._functional_layout is not None:
            shape, stride, dtype = self._functional_layout
            inter = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        else:
            assert self.intermediate is not None
            inter = self.intermediate
        num_elements = proj.numel()
        if num_elements > 0:
            if source.is_cuda and self._act_compiled is not None:
                args = (proj, inter, num_elements, self.clamp_scale, self.inv_clamp_scale)
                launch_triton(_clamped_relu2_kernel, self._act_compiled, args, self._act_grid, **self._act_options)
            else:
                clamped_relu2(proj, self.clamp_scale, out=inter)
        return self.w2(inter) if output is None else self.w2(inter, output=output)
