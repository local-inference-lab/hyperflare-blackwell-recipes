# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused gated RMS normalization of recurrent attention outputs before their output projection."""

import torch
import triton
import triton.language as tl

from ignition.preparation.triton import launch_triton, warmup_triton
from b12x.gemm.blockscaled import mxfp8_scale_offset as _scale_offset
from b12x.preparation import PreparedCall

from ignition.preparation.tuning import declare
from . import sm103


def supports_fused_gated_rmsnorm_nvfp4(
    device=None,
    *,
    m: int | None = None,
    num_heads: int | None = None,
    head_dim: int | None = None,
    gate_activation: str = "silu",
    weight_dtype: torch.dtype | str = "bfloat16",
    scale_layout: str = "swizzled_128x4",
    round_normalized: bool = False,
    bf16_weight: bool = False,
    dynamic_global_scale: bool = False,
    per_row_global_scale: bool = False,
) -> bool:
    """True when b12x exposes SM120/SM121 single-launch gated RMSNorm + NVFP4 quantization."""
    try:
        from b12x.quantization import nvfp4
    except ImportError:
        return False
    if not getattr(nvfp4, "SUPPORTS_FUSED_GATED_RMSNORM_NVFP4", False):
        return False
    if device is not None:
        dev = torch.device(device)
        if dev.type == "cuda" and sm103.is_sm103(dev):
            return False
        if dev.type == "cuda" and not nvfp4.is_supported(dev):
            return False
    wdt = (
        "bfloat16"
        if weight_dtype in (torch.bfloat16, "bfloat16")
        else ("float32" if weight_dtype in (torch.float32, "float32") else str(weight_dtype))
    )
    if m is not None and num_heads is not None and head_dim is not None:
        return bool(
            nvfp4.fused_gated_rmsnorm_nvfp4_supported(
                m=int(m),
                num_heads=int(num_heads),
                head_dim=int(head_dim),
                gate_activation=gate_activation,
                weight_dtype=wdt,
                scale_layout=scale_layout,
                round_normalized=bool(round_normalized),
                bf16_weight=bool(bf16_weight),
                dynamic_global_scale=bool(dynamic_global_scale),
                per_row_global_scale=bool(per_row_global_scale),
            )
        )
    return True


@triton.jit
def _gated_values(Hidden, Gate, Weight, Live, gate_row_stride, EPS: tl.constexpr, HEADS: tl.constexpr,
                    DIM: tl.constexpr, HEAD_BLOCK: tl.constexpr, ROUND_NORMALIZED: tl.constexpr,
                    BF16_WEIGHT: tl.constexpr, SILU_GATE: tl.constexpr,
                    NORM_BEFORE_GATE: tl.constexpr = True, WEIGHT_PER_HEAD: tl.constexpr = False):
    # FP32 RMS normalization per head with configurable gate placement.
    # ROUND_NORMALIZED rounds the normalized values to BF16 before weighting, and BF16_WEIGHT also
    # rounds their product with a BF16 weight, as a module computing in its input dtype does.
    # Rows at or after the live count are written as zeros.
    row = tl.program_id(0)
    head = tl.program_id(1) * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)[:, None]
    column = tl.arange(0, DIM)[None, :]
    mask = head < HEADS
    live = row < tl.load(Live)
    live_mask = mask & live
    offset = row * (HEADS * DIM) + head * DIM + column
    hidden = tl.load(Hidden + offset, mask=live_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    gate = tl.load(Gate + row.to(tl.int64) * gate_row_stride + head * DIM + column, mask=live_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    gate = gate * tl.sigmoid(gate) if SILU_GATE else tl.sigmoid(gate)
    if not NORM_BEFORE_GATE:
        hidden = hidden * gate
    weight = tl.load(Weight + (head * DIM if WEIGHT_PER_HEAD else 0) + column, mask=mask, other=0).to(tl.float32)
    variance = tl.sum(hidden * hidden, axis=1)[:, None] / DIM
    # A constexpr epsilon keeps the arithmetic FP32 under whole-forward compilation,
    # which would pass a float argument as FP64.
    hidden = hidden * tl.rsqrt(variance + EPS)
    if ROUND_NORMALIZED:
        hidden = hidden.to(tl.bfloat16)
        if BF16_WEIGHT:
            hidden = (hidden * weight).to(tl.bfloat16).to(tl.float32)
        else:
            hidden = weight * hidden.to(tl.float32)
    else:
        hidden = weight * hidden
    value = hidden * gate if NORM_BEFORE_GATE else hidden
    return offset, mask, tl.where(live, value, 0.0).to(tl.bfloat16)


@triton.jit
def _gated_rms_norm(Hidden, Gate, Weight, Output, Live, gate_row_stride, EPS: tl.constexpr, HEADS: tl.constexpr,
                    DIM: tl.constexpr, HEAD_BLOCK: tl.constexpr, ROUND_NORMALIZED: tl.constexpr,
                    BF16_WEIGHT: tl.constexpr, SILU_GATE: tl.constexpr,
                    NORM_BEFORE_GATE: tl.constexpr = True, WEIGHT_PER_HEAD: tl.constexpr = False):
    offset, mask, value = _gated_values(Hidden, Gate, Weight, Live, gate_row_stride, EPS, HEADS,
        DIM, HEAD_BLOCK, ROUND_NORMALIZED, BF16_WEIGHT, SILU_GATE, NORM_BEFORE_GATE, WEIGHT_PER_HEAD)
    tl.store(Output + offset, value, mask=mask)


@triton.jit
def _gated_rms_norm_mxfp8(Hidden, Gate, Weight, Output, Live, gate_row_stride, Values, ScaleRows, ScaleMma,
                         EPS: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr, HEAD_BLOCK: tl.constexpr,
                         ROUND_NORMALIZED: tl.constexpr, BF16_WEIGHT: tl.constexpr, SILU_GATE: tl.constexpr,
                         NORM_BEFORE_GATE: tl.constexpr, WEIGHT_PER_HEAD: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0)
    groups: tl.constexpr = HEADS * DIM // 32
    local_groups: tl.constexpr = HEAD_BLOCK * DIM // 32
    group = tl.program_id(1) * local_groups + tl.arange(0, local_groups)
    if row >= ROWS:
        tl.store(
            ScaleMma + _scale_offset(row, group, groups),
            tl.full((local_groups,), 127, dtype=tl.uint8),
            group < groups,
        )
        return
    offset, mask, value = _gated_values(Hidden, Gate, Weight, Live, gate_row_stride, EPS, HEADS,
        DIM, HEAD_BLOCK, ROUND_NORMALIZED, BF16_WEIGHT, SILU_GATE, NORM_BEFORE_GATE, WEIGHT_PER_HEAD)
    if Output is not None:
        tl.store(Output + offset, value, mask=mask)
    x = tl.reshape(value.to(tl.float32), (local_groups, 32))
    amax = tl.max(tl.abs(x), 1)
    ratio = tl.where(amax > 0, amax / 448.0, 1.0)
    exponent = tl.minimum(tl.maximum(tl.ceil(tl.log2(ratio)), -127.0), 127.0)
    scale = tl.exp2(exponent)
    quantized = (x / scale[:, None]).to(tl.float8e4nv)
    tl.store(Values + offset, tl.reshape(quantized, (HEAD_BLOCK, DIM)), mask=mask)
    byte = (exponent + 127).to(tl.uint8)
    tl.store(ScaleRows + row * groups + group, byte, group < groups)
    tl.store(ScaleMma + _scale_offset(row, group, groups), byte, group < groups)


class PreparedGatedRMSNorm:
    """Normalize BF16 groups and gate them with sigmoid(gate) or silu(gate).

    Matches an FP32 gated RMSNorm (normalize, scale by the weight, multiply by
    the sigmoid gate, round to BF16) such as Transformers' RMSNormGated with a
    sigmoid activation. ``round_normalized`` instead matches a module that rounds
    the normalized values to its BF16 input dtype before weighting them, as
    Qwen's gated norms do. Rows at or after the device live count become zeros.
    Bound calls use caller-owned storage with contiguous rows; the gate may be
    a column slice of a wider row. Functional calls accept runtime operands and
    allocate their output inside the traced forward.
    ``norm_before_gate=False`` gates in FP32 before computing the variance.
    A [heads, dim] weight gives each group separate affine parameters. Passing a
    preparation session declares compilation and tuning with the model's batch.
    With an encoded destination, output=None omits the BF16 output entirely.
    """

    def __init__(self, hidden, gate, weight, output, live, *, eps, round_normalized=False, activation="sigmoid",
                 norm_before_gate=True, session=None, name=None, encoded=None, global_scale=None,
                 dynamic_global_scale: bool = False, weight_offset: float = 0.0, fp64_norm: bool = False,
                 fast_math: bool = False, use_pdl: bool | None = None):
        rows, heads, dim = hidden.shape
        gate_rows_contiguous = gate.stride()[1:] == (dim, 1)
        if output is None and encoded is None:
            raise ValueError("gated RMS norm requires a BF16 output or an encoded destination")
        outputs = () if output is None else (output,)
        if (gate.shape != hidden.shape or any(t.shape != hidden.shape for t in outputs)
                or weight.shape not in ((dim,), (heads, dim))
                or any(t.dtype != torch.bfloat16 for t in (hidden, gate, *outputs))
                or weight.dtype not in (torch.bfloat16, torch.float32)
                or not all(t.is_contiguous() for t in (hidden, weight, *outputs)) or not gate_rows_contiguous
                or (live is not None and live.shape != (1,)) or dim & (dim - 1)
                or activation not in ("sigmoid", "silu")):
            raise ValueError("gated RMS norm requires BF16 [rows,heads,dim] tensors with contiguous rows "
                             "and a [dim] or [heads,dim] weight")
        self.nvfp4_mode = False
        self.nvfp4_plan = None
        self.nvfp4_bases = None
        self.nvfp4_layout = None
        self.nvfp4_global_scale = None
        self.nvfp4_dynamic_global_scale = False
        self.nvfp4_eps = float(eps)
        self.nvfp4_weight_offset = float(weight_offset)
        self.nvfp4_emit_normed = False

        if encoded is not None:
            from b12x.quantization import mxfp8, nvfp4

            is_nvfp4_encoded = (
                isinstance(encoded, nvfp4.Outputs)
                or (
                    isinstance(encoded, tuple)
                    and len(encoded) == 2
                    and all(isinstance(t, torch.Tensor) for t in encoded)
                    and encoded[0].dtype == torch.uint8
                )
            )
            if is_nvfp4_encoded:
                if session is None:
                    raise ValueError("NVFP4 encoded gated RMSNorm requires a PreparationSession")
                fp4_out = (
                    encoded.packed_a_storage.squeeze(0)
                    if isinstance(encoded, nvfp4.Outputs)
                    else encoded[0]
                )
                scale_out = (
                    encoded.scale_storage
                    if isinstance(encoded, nvfp4.Outputs)
                    else encoded[1]
                )
                wdt = "bfloat16" if weight.dtype == torch.bfloat16 else "float32"
                bf16_w = bool(round_normalized and weight.dtype == torch.bfloat16)
                per_row_gs = (
                    global_scale is not None
                    and global_scale.ndim == 1
                    and global_scale.shape[0] == rows
                    and rows > 1
                )
                if not supports_fused_gated_rmsnorm_nvfp4(
                    hidden.device,
                    m=rows,
                    num_heads=heads,
                    head_dim=dim,
                    gate_activation=activation,
                    weight_dtype=wdt,
                    scale_layout="swizzled_128x4",
                    round_normalized=bool(round_normalized),
                    bf16_weight=bf16_w,
                    dynamic_global_scale=bool(dynamic_global_scale),
                    per_row_global_scale=per_row_gs,
                ):
                    raise ValueError(
                        "NVFP4 encoded gated RMSNorm requires SM120/SM121 and a supported head geometry"
                    )
                if (global_scale is None) == (not dynamic_global_scale):
                    raise ValueError(
                        "NVFP4 encoded gated RMSNorm requires either global_scale or dynamic_global_scale=True"
                    )
                self.nvfp4_mode = True
                self.nvfp4_emit_normed = output is not None
                self.nvfp4_dynamic_global_scale = bool(dynamic_global_scale)
                self.nvfp4_global_scale = global_scale
                gs_out = (
                    torch.empty((rows,), dtype=torch.float32, device=hidden.device)
                    if self.nvfp4_dynamic_global_scale
                    else None
                )
                self.nvfp4_bases = (fp4_out, scale_out) if gs_out is None else (fp4_out, scale_out, gs_out)
                self.nvfp4_layout = tuple((tuple(t.shape), t.dtype) for t in self.nvfp4_bases)
                self.args = (hidden, gate, weight, output, live, gate.stride(0))
                self.plan = self.nvfp4_plan = nvfp4.plan_fused_gated_rmsnorm(
                    nvfp4.FusedGatedRmsNormCaps(
                        device=hidden.device,
                        max_m=rows,
                        num_heads=heads,
                        head_dim=dim,
                        gate_activation=activation,
                        norm_before_gate=bool(norm_before_gate),
                        weight_per_head=weight.ndim == 2,
                        weight_dtype=wdt,
                        round_normalized=bool(round_normalized),
                        bf16_weight=bf16_w,
                        has_weight_offset=(self.nvfp4_weight_offset != 0.0),
                        scale_layout="swizzled_128x4",
                        emit_normed=self.nvfp4_emit_normed,
                        dynamic_global_scale=self.nvfp4_dynamic_global_scale,
                        per_row_global_scale=per_row_gs,
                        has_live_rows=(live is not None),
                        fp64_norm=bool(fp64_norm),
                        fast_math=bool(fast_math),
                        use_pdl=use_pdl,
                    )
                )
                declare(
                    session,
                    (
                        self.nvfp4_plan.request(
                            name=name or "gated_rms_norm_nvfp4",
                            prepare_call=lambda state: PreparedCall(
                                run=lambda: state.run(
                                    hidden,
                                    gate,
                                    weight,
                                    fp4_out,
                                    scale_out,
                                    global_scale=global_scale,
                                    global_scale_out=gs_out,
                                    normed_out=output if self.nvfp4_emit_normed else None,
                                    live_rows=live,
                                    eps=self.nvfp4_eps,
                                    weight_offset=self.nvfp4_weight_offset,
                                )
                            ),
                        ),
                    ),
                )
                return

        self.head_block = min(8, triton.next_power_of_2(heads))
        self.args = (hidden, gate, weight, output, live, gate.stride(0))
        self.grid = (rows, triton.cdiv(heads, self.head_block), 1)
        self.options = {"EPS": float(eps), "HEADS": heads, "DIM": dim, "HEAD_BLOCK": self.head_block,
                        "ROUND_NORMALIZED": bool(round_normalized),
                        "BF16_WEIGHT": weight.dtype == torch.bfloat16, "SILU_GATE": activation == "silu",
                        "NORM_BEFORE_GATE": bool(norm_before_gate), "WEIGHT_PER_HEAD": weight.ndim == 2,
                        "num_warps": 4}
        self.kernel = _gated_rms_norm
        if encoded is not None:
            from b12x.quantization import mxfp8

            if (session is not None or dim % 32 or not isinstance(encoded, mxfp8.MXFP8Rows)
                    or encoded.values.shape != (rows, heads * dim) or encoded.values.device != hidden.device):
                raise ValueError("encoded gated norm requires prepared MXFP8 rows and 32-aligned head dimensions")
            self.kernel = _gated_rms_norm_mxfp8
            self.grid = (((rows + 127) // 128) * 128, triton.cdiv(heads, self.head_block), 1)
            self.options["ROWS"] = rows
            self.args += (encoded.values, encoded.scale_rows.view(torch.uint8),
                          mxfp8.dense_scale_storage(encoded.scale_mma))
        self.plan = None
        if session is None:
            self.compiled = warmup_triton(self.kernel, self.args, self.grid, **self.options)
        else:
            from .gated_norm_preparation import declare_norm

            self.plan = declare_norm(self.args, self.options, session=session, name=name)

    def functional(self, *, session=None, dynamic_live=False):
        if self.args is None:
            return self
        hidden, gate, self.weight, output, self.live, _ = self.args[:6]
        if dynamic_live:
            self.live = None
        self.output_shape = tuple(hidden.shape)
        self.output_dtype = hidden.dtype
        self.writes_output = output is not None
        self.encoded = len(self.args) > 6 or self.nvfp4_mode
        self.args = None
        if self.nvfp4_mode:
            self.nvfp4_bases = None
        return self

    def __call__(self, hidden=None, gate=None, *, encoded_bases=None, live=None, global_scale=None):
        if self.nvfp4_mode:
            from b12x.quantization import nvfp4

            if self.args is not None:
                hidden_t, gate_t, weight_t, output_t, live_t, _ = self.args
                bases = self.nvfp4_bases if encoded_bases is None else tuple(encoded_bases)
            else:
                if hidden is None or gate is None:
                    raise ValueError("functional NVFP4 gated norm requires hidden and gate operands")
                hidden_t, gate_t, weight_t = hidden, gate, self.weight
                live_t = self.live if live is None else live
                output_t = (
                    torch.empty(self.output_shape, dtype=self.output_dtype, device=hidden.device)
                    if self.writes_output
                    else None
                )
                if encoded_bases is None:
                    bases = tuple(
                        torch.empty(shape, dtype=dtype, device=hidden.device)
                        for shape, dtype in self.nvfp4_layout
                    )
                else:
                    bases = tuple(encoded_bases)
            fp4_out = bases[0]
            scale_out = bases[1]
            gs_out = bases[2] if self.nvfp4_dynamic_global_scale else None
            gs_in = self.nvfp4_global_scale if global_scale is None else global_scale
            nvfp4.run_fused_gated_rmsnorm(
                plan=self.nvfp4_plan,
                hidden=hidden_t,
                gate=gate_t,
                weight=weight_t,
                fp4_out=fp4_out,
                scale_out=scale_out,
                global_scale=None if self.nvfp4_dynamic_global_scale else gs_in,
                global_scale_out=gs_out,
                normed_out=output_t if self.nvfp4_emit_normed else None,
                live_rows=live_t,
                eps=self.nvfp4_eps,
                weight_offset=self.nvfp4_weight_offset,
            )
            return (bases, output_t) if self.nvfp4_emit_normed else bases
        args = self.args
        output = None
        if args is None:
            if hidden is None or gate is None:
                raise ValueError("functional gated norm requires hidden and gate operands")
            output = (torch.empty(self.output_shape, dtype=self.output_dtype, device=hidden.device)
                      if self.writes_output else None)
            live = self.live if live is None else live
            if live is None:
                raise ValueError("functional gated norm requires a live count")
            args = (hidden, gate, self.weight, output, live, gate.stride(0))
            if self.encoded:
                if encoded_bases is None:
                    raise ValueError("functional encoded gated norm requires destination bases")
                args += tuple(encoded_bases)
        if self.plan is None:
            launch_triton(self.kernel, self.compiled, args, self.grid, **self.options)
        else:
            from .gated_norm_preparation import execute

            execute(*args[:5], self.plan.handle)
        return output
