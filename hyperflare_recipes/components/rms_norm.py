# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared RMS normalization reading projection slices with explicit row strides."""

from dataclasses import dataclass, replace

import torch
from b12x.norm import torch_rmsnorm
from b12x.norm.hyperconnection import api as hyperconnection
from b12x.preparation import PreparedCall

from hyperflare_recipes.components import sm103
from hyperflare_recipes.fixtures.hyperconnection import HyperconnectionBenchmarkInputs
from ignition.preparation.persistent import persistent_cat
from ignition.preparation.tuning import benchmark_resource, declare


def supports_fused_rmsnorm_mxfp8(
    device=None,
    *,
    k: int | None = None,
    act_dtype: torch.dtype | None = None,
    weight_dtype: torch.dtype | None = None,
    scale_layout: str = "swizzled_128x4",
    emit_scale_rows: bool = False,
) -> bool:
    """True when b12x exposes SM120/SM121 single-launch RMSNorm + MXFP8 quantization."""
    try:
        from b12x.quantization import mxfp8
    except ImportError:
        return False
    if not getattr(mxfp8, "SUPPORTS_FUSED_RMSNORM_MXFP8", False):
        return False
    if device is not None:
        dev = torch.device(device)
        if dev.type == "cuda" and sm103.is_sm103(dev):
            return False
        if dev.type == "cuda" and not mxfp8.is_supported(dev):
            return False
    if k is not None:
        if type(k) is not int or k < 64 or k > 8192 or k % 64 != 0:
            return False
    if act_dtype is not None and act_dtype not in (torch.bfloat16, torch.float16):
        return False
    if weight_dtype is not None and weight_dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        return False
    if scale_layout not in ("swizzled_128x4", "linear"):
        return False
    if emit_scale_rows and scale_layout == "linear":
        return False
    return True


class PreparedTorchRMSNorm:
    """Caller-owned BF16 RMSNorm with Torch's vectorized FP32 arithmetic."""

    def __init__(self, source, weight, output, *, eps, session, name):
        self.weight, self.output = weight, output
        self.eps = torch.finfo(torch.float32).eps if eps is None else float(eps)
        query = torch_rmsnorm.query_from_call(source, weight, out=output, eps=self.eps)
        self.plan = torch_rmsnorm.plan(query, device=source.device)
        declare(session, (self.plan.request(name=name, prepare_call=lambda state: PreparedCall(
            run=lambda: state.run(source, weight, out=output, eps=self.eps), output=output)),))

    def functional(self, *, session):
        del session
        self.output_layout = (tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype)
        self.output = None
        return self

    def __call__(self, source):
        output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        torch.ops.b12x.torch_rmsnorm(source, self.weight, output, self.eps, self.plan.handle)
        return output


class PreparedRMSNorm:
    def __init__(
        self,
        source,
        weight,
        output,
        *,
        eps,
        session,
        name,
        zero_centered=False,
        residual=None,
        encoded=None,
        emit_scale_rows: bool = True,
        min_amax: float = 0.0,
        fp64_norm: bool = False,
        use_pdl: bool | None = None,
    ):
        self.weight, self.output, self.eps = weight, output, float(eps)
        self.zero_centered, self.add_residual = bool(zero_centered), residual is not None
        self.encoded_bases = None
        self.encoded_layout = None
        self.emit_normed = False
        self.emit_scale_rows = False
        self.min_amax = float(min_amax)
        self.staging = None

        if encoded is not None:
            from b12x.quantization import mxfp8

            if not isinstance(encoded, mxfp8.MXFP8Rows):
                raise ValueError("encoded RMS normalization requires b12x.quantization.mxfp8.MXFP8Rows")
            if (
                source.ndim != 2
                or not source.is_contiguous()
                or source.dtype not in (torch.bfloat16, torch.float16)
                or weight.shape != source.shape[1:]
                or not weight.is_contiguous()
                or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
                or encoded.values.shape != source.shape
                or encoded.values.device != source.device
                or not supports_fused_rmsnorm_mxfp8(
                    source.device,
                    k=int(source.shape[1]),
                    act_dtype=source.dtype,
                    weight_dtype=weight.dtype,
                    scale_layout="swizzled_128x4",
                    emit_scale_rows=bool(emit_scale_rows),
                )
            ):
                raise ValueError(
                    "fused RMSNorm + MXFP8 requires contiguous BF16/FP16 [M, K] input (64<=K<=8192, K%64==0), "
                    "matching MXFP8Rows, and SM120/SM121 support"
                )
            if residual is not None and (
                residual.shape != source.shape
                or residual.dtype != source.dtype
                or not residual.is_contiguous()
            ):
                raise ValueError("fused RMSNorm + MXFP8 residual must be contiguous and match input shape/dtype")
            if output is not None and (
                output.shape != source.shape
                or output.dtype != source.dtype
                or not output.is_contiguous()
            ):
                raise ValueError("fused RMSNorm + MXFP8 normed output must be contiguous and match input shape/dtype")
            self.emit_normed = output is not None
            self.emit_scale_rows = bool(emit_scale_rows)
            self.encoded_bases = (
                encoded.values,
                encoded.scale_rows.view(torch.uint8),
                mxfp8.dense_scale_storage(encoded.scale_mma),
            )
            self.encoded_layout = tuple((tuple(base.shape), base.dtype) for base in self.encoded_bases)
            act_dtype_name = "bfloat16" if source.dtype == torch.bfloat16 else "float16"
            weight_dtype_name = (
                "bfloat16"
                if weight.dtype == torch.bfloat16
                else ("float16" if weight.dtype == torch.float16 else "float32")
            )
            self.plan = mxfp8.plan_fused_rmsnorm(
                mxfp8.FusedRmsNormCaps(
                    device=source.device,
                    k=int(source.shape[1]),
                    act_dtype=act_dtype_name,
                    weight_dtype=weight_dtype_name,
                    scale_layout="swizzled_128x4",
                    fuse_residual=self.add_residual,
                    emit_normed=self.emit_normed,
                    emit_scale_rows=self.emit_scale_rows,
                    fp64_norm=bool(fp64_norm),
                    use_pdl=use_pdl,
                )
            )
            q_decl, sr_decl, sm_decl = self.encoded_bases
            rows, cols = int(source.shape[0]), int(source.shape[1])
            sr_2d = sr_decl.view(rows, cols // 32) if self.emit_scale_rows else None
            woff = 1.0 if self.zero_centered else 0.0

            def _prepare_fused(state):
                # In-place residual update uses outputs.residual_out is residual;
                # pass x=update, residual=source, residual_out=source so source accumulates update.
                if self.add_residual:
                    return PreparedCall(
                        run=lambda: state.run(
                            residual,
                            weight,
                            q_decl,
                            sm_decl,
                            residual=source,
                            residual_out=source,
                            normed_out=output if self.emit_normed else None,
                            scale_rows_out=sr_2d,
                            eps=self.eps,
                            weight_offset=woff,
                            min_amax=self.min_amax,
                        )
                    )
                return PreparedCall(
                    run=lambda: state.run(
                        source,
                        weight,
                        q_decl,
                        sm_decl,
                        normed_out=output if self.emit_normed else None,
                        scale_rows_out=sr_2d,
                        eps=self.eps,
                        weight_offset=woff,
                        min_amax=self.min_amax,
                    )
                )

            declare(session, (self.plan.request(name=name, prepare_call=_prepare_fused),))
            return

        if (output is None or source.ndim != 2 or source.shape != output.shape or weight.shape != source.shape[1:]
                or source.dtype not in (torch.bfloat16, torch.float32) or output.dtype != torch.bfloat16
                or weight.dtype not in (torch.bfloat16, torch.float32)
                or source.stride(1) != 1 or source.stride(0) < source.shape[1]
                or not output.is_contiguous() or not weight.is_contiguous()):
            raise ValueError("RMS normalization requires BF16/FP32 input, BF16 output, and contiguous affine weights")
        if residual is not None and (residual.shape != source.shape or residual.dtype not in (torch.bfloat16, torch.float32)):
            raise ValueError("normalization residual must match the input matrix")
        # A private accumulator preserves inputs when normalization writes an
        # overlapping output or adds a residual alias. Disjoint projection
        # slices retain their row strides through the prepared kernel.
        def byte_interval(tensor):
            start = tensor.data_ptr()
            extent = (0 if tensor.numel() == 0 else 1 + sum(
                (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())))
            return start, start + extent * tensor.element_size()

        start, end = byte_interval(source)
        aliases = (output,) if residual is None else (weight, output, residual)
        overlap = any(start < other_end and other_start < end
                      for other_start, other_end in map(byte_interval, aliases))
        self.staging = (torch.empty(source.shape, dtype=source.dtype, device=source.device)
                        if not source.is_contiguous() and overlap else None)
        if self.staging is not None:
            self.staging.copy_(source)
        prepared_source = source if self.staging is None else self.staging
        self.plan = hyperconnection.plan(hyperconnection.Caps(device=source.device,
            max_tokens=source.shape[0], hidden_size=source.shape[1], streams=1, lowrank=1, dtype=source.dtype),
            invocation={"operation": "grouped_rmsnorm", "zero_centered": self.zero_centered, "eps": self.eps,
                        "add_residual": self.add_residual,
                        "right_dtype": str(source.dtype if residual is None else residual.dtype).removeprefix("torch."),
                        "weight_dtype": str(weight.dtype).removeprefix("torch.")})
        kwargs = {"eps": self.eps} if residual is None else {"eps": self.eps, "residual": residual}
        def benchmark(state):
            arguments = ((prepared_source, weight, output) if residual is None
                         else (prepared_source, weight, residual, output))
            operands = benchmark_resource(session, ("rms_norm", name),
                lambda: HyperconnectionBenchmarkInputs("grouped_rmsnorm", arguments))
            if residual is None:
                return PreparedCall(run=lambda: state.launch(*operands.arguments, **kwargs),
                                    output=operands.output, produce=operands.produce, owners=(operands,))
            a, w, r, o = operands.arguments
            return PreparedCall(run=lambda: state.launch(a, w, o, eps=self.eps, residual=r),
                                output=o, produce=operands.produce, owners=(operands,))
        declare(session, (self.plan.request(name=name,
            prepare_call=lambda state: PreparedCall(run=lambda: state.launch(prepared_source, weight, output, **kwargs)),
            benchmark_call=benchmark),))

    def functional(self):
        if self.encoded_layout is not None:
            return _FunctionalRMSNormMXFP8(
                self.weight,
                self.plan,
                self.eps,
                self.zero_centered,
                self.add_residual,
                self.emit_normed,
                self.emit_scale_rows,
                self.min_amax,
                self.encoded_layout,
            )
        return _FunctionalRMSNorm(self.weight, self.plan, self.eps, self.zero_centered,
                                  self.add_residual, self.staging is not None)

    def __call__(self, source, residual=None, *, encoded_bases=None):
        if self.encoded_bases is not None:
            from b12x.quantization import mxfp8

            bases = self.encoded_bases if encoded_bases is None else encoded_bases
            q_out, sr_out, sm_out = bases
            rows, cols = int(source.shape[0]), int(source.shape[1])
            sr_2d = sr_out.view(rows, cols // 32) if self.emit_scale_rows else None
            woff = 1.0 if self.zero_centered else 0.0
            if self.add_residual:
                if residual is None:
                    raise ValueError("fused residual RMSNorm + MXFP8 requires residual update tensor")
                mxfp8.run_fused_rmsnorm(
                    plan=self.plan,
                    x=residual,
                    weight=self.weight,
                    q_out=q_out,
                    scale_out=sm_out,
                    residual=source,
                    residual_out=source,
                    normed_out=self.output if self.emit_normed else None,
                    scale_rows_out=sr_2d,
                    eps=self.eps,
                    weight_offset=woff,
                    min_amax=self.min_amax,
                )
            else:
                mxfp8.run_fused_rmsnorm(
                    plan=self.plan,
                    x=source,
                    weight=self.weight,
                    q_out=q_out,
                    scale_out=sm_out,
                    normed_out=self.output if self.emit_normed else None,
                    scale_rows_out=sr_2d,
                    eps=self.eps,
                    weight_offset=woff,
                    min_amax=self.min_amax,
                )
            return (bases, self.output) if self.emit_normed else bases
        original_source = source
        if self.staging is not None:
            self.staging.copy_(source)
            source = self.staging
        if self.add_residual:
            torch.ops.b12x.hyperconnection_residual_rmsnorm(
                source, residual, self.weight, self.output, self.eps, self.plan.handle, self.zero_centered)
            if self.staging is not None:
                original_source.copy_(source)
        else:
            torch.ops.b12x.hyperconnection_grouped_rmsnorm(
                source, self.weight, self.output, self.eps, self.plan.handle, self.zero_centered)
        return self.output


@dataclass(frozen=True)
class _FunctionalRMSNormMXFP8:
    weight: torch.Tensor
    plan: object
    eps: float
    zero_centered: bool
    add_residual: bool
    emit_normed: bool
    emit_scale_rows: bool
    min_amax: float
    encoded_layout: tuple

    def __call__(self, source, residual=None, *, encoded_bases=None):
        from b12x.quantization import mxfp8

        if encoded_bases is None:
            q_out = torch.empty(self.encoded_layout[0][0], dtype=self.encoded_layout[0][1], device=source.device)
            sr_out = torch.empty(self.encoded_layout[1][0], dtype=self.encoded_layout[1][1], device=source.device)
            sm_out = torch.empty(self.encoded_layout[2][0], dtype=self.encoded_layout[2][1], device=source.device)
            bases = (q_out, sr_out, sm_out)
        else:
            bases = tuple(encoded_bases)
            q_out, sr_out, sm_out = bases
        normed_out = torch.empty_like(source) if self.emit_normed else None
        rows, cols = int(source.shape[0]), int(source.shape[1])
        sr_2d = sr_out.view(rows, cols // 32) if self.emit_scale_rows else None
        woff = 1.0 if self.zero_centered else 0.0
        if self.add_residual:
            if residual is None:
                raise ValueError("functional fused residual RMSNorm + MXFP8 requires residual update tensor")
            mxfp8.run_fused_rmsnorm(
                plan=self.plan,
                x=residual,
                weight=self.weight,
                q_out=q_out,
                scale_out=sm_out,
                residual=source,
                residual_out=source,
                normed_out=normed_out,
                scale_rows_out=sr_2d,
                eps=self.eps,
                weight_offset=woff,
                min_amax=self.min_amax,
            )
        else:
            mxfp8.run_fused_rmsnorm(
                plan=self.plan,
                x=source,
                weight=self.weight,
                q_out=q_out,
                scale_out=sm_out,
                normed_out=normed_out,
                scale_rows_out=sr_2d,
                eps=self.eps,
                weight_offset=woff,
                min_amax=self.min_amax,
            )
        return (bases, normed_out) if self.emit_normed else bases


@dataclass(frozen=True)
class _FunctionalRMSNorm:
    weight: torch.Tensor
    plan: object
    eps: float
    zero_centered: bool
    add_residual: bool
    stage_source: bool

    def __call__(self, source, residual=None):
        original = source
        if self.stage_source:
            source = source.contiguous()
        output = torch.empty(source.shape, dtype=torch.bfloat16, device=source.device)
        if self.add_residual:
            torch.ops.b12x.hyperconnection_residual_rmsnorm(
                source, residual, self.weight, output, self.eps, self.plan.handle, self.zero_centered)
            if self.stage_source:
                original.copy_(source)
        else:
            torch.ops.b12x.hyperconnection_grouped_rmsnorm(
                source, self.weight, output, self.eps, self.plan.handle, self.zero_centered)
        return output


class PreparedIndexedRMSNorm:
    """Normalize a nonnegative, in-range row selection without materializing a gather."""

    def __init__(self, source, indices, weight, output, *, eps, session, name, zero_centered=False):
        if (source.ndim != 2 or source.stride(1) != 1 or source.stride(0) < source.shape[1]
                or source.dtype not in (torch.bfloat16, torch.float32)
                or indices.ndim != 1 or not indices.is_contiguous()
                or indices.dtype not in (torch.int32, torch.int64)
                or output.shape != (indices.numel(), source.shape[1])
                or output.dtype != torch.bfloat16 or not output.is_contiguous()
                or weight.shape != source.shape[1:] or not weight.is_contiguous()
                or weight.dtype not in (torch.bfloat16, torch.float32)
                or any(t.device != source.device for t in (indices, weight, output))):
            raise ValueError("indexed RMS normalization requires an integer row selection and contiguous BF16 output")
        self.weight, self.output, self.eps = weight, output, float(eps)
        self.plan = hyperconnection.plan(hyperconnection.Caps(device=source.device,
            max_tokens=indices.numel(), hidden_size=source.shape[1], streams=1, lowrank=1, dtype=source.dtype),
            invocation={"operation": "grouped_rmsnorm", "zero_centered": bool(zero_centered), "eps": self.eps,
                "weight_dtype": str(weight.dtype).removeprefix("torch."),
                "indexed_rows": source.shape[0], "index_dtype": str(indices.dtype).removeprefix("torch.")})

        def benchmark(state):
            def fixture():
                operands = HyperconnectionBenchmarkInputs("grouped_rmsnorm", (source, weight, output))
                rows = torch.arange(indices.numel(), device=source.device, dtype=indices.dtype) % source.shape[0]
                return operands, rows
            operands, rows = benchmark_resource(session, ("indexed_rms_norm", name), fixture)
            a, w, o = operands.arguments
            return PreparedCall(run=lambda: state.launch(a, w, o, eps=self.eps, indices=rows),
                                output=o, produce=operands.produce, owners=(operands, rows))
        # Priming drains before publication; private operands must not become plan owners.
        declare(session, (self.plan.request(name=name,
            prepare_call=lambda state: replace(benchmark(state), owners=()), benchmark_call=benchmark),))

    def functional(self):
        return _FunctionalIndexedRMSNorm(self.weight, self.plan, self.eps)

    def __call__(self, source, indices):
        torch.ops.b12x.hyperconnection_indexed_rmsnorm(
            source, self.weight, indices, self.output, self.eps, self.plan.handle)
        return self.output


@dataclass(frozen=True)
class _FunctionalIndexedRMSNorm:
    weight: torch.Tensor
    plan: object
    eps: float

    def __call__(self, source, indices):
        output = torch.empty((indices.numel(), source.shape[1]), dtype=torch.bfloat16, device=source.device)
        torch.ops.b12x.hyperconnection_indexed_rmsnorm(
            source, self.weight, indices, output, self.eps, self.plan.handle)
        return output


class PreparedPairedRMSNorm:
    """Normalize two BF16 matrices into adjacent column blocks in one launch."""

    def __init__(self, left, right, weights, output, *, eps, session, name, zero_centered=False):
        if (left.ndim != 2 or right.shape != left.shape or output.shape != (left.shape[0], 2 * left.shape[1])
                or any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (left, right, output))
                or len(weights) != 2 or any(w.shape != left.shape[1:] for w in weights)
                or weights[0].dtype != weights[1].dtype):
            raise ValueError("paired normalization requires two BF16 matrices and matching gains")
        self.weight, self.output, self.eps = persistent_cat(weights), output, float(eps)
        self.plan = hyperconnection.plan(hyperconnection.Caps(device=left.device,
            max_tokens=left.shape[0], hidden_size=left.shape[1], streams=2, lowrank=1),
            invocation={"operation": "grouped_rmsnorm", "zero_centered": zero_centered, "eps": self.eps,
                        "paired": True, "weight_dtype": str(self.weight.dtype).removeprefix("torch.")})

        def benchmark(state):
            operands = benchmark_resource(session, ("paired_rms_norm", name),
                lambda: HyperconnectionBenchmarkInputs("grouped_rmsnorm", (left, self.weight, right, output)))
            a, w, b, out = operands.arguments
            return PreparedCall(run=lambda: state.launch(a, w, out, eps=self.eps, paired=b), output=out,
                                produce=operands.produce, owners=(operands,))
        declare(session, (self.plan.request(name=name,
            prepare_call=lambda state: PreparedCall(run=lambda: state.launch(
                left, self.weight, output, eps=self.eps, paired=right)), benchmark_call=benchmark),))

    def functional(self):
        return _FunctionalPairedRMSNorm(self.weight, self.plan, self.eps)

    def __call__(self, left, right):
        torch.ops.b12x.hyperconnection_paired_rmsnorm(left, right, self.weight, self.output, self.eps, self.plan.handle)
        return self.output


@dataclass(frozen=True)
class _FunctionalPairedRMSNorm:
    weight: torch.Tensor
    plan: object
    eps: float

    def __call__(self, left, right):
        output = torch.empty((left.shape[0], 2 * left.shape[1]), dtype=torch.bfloat16, device=left.device)
        torch.ops.b12x.hyperconnection_paired_rmsnorm(left, right, self.weight, output, self.eps, self.plan.handle)
        return output
