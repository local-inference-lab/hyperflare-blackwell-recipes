# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared b12x projections with bound or forward-local output and scratch storage."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
import math

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from b12x.gemm import bf16_gemv, blockscaled
from b12x.preparation import PreparationSession, PreparedCall

from hyperflare_recipes.components import decode_gemv, sm103_projection
from ignition.preparation.examples import declaration_tensor
from hyperflare_recipes.fixtures import bf16_gemv as bf16_fixtures
from hyperflare_recipes.fixtures import blockscaled_gemm as gemm_fixtures
from hyperflare_recipes.fixtures.projection import input_factory
from ignition.preparation.scratch import ScratchArena, prime_owners, scratch_storage
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer


def mxfp8_scale_mma_storage(scale_mma: torch.Tensor) -> torch.Tensor:
    """Return the Dynamo-safe contiguous [1, m_tiles, k_tiles, 32, 4, 4] uint8 view of scale_mma."""
    # Inverse of dense_scale_view_from_storage's permute(3, 4, 1, 5, 2, 0).
    return scale_mma.permute(5, 2, 4, 0, 1, 3).view(torch.uint8)


def ensure_persistent_flags(projection) -> torch.Tensor | None:
    """Return a projection's dedicated persistent split-K flags buffer, finalizing if its plan is prepared."""
    flags = getattr(projection, "persistent_flags", None)
    if flags is not None:
        return flags
    plan = getattr(projection, "plan", None)
    if getattr(plan, "prepared", None) is None and getattr(plan, "_prepared", None) is None:
        return None
    finalize = getattr(projection, "_finalize_persistent_flags", None)
    if callable(finalize):
        finalize()
    return getattr(projection, "persistent_flags", None)


def pack_persistent_flags(
    flags: list[torch.Tensor | None] | tuple[torch.Tensor | None, ...],
) -> tuple[list[torch.Tensor], list[int]]:
    """Pack optional per-step persistent flag tensors into a dense tensor list and index map (-1 for None)."""
    tensors: list[torch.Tensor] = []
    indices: list[int] = []
    for item in flags:
        if item is None:
            indices.append(-1)
        else:
            indices.append(len(tensors))
            tensors.append(item)
    return tensors, indices


def slice_linear_weight_rows(weight, row_start: int, row_end: int):
    """Return a zero-copy ``[row_start:row_end]`` row slice of a BF16 or MXFP8 linear weight, or ``None`` if unsupported."""
    if row_start < 0 or row_end <= row_start:
        return None
    if isinstance(weight, torch.Tensor):
        if weight.ndim != 2 or row_end > weight.shape[0] or not weight.is_contiguous():
            return None
        sliced = weight[row_start:row_end]
        if sliced.device.type == "cuda" and sliced.data_ptr() % 16:
            return None
        return sliced
    from b12x.gemm import blockscaled
    from b12x.quantization import mxfp8

    if not isinstance(weight, blockscaled.MXFP8LinearWeight):
        return None
    packed = weight.weight
    if (
        packed.values_tiled is not None
        or row_start % 128 != 0
        or row_end % 128 != 0
        or row_end > weight.out_features
        or packed.values.ndim != 2
        or packed.values.shape != (weight.out_features, weight.padded_in_features)
        or not packed.values.is_contiguous()
        or packed.scale_mma.device.type != "cuda"
    ):
        return None
    sub_rows = row_end - row_start
    sub_values = packed.values[row_start:row_end]
    if sub_values.data_ptr() % 16:
        return None
    try:
        physical = mxfp8.dense_scale_storage(packed.scale_mma)
    except ValueError:
        return None
    t0, t1 = row_start // 128, row_end // 128
    if (
        physical.ndim != 6
        or physical.shape[0] != 1
        or t1 > physical.shape[1]
        or physical.shape[3:] != (32, 4, 4)
    ):
        return None
    sub_phys = physical[:, t0:t1, :, :, :, :].view(
        1, t1 - t0, physical.shape[2], 32, 4, 4
    )
    try:
        sub_scale_mma = mxfp8.dense_scale_view_from_storage(
            sub_phys, sub_rows, weight.padded_in_features
        )
    except ValueError:
        return None
    sub_scale_rows = None
    if packed.scale_rows is not None:
        if (
            packed.scale_rows.ndim != 3
            or packed.scale_rows.shape[0] != 1
            or packed.scale_rows.shape[1] < row_end
            or not packed.scale_rows.is_contiguous()
        ):
            return None
        sub_scale_rows = packed.scale_rows[:, row_start:row_end, :].view(
            1, sub_rows, packed.scale_rows.shape[2]
        )
    return blockscaled.MXFP8LinearWeight(
        weight=mxfp8.MXFP8Rows(
            values=sub_values,
            scale_rows=sub_scale_rows,
            scale_mma=sub_scale_mma,
            values_tiled=None,
        ),
        in_features=weight.in_features,
        padded_in_features=weight.padded_in_features,
        out_features=sub_rows,
    )


def projection_activation_mode(weight) -> str:
    """Use A16 activations for uncalibrated W4A16 NVFP4 weights and auto for calibrated/MXFP8 weights."""
    from b12x.gemm.blockscaled import NVFP4LinearWeight
    from .weights import GroupedLinearWeights

    if isinstance(weight, GroupedLinearWeights):
        if any(
            isinstance(part, NVFP4LinearWeight) and part.activation_global_scale is None
            for part in weight.parts
        ):
            return "a16"
        return "auto"
    if isinstance(weight, NVFP4LinearWeight) and weight.activation_global_scale is None:
        return "a16"
    return "auto"


def prepare_projection(source, weight, output, *, session, name, workspace, activation_mode="auto", staging=None,
                       bias=None, source_activation="identity", compute_sms: int | None = None, encoded=None):
    """Bind a projection without changing its checkpoint weight representation."""
    from .block_fp8 import BlockFP8Projection, BlockFP8Weight
    from .tensor_fp8 import TensorFP8Projection, TensorFP8Weight
    from .weights import GroupedLinearWeights, TrellisLinearWeight

    if source_activation != "identity" and isinstance(weight, (GroupedLinearWeights, torch.Tensor, BlockFP8Weight, TensorFP8Weight, TrellisLinearWeight)):
        raise ValueError(f"{name}: source_activation={source_activation!r} requires a blockscaled QuantizedProjection")
    if bias is not None and isinstance(weight, (GroupedLinearWeights, BlockFP8Weight, TensorFP8Weight, TrellisLinearWeight)):
        raise ValueError(f"{name}: bias is not supported for grouped, block-FP8, tensor-FP8, or trellis projections")
    if encoded is not None and isinstance(weight, (GroupedLinearWeights, torch.Tensor, BlockFP8Weight, TensorFP8Weight, TrellisLinearWeight)):
        raise ValueError(f"{name}: encoded requires a blockscaled QuantizedProjection")
    if isinstance(weight, GroupedLinearWeights):
        return PreparedProjectionGroup(source, weight, output, session=session, name=name, workspace=workspace,
                                       activation_mode=activation_mode, staging=staging)
    if isinstance(weight, torch.Tensor):
        return UnquantizedProjection(source, weight, output, session=session, name=name, bias=bias)
    if isinstance(weight, BlockFP8Weight):
        return BlockFP8Projection(source, weight, output, session=session, name=name)
    if isinstance(weight, TensorFP8Weight):
        return TensorFP8Projection(source, weight, output, session=session, name=name)
    from hyperflare_recipes.components.bf12_csr import is_bf12_csr_weight

    if is_bf12_csr_weight(weight):
        raise TypeError(
            f"{name}: BF12CSRLinearWeight must be prepared through BF12CSRProjection or PreparedVocabularyProjection"
        )
    if isinstance(weight, TrellisLinearWeight):
        return TrellisLinearProjection(source, weight, output, session=session, name=name, workspace=workspace)
    return QuantizedProjection(source, weight, output, session=session, name=name,
                               workspace=workspace, activation_mode=activation_mode,
                               source_activation=source_activation, bias=bias,
                               compute_sms=compute_sms, encoded=encoded)


def _resolve_projection_output(
    bound_output: torch.Tensor | None,
    output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None,
    output: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor:
    """Validate an optional caller-owned projection output or return the bound/allocated tensor."""
    if bound_output is None:
        shape, stride, dtype = output_layout
    else:
        shape, stride, dtype = tuple(bound_output.shape), bound_output.stride(), bound_output.dtype
    if output is not None:
        if (tuple(output.shape) != shape or output.stride() != stride
                or output.dtype != dtype or output.device != device):
            raise ValueError("projection output must preserve the prepared shape, strides, dtype, and device")
        return output
    if bound_output is not None:
        return bound_output
    return torch.empty_strided(shape, stride, dtype=dtype, device=device)


class PreparedProjectionGroup:
    """Project one source into ordered output slices with compatible weights fused."""

    def __init__(self, source, weight, output, *, session, name, workspace, activation_mode, staging):
        from .block_fp8 import BlockFP8Weight
        from .tensor_fp8 import TensorFP8Weight

        self.output = output
        self.widths = weight.widths
        self.projections, self.copies = [], []
        for index, (part, target) in enumerate(zip(weight.parts, output.split(weight.widths, dim=-1), strict=True)):
            destination = target
            if not isinstance(part, (torch.Tensor, BlockFP8Weight, TensorFP8Weight)) and not target.is_contiguous():
                if (staging is None or not staging.is_contiguous() or staging.numel() < target.numel()
                        or staging.dtype != target.dtype or staging.device != target.device):
                    raise ValueError("mixed packed projections require caller-owned contiguous staging")
                destination = staging.view(-1)[:target.numel()].view(target.shape)
            self.projections.append(prepare_projection(source, part, destination, session=session,
                name=f"{name}.part{index}", workspace=workspace, activation_mode=activation_mode))
            self.copies.append(None if destination is target else target)
        self.plans = tuple(projection.plan for projection in self.projections)

    def functional(self, *, session, release_weight=False):
        """Keep grouped weight formats while allocating projection results locally."""
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = self.copies = None
            for projection in self.projections:
                projection.functional(session=session, release_weight=release_weight)
        return self

    def __call__(self, source, output=None, *, weight=None):
        parts = None if weight is None else (weight.parts if hasattr(weight, "parts") else weight)
        if self.output is None:
            output = _resolve_projection_output(None, self.output_layout, output, source.device)
            part_iter = (None,) * len(self.projections) if parts is None else parts
            for projection, part, target in zip(
                self.projections, part_iter, output.split(self.widths, dim=-1), strict=True
            ):
                if (
                    isinstance(projection, (UnquantizedProjection, QuantizedProjection))
                    and getattr(projection, "output_layout", None) == (tuple(target.shape), target.stride(), target.dtype)
                ):
                    if part is None:
                        projection(source, output=target)
                    else:
                        projection(source, output=target, weight=part)
                else:
                    target.copy_(projection(source) if part is None else projection(source, weight=part))
            return output
        if output is not None and output is not self.output:
            raise ValueError("bound projection group output cannot be overridden")
        if parts is None:
            for projection, destination in zip(self.projections, self.copies, strict=True):
                value = projection(source)
                if destination is not None:
                    destination.copy_(value)
        else:
            for projection, part, destination in zip(self.projections, parts, self.copies, strict=True):
                value = projection(source, weight=part)
                if destination is not None:
                    destination.copy_(value)
        return self.output


class BatchedUnquantizedProjection:
    """Multiply BF16 matrix stacks into caller-owned, possibly strided outputs."""

    def __init__(self, source, weight, output, *, major, session, name):
        del session, name
        if major not in ("n", "k"):
            raise ValueError("batched projections take an n-major or k-major RHS")
        self.major = major
        self.weight = weight if major == "n" else weight.transpose(1, 2)
        if (source.ndim != 3 or output.shape[:2] != source.shape[:2]
                or self.weight.shape != (source.shape[0], source.shape[2], output.shape[2])
                or any(value.dtype != torch.bfloat16 or value.device != source.device
                       for value in (source, weight, output))):
            raise ValueError("batched BF16 projections require matching matrix stacks and outputs")
        record_numeric_tensor(weight)
        self.output = output

    def functional(self, *, session, release_weight=False):
        """Allocate each batched result with the prepared output layout."""
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        if release_weight:
            register_finalizer(session, self._release_weight)
        return self

    def _release_weight(self):
        self.weight = self.expanded = None

    def __call__(self, source, output=None, *, weight=None):
        if output is not None:
            template = self.output
            shape, stride, dtype = (self.output_layout if template is None else
                (tuple(template.shape), template.stride(), template.dtype))
            if (tuple(output.shape) != shape or output.stride() != stride
                    or output.dtype != dtype or output.device != source.device):
                raise ValueError("batched output must preserve the prepared shape, strides, dtype, and device")
        else:
            output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        rhs = self.weight if weight is None else (weight if self.major == "n" else weight.transpose(1, 2))
        _bmm_out(source, rhs, output)
        return output


@torch.library.custom_op("flare::bmm_out", mutates_args=("out",))
def _bmm_out(source: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    torch.bmm(source, weight, out=out)


@_bmm_out.register_fake
def _fake_bmm_out(source, weight, out):
    pass


class UnquantizedProjection:
    # Set by `__init__` when the bounded decode GEMV route applies; a false
    # class default keeps hand-built projections (tests, partial preparation)
    # on the b12x path.
    fused = False

    def __init__(
        self,
        source: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        bias: torch.Tensor | None = None,
        alpha: float = 1.0,
        plan_override=None,
    ) -> None:
        if any(t.dtype not in (torch.bfloat16, torch.float32) for t in (source, weight, output)):
            raise TypeError("unquantized projections require BF16 or FP32 operands")
        for tensor in (weight, bias):
            if tensor is not None:
                record_numeric_tensor(tensor)
        self.alpha = float(alpha)
        self._device = source.device
        self.persistent_flags: torch.Tensor | None = None
        self._persistent_flags_finalized: bool = False
        # FlashInfer's GEMMs read and write contiguous rows; column slices of wider rows keep b12x's GEMV.
        rows = source.numel() // source.shape[-1]
        self.dense = (sm103_projection.is_sm103(source.device) and bias is None and self.alpha == 1.0
                      and source.dtype == weight.dtype == torch.bfloat16
                      and source.is_contiguous() and output.is_contiguous()
                      and sm103_projection.dense_serves(rows, output.shape[-1]))
        if self.dense:
            # b12x's GEMV reaches about 1.7 TB/s on GB300; FlashInfer's tuned GEMMs approach its bandwidth.
            self.weight, self.bias, self.output = weight, None, output
            self.plan = sm103_projection.dense_plan(sm103_projection.DenseProjectionQuery(
                source.numel() // source.shape[-1], source.shape[-1], output.shape[-1],
                str(output.dtype).removeprefix("torch.")), source.device)
            declare(session, (self.plan.request(name=name, prepare_call=lambda state: PreparedCall(
                run=lambda: state.run(source, weight, out=output)),
                benchmark_call=partial(bf16_fixtures.benchmark_call,
                    inputs=input_factory(source, output, storage=getattr(session, "benchmark_storage", None),
                                         session=session), weight=weight,
                                       bias=None)),))
            return
        # One launch for the bounded wide-output/short-inner route: the
        # vocabulary correction of the proposal step streams the folded head
        # once per launch, where b12x's default one-column-per-CTA plan leaves
        # each CTA nearly empty; see `decode_gemv` for the measured comparison.
        # SM120 always enters this route (preserving its fixed default under
        # `--autotune-effort off`); SM121 enters only when autotuning is active
        # so `--autotune-effort off` stays on b12x's plan unchanged.
        self.fused = (
            self.alpha == 1.0
            and plan_override is None
            and decode_gemv.decode_gemv_supported(source, weight, output, bias)
            and decode_gemv.decode_gemv_route_enabled(source.device, session)
        )
        if self.fused:
            self.weight, self.bias, self.output = weight, bias, output
            self.query = decode_gemv.DecodeGemvQuery(
                rows=int(source.shape[0]),
                in_features=int(source.shape[1]),
                out_features=int(output.shape[1]),
                has_bias=bias is not None,
            )
            self.plan = decode_gemv.decode_gemv_plan(self.query, source.device)
            self._apply_decode_gemv_tactic(decode_gemv.DEFAULT_TRITON_TACTIC, program=None)

            def _prepare_decode_call(state):
                return PreparedCall(run=lambda: state.run(source, weight, output, bias))

            def _benchmark_decode_call(state, *, inputs):
                operands = inputs()
                return PreparedCall(
                    run=lambda: state.run(operands.source, weight, operands.output, bias),
                    produce=operands.produce,
                    output=operands.output,
                    owners=(operands, weight, bias),
                )

            declare(
                session,
                (
                    self.plan.request(
                        name=name,
                        prepare_call=_prepare_decode_call,
                        benchmark_call=partial(
                            _benchmark_decode_call,
                            inputs=input_factory(
                                source,
                                output,
                                storage=getattr(session, "benchmark_storage", None),
                                session=session,
                            ),
                        ),
                    ),
                ),
            )
            register_finalizer(session, self._finalize_decode_gemv)
            return
        query_extra = {"alpha": self.alpha} if self.alpha != 1.0 else {}
        query = bf16_gemv.query_from_call(source, weight, out=output, bias=bias, **query_extra)
        self.plan = _overridden(bf16_gemv.plan, query, plan_override)
        self.weight = weight
        self.bias = bias
        self.output = output

        def _prepare_call(state):
            def _run():
                call_extra = dict(query_extra)
                flags = bf16_fixtures.candidate_flags(state, source.device)
                if flags is not None:
                    call_extra["flags"] = flags
                return state.run(source, weight, out=output, bias=bias, **call_extra)

            return PreparedCall(run=_run)

        declare(session, (self.plan.request(
            name=name,
            prepare_call=_prepare_call,
            benchmark_call=partial(bf16_fixtures.benchmark_call,
                inputs=input_factory(source, output, storage=getattr(session, "benchmark_storage", None), session=session),
                                   weight=weight, bias=bias, alpha=self.alpha),
        ),))
        register_finalizer(session, self._finalize_persistent_flags)

    def _finalize_persistent_flags(self) -> None:
        """Allocate a dedicated per-instance pre-zeroed persistent flags buffer for split-K TC-GEMV."""
        if (
            getattr(self, "_persistent_flags_finalized", False)
            or self.dense
            or self.fused
            or getattr(self, "persistent_flags", None) is not None
        ):
            return
        device = getattr(self, "_device", None)
        if device is None or device.type != "cuda":
            return
        from b12x.preparation.types import require_prepared
        from ignition.preparation.persistent import persistent_zeros

        state = require_prepared(self.plan, "gemm.bf16_gemv", device)
        nbytes = int(getattr(state, "persistent_flags_bytes", 0) or 0)
        if nbytes <= 0:
            self._persistent_flags_finalized = True
            return
        if nbytes % 4 != 0:
            raise ValueError(f"persistent_flags_bytes must be a multiple of 4, got {nbytes}")
        self.persistent_flags = persistent_zeros((nbytes // 4,), torch.uint32, device)
        self._persistent_flags_finalized = True

    def functional(self, *, session, release_weight=False):
        """Allocate the selected projection's output inside each forward."""
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        if release_weight:
            register_finalizer(session, lambda: setattr(self, "weight", None))
        return self

    def _apply_decode_gemv_tactic(self, tactic: tuple, *, program=None) -> None:
        self.tactic = tactic
        kernel, grid, options = decode_gemv.decode_gemv_kernel_and_schedule(self.query, tactic)
        if kernel is None:
            self.grid = None
            self.options = None
            self._program = None
            return
        self.grid = grid
        self.options = options
        self._program = program

    def _finalize_decode_gemv(self) -> None:
        if not self.fused or self.plan is None:
            return
        prepared = getattr(self.plan, "prepared", None) or getattr(self.plan, "_prepared", None)
        if prepared is None:
            return
        state = getattr(prepared, "state", None)
        if state is None:
            return
        self._apply_decode_gemv_tactic(state.tactic, program=state.program)

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_program", None)
        if state.get("fused"):
            state["plan"] = None
        return state

    def allocate(self, device):
        """Return a functional call's output buffer for ``run_into`` elsewhere."""
        shape, stride, dtype = self.output_layout
        return torch.empty_strided(shape, stride, dtype=dtype, device=device)

    def run_into(self, source: torch.Tensor, output: torch.Tensor, *, weight: torch.Tensor | None = None) -> torch.Tensor:
        """Launch the selected projection into ``output`` on the current stream."""
        rhs = self.weight if weight is None else weight
        if self.dense:
            sm103_projection.dense_out(source, rhs, output, self.plan.handle)
            return output
        if self.fused:
            tracing = torch.compiler.is_compiling() or get_proxy_mode() is not None
            align = decode_gemv.POINTER_ALIGNMENT
            expected_source = (self.query.rows, self.query.in_features)
            expected_output = (self.query.rows, self.query.out_features)
            expected_weight = (self.query.out_features, self.query.in_features)
            if (source.shape != expected_source or source.dtype is not torch.bfloat16
                    or source.device != output.device or not source.is_contiguous()
                    or (not tracing and source.data_ptr() % align != 0)):
                raise ValueError(
                    f"decode_gemv expected contiguous {align}-byte aligned bf16 source of shape "
                    f"{expected_source} on {output.device}, got {tuple(source.shape)} "
                    f"{source.dtype} on {source.device}"
                )
            if (output.shape != expected_output or output.dtype is not torch.bfloat16
                    or not output.is_contiguous()
                    or (not tracing and output.data_ptr() % align != 0)):
                raise ValueError(
                    f"decode_gemv expected contiguous {align}-byte aligned bf16 output of shape "
                    f"{expected_output} on {output.device}, got {tuple(output.shape)} "
                    f"{output.dtype} on {output.device}"
                )
            if (self.bias is None or self.bias.shape != (self.query.out_features,)
                    or self.bias.dtype is not torch.bfloat16
                    or self.bias.device != output.device or not self.bias.is_contiguous()
                    or (not tracing and self.bias.data_ptr() % align != 0)):
                raise ValueError(
                    f"decode_gemv expected contiguous {align}-byte aligned bf16 bias of shape "
                    f"{(self.query.out_features,)} on {output.device}"
                )
            if weight is not None:
                if (rhs.shape != expected_weight or rhs.dtype is not torch.bfloat16
                        or rhs.device != output.device or not rhs.is_contiguous()
                        or (not tracing and rhs.data_ptr() % align != 0)):
                    raise ValueError(
                        f"decode_gemv expected contiguous {align}-byte aligned bf16 weight of shape "
                        f"{expected_weight} on {output.device}, got {tuple(rhs.shape)} "
                        f"{rhs.dtype} on {rhs.device}"
                    )
            backend = str(self.tactic[0])
            if backend == "torch":
                torch.addmm(self.bias, source, rhs.T, beta=1.0, alpha=1.0, out=output)
                return output
            kernel = (
                decode_gemv._decode_gemv_vec
                if backend == "triton_vec"
                else decode_gemv._decode_gemv
            )
            args = (source, rhs, output, self.bias)
            # Compiled forwards trace the kernel, never the process-local handle.
            if tracing:
                launch_triton(kernel, None, args, self.grid, **self.options)
            else:
                program = getattr(self, "_program", None)
                if program is None:
                    if source.is_cuda and torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            "decode_gemv cannot lazily compile during CUDA graph capture; "
                            "tune and finalize the preparation session before capture"
                        )
                    program = prepare_triton(
                        kernel, args, self.grid, **self.options
                    ).compiled
                    self._program = program
                launch_triton(kernel, program, args, self.grid, **self.options)
            return output
        extra = {}
        if getattr(self, "persistent_flags", None) is not None:
            extra["flags"] = self.persistent_flags
        if getattr(self, "alpha", 1.0) != 1.0:
            extra["alpha"] = self.alpha
        return bf16_gemv.mm(source, rhs, out=output, plan=self.plan, bias=self.bias, **extra)

    def __call__(self, source: torch.Tensor, output: torch.Tensor | None = None,
                 *, weight: torch.Tensor | None = None) -> torch.Tensor:
        output = _resolve_projection_output(
            self.output, getattr(self, "output_layout", None), output, source.device
        )
        return self.run_into(source, output, weight=weight)


def mxfp8_dense_bases(layout, device):
    """Invocation-local bases for ``mxfp8.quantize_dense_rows``: values, compact scales, MMA scales."""
    (values_shape, values_dtype), (rows_shape, rows_dtype), (mma_shape, mma_dtype) = layout
    rows = values_shape[0]
    mma = torch.empty if rows % 128 == 0 else torch.zeros
    return (
        torch.empty(values_shape, dtype=values_dtype, device=device),
        torch.empty(rows_shape, dtype=rows_dtype, device=device),
        mma(mma_shape, dtype=mma_dtype, device=device),
    )


def _same_declaration_except_override(plan, override) -> bool:
    """Return True when two Plans share the same operator declaration modulo launch-config override."""
    if type(plan) is not type(override) or plan.contract != override.contract:
        return False
    if hasattr(plan, "device") and hasattr(override, "device") and plan.device != override.device:
        return False
    return (
        plan.query == override.query
        and plan.invocation == override.invocation
    )


def _overridden(factory, query, payload):
    """Return ``factory(query)``, optionally applying an explicit launch-config override."""
    plan = factory(query)
    if payload is None:
        return plan
    from collections.abc import Mapping

    if not isinstance(payload, Mapping):
        raise TypeError("a projection plan override is a launch-config mapping")
    override = factory(query, override=plan.contract.decode_config(dict(payload)))
    if not _same_declaration_except_override(plan, override):
        raise ValueError("a projection plan override must not change the operator declaration")
    return override


class QuantizedProjection:
    def __init__(
        self,
        source: torch.Tensor,
        weight: blockscaled.Weight,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        activation_mode: str = "quantized",
        activation_scale: torch.Tensor | None = None,
        source_activation: str = "identity",
        bias: torch.Tensor | None = None,
        workspace: ScratchArena | torch.Tensor | None = None,
        mxfp8_min_amax: float | None = None,
        encoded=None,
        rhs_prefetch_ready: bool = False,
        allow_bf16_atomic_reduction: bool | None = None,
        compute_sms: int | None = None,
        buffers=None,
        examples=None,
        example_role=None,
        plan_override=None,
        strided_a: bool = False,
    ) -> None:
        from b12x.gemm.blockscaled import (
            MXFP8LinearWeight,
            NVFP4LinearWeight,
            overlap as _overlap,
            validate_bias as _validate_bias,
            weight_parts as _weight_parts,
        )

        if examples is not None and (not isinstance(example_role, str) or not example_role):
            raise ValueError("shared projection declarations require an explicit operand role")

        # Address-dependent bias checks run before metadata-only forward compilation.
        _validate_bias(bias, out_features=weight.out_features, out_dtype=output.dtype, device=source.device)
        if bias is not None and _overlap(output, bias):
            raise ValueError("projection output must not overlap bias")

        if allow_bf16_atomic_reduction is None:
            allow_bf16_atomic_reduction = not isinstance(weight, MXFP8LinearWeight)
        elif type(allow_bf16_atomic_reduction) is not bool:
            raise TypeError("BF16 atomic reduction permission must be a boolean or None")

        self.weight = weight
        self.output = output
        self._device = source.device
        self.persistent_flags: torch.Tensor | None = None
        self._persistent_flags_finalized: bool = False
        self.activation_scale = (
            getattr(weight, "activation_global_scale", None)
            if activation_scale is None
            else activation_scale
        )
        native = activation_mode == "auto" and getattr(session, "native_dense_activations", False)
        if native:
            activation_mode = "quantized"
            if isinstance(weight, NVFP4LinearWeight) and self.activation_scale is None:
                raise ValueError(f"{name}: native NVFP4 dense activations require an activation global scale")
        elif isinstance(weight, NVFP4LinearWeight) and self.activation_scale is None:
            activation_mode = "a16"
        self.activation_mode = activation_mode
        self.bias = bias
        self.workspace = workspace
        self.preparation_arena = workspace if isinstance(workspace, ScratchArena) else None
        self.encoded = self.quantizer_plan = None
        self.encoded_layout = None
        self.mxfp8_min_amax = mxfp8_min_amax
        self.strided_a = bool(strided_a)
        self.sm103 = sm103_projection.is_sm103(source.device)
        if source_activation != "identity":
            supported = (
                (self.sm103 and source_activation == "swiglu_bf16" and isinstance(weight, MXFP8LinearWeight))
                or (not self.sm103 and isinstance(weight, NVFP4LinearWeight))
            )
            if not supported:
                raise ValueError("rounded SwiGLU projection requires b12x NVFP4 or SM103 MXFP8 execution")
        if mxfp8_min_amax is not None or encoded is not None:
            from b12x.quantization import mxfp8

            if (self.sm103 or not isinstance(weight, MXFP8LinearWeight)
                    or activation_mode not in ("auto", "quantized") or bias is not None
                    or workspace is None or source.ndim != 2 or source.dtype != torch.bfloat16
                    or not source.is_contiguous() or weight.padded_in_features != source.shape[1]
                    or output.shape != (source.shape[0], weight.out_features)
                    or output.dtype != torch.bfloat16 or not output.is_contiguous()
                    or (encoded is not None and (mxfp8_min_amax is not None
                                                 or not isinstance(encoded, mxfp8.MXFP8Rows)))):
                raise ValueError("prepared MXFP8 activation projection requires BF16 rows, packed MXFP8 weights,"
                                 " BF16 output, and caller-owned scratch")
            self.activation_mode = "quantized"
            rows, columns = source.shape
            def allocate(role, shape, dtype):
                if examples is not None:
                    return declaration_tensor(examples, example_role + "." + role, shape, dtype, source.device)
                return (torch.zeros(shape, dtype=dtype, device=source.device) if buffers is None
                        else buffers.zeros(shape, dtype))

            values_shape, row_shape, mma_shape = mxfp8.dense_rows_storage_shapes(rows, columns)
            if encoded is None:
                self.encoded_bases = (allocate("values", values_shape, torch.float8_e4m3fn),
                                      allocate("scale_rows", row_shape, torch.uint8),
                                      allocate("scale_mma", mma_shape, torch.uint8))
                self.encoded = mxfp8.dense_rows_from_bases(*self.encoded_bases)
                self.quantizer_plan = mxfp8.plan(mxfp8.query_from_call(
                    source, self.encoded.values, self.encoded.scale_rows, self.encoded.scale_mma,
                    min_amax=mxfp8_min_amax, release_dependents=rhs_prefetch_ready))
            else:
                self.encoded_bases = (encoded.values, encoded.scale_rows.view(torch.uint8),
                                      mxfp8.dense_scale_storage(encoded.scale_mma))
                self.encoded = mxfp8.dense_rows_from_bases(*self.encoded_bases)
                if self.encoded.values.shape != source.shape or self.encoded.values.device != source.device:
                    raise ValueError("prepared MXFP8 activation rows must match their BF16 producer")
            encoded = self.encoded
            packed = weight.weight
            self.parts = packed.values, mxfp8.dense_scale_storage(packed.scale_mma), None
            for tensor in (packed.values, packed.scale_rows, packed.scale_mma):
                if tensor is not None:
                    record_numeric_tensor(tensor)
            from b12x import gemm as _b12x_gemm

            use_strided = self.strided_a and bool(
                getattr(_b12x_gemm, "MXFP8_MM_BASES_SUPPORTS_STRIDED_A", False)
            )
            raw_source = (encoded.values.unsqueeze(-1) if use_strided else encoded.values.view(rows, columns, 1)), encoded.scale_mma
            raw_weight = packed.values.view(weight.out_features, columns, 1), packed.scale_mma
            raw_output = output.view(rows, weight.out_features, 1)
            query_extra = {"strided_a": True} if use_strided else {}
            # QuantizedProjection binds or validates a fixed row count on every execution.
            query = blockscaled.query_from_call(raw_source, raw_weight, out=raw_output,
                ab_dtype="float8_e4m3fn", sf_dtype="float8_e8m0fnu", sf_vec_size=32,
                expected_m=rows or None,
                rhs_prefetch_ready=rhs_prefetch_ready,
                allow_bf16_atomic_reduction=allow_bf16_atomic_reduction,
                **query_extra)
            if isinstance(workspace, ScratchArena):
                query = replace(query, workspace_form="provided", workspace_nbytes=None)
            self.plan = _overridden(blockscaled.plan, query, plan_override)

            def selected_workspace(nbytes=None):
                if nbytes is None:
                    nbytes = self.plan.memory_requirements().scratch_nbytes
                return scratch_storage(workspace, nbytes=nbytes, device=source.device)

            def candidate_workspace():
                # RecordedPreparationSession reserves the complete candidate
                # envelope before tuning; the selected view is bound afterwards.
                return workspace.tensor if isinstance(workspace, ScratchArena) else workspace

            def prepare_quantizer(state):
                return PreparedCall(run=lambda: state.run(source, encoded.values, encoded.scale_rows,
                                                          encoded.scale_mma))

            def prepare_projection(state):
                storage = candidate_workspace()
                return PreparedCall(run=lambda: state.run(*raw_source, *raw_weight, None,
                    raw_output, storage.view(torch.float32), torch.bfloat16, None),
                    owners=prime_owners(workspace, storage, encoded))

            def benchmark_projection(state):
                def make_inputs():
                    bases = (torch.empty(values_shape, dtype=torch.float8_e4m3fn, device=source.device),
                             torch.empty(row_shape, dtype=torch.uint8, device=source.device),
                             torch.empty(mma_shape, dtype=torch.uint8, device=source.device))
                    trial = mxfp8.dense_rows_from_bases(*bases)
                    seeds = (torch.ones_like(trial.values),
                             torch.full_like(trial.scale_rows.view(torch.uint8), 127),
                             torch.full_like(trial.scale_mma.view(torch.uint8), 127))
                    return trial, torch.empty_like(output), seeds

                trial, trial_output, seeds = benchmark_resource(session, ("mxfp8_projection", name), make_inputs)
                lhs = trial.values.view(rows, columns, 1), trial.scale_mma
                out = trial_output.view(rows, weight.out_features, 1)
                storage = candidate_workspace()
                def produce():
                    trial.values.copy_(seeds[0])
                    trial.scale_rows.view(torch.uint8).copy_(seeds[1])
                    trial.scale_mma.view(torch.uint8).copy_(seeds[2])

                return PreparedCall(run=lambda: state.run(*lhs, *raw_weight, None,
                    out, storage.view(torch.float32), torch.bfloat16, None),
                    produce=produce, output=trial_output,
                    owners=(trial, trial_output, seeds, *prime_owners(workspace, storage)))

            requests = []
            if self.quantizer_plan is not None:
                requests.append(self.quantizer_plan.request(name=name + ".activation",
                    prepare_call=prepare_quantizer))
            requests.append(self.plan.request(name=name,
                prepare_call=prepare_projection, benchmark_call=benchmark_projection))
            declare(session, tuple(requests))
            register_finalizer(session, lambda: setattr(self, "workspace", selected_workspace()), workspace=workspace)
            return
        if self.sm103:
            # b12x targets SM120/SM121; SM103 runs FlashInfer's native GEMMs under the same preparation.
            from b12x.gemm.blockscaled import weight_parts as parts

            query = sm103_projection.query_for(
                source, weight, output, workspace_form="provided",
                source_activation=source_activation, compute_sms=compute_sms)
            if native and query.mode != "quantized":
                raise ValueError(f"{name}: native dense activations are unsupported for this SM103 projection")
            self.plan = sm103_projection.plan(query,
                weight=parts(weight)[:2])
        else:
            expected_rows = math.prod(source.shape[:-1]) if source.ndim >= 2 else 0
            query = blockscaled.query_from_call(source, weight, out=output, activation_mode=activation_mode,
                                               source_activation=source_activation,
                                               expected_m=expected_rows or None,
                                               allow_bf16_atomic_reduction=allow_bf16_atomic_reduction,
                                               workspace=None if isinstance(workspace, ScratchArena) else workspace,
                                               **({} if self.activation_scale is None else {"activation_global_scale": self.activation_scale}))
            if workspace is None or isinstance(workspace, ScratchArena):
                query = replace(query, workspace_form="provided", workspace_nbytes=None)
            self.plan = _overridden(blockscaled.plan, query, plan_override)
        values, scales, gain, _ = _weight_parts(weight)
        if self.sm103 and scales.dtype == torch.float8_e8m0fnu:
            # Operators receive UE8M0 scales as bytes, as b12x's own packed operators do.
            scales = scales.view(torch.uint8)
        self.parts = values, scales, gain
        # Packing can replace the checkpoint storage, including integer payloads
        # and byte-encoded scales. Their bits must not become export dependencies.
        planes = (*self.parts, self.activation_scale, self.bias)
        if isinstance(weight, MXFP8LinearWeight):
            planes += (weight.weight.scale_rows, weight.weight.values_tiled)
        for tensor in planes:
            if tensor is not None:
                record_numeric_tensor(tensor)

        def selected_workspace(nbytes=None):
            if nbytes is None:
                nbytes = self.plan.memory_requirements().scratch_nbytes
            return scratch_storage(workspace, nbytes=nbytes, device=source.device)

        def prepare(state):
            storage = selected_workspace(state.required_workspace)
            owners = prime_owners(workspace, storage) if storage is not None else ()

            def _run():
                call_extra = {}
                flags = gemm_fixtures.candidate_flags(state, source.device)
                if flags is not None:
                    call_extra["flags"] = flags
                return state.run(
                    source, values, scales, gain,
                    out=output, workspace=storage,
                    activation_scale=self.activation_scale, **call_extra,
                )

            return PreparedCall(run=_run, owners=owners)

        declare(session, (self.plan.request(
            name=name,
            prepare_call=prepare,
            benchmark_call=partial(gemm_fixtures.benchmark_call,
                inputs=input_factory(source, output, storage=getattr(session, "benchmark_storage", None), session=session),
                values=values, scales=scales, gain=gain, bias=bias, weight=weight,
                activation_scale=self.activation_scale,
                selected_workspace=selected_workspace),
        ),))
        register_finalizer(session, lambda: setattr(self, "workspace", selected_workspace()), workspace=workspace)
        if not self.sm103:
            register_finalizer(session, self._finalize_persistent_flags)

    def _finalize_persistent_flags(self) -> None:
        """Allocate a dedicated per-instance pre-zeroed persistent flags buffer for split-K TC-GEMV."""
        if (
            getattr(self, "_persistent_flags_finalized", False)
            or getattr(self, "sm103", False)
            or getattr(self, "encoded", None) is not None
            or getattr(self, "encoded_layout", None) is not None
            or getattr(self, "persistent_flags", None) is not None
        ):
            return
        device = getattr(self, "_device", None)
        if device is None or device.type != "cuda":
            return
        if not hasattr(blockscaled, "allocate_persistent_flags"):
            self._persistent_flags_finalized = True
            return
        from b12x.preparation.types import require_prepared
        from ignition.preparation.persistent import persistent_zeros

        state = require_prepared(self.plan, "gemm.blockscaled_precision", device)
        nbytes = int(getattr(state, "persistent_flags_bytes", 0) or 0)
        if nbytes <= 0:
            self._persistent_flags_finalized = True
            return
        if nbytes % 4 != 0:
            raise ValueError(f"persistent_flags_bytes must be a multiple of 4, got {nbytes}")
        self.persistent_flags = persistent_zeros((nbytes // 4,), torch.uint32, device)
        self._persistent_flags_finalized = True

    def functional(self, *, session, release_weight=False):
        """Keep selected plans while moving private storage into the forward.

        Preencoded activations must be supplied through ``encoded_bases`` on each
        call. Projection-owned quantization allocates and fills its own bases.
        """
        self._release_weight = bool(release_weight)
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
            self.workspace = None
            self.workspace_nbytes = None
            if self.encoded is not None:
                self.encoded_layout = tuple((tuple(base.shape), base.dtype) for base in self.encoded_bases)
                self.encoded = self.encoded_bases = None
            register_finalizer(session, self._finalize_functional, workspace=self.preparation_arena)
        return self

    def _finalize_functional(self):
        self.workspace_nbytes = self.plan.memory_requirements().scratch_nbytes
        self.workspace = None
        self.preparation_arena = None
        if getattr(self, "_release_weight", False):
            self.weight = None
            self.parts = None

    def __call__(self, source: torch.Tensor, output: torch.Tensor | None = None,
                 *, encoded_bases=None, prequantized: bool = False, weight=None) -> torch.Tensor:
        if self.output is None:
            if self.workspace_nbytes is None:
                raise RuntimeError("functional projection requires preparation before execution")
            workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=source.device)
        else:
            workspace = self.workspace
        caller_output = output is not None
        output = _resolve_projection_output(
            self.output, getattr(self, "output_layout", None), output, source.device
        )
        if (caller_output and self.bias is not None
                and type(output) in (torch.Tensor, torch.nn.Parameter)
                and type(self.bias) in (torch.Tensor, torch.nn.Parameter)
                and output.device.type != "meta" and self.bias.device.type != "meta"
                and blockscaled.overlap(output, self.bias)):
            raise ValueError("projection output must not overlap bias")
        return self.run_into(
            source, output, workspace, encoded_bases=encoded_bases,
            prequantized=prequantized, weight=weight,
        )

    def allocate(self, device):
        """Return a functional call's invocation-local buffers: ``(output, workspace, bases)``."""
        if self.workspace_nbytes is None:
            raise RuntimeError("functional projection requires preparation before execution")
        shape, stride, dtype = self.output_layout
        output = torch.empty_strided(shape, stride, dtype=dtype, device=device)
        workspace = torch.empty(self.workspace_nbytes, dtype=torch.uint8, device=device)
        bases = mxfp8_dense_bases(self.encoded_layout, device) if self.allocates_bases else None
        return output, workspace, bases

    @property
    def allocates_bases(self):
        return self.encoded is None and self.encoded_layout is not None and self.quantizer_plan is not None

    def run_into(self, source: torch.Tensor, output: torch.Tensor, workspace: torch.Tensor,
                 *, encoded_bases=None, prequantized: bool = False, weight=None) -> torch.Tensor:
        if self.encoded is not None or self.encoded_layout is not None:
            from b12x import gemm
            from b12x.quantization import mxfp8

            if encoded_bases is None:
                if prequantized:
                    raise ValueError("prequantized=True requires caller-supplied encoded_bases")
                if self.encoded is not None:
                    encoded_bases = self.encoded_bases
                elif self.quantizer_plan is not None:
                    encoded_bases = mxfp8_dense_bases(self.encoded_layout, source.device)
                else:
                    raise ValueError("functional preencoded projection requires encoded_bases")
            if self.quantizer_plan is not None and not prequantized:
                mxfp8.quantize_dense_rows(source, *encoded_bases, plan=self.quantizer_plan)
            if weight is None:
                w_values, w_scales = self.parts[0], self.parts[1]
            else:
                packed = weight.weight
                w_values = packed.values
                w_scales = mxfp8_scale_mma_storage(packed.scale_mma)
                if not w_scales.is_contiguous():
                    raise ValueError("dense MXFP8 MMA scales must be contiguous in F8_128x4 layout")
            gemm.mxfp8_mm_bases(encoded_bases[0], encoded_bases[2],
                w_values, w_scales, output, workspace, plan=self.plan)
            return output
        if encoded_bases is not None:
            raise ValueError("encoded_bases requires a prepared MXFP8 activation projection")
        if prequantized:
            raise ValueError("prequantized=True requires a prepared MXFP8 activation projection")
        if self.sm103:
            if weight is None:
                values, scales, gain = self.parts
            else:
                from b12x.gemm.blockscaled import weight_parts as _weight_parts

                values, scales, gain, _ = _weight_parts(weight)
                if scales.dtype == torch.float8_e8m0fnu:
                    scales = scales.view(torch.uint8)
            torch.ops.flare.sm103_packed_out(source, values, scales, gain, output, workspace,
                                             self.plan.handle)
        else:
            extra = {}
            activation_scale = getattr(self, "activation_scale", None)
            if activation_scale is not None:
                extra["activation_global_scale"] = activation_scale
            persistent_flags = getattr(self, "persistent_flags", None)
            if persistent_flags is not None:
                extra["flags"] = persistent_flags
            blockscaled.mm(source, self.weight if weight is None else weight,
                           out=output, plan=self.plan, workspace=workspace, **extra)
        if self.bias is not None:
            output.add_(self.bias)
        return output


_EXPANDED_BMM_WEIGHTS = {}


def _expanded_bmm_weight(weight):
    """BF16 copy of one packed E4M3 matrix stack with per-32 E8M0 scales along its last axis.

    E4M3 values times power-of-two scales are exact in BF16. Layers that slice the
    same weights share one copy.
    """
    values, scales = weight
    key = (values.data_ptr(), tuple(values.shape), tuple(values.stride()))
    expanded = _EXPANDED_BMM_WEIGHTS.get(key)
    if expanded is None:
        exponents = scales.view(torch.uint8).to(torch.float32) - 127
        factors = torch.exp2(exponents).repeat_interleave(32, dim=-1)[..., :values.shape[-1]]
        expanded = (values.to(torch.float32) * factors).to(torch.bfloat16)
        _EXPANDED_BMM_WEIGHTS[key] = expanded
    return expanded


# Rows b12x's BF16-by-MXFP8 BMM covers in one launch.
_BMM_ROWS = 4096


class BatchedQuantizedProjection:
    """Prepared BF16-by-rowwise-MXFP8 BMM over caller-owned strided tensors.

    The RHS remains packed E4M3 values and per-32 E8M0 scales. The native b12x
    kernel has a fixed configuration and requires no scratch. The major axis
    describes the RHS layout and the axis compressed by its scales. On SM103,
    where b12x's kernel does not run, the RHS expands once to BF16 and cuBLAS
    multiplies it.
    """

    def __init__(self, source, weight, output, *, major, session, name):
        from b12x import gemm
        from b12x.gemm import BmmQuery

        if source.ndim != 3 or output.ndim != 3 or source.shape[:2] != output.shape[:2]:
            raise ValueError("batched projections require matching batch and row dimensions")
        self.weight, self.output, self.major = weight, output, major
        for tensor in weight:
            record_numeric_tensor(tensor)
        self.expanded = None
        if sm103_projection.is_sm103(source.device):
            if major not in ("n", "k"):
                raise ValueError("batched projections take an n-major or k-major RHS")
            expanded = _expanded_bmm_weight(weight)
            # n-major stacks are [in, out]; k-major stacks are [out, in].
            self.expanded = expanded if major == "n" else expanded.transpose(1, 2)
            if self.expanded.shape != (source.shape[0], source.shape[2], output.shape[2]):
                raise ValueError("batched projection weights must match the source and output widths")
            return
        # b12x's kernel covers at most _BMM_ROWS rows; longer prefill chunks run in row slices.
        rows = source.shape[1]
        self.slices = tuple((start, min(rows, start + _BMM_ROWS)) for start in range(0, rows, _BMM_ROWS))
        self.plans = []
        for start, end in self.slices:
            plan = gemm.plan_bmm(BmmQuery(batch=source.shape[0], max_rows=end - start,
                in_features=source.shape[2], out_features=output.shape[2], b_major=major, sf_axis=major))
            rows_in, rows_out = source[:, start:end], output[:, start:end]
            declare(session, (plan.request(name=name if len(self.slices) == 1 else f"{name}.rows{start}",
                prepare_call=lambda state, rows_in=rows_in, rows_out=rows_out: PreparedCall(
                    run=lambda: state.run(rows_in, weight, rows_out, b_major=major, sf_axis=major))),))
            self.plans.append(plan)

    def functional(self, *, session, release_weight=False):
        """Allocate each batched result with the prepared output layout."""
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        if release_weight:
            register_finalizer(session, self._release_weight)
        return self

    def _release_weight(self):
        self.weight = self.expanded = None

    def __call__(self, source, output=None, *, weight=None):
        from b12x import gemm

        if output is not None:
            template = self.output
            shape, stride, dtype = (self.output_layout if template is None else
                (tuple(template.shape), template.stride(), template.dtype))
            if (tuple(output.shape) != shape or output.stride() != stride
                    or output.dtype != dtype or output.device != source.device):
                raise ValueError("batched output must preserve the prepared shape, strides, dtype, and device")
        else:
            output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        if self.expanded is not None:
            rhs = self.expanded if weight is None else _expanded_bmm_weight(weight)
            if weight is not None and self.major != "n":
                rhs = rhs.transpose(1, 2)
            torch.ops.flare.sm103_bmm_out(source, rhs, output)
            return output
        rhs = self.weight if weight is None else weight
        for (start, end), plan in zip(self.slices, self.plans, strict=True):
            gemm.bmm(source[:, start:end], rhs, output[:, start:end], plan=plan,
                a_dtype="bfloat16", b_dtype="float8_e4m3fn", sf_dtype="float8_e8m0fnu",
                c_dtype="bfloat16", sf_vec_size=32, b_major=self.major, sf_axis=self.major)
        return output


# cuBLAS writes strided-batched results straight into the caller's per-head views; traced copies would
# instead stage a contiguous result (300 us per 4096-row GLM absorption on GB300).
@torch.library.custom_op("flare::sm103_bmm_out", mutates_args=("out",))
def _sm103_bmm_out(source: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    torch.bmm(source, weight, out=out)


@_sm103_bmm_out.register_fake
def _fake_sm103_bmm_out(source, weight, out):
    pass


def _run_parallel_mx_projections(
    source, values, scales, outputs, workspaces, plans, auxiliary_stream, join=True,
    flags=(), flag_indices=None,
) -> None:
    main = torch.cuda.current_stream(source.device)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    auxiliary.wait_stream(main)

    def project(index):
        step_flags = None if not flag_indices or flag_indices[index] < 0 else flags[flag_indices[index]]
        packed_extra = {} if step_flags is None else {"flags": step_flags}
        sm103_projection.packed_out_workspace(
            source, values[index], scales[index], None, None, outputs[index],
            workspaces[index], "none", None, plans[index], "any", **packed_extra)

    with torch.cuda.stream(auxiliary):
        project(1)
    project(0)
    if join:
        main.wait_stream(auxiliary)


@torch.library.custom_op("flare::parallel_mx_projections", mutates_args=("outputs", "workspaces"))
def _parallel_mx_projections(
    source: torch.Tensor, values: list[torch.Tensor], scales: list[torch.Tensor],
    outputs: list[torch.Tensor], workspaces: list[torch.Tensor],
    plans: list[int], auxiliary_stream: int, join: bool = True,
) -> None:
    _run_parallel_mx_projections(
        source, values, scales, outputs, workspaces, plans, auxiliary_stream, join=join,
    )


@_parallel_mx_projections.register_fake
def _fake_parallel_mx_projections(source, values, scales, outputs, workspaces, plans, auxiliary_stream, join=True):
    pass


@torch.library.custom_op("flare::parallel_mx_projections_flags", mutates_args=("outputs", "workspaces", "flags"))
def _parallel_mx_projections_flags(
    source: torch.Tensor, values: list[torch.Tensor], scales: list[torch.Tensor],
    outputs: list[torch.Tensor], workspaces: list[torch.Tensor], flags: list[torch.Tensor],
    flag_indices: list[int], plans: list[int], auxiliary_stream: int, join: bool = True,
) -> None:
    _run_parallel_mx_projections(
        source, values, scales, outputs, workspaces, plans, auxiliary_stream, join=join,
        flags=flags, flag_indices=flag_indices,
    )


@_parallel_mx_projections_flags.register_fake
def _fake_parallel_mx_projections_flags(
    source, values, scales, outputs, workspaces, flags, flag_indices, plans, auxiliary_stream, join=True
):
    pass


class ParallelProjections:
    """Two prepared MX projections with explicit storage and a captured join."""

    @staticmethod
    def supports(*projections) -> bool:
        from b12x.gemm.blockscaled import weight_parts as _weight_parts

        for projection in projections:
            if not isinstance(projection, QuantizedProjection) or projection.bias is not None:
                return False
            values, _, gain, fp4 = _weight_parts(projection.weight)
            if values.dtype not in (torch.float8_e4m3fn, torch.uint8) or gain is not None or fp4:
                return False
        return bool(projections)

    def __init__(self, main: QuantizedProjection, auxiliary: QuantizedProjection, *, session,
                 workspace: ScratchArena):
        from b12x.gemm.blockscaled import weight_parts as _weight_parts

        self.projections = (main, auxiliary)
        self.arena = workspace
        self.values, self.scales, self.outputs, self.plans = [], [], [], []
        for projection in self.projections:
            values, scales, gain, fp4 = _weight_parts(projection.weight)
            if (values.dtype not in (torch.float8_e4m3fn, torch.uint8) or gain is not None or fp4
                    or projection.bias is not None):
                raise ValueError("parallel projections require unbiased MXFP8 or MXFP4 weights")
            self.values.append(values)
            self.scales.append(scales.view(torch.uint8))
            self.outputs.append(projection.output)
            self.plans.append(projection.plan.handle)
        workspace.register_parallel(*(projection.plan for projection in self.projections))
        self.stream = workspace.auxiliary_stream
        self.stream_handle = self.stream.cuda_stream
        self.flag_tensors: list[torch.Tensor] = []
        self.flag_indices: list[int] = []
        register_finalizer(session, self.refresh, workspace=workspace)

    def refresh(self):
        if self.outputs is None:
            self._finalize_functional()
            return
        self.workspaces = list(self.arena.views(*(
            ((projection.plan.memory_requirements().scratch_nbytes,), torch.uint8)
            for projection in self.projections)))
        self.flag_tensors, self.flag_indices = pack_persistent_flags(
            [ensure_persistent_flags(projection) for projection in self.projections]
        )

    def __call__(self, source):
        outputs, workspaces = self.outputs, self.workspaces
        if outputs is None:
            outputs = [torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
                       for shape, stride, dtype in self.output_layouts]
            workspaces = [torch.empty(size, dtype=torch.uint8, device=source.device)
                          for size in self.workspace_sizes]
        flag_tensors = getattr(self, "flag_tensors", None)
        if flag_tensors:
            _parallel_mx_projections_flags(
                source, self.values, self.scales, outputs, workspaces,
                flag_tensors, self.flag_indices, self.plans, self.stream_handle,
            )
        else:
            _parallel_mx_projections(source, self.values, self.scales, outputs,
                                    workspaces, self.plans, self.stream_handle)
        if self.outputs is None:
            return tuple(outputs)

    def allocate_runtime(self, source):
        """Allocate disjoint output and workspace tensors for fused projection overlap."""
        outputs, workspaces = self.outputs, self.workspaces
        if outputs is None:
            outputs = [torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
                       for shape, stride, dtype in self.output_layouts]
            workspaces = [torch.empty(size, dtype=torch.uint8, device=source.device)
                          for size in self.workspace_sizes]
        return list(outputs), list(workspaces)

    def functional(self, *, session):
        """Allocate disjoint branch buffers while preserving the prepared fork and join."""
        if self.outputs is not None:
            self.output_layouts = tuple((tuple(output.shape), output.stride(), output.dtype)
                                        for output in self.outputs)
            self.outputs = self.workspaces = None
            for projection in self.projections:
                projection.functional(session=session)
            register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.workspace_sizes = tuple(projection.plan.memory_requirements().scratch_nbytes
                                     for projection in self.projections)
        self.plans = [projection.plan.handle for projection in self.projections]
        self.flag_tensors, self.flag_indices = pack_persistent_flags(
            [ensure_persistent_flags(projection) for projection in self.projections]
        )
        self.workspaces = None
        self.arena = None


@torch.library.custom_op(
    "flare::trellis_linear_out",
    mutates_args=("barrier_ws", "output", "gemm_output", "rotated_f16", "c_tmp"),
)
def _trellis_linear_out(
    source: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor,
    barrier_ws: torch.Tensor,
    output: torch.Tensor,
    gemm_output: torch.Tensor,
    rotated_f16: torch.Tensor,
    c_tmp: torch.Tensor,
    handle: int,
) -> None:
    from b12x.moe._shared.kernels.w4a16.kernel.execution import run_trellis256_dense
    from b12x.moe._shared.kernels.w4a16.kernel.types import _W4A16GemmLaunch
    from b12x.preparation.types import plan_from_handle, require_prepared

    state = require_prepared(plan_from_handle(handle), "gemm.trellis_linear", source.device)
    launch = _W4A16GemmLaunch(kernel=state.launch.kernel, c_tmp=c_tmp)
    weight = replace(
        state.weight,
        trellis=trellis,
        suh=suh,
        svh=svh,
        scale=scale,
        global_scale=global_scale,
        workspace=barrier_ws,
    )
    run_trellis256_dense(
        source,
        weight,
        launch=launch,
        execution_lut=state.execution_lut,
        grid_cap=state.grid_cap,
        output=output,
        gemm_output=gemm_output,
        rotated_f16=rotated_f16,
        hadamard_128=state.hadamard_128,
    )


@_trellis_linear_out.register_fake
def _fake_trellis_linear_out(
    source,
    trellis,
    suh,
    svh,
    scale,
    global_scale,
    barrier_ws,
    output,
    gemm_output,
    rotated_f16,
    c_tmp,
    handle,
):
    pass


_TRELLIS_SESSION_C_TMPS: dict[tuple[int, int], list[torch.Tensor]] = {}


def _trellis_device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _acquire_trellis_c_tmp(session, device: torch.device, need_elements: int) -> torch.Tensor:
    key = (id(session), _trellis_device_index(device))
    pool = _TRELLIS_SESSION_C_TMPS.setdefault(key, [])
    for existing in pool:
        if existing.numel() >= need_elements:
            return existing
    allocated = torch.empty((need_elements,), dtype=torch.float32, device=device)
    pool.append(allocated)
    return allocated


class TrellisLinearProjection:
    """Prepared native EXL3 dense linear projection using in-tree Hadamard-128 transforms."""

    def __init__(self, source, weight, output, *, session, name, workspace=None):
        from b12x.gemm import trellis_linear
        from b12x.moe._shared.kernels.w4a16.host import packed_gemm_scratch_elements
        from b12x.preparation.types import require_prepared

        packed = weight.packed
        if (
            source.ndim != 2
            or source.dtype != torch.bfloat16
            or not source.is_contiguous()
            or source.shape[1] != packed.in_features
            or output.shape != (source.shape[0], packed.out_features)
            or output.dtype != torch.bfloat16
            or not output.is_contiguous()
            or output.device != source.device
            or packed.params_dtype != torch.float16
        ):
            raise ValueError(
                f"{name}: trellis linear projection requires contiguous BF16 [M, K] -> [M, N] "
                "and FP16-compute prepared EXL3 weights"
            )
        for tensor in (packed.suh, packed.svh, packed.scale, packed.global_scale):
            record_numeric_tensor(tensor)

        self.weight = weight
        self.output = output
        self.bias = None
        self.output_layout = None
        self.rows = int(source.shape[0])
        self.in_features = int(packed.in_features)
        self.out_features = int(packed.out_features)
        self.device = source.device
        self.c_tmp_elements = 0
        self._bound_scratch: tuple[torch.Tensor, ...] | None = None
        self._arena = workspace if isinstance(workspace, ScratchArena) else None

        sm_count = torch.cuda.get_device_properties(self.device).multi_processor_count
        need_c_tmp = max(
            packed_gemm_scratch_elements(
                size_n=self.out_features,
                route_slots=((self.rows + br - 1) // br) * br,
                moe_block_size=br,
                sms=sm_count,
            )
            for br in (8, 16, 32, 64)
        )
        shared_c_tmp = _acquire_trellis_c_tmp(session, self.device, need_c_tmp)

        query = trellis_linear.query_from_weight(
            packed,
            max_rows=self.rows,
            input_dtype=torch.bfloat16,
            output_mode="provided",
            c_tmp_mode="provided",
            hadamard_128=None,
            gemm_output_provided=True,
            input_f16_provided=False,
            rotated_f16_provided=True,
            output_f16_provided=False,
        )
        self.plan = trellis_linear.plan(query, weight=packed, c_tmp=shared_c_tmp, hadamard_128=None)

        rows, k, n, device = self.rows, self.in_features, self.out_features, self.device
        dev_idx = _trellis_device_index(device)

        def _make_call(state, *, random_inputs: bool):
            def _make_inputs():
                if random_inputs:
                    return benchmark_resource(
                        session,
                        ("trellis_linear.x", rows, k, dev_idx),
                        lambda: torch.randn((rows, k), dtype=torch.bfloat16, device=device).mul_(0.25),
                    )
                return torch.zeros((rows, k), dtype=torch.bfloat16, device=device)

            x = _make_inputs()
            out = torch.empty((rows, n), dtype=torch.bfloat16, device=device)
            gemm_out = torch.empty((rows, n), dtype=torch.bfloat16, device=device)
            rot_f16 = torch.empty((rows, k), dtype=torch.float16, device=device)
            return PreparedCall(
                run=lambda: state.run(
                    x,
                    output=out,
                    gemm_output=gemm_out,
                    rotated_f16=rot_f16,
                ),
                produce=lambda: None,
                owners=(weight,),
            )

        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda state: _make_call(state, random_inputs=False),
                    benchmark_call=lambda state: _make_call(state, random_inputs=True),
                ),
            ),
        )

        def _finalize():
            from b12x.gemm.trellis_linear import _preparation as trellis_prep
            from b12x.moe._shared.kernels.w4a16.kernel.types import _W4A16GemmLaunch

            state = require_prepared(self.plan, "gemm.trellis_linear", device)
            self.c_tmp_elements = int(
                getattr(state, "c_tmp_elements", 0)
                or (state.launch.c_tmp.numel() if state.launch.c_tmp is not None else 0)
            )
            if state.launch.c_tmp is not None:
                object.__setattr__(state, "c_tmp_elements", self.c_tmp_elements)
                object.__setattr__(
                    state,
                    "launch",
                    _W4A16GemmLaunch(kernel=state.launch.kernel, c_tmp=None),
                )
            _TRELLIS_SESSION_C_TMPS.pop((id(session), dev_idx), None)
            owner = getattr(state, "c_tmp_owner", None)
            if owner is not None:
                trellis_prep._INTERNAL_C_TMPS.pop(owner, None)
            if self.output is not None:
                if self._arena is not None:
                    self._bound_scratch = self._arena.views(
                        ((rows, n), torch.bfloat16),
                        ((rows, k), torch.float16),
                        ((self.c_tmp_elements,), torch.float32),
                    )
                else:
                    self._bound_scratch = (
                        torch.empty((rows, n), dtype=torch.bfloat16, device=device),
                        torch.empty((rows, k), dtype=torch.float16, device=device),
                        torch.empty((self.c_tmp_elements,), dtype=torch.float32, device=device),
                    )
            self._arena = None

        register_finalizer(session, _finalize, workspace=self._arena)

    def functional(self, *, session, release_weight=False):
        """Expose projection outputs and scratch allocations to forward compilation."""
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
            self._bound_scratch = None
        if release_weight:
            register_finalizer(session, lambda: setattr(self, "weight", None))
        return self

    def __call__(self, source, output=None, *, weight=None):
        rhs = (self.weight if weight is None else weight).packed
        out = _resolve_projection_output(self.output, self.output_layout, output, source.device)
        if self.output is None:
            gemm_out = torch.empty((self.rows, self.out_features), dtype=torch.bfloat16, device=source.device)
            rot_f16 = torch.empty((self.rows, self.in_features), dtype=torch.float16, device=source.device)
            c_tmp = torch.empty((self.c_tmp_elements,), dtype=torch.float32, device=source.device)
        else:
            gemm_out, rot_f16, c_tmp = self._bound_scratch
        _trellis_linear_out(
            source,
            rhs.trellis,
            rhs.suh,
            rhs.svh,
            rhs.scale,
            rhs.global_scale,
            rhs.workspace,
            out,
            gemm_out,
            rot_f16,
            c_tmp,
            self.plan.handle,
        )
        return out
