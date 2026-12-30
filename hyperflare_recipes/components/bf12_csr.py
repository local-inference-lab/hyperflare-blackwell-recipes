# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared bit-exact lossless BF12 + CSR Tensor-Core linear projections."""

from __future__ import annotations

from dataclasses import dataclass
import sys
from typing import TYPE_CHECKING

import torch

from hyperflare_recipes.fixtures.projection import input_factory
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer

from .linear import _overridden, _resolve_projection_output

if TYPE_CHECKING:
    from b12x.gemm.bf12_csr_gemv import BF12CSRWeight
    from b12x.preparation import PreparationSession


@weight_container(("packed_dense", "csr_row_ptr", "csr_col_val"))
@dataclass(frozen=True)
class BF12CSRLinearWeight:
    """CoreStorage-compatible container for a lossless BF12 + CSR weight matrix."""

    packed_dense: torch.Tensor
    csr_row_ptr: torch.Tensor
    csr_col_val: torch.Tensor
    exp_lut: tuple[int, ...]
    out_features: int
    in_features: int

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def device(self) -> torch.device:
        return self.packed_dense.device

    @property
    def nnz(self) -> int:
        return int(self.csr_row_ptr[-1].item()) if self.csr_row_ptr.numel() > 0 else 0

    @property
    def total_bytes(self) -> int:
        return (
            int(self.packed_dense.nbytes)
            + int(self.csr_row_ptr.nbytes)
            + int(self.csr_col_val.nbytes)
        )

    def as_b12x_weight(self) -> BF12CSRWeight:
        """Return a zero-copy ``b12x.gemm.bf12_csr_gemv.BF12CSRWeight`` view."""
        from b12x.gemm.bf12_csr_gemv import BF12CSRWeight

        return BF12CSRWeight(
            packed_dense=self.packed_dense,
            csr_row_ptr=self.csr_row_ptr,
            csr_col_val=self.csr_col_val,
            exp_lut=self.exp_lut,
            out_features=self.out_features,
            in_features=self.in_features,
        )


def _loaded_b12x_bf12_weight_type() -> type | None:
    """Return ``BF12CSRWeight`` if already imported, without triggering ``b12x`` imports."""
    for mod_name in (
        "b12x.gemm.bf12_csr_gemv._weight",
        "flashinfer.experimental.b12x.gemm.bf12_csr_gemv._weight",
        "b12x.gemm.bf12_csr_gemv",
        "flashinfer.experimental.b12x.gemm.bf12_csr_gemv",
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            cls = mod.__dict__.get("BF12CSRWeight")
            if isinstance(cls, type):
                return cls
    return None


def is_bf12_csr_weight(weight: object) -> bool:
    """Return True when ``weight`` is a BF12 + CSR packed weight container."""
    if isinstance(weight, BF12CSRLinearWeight):
        return True
    weight_cls = _loaded_b12x_bf12_weight_type()
    return weight_cls is not None and isinstance(weight, weight_cls)


def bf12_csr_compilation_variant(target: object) -> str | None:
    """Return a deterministic compilation-variant tag for a BF12 + CSR weight or projection.

    ``b12x.gemm.bf12_csr_gemv`` specializes traced forwards on the 16-byte ``exp_lut``
    table of each packed weight. Across tensor-parallel ranks, shard-local packing can
    select distinct tables; including the table bytes in ``compilation_variant`` gives
    differing ranks distinct AOT artifacts while still sharing one artifact whenever
    ranks select the same table and leaving non-BF12 targets unchanged.
    """
    proj: BF12CSRProjection | None = None
    if isinstance(target, BF12CSRProjection):
        proj = target
    else:
        inner = getattr(target, "projection", None)
        if isinstance(inner, BF12CSRProjection):
            proj = inner
    if proj is not None:
        cached = getattr(proj, "_compilation_variant", None)
        if cached is not None:
            return cached
        weight: object = proj._b12x_weight if proj._b12x_weight is not None else proj.weight
    else:
        weight = target
    if not is_bf12_csr_weight(weight):
        return None
    return f"bf12.{bytes(weight.exp_lut).hex()}"


def with_bf12_csr_compilation_variant(base: str, *targets: object) -> str:
    """Append any BF12 + CSR exponent-table tags from ``targets`` to ``base``.

    Returns ``base`` unchanged when none of ``targets`` carry a BF12 + CSR weight or
    projection.
    """
    tags = [
        tag
        for target in targets
        if (tag := bf12_csr_compilation_variant(target)) is not None
    ]
    if not tags:
        return base
    return ".".join((base, *tags))


def _as_b12x_weight(weight: BF12CSRLinearWeight | BF12CSRWeight) -> BF12CSRWeight:
    if isinstance(weight, BF12CSRLinearWeight):
        return weight.as_b12x_weight()
    from b12x.gemm.bf12_csr_gemv import BF12CSRWeight

    if isinstance(weight, BF12CSRWeight):
        return weight
    raise TypeError(
        f"expected BF12CSRLinearWeight or BF12CSRWeight, got {type(weight).__name__}"
    )


def _require_cuda_support(device: torch.device, context: str) -> None:
    if device.type != "cuda":
        raise ValueError(
            f"{context} requires SM120/SM121 CUDA with CuTe-DSL support, unsupported on {device}"
        )
    from b12x.gemm import bf12_csr_gemv

    if not bf12_csr_gemv.is_supported(device):
        raise ValueError(
            f"{context} requires SM120/SM121 CUDA with CuTe-DSL support, unsupported on {device}"
        )


@torch.no_grad()
def pack_bf12_csr_head(
    weight: torch.Tensor,
    *,
    group: torch.distributed.ProcessGroup | None = None,
) -> BF12CSRLinearWeight:
    """Losslessly pack a contiguous BF16 ``[N, K]`` weight into persistent BF12 + CSR storage.

    Allocates persistent ``CoreStorage``-backed tensors and records numeric
    metadata on every persistent tensor. When an explicit tensor-parallel
    ``group`` with ``world_size > 1`` is supplied, ``csr_col_val`` is
    zero-padded to the cross-rank maximum ``nnz`` so all ranks present
    identical tensor shapes to AOT Inductor forward guards without changing any
    row range in ``csr_row_ptr``.
    """
    _require_cuda_support(weight.device, "BF12 + CSR lm_head packing")
    from b12x.gemm.bf12_csr_gemv import pack_bf12_csr_weight

    packed = pack_bf12_csr_weight(weight)
    raw_col_val = packed.csr_col_val
    if (
        group is not None
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size(group) > 1
    ):
        max_nnz_t = torch.tensor(
            [raw_col_val.numel()], dtype=torch.int64, device=raw_col_val.device
        )
        torch.distributed.all_reduce(
            max_nnz_t, op=torch.distributed.ReduceOp.MAX, group=group
        )
        max_nnz = int(max_nnz_t.item())
        # NCCL records its internal stream on max_nnz_t; release the tensor, synchronize
        # the device, and flush pending-free caching-allocator events so an enclosing
        # CoreStorage.transient() exits with zero active_pending_free allocations.
        del max_nnz_t
        torch.cuda.synchronize(raw_col_val.device)
        torch.cuda.empty_cache()
        if max_nnz > raw_col_val.numel():
            padded = torch.zeros(
                (max_nnz,), dtype=raw_col_val.dtype, device=raw_col_val.device
            )
            if raw_col_val.numel() > 0:
                padded[: raw_col_val.numel()].copy_(raw_col_val)
            raw_col_val = padded
    packed_dense = persistent_copy(packed.packed_dense)
    csr_row_ptr = persistent_copy(packed.csr_row_ptr)
    csr_col_val = persistent_copy(raw_col_val)
    for tensor in (packed_dense, csr_row_ptr, csr_col_val):
        record_numeric_tensor(tensor)
    return BF12CSRLinearWeight(
        packed_dense=packed_dense,
        csr_row_ptr=csr_row_ptr,
        csr_col_val=csr_col_val,
        exp_lut=packed.exp_lut,
        out_features=packed.out_features,
        in_features=packed.in_features,
    )


class BF12CSRProjection:
    """Prepared b12x BF12 + CSR projection producing BF16 or FP32 outputs."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: BF12CSRLinearWeight | BF12CSRWeight,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        plan_override=None,
    ) -> None:
        b12x_weight = _as_b12x_weight(weight)
        _require_cuda_support(source.device, "BF12 + CSR projection")
        from b12x.gemm import bf12_csr_gemv
        from b12x.preparation import PreparedCall

        if (
            source.ndim != 2
            or source.dtype != torch.bfloat16
            or not source.is_contiguous()
            or source.shape[1] != b12x_weight.in_features
            or output.shape != (source.shape[0], b12x_weight.out_features)
            or output.dtype not in (torch.bfloat16, torch.float32)
            or not output.is_contiguous()
            or output.device != source.device
        ):
            raise ValueError(
                "BF12 + CSR projection requires contiguous BF16 [M, K] input and matching "
                "contiguous BF16/FP32 [M, N] output"
            )
        for tensor in (
            b12x_weight.packed_dense,
            b12x_weight.csr_row_ptr,
            b12x_weight.csr_col_val,
        ):
            record_numeric_tensor(tensor)
        self.weight = weight
        self._b12x_weight = b12x_weight
        self._compilation_variant = f"bf12.{bytes(b12x_weight.exp_lut).hex()}"
        self.output: torch.Tensor | None = output
        self.output_layout: (
            tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None
        ) = None
        query = bf12_csr_gemv.query_from_call(source, b12x_weight, out=output)
        self.plan = _overridden(bf12_csr_gemv.plan, query, plan_override)

        inputs = input_factory(
            source,
            output,
            storage=getattr(session, "benchmark_storage", None),
            session=session,
        )

        def _prepare_call(state):
            return PreparedCall(
                run=lambda: state.run(source, b12x_weight, out=output),
                owners=(weight,),
            )

        def _benchmark_call(state):
            operands = inputs()
            return PreparedCall(
                run=lambda: state.run(
                    operands.source, b12x_weight, out=operands.output
                ),
                produce=operands.produce,
                output=operands.output,
                owners=(operands, weight),
            )

        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=_prepare_call,
                    benchmark_call=_benchmark_call,
                ),
            ),
        )

    def functional(self, *, session: PreparationSession, release_weight: bool = False):
        """Allocate the projection output inside each forward instead of retaining bound storage."""
        if self.output is not None:
            self.output_layout = (
                tuple(self.output.shape),
                self.output.stride(),
                self.output.dtype,
            )
            self.output = None
        if release_weight:

            def _release() -> None:
                self.weight = None
                self._b12x_weight = None

            register_finalizer(session, _release)
        return self

    def allocate(self, device: torch.device) -> torch.Tensor:
        """Return a functional call output buffer matching the declared layout."""
        if self.output_layout is None:
            raise RuntimeError("BF12CSRProjection.allocate requires functional() preparation")
        shape, stride, dtype = self.output_layout
        return torch.empty_strided(shape, stride, dtype=dtype, device=device)

    def run_into(
        self,
        source: torch.Tensor,
        output: torch.Tensor,
        *,
        weight: BF12CSRLinearWeight | BF12CSRWeight | None = None,
    ) -> torch.Tensor:
        """Launch the prepared BF12 + CSR GEMV directly into ``output``."""
        rhs = self._b12x_weight if weight is None else _as_b12x_weight(weight)
        if rhs is None:
            raise RuntimeError("BF12CSRProjection weight was released; pass weight explicitly")
        from b12x.gemm import bf12_csr_gemv

        return bf12_csr_gemv.mm(source, rhs, plan=self.plan, out=output)

    def __call__(
        self,
        source: torch.Tensor,
        output: torch.Tensor | None = None,
        *,
        weight: BF12CSRLinearWeight | BF12CSRWeight | None = None,
    ) -> torch.Tensor:
        resolved_output = _resolve_projection_output(
            self.output, self.output_layout, output, source.device
        )
        return self.run_into(source, resolved_output, weight=weight)


__all__ = [
    "BF12CSRLinearWeight",
    "BF12CSRProjection",
    "bf12_csr_compilation_variant",
    "is_bf12_csr_weight",
    "pack_bf12_csr_head",
    "with_bf12_csr_compilation_variant",
]
