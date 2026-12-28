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


def bf12_csr_supported(
    device: torch.device | str,
    *,
    out_features: int | None = None,
    in_features: int | None = None,
) -> bool:
    """Return True when ``device`` (and optional ``[N, K]`` geometry) supports BF12 + CSR GEMV."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return False
    if out_features is not None and (out_features <= 0 or out_features % 16 != 0):
        return False
    if in_features is not None and (in_features <= 0 or in_features % 128 != 0 or in_features > 65535):
        return False
    from b12x.gemm import bf12_csr_gemv

    return bool(bf12_csr_gemv.is_supported(dev))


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


def _group_uses_cpu(group: torch.distributed.ProcessGroup) -> bool:
    try:
        return str(torch.distributed.get_backend(group)).lower() == "gloo"
    except (ValueError, RuntimeError, AttributeError):
        return False


@torch.no_grad()
def _promote_bf12_csr_to_nnz(
    weight: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    target_nnz: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Promote dense elements into CSR outliers so ``csr_row_ptr[-1] == target_nnz`` bit-exactly.

    Distributes promoted entries across the lightest rows first so every row gains at most
    ``ceil(extra / N)`` outliers, clears each promoted dense slot to ``(code=15, sm=0)``,
    and keeps ``(row, col)`` strictly sorted and unique for ``b12x`` CSR contract validation.
    """
    local_nnz = int(csr_col_val.numel())
    if target_nnz <= local_nnz:
        return packed_dense, csr_row_ptr, csr_col_val
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if target_nnz > n * k:
        raise ValueError(f"target_nnz {target_nnz} exceeds matrix size {n}x{k}")

    device = packed_dense.device
    extra = target_nnz - local_nnz
    row_counts = (csr_row_ptr[1:].to(torch.int64) - csr_row_ptr[:-1].to(torch.int64))
    existing_rows = (
        torch.repeat_interleave(torch.arange(n, device=device, dtype=torch.int64), row_counts)
        if local_nnz > 0
        else torch.empty((0,), device=device, dtype=torch.int64)
    )
    existing_cols = (csr_col_val.to(torch.int64) & 0xFFFF) if local_nnz > 0 else torch.empty((0,), device=device, dtype=torch.int64)
    existing_keys = torch.sort(existing_rows * k + existing_cols).values

    row_order = torch.argsort(row_counts, stable=True)
    chosen_rows: list[torch.Tensor] = []
    chosen_cols: list[torch.Tensor] = []
    remaining = extra
    for col_idx in range(k):
        if remaining <= 0:
            break
        cand_rows = row_order
        cand_keys = cand_rows * k + col_idx
        if existing_keys.numel() > 0:
            pos = torch.searchsorted(existing_keys, cand_keys)
            in_bounds = pos < existing_keys.numel()
            safe_pos = torch.where(in_bounds, pos, torch.zeros_like(pos))
            is_existing = in_bounds & (existing_keys[safe_pos] == cand_keys)
            valid_rows = cand_rows[~is_existing]
        else:
            valid_rows = cand_rows
        take = min(remaining, int(valid_rows.numel()))
        if take > 0:
            sel_rows = valid_rows[:take]
            chosen_rows.append(sel_rows)
            chosen_cols.append(torch.full((take,), col_idx, device=device, dtype=torch.int64))
            remaining -= take
    if remaining != 0:
        raise RuntimeError(f"failed to promote {extra} BF12+CSR entries (short by {remaining})")

    add_rows = torch.cat(chosen_rows)
    add_cols = torch.cat(chosen_cols)
    add_u16 = weight[add_rows, add_cols].view(torch.uint16).to(torch.int64)
    add_col_val = ((add_u16 << 16) | add_cols).to(torch.uint32)

    # Zero each promoted element's dense slot (sm=0, exp_code=15).
    # Even and odd lanes touch distinct nibbles so two passes avoid read-modify-write races.
    new_dense = packed_dense.clone()
    tile = add_rows // 16
    row_in_tile = add_rows % 16
    half = row_in_tile // 8
    grp = row_in_tile % 8
    chunk = add_cols // 128
    col_in_chunk = add_cols % 128
    quad = col_in_chunk // 32
    lane = col_in_chunk % 32
    sm_off = half * 1024 + grp * 128 + quad * 32 + lane
    new_dense[tile, chunk, sm_off] = 0
    exp_off = 2048 + grp * 128 + quad * 32 + half * 16 + (lane // 2)
    even = (lane & 1) == 0
    if bool(even.any().item()):
        new_dense[tile[even], chunk[even], exp_off[even]] = (
            new_dense[tile[even], chunk[even], exp_off[even]] | 0x0F
        )
    odd = ~even
    if bool(odd.any().item()):
        new_dense[tile[odd], chunk[odd], exp_off[odd]] = (
            new_dense[tile[odd], chunk[odd], exp_off[odd]] | 0xF0
        )

    all_rows = torch.cat((existing_rows, add_rows)) if local_nnz > 0 else add_rows
    all_cols = torch.cat((existing_cols, add_cols)) if local_nnz > 0 else add_cols
    all_col_val = torch.cat((csr_col_val, add_col_val)) if local_nnz > 0 else add_col_val
    sort_idx = torch.argsort(all_rows * k + all_cols)
    all_rows = all_rows[sort_idx]
    new_col_val = all_col_val.view(torch.int32)[sort_idx].view(torch.uint32).contiguous()

    new_counts = torch.bincount(all_rows, minlength=n)
    new_row_ptr = torch.zeros((n + 1,), device=device, dtype=torch.int32)
    new_row_ptr[1:] = torch.cumsum(new_counts, dim=0).to(torch.int32)
    return new_dense, new_row_ptr, new_col_val


@torch.no_grad()
def pack_bf12_csr_head(
    weight: torch.Tensor,
    *,
    group: torch.distributed.ProcessGroup | None = None,
    unify_exp_lut: bool = False,
) -> BF12CSRLinearWeight:
    """Losslessly pack a contiguous BF16 ``[N, K]`` weight into persistent BF12 + CSR storage.

    Allocates persistent ``CoreStorage``-backed tensors and records numeric
    metadata on every persistent tensor. When an explicit tensor-parallel
    ``group`` with ``world_size > 1`` is supplied, ranks with fewer outliers
    than the cross-rank maximum bit-exact promote ``max_nnz - local_nnz``
    dense elements into CSR outliers so all ranks present identical
    ``csr_col_val`` shapes to AOT Inductor forward guards while preserving
    ``csr_row_ptr[-1] == csr_col_val.numel()``. When ``unify_exp_lut`` is True,
    the 16-entry exponent LUT is also unified across ``group`` via a global
    exponent histogram so every rank shares one AOT ``compilation_variant``.
    """
    _require_cuda_support(weight.device, "BF12 + CSR lm_head packing")
    from b12x.gemm.bf12_csr_gemv import pack_bf12_csr_weight

    shared_lut: tuple[int, ...] | None = None
    if (
        unify_exp_lut
        and group is not None
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size(group) > 1
    ):
        # Unify the 16-entry exponent LUT across TP ranks so every rank produces the
        # exact same compilation_variant and shares one AOT Inductor forward artifact.
        counts = torch.zeros(256, dtype=torch.int64, device=weight.device)
        pos_zero_count = torch.zeros((), dtype=torch.int64, device=weight.device)
        rows = weight.shape[0]
        step = max(16, min(rows, (4 * 1024 * 1024) // max(1, weight.shape[1]) // 16 * 16))
        for start in range(0, rows, step):
            u16 = weight[start : min(start + step, rows)].view(torch.uint16).to(torch.int32)
            pos_zero_count += (u16 == 0).sum()
            u16.bitwise_right_shift_(7).bitwise_and_(0xFF)
            counts += torch.bincount(u16.reshape(-1), minlength=256)
            del u16
        counts[0] = counts[0] - pos_zero_count
        use_cpu = _group_uses_cpu(group)
        if use_cpu:
            counts_cpu = counts.cpu()
            torch.distributed.all_reduce(counts_cpu, op=torch.distributed.ReduceOp.SUM, group=group)
            _, top_idx = torch.sort(counts_cpu, descending=True, stable=True)
            top15 = torch.sort(top_idx[:15]).values.to(torch.uint8).tolist()
            del counts_cpu
        else:
            torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.SUM, group=group)
            _, top_idx = torch.sort(counts, descending=True, stable=True)
            top15 = torch.sort(top_idx[:15]).values.to(torch.uint8).cpu().tolist()
        shared_lut = (*[int(v) for v in top15], 0)
        del counts, pos_zero_count, top_idx
        if not use_cpu:
            torch.cuda.synchronize(weight.device)
        torch.cuda.empty_cache()

    packed = (
        pack_bf12_csr_weight(weight, exp_lut=shared_lut)
        if shared_lut is not None
        else pack_bf12_csr_weight(weight)
    )
    raw_dense = packed.packed_dense
    raw_row_ptr = packed.csr_row_ptr
    raw_col_val = packed.csr_col_val
    if (
        group is not None
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size(group) > 1
    ):
        use_cpu = _group_uses_cpu(group)
        sync_device = torch.device("cpu") if use_cpu else raw_col_val.device
        max_nnz_t = torch.tensor(
            [raw_col_val.numel()], dtype=torch.int64, device=sync_device
        )
        torch.distributed.all_reduce(
            max_nnz_t, op=torch.distributed.ReduceOp.MAX, group=group
        )
        max_nnz = int(max_nnz_t.item())
        # NCCL records its internal stream on max_nnz_t; release the tensor, synchronize
        # the device, and flush pending-free caching-allocator events so an enclosing
        # CoreStorage.transient() exits with zero active_pending_free allocations.
        del max_nnz_t
        if not use_cpu:
            torch.cuda.synchronize(raw_col_val.device)
            torch.cuda.empty_cache()
        if max_nnz > raw_col_val.numel():
            raw_dense, raw_row_ptr, raw_col_val = _promote_bf12_csr_to_nnz(
                weight, raw_dense, raw_row_ptr, raw_col_val, max_nnz
            )
    packed_dense = persistent_copy(raw_dense)
    csr_row_ptr = persistent_copy(raw_row_ptr)
    csr_col_val = persistent_copy(raw_col_val)
    exp_lut = packed.exp_lut
    out_features = packed.out_features
    in_features = packed.in_features
    del packed, raw_dense, raw_row_ptr, raw_col_val
    for tensor in (packed_dense, csr_row_ptr, csr_col_val):
        record_numeric_tensor(tensor)
    result = BF12CSRLinearWeight(
        packed_dense=packed_dense,
        csr_row_ptr=csr_row_ptr,
        csr_col_val=csr_col_val,
        exp_lut=exp_lut,
        out_features=out_features,
        in_features=in_features,
    )
    _validate_bf12_csr_weight_eagerly(result.as_b12x_weight())
    return result


def _validate_bf12_csr_weight_eagerly(b12x_weight: object) -> None:
    """Validate persistent CUDA BF12+CSR metadata outside graph capture when supported."""
    packed_dense = getattr(b12x_weight, "packed_dense", None)
    if packed_dense is None or packed_dense.device.type != "cuda":
        return
    from contextlib import nullcontext
    from torch._subclasses.fake_tensor import is_fake

    if is_fake(packed_dense):
        return
    dev_index = packed_dense.device.index
    dev_ctx = (
        nullcontext()
        if dev_index is None or dev_index == torch.cuda.current_device()
        else torch.cuda.device(packed_dense.device)
    )
    with dev_ctx:
        if torch.cuda.is_current_stream_capturing():
            return
        validate = getattr(b12x_weight, "validate_csr", None)
        if callable(validate):
            validate()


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
        _validate_bf12_csr_weight_eagerly(b12x_weight)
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
