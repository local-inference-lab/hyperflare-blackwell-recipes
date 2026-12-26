# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Keep grouped attention weights compressed between calls, independently for each matrix."""

from dataclasses import replace

import torch

from .packed_dense import LAYOUTS, PackedMXFP8, _example, _persist_rows, pack_mxfp8, project_bf16, unpack_mxfp8


def persist_output(weights, selected):
    from ignition.preparation.persistent import persistent_copy

    def store(rhs, kind):
        if (kind not in selected or weights.sfb_k_replicated or rhs.values_tiled is not None
                or rhs.scale_rows is not None or weights.groups not in (4, 8)
                or (weights.group_width, weights.rank, weights.hidden) != (4096, 1024, 5120)):
            return _persist_rows(rhs)
        # Group is the slow axis in storage, the last axis in b12x descriptors.
        values = rhs.values.permute(2, 0, 1).view(weights.groups * 1024, 4096) if kind == 2 else rhs.values
        scales = rhs.scale_mma.permute(5, 2, 4, 0, 1, 3)
        packed = pack_mxfp8(values, scales)
        if packed is None:
            return _persist_rows(rhs)
        if packed.kind != (kind + 4 if weights.groups == 4 else kind):
            raise ValueError("unexpected attention output matrix shape")
        return replace(packed, stored=persistent_copy(packed.stored))

    return replace(weights, wo_a=store(weights.wo_a, 2), wo_b=store(weights.wo_b, 3))


def is_packed(weights):
    return any(isinstance(getattr(weights, name, None), PackedMXFP8) for name in ("wo_a", "wo_b"))


def restore(weights, *, tuning=False, examples=None):
    """Build b12x operands from pooled tuning data or from the actual layer in a forward."""
    from b12x.quantization import mxfp8

    def matrix(rhs, kind):
        if not isinstance(rhs, PackedMXFP8):
            return rhs
        if rhs.kind != (kind + 4 if weights.groups == 4 else kind):
            raise ValueError("wrong packed attention output projection")
        values, scales = _example(rhs, examples) if tuning else unpack_mxfp8(rhs)
        if kind == 2:
            values = values.view(weights.groups, 1024, 4096).permute(1, 2, 0)
            physical = scales.view(weights.groups, 8, 32, 32, 4, 4)
        else:
            physical = scales.view(1, 40, weights.groups * 8, 32, 4, 4)
        mma = physical.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
        return mxfp8.MXFP8Rows(values, None, mma)

    return replace(weights, wo_a=matrix(weights.wo_a, 2), wo_b=matrix(weights.wo_b, 3))


def bind(projection, weights, *, split_angles, short_rows=False):
    """Keep only the persisted operands in the callable projection."""
    from ignition.preparation.persistent import persistent_zeros

    projection.weights = weights
    projection.operands = [
        tensor for rhs in (weights.wo_a, weights.wo_b)
        for tensor in ((rhs.stored,) if isinstance(rhs, PackedMXFP8)
                       else (rhs.values, rhs.scale_mma.view(torch.uint8)))
    ]
    projection.packed_output = True
    projection.packed_split_angles = split_angles
    projection.short_attention = short_rows and weights.groups == 8
    projection.packed_woa_counts = (
        persistent_zeros((LAYOUTS[weights.wo_a.kind].outputs // 16,), torch.int32, weights.wo_a.stored.device)
        if projection.short_attention and isinstance(weights.wo_a, PackedMXFP8) else None
    )
    projection.packed_wob_counts = (
        persistent_zeros((LAYOUTS[weights.wo_b.kind].outputs // 16,), torch.int32, weights.wo_b.stored.device)
        if projection.short_attention and isinstance(weights.wo_b, PackedMXFP8) else None
    )


def supports_bf16(projection):
    from b12x.preparation.types import require_prepared

    if (not projection.packed_split_angles or not projection._fused_inv_rope
            or projection.prequantized or projection.prequantized_input
            or projection.micro_chunks != 1 or not 1 <= projection.micro_rows <= 64):
        return False
    plan = require_prepared(projection.plan, "gemm.wo_projection", projection.device)
    return getattr(plan, "a16_wo_a", None) is not None and getattr(plan, "a16_wo_b", None) is not None


def run_bf16(projection, source, weights, positions, angles, output, scratch):
    """b12x split A16 places the local WO-A result at the start of scratch."""
    from b12x.gemm import wo_projection

    rows = source.shape[0]
    short_rows = getattr(projection, "short_attention", False) and rows <= 16 and weights.groups == 8
    width = weights.groups * weights.rank
    intermediate = scratch[:rows * width * 2].view(torch.bfloat16).view(rows, width)
    if isinstance(weights.wo_a, PackedMXFP8):
        rotation = angles if short_rows else torch.index_select(angles, 0, positions[:rows])
        project_bf16(source.reshape(rows, weights.groups * weights.group_width), weights.wo_a, rotation,
                     positions=positions[:rows] if short_rows else None,
                     counts=getattr(projection, "packed_woa_counts", None) if short_rows else None,
                     out=intermediate, short_rows=short_rows)
        dep = scratch[:1]
    else:
        dep = wo_projection.run_inv_rope_wo_a(
            source, positions, angles, weights.wo_a, scratch=scratch,
            plan=projection.plan, flags=projection.woa_persistent_flags,
        )
    if isinstance(weights.wo_b, PackedMXFP8):
        project_bf16(intermediate, weights.wo_b, counts=getattr(projection, "packed_wob_counts", None) if short_rows else None,
                     out=output[:rows], short_rows=short_rows)
    else:
        wo_projection.run_wo_b(
            dep, weights.wo_b, out=output[:rows], scratch=scratch,
            plan=projection.plan, flags=projection.wob_persistent_flags,
        )
    return output
