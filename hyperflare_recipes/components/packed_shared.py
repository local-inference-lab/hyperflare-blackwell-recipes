# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Run the shared gate/up projection with scratch owned by the fork and join."""

from dataclasses import replace

import torch

from .packed_dense import LAYOUTS, PackedMXFP8, _example, linear_weight

# Discriminators after the six ordinary scale kinds in ConcurrentSharedExpert.
DIRECT = 6
EXPAND = 7
SHORT_DIRECT = 8


def example(weights, examples):
    gate = getattr(weights, "gate_up", None)
    if not isinstance(gate, PackedMXFP8):
        return weights
    if gate.kind not in (4, 8):
        raise ValueError("expected the packed shared gate and up projections")
    return replace(weights, gate_up=linear_weight(*_example(gate, examples)))


def finalize(projection):
    """Retire the tuning operand and reserve disjoint space for any b12x expansion."""
    from b12x.preparation.types import require_prepared

    gate = projection.packed_shared
    state = require_prepared(projection.plan, "gemm.blockscaled_precision", gate.stored.device)
    (rows, columns), stride, dtype = projection.output_layout
    if (projection.encoded_layout is not None or projection.bias is not None
            or projection.activation_scale is not None or columns != LAYOUTS[gate.kind].outputs
            or stride != (columns, 1) or dtype != torch.bfloat16):
        raise ValueError("packed shared weights require a dense, unbiased BF16 gate/up output")
    direct = 1 <= rows <= 16 and getattr(getattr(state, "config", None), "mode", None) == "a16"
    projection.shared_kind = DIRECT if direct else EXPAND
    if direct:
        from ignition.preparation.persistent import persistent_zeros

        if gate.kind == 4 and getattr(projection, "short_rows", False):
            projection.shared_kind = SHORT_DIRECT
        projection.workspace_nbytes = 4 * (columns // 16) * (1 + 128 * (4 if rows <= 8 else 14))
        if projection.shared_kind == SHORT_DIRECT:
            projection.persistent_flags = persistent_zeros((columns // 16,), torch.int32, gate.stored.device)
            projection._persistent_flags_finalized = True
    else:
        projection.workspace_nbytes += columns * LAYOUTS[gate.kind].inputs * 33 // 32
    projection.weight = gate
    projection.parts = None


def project(source, stored, output, workspace, kind, handle, flags):
    """No temporary device allocations: a side stream may outlive the launch call."""
    layout = 8 if output.shape[1] == LAYOUTS[8].outputs else 4
    if kind in (DIRECT, SHORT_DIRECT):
        torch.ops.flare.packed_bf16_out(
            source, stored, layout, None, workspace.view(torch.float32), output,
            kind == SHORT_DIRECT, None, flags if kind == SHORT_DIRECT else None
        )
    else:
        from b12x.gemm.blockscaled import out_workspace

        spec = LAYOUTS[layout]
        size = spec.outputs * spec.inputs
        planes = size + size // 32
        values = workspace[:size].view(spec.outputs, spec.inputs)
        scales = workspace[size:planes]
        torch.ops.flare.dense_decode_into(stored, layout, values, scales)
        scales = scales.view(1, spec.outputs // 128, 40, 32, 4, 4).permute(3, 4, 1, 5, 2, 0)
        tensors = (source, values.view(torch.float8_e4m3fn), scales, None, None, output, workspace[planes:])
        # The handle is symbolic while an export traces this call, so only b12x's operators may resolve it.
        if flags is None:
            out_workspace(*tensors, "none", None, handle, "any")
        else:
            torch.ops.b12x.blockscaled_bf16_out_workspace_flags(*tensors, flags, "none", None, handle, "any")
    return output
