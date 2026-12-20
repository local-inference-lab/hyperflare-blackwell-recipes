# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Finite strided activation trials for blockscaled GEMM preparation."""

import torch
from b12x.gemm import blockscaled
from b12x.preparation import PreparedCall


def candidate_flags(state, device: torch.device) -> torch.Tensor | None:
    """Allocate a candidate-local zeroed uint32 flags buffer for split-K TC-GEMV priming/benchmarking."""
    if not hasattr(blockscaled, "allocate_persistent_flags"):
        return None
    nbytes = int(getattr(state, "persistent_flags_bytes", 0) or 0)
    if nbytes <= 0:
        return None
    if nbytes % 4 != 0:
        raise ValueError(f"persistent_flags_bytes must be a multiple of 4, got {nbytes}")
    return torch.zeros((nbytes // 4,), dtype=torch.uint32, device=device)


def benchmark_call(state, *, inputs, values, scales, gain, bias, weight,
                   selected_workspace, activation_scale=None):
    operands = inputs()
    storage = selected_workspace(state.required_workspace)
    flags = candidate_flags(state, operands.source.device)
    extra = {} if flags is None else {"flags": flags}

    def run():
        state.run(operands.source, values, scales, gain, out=operands.output, workspace=storage,
                  activation_scale=activation_scale, **extra)
        if bias is not None:
            operands.output.add_(bias)
        return operands.output

    owners = (operands, storage, weight) if flags is None else (operands, storage, weight, flags)
    return PreparedCall(run=run, produce=operands.produce,
                        output=operands.output, owners=owners)
