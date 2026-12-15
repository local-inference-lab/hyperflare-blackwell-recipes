# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Private activation trials for BF16 projection backend selection."""

import torch
from b12x.preparation import PreparedCall


def candidate_flags(state, device: torch.device) -> torch.Tensor | None:
    """Allocate a candidate-local zeroed uint32 flags buffer for split-K priming/benchmarking."""
    nbytes = int(getattr(state, "persistent_flags_bytes", 0) or 0)
    if nbytes <= 0:
        return None
    if nbytes % 4 != 0:
        raise ValueError(f"persistent_flags_bytes must be a multiple of 4, got {nbytes}")
    return torch.zeros((nbytes // 4,), dtype=torch.uint32, device=device)


def benchmark_call(state, *, inputs, weight, bias, alpha: float = 1.0):
    operands = inputs()
    extra: dict[str, object] = {}
    alpha_val = float(alpha)
    if alpha_val != 1.0:
        extra["alpha"] = alpha_val
    flags = candidate_flags(state, operands.source.device)
    if flags is not None:
        extra["flags"] = flags
    owners = (operands, weight, bias) if flags is None else (operands, weight, bias, flags)
    return PreparedCall(
        run=lambda: state.run(operands.source, weight, out=operands.output, bias=bias, **extra),
        produce=operands.produce, output=operands.output,
        owners=owners,
    )
