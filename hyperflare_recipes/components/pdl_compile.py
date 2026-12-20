# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inductor compile options for same-stream Programmatic Dependent Launch (PDL)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

_MIN_PDL_MAJOR = 9


def supports_triton_pdl(device: torch.device | str | int | None) -> bool:
    """Return whether ``device`` supports CUDA same-stream Triton PDL codegen (CC >= 9.0)."""
    if device is None or isinstance(device, bool):
        return False
    if getattr(torch.version, "hip", None):
        return False
    try:
        resolved = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    except (TypeError, ValueError, RuntimeError):
        return False
    if resolved.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability(resolved)
    except (AssertionError, RuntimeError, ValueError):
        return False
    return major >= _MIN_PDL_MAJOR


def pdl_compile_options(
    device: torch.device | str | int | None,
    base: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return Inductor compile-option overrides enabling ``triton.enable_pdl`` on CC >= 9.0 CUDA devices.

    ``ignition.preparation.capture.ForwardCache`` merges returned overrides over
    ``ignition.preparation.compilation._OPTIONS`` for both compilation and cache
    keying. Caller-supplied ``base`` entries are preserved without mutating
    ``base``, and an explicit ``"triton.enable_pdl"`` entry in ``base`` takes
    precedence over the hardware default.
    """
    merged = dict(base) if base is not None else None
    if merged is not None and "triton.enable_pdl" in merged:
        return merged
    if not supports_triton_pdl(device):
        return merged
    if merged is None:
        return {"triton.enable_pdl": True}
    merged["triton.enable_pdl"] = True
    return merged


__all__ = ["pdl_compile_options", "supports_triton_pdl"]
