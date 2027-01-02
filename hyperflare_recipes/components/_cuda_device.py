# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared host-side CUDA device-scoping and single-ordinal operand validation helpers."""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch._subclasses.fake_tensor import FakeTensor


@torch.compiler.assume_constant_result
def _has_cuda_device(device_index: int | None) -> bool:
    if not torch.cuda.is_available():
        return False
    count = torch.cuda.device_count()
    if device_index is None:
        return count > 0
    return 0 <= device_index < count


def unwrap_functional_tensor(value: object) -> object:
    """Unwrap nested ``FunctionalTensor`` wrappers to their underlying tensor."""
    from torch._subclasses.functional_tensor import FunctionalTensor

    inner = value
    while isinstance(inner, FunctionalTensor):
        if hasattr(inner, "from_functional"):
            inner = inner.from_functional()
        elif hasattr(inner, "elem"):
            inner = inner.elem
        else:
            inner = torch._from_functional_tensor(inner)
    return inner


_unwrap_tensor = unwrap_functional_tensor


def is_fake_or_meta_tensor(tensor: object) -> bool:
    """Return True when ``tensor`` (unwrapping ``FunctionalTensor``) is fake or meta."""
    from torch._subclasses.fake_tensor import is_fake

    inner = unwrap_functional_tensor(tensor)
    return isinstance(inner, FakeTensor) or is_fake(inner) or getattr(inner, "is_meta", False)


def is_concrete_tensor(tensor: object) -> bool:
    """Return True when ``tensor`` (unwrapping ``FunctionalTensor``) is concrete (not compiling, proxied, fake, or meta)."""
    from torch.fx.experimental.proxy_tensor import get_proxy_mode

    return (
        not torch.compiler.is_compiling()
        and get_proxy_mode() is None
        and not is_fake_or_meta_tensor(tensor)
    )


def concrete_data_ptr(tensor: object) -> int | None:
    """Return the byte address of ``tensor`` (unwrapping ``FunctionalTensor``), or ``None`` when non-concrete."""
    if not is_concrete_tensor(tensor):
        return None
    inner = unwrap_functional_tensor(tensor)
    return int(inner.data_ptr())


def _normalize_device(device) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", int(torch.cuda.current_device()))
    return dev


def cuda_device_context(device, *, tensor: object | None = None):
    """Return ``torch.cuda.device(device)`` when ``device`` is a concrete in-range CUDA device.

    Returns ``nullcontext()`` when tracing or compiling, when CUDA is unavailable,
    when ``tensor`` (unwrapping ``FunctionalTensor``) is fake or meta, when ``device``
    is not a CUDA device, or when an explicit CUDA ordinal lies outside
    ``[0, torch.cuda.device_count())``.
    """
    from torch._guards import detect_fake_mode
    from torch.fx.experimental.proxy_tensor import get_proxy_mode

    if device is None or isinstance(device, bool):
        return nullcontext()
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        return nullcontext()
    inner = unwrap_functional_tensor(tensor) if tensor is not None else None
    if inner is not None and is_fake_or_meta_tensor(inner):
        return nullcontext()
    if detect_fake_mode((inner,) if isinstance(inner, torch.Tensor) else ()) is not None:
        return nullcontext()
    if isinstance(device, int):
        if _has_cuda_device(device):
            return torch.cuda.device(device)
        return nullcontext()
    if not isinstance(device, (torch.device, str)):
        return nullcontext()
    dev = torch.device(device)
    if dev.type != "cuda":
        return nullcontext()
    if not _has_cuda_device(dev.index):
        return nullcontext()
    return torch.cuda.device(dev)


def same_operand_device(
    *operands: object | None,
    op_name: str,
    require_cuda: bool = False,
) -> tuple[torch.device | None, object | None]:
    """Validate that all tensor-like operands share one device and return ``(device, first_tensor)``."""
    target: torch.device | None = None
    first_tensor: object | None = None
    for operand in operands:
        if operand is None or not hasattr(operand, "device"):
            continue
        dev = _normalize_device(operand.device)
        if require_cuda and dev.type != "cuda":
            if target is not None:
                raise ValueError(f"{op_name} requires CUDA operands on {target}, got {dev!r}")
            raise ValueError(f"{op_name} requires CUDA operands, got {dev!r}")
        if target is None:
            target = dev
            first_tensor = operand
        elif dev != target:
            raise ValueError(f"{op_name} requires all operands on {target}, got {dev}")
    if require_cuda and target is None:
        raise ValueError(f"{op_name} requires at least one CUDA operand")
    return target, first_tensor


def resolve_cuda_target(
    device,
    *operands: object | None,
    op_name: str,
) -> tuple[int, torch.device]:
    """Validate that ``device`` and every non-``None`` operand share one CUDA ordinal."""
    target = _normalize_device(device)
    if target.type != "cuda":
        raise ValueError(f"{op_name} requires a CUDA device, got {target!r}")
    if target.index is None:
        target = torch.device("cuda", int(torch.cuda.current_device()))
    ordinal = int(target.index)
    for operand in operands:
        if operand is not None:
            op_dev = _normalize_device(operand.device)
            if op_dev.type != "cuda":
                raise ValueError(f"{op_name} requires CUDA operands on {target}, got {op_dev!r}")
            if op_dev.index is None:
                op_dev = torch.device("cuda", int(torch.cuda.current_device()))
            if int(op_dev.index) != ordinal:
                raise ValueError(f"{op_name} requires all operands on {target}, got cuda:{int(op_dev.index)}")
    return ordinal, target


def guard_sm103_extension_load(
    device,
    *,
    capability_error: str,
    capture_error: str,
) -> torch.device | None:
    """Validate SM103 CUDA capability on ``device`` and reject cold loads during capture."""
    target = None if device is None else torch.device(device)
    if target is not None and target.type != "cuda":
        raise ValueError(capability_error)
    with cuda_device_context(target):
        cap = (
            torch.cuda.get_device_capability()
            if target is None
            else torch.cuda.get_device_capability(target)
        )
        if cap != (10, 3):
            raise ValueError(capability_error)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(capture_error)
    return target
