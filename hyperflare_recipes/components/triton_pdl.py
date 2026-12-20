# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Same-stream SM120 Triton programmatic dependent launch (PDL) capture partitioning."""

from __future__ import annotations

from collections.abc import Mapping
import inspect

import torch

SM120_DECODE_TRITON_PDL_MAX_TOKENS = 128


def supports_sm120_decode_triton_pdl(
    device: torch.device | str | None = None,
    *,
    capability: tuple[int, int] | None = None,
) -> bool:
    """Return True when the target device is SM120 (12, 0) and core ignition supports Triton PDL attributes."""
    if capability is None:
        if device is None:
            return False
        dev = torch.device(device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            return False
        capability = torch.cuda.get_device_capability(dev)
    if tuple(capability) != (12, 0):
        return False
    try:
        from ignition.runtime_patches import static_triton
    except ImportError:
        return False
    return hasattr(static_triton, "_run_launch_attributes")


def signature_uses_sm120_decode_triton_pdl(
    signature,
    *,
    max_tokens: int = SM120_DECODE_TRITON_PDL_MAX_TOKENS,
) -> bool:
    """Return True for ``1 <= M <= max_tokens`` decode or speculative captures (never prefill/vision/resume)."""
    kind = getattr(signature, "kind", None)
    if kind not in ("decode", "speculative"):
        return False
    packed = int(getattr(signature, "packed_token_capacity", 0) or 0)
    tokens = (
        packed
        if packed > 0
        else int(getattr(signature, "batch_capacity", 0) or 0) * int(getattr(signature, "token_capacity", 0) or 0)
    )
    return 1 <= tokens <= int(max_tokens)


def partition_sm120_pdl_capture_names(
    forwards: Mapping[str, object],
    signatures: Mapping[str, object],
    *,
    pdl_enabled: bool,
    max_tokens: int = SM120_DECODE_TRITON_PDL_MAX_TOKENS,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Partition graph names into ``(default_names, pdl_names)`` preserving catalog order."""
    if not pdl_enabled:
        return tuple(forwards.keys()), ()
    default_names = tuple(
        name for name in forwards if not signature_uses_sm120_decode_triton_pdl(signatures[name], max_tokens=max_tokens)
    )
    pdl_names = tuple(
        name for name in forwards if signature_uses_sm120_decode_triton_pdl(signatures[name], max_tokens=max_tokens)
    )
    return default_names, pdl_names


def capture_catalog_forwards(
    forwards,
    signatures,
    *,
    capture_fn,
    device,
    compile_decoder: bool,
    pdl_enabled: bool = False,
    max_tokens: int = SM120_DECODE_TRITON_PDL_MAX_TOKENS,
    capability: tuple[int, int] | None = None,
    materialize=None,
    pdl_materialize=None,
    **capture_kwargs,
):
    """Capture serving forwards, routing eligible SM120 ``M <= max_tokens`` decode/speculative graphs through Triton PDL."""
    capture_params = inspect.signature(capture_fn).parameters
    use_pdl = (
        bool(compile_decoder)
        and bool(pdl_enabled)
        and supports_sm120_decode_triton_pdl(device, capability=capability)
        and "compile_options" in capture_params
        and "capture_names" in capture_params
    )
    default_names, pdl_names = partition_sm120_pdl_capture_names(
        forwards, signatures, pdl_enabled=use_pdl, max_tokens=max_tokens
    )
    if not pdl_names:
        return capture_fn(
            forwards,
            signatures,
            device=device,
            compile_decoder=compile_decoder,
            materialize=materialize,
            **capture_kwargs,
        )
    graphs: dict[str, object] = {}
    compiled: dict[str, object] = {}
    if default_names:
        base_graphs, base_compiled = capture_fn(
            forwards,
            signatures,
            device=device,
            compile_decoder=compile_decoder,
            materialize=materialize,
            capture_names=default_names,
            **capture_kwargs,
        )
        graphs.update(base_graphs)
        compiled.update(base_compiled)
        second_materialize = materialize if pdl_materialize is None else pdl_materialize
    else:
        second_materialize = materialize
    pdl_kwargs = dict(capture_kwargs)
    pdl_kwargs.setdefault("label", "Prepare serving graphs (Triton PDL)")
    pdl_graphs, pdl_compiled = capture_fn(
        forwards,
        signatures,
        device=device,
        compile_decoder=compile_decoder,
        materialize=second_materialize,
        capture_names=pdl_names,
        compile_options={"triton.enable_pdl": True},
        **pdl_kwargs,
    )
    graphs.update(pdl_graphs)
    compiled.update(pdl_compiled)
    ordered_graphs = {name: graphs[name] for name in forwards if name in graphs}
    ordered_compiled = {name: compiled[name] for name in forwards if name in compiled}
    return ordered_graphs, ordered_compiled


__all__ = [
    "SM120_DECODE_TRITON_PDL_MAX_TOKENS",
    "capture_catalog_forwards",
    "partition_sm120_pdl_capture_names",
    "signature_uses_sm120_decode_triton_pdl",
    "supports_sm120_decode_triton_pdl",
]
