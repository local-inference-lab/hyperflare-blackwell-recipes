# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for SM120 decode/speculative Triton PDL capture partitioning."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import triton_pdl


def _sig(kind: str, *, batch: int = 1, tokens: int = 1, packed: int = 0):
    return SimpleNamespace(
        kind=kind,
        batch_capacity=batch,
        token_capacity=tokens,
        packed_token_capacity=packed,
    )


def test_supports_sm120_decode_triton_pdl_capability_and_runtime_probe(monkeypatch):
    """Triton PDL support requires SM120 (12, 0) and ignition static_triton._run_launch_attributes."""
    import ignition.runtime_patches.static_triton as static_triton

    assert triton_pdl.supports_sm120_decode_triton_pdl(None) is False
    assert triton_pdl.supports_sm120_decode_triton_pdl("cpu") is False
    assert triton_pdl.supports_sm120_decode_triton_pdl(capability=(10, 3)) is False
    assert triton_pdl.supports_sm120_decode_triton_pdl(capability=(12, 1)) is False
    assert triton_pdl.supports_sm120_decode_triton_pdl(capability=(9, 0)) is False

    has_attr = hasattr(static_triton, "_run_launch_attributes")
    assert triton_pdl.supports_sm120_decode_triton_pdl(capability=(12, 0)) is has_attr

    # Verify probe fails closed when _run_launch_attributes is absent.
    monkeypatch.delattr(static_triton, "_run_launch_attributes", raising=False)
    assert triton_pdl.supports_sm120_decode_triton_pdl(capability=(12, 0)) is False

    # Verify probe succeeds when _run_launch_attributes is present.
    monkeypatch.setattr(static_triton, "_run_launch_attributes", lambda *a, **kw: {}, raising=False)
    assert triton_pdl.supports_sm120_decode_triton_pdl(capability=(12, 0)) is True


def test_signature_uses_sm120_decode_triton_pdl_filters_kinds_and_token_caps():
    """Only decode and speculative signatures with 1 <= tokens <= max_tokens are eligible."""
    assert triton_pdl.signature_uses_sm120_decode_triton_pdl(_sig("decode", batch=1, tokens=1)) is True
    assert triton_pdl.signature_uses_sm120_decode_triton_pdl(_sig("decode", batch=64, tokens=2)) is True
    assert triton_pdl.signature_uses_sm120_decode_triton_pdl(_sig("speculative", batch=1, tokens=8)) is True
    assert triton_pdl.signature_uses_sm120_decode_triton_pdl(_sig("speculative", batch=16, tokens=8)) is True
    assert triton_pdl.signature_uses_sm120_decode_triton_pdl(_sig("speculative", batch=8, tokens=8, packed=64)) is True
    assert triton_pdl.signature_uses_sm120_decode_triton_pdl(_sig("speculative", batch=16, tokens=9, packed=129)) is False
    assert triton_pdl.signature_uses_sm120_decode_triton_pdl(_sig("decode", batch=0, tokens=1)) is False
    assert triton_pdl.signature_uses_sm120_decode_triton_pdl(_sig("decode", batch=64, tokens=3)) is False
    assert triton_pdl.signature_uses_sm120_decode_triton_pdl(_sig("decode", batch=16, tokens=4), max_tokens=32) is False
    for excluded in ("prefill", "terminal_prefill", "scored_prefill", "vision", "resume", "maintenance", None):
        assert triton_pdl.signature_uses_sm120_decode_triton_pdl(_sig(excluded, batch=1, tokens=1)) is False


def test_capture_catalog_forwards_two_pass_partition_order_and_materialize_isolation(monkeypatch):
    """Two-pass capture routes only SM120 M <= 128 decode/spec graphs into PDL and preserves catalog order."""
    import ignition.runtime_patches.static_triton as static_triton

    monkeypatch.setattr(static_triton, "_run_launch_attributes", lambda *a, **kw: {}, raising=False)

    forwards = {
        "prefill-512": object(),
        "decode-1": object(),
        "spec-8x8": object(),
        "spec-32x8": object(),
        "vision-1": object(),
        "decode-64": object(),
    }
    signatures = {
        "prefill-512": _sig("prefill", batch=1, tokens=512),
        "decode-1": _sig("decode", batch=1, tokens=1),
        "spec-8x8": _sig("speculative", batch=8, tokens=8),
        "spec-32x8": _sig("speculative", batch=32, tokens=8),
        "vision-1": _sig("vision", batch=1, tokens=1),
        "decode-64": _sig("decode", batch=64, tokens=1),
    }

    calls = []

    def _capture_fn(fwds, sigs, *, device, compile_decoder, materialize=None, capture_names=None, compile_options=None, **kw):
        names = tuple(fwds.keys()) if capture_names is None else tuple(capture_names)
        calls.append((names, compile_options, materialize))
        return {n: f"g:{n}" for n in names}, {n: f"c:{n}" for n in names}

    base_mat = lambda: "base"
    pdl_mat = lambda: "pdl"

    # Explicit pdl_enabled=True on SM120 runs two passes and restores catalog order.
    graphs, compiled = triton_pdl.capture_catalog_forwards(
        forwards,
        signatures,
        capture_fn=_capture_fn,
        device=torch.device("cpu"),
        compile_decoder=True,
        pdl_enabled=True,
        capability=(12, 0),
        materialize=base_mat,
        pdl_materialize=pdl_mat,
    )
    assert list(graphs.keys()) == list(forwards.keys())
    assert list(compiled.keys()) == list(forwards.keys())
    assert len(calls) == 2
    assert calls[0] == (("prefill-512", "spec-32x8", "vision-1"), None, base_mat)
    assert calls[1] == (("decode-1", "spec-8x8", "decode-64"), {"triton.enable_pdl": True}, pdl_mat)

    # Explicit pdl_enabled=False (default) runs a single default pass even on SM120.
    calls.clear()
    triton_pdl.capture_catalog_forwards(
        forwards,
        signatures,
        capture_fn=_capture_fn,
        device=torch.device("cpu"),
        compile_decoder=True,
        pdl_enabled=False,
        capability=(12, 0),
        materialize=base_mat,
        pdl_materialize=pdl_mat,
    )
    assert len(calls) == 1
    assert calls[0] == (tuple(forwards.keys()), None, base_mat)

    # Non-SM120 capability stays on single pass even when pdl_enabled=True.
    calls.clear()
    triton_pdl.capture_catalog_forwards(
        forwards,
        signatures,
        capture_fn=_capture_fn,
        device=torch.device("cpu"),
        compile_decoder=True,
        pdl_enabled=True,
        capability=(10, 3),
        materialize=base_mat,
    )
    assert len(calls) == 1
    assert calls[0][1] is None

    # Default pdl_enabled=False stays on a single capture pass on SM120.
    calls.clear()
    triton_pdl.capture_catalog_forwards(
        forwards,
        signatures,
        capture_fn=_capture_fn,
        device=torch.device("cpu"),
        compile_decoder=True,
        capability=(12, 0),
    )
    assert len(calls) == 1
    assert calls[0][1] is None
