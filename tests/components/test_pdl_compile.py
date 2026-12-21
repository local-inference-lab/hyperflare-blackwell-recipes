# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for same-stream Triton PDL compile options."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.pdl_compile import (
    pdl_compile_options,
    supports_triton_pdl,
)


@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        ((8, 0), False),
        ((8, 7), False),
        ((8, 9), False),
        ((9, 0), True),
        ((10, 0), True),
        ((10, 3), True),
        ((12, 0), True),
        ((12, 1), True),
    ],
)
def test_supports_triton_pdl_gates_on_cuda_capability(monkeypatch, capability, expected):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: capability)

    assert supports_triton_pdl(torch.device("cuda", 0)) is expected
    assert supports_triton_pdl("cuda:0") is expected
    assert supports_triton_pdl(0) is expected


def test_supports_triton_pdl_rejects_non_cuda_rocm_and_unavailable(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (12, 0))

    assert supports_triton_pdl(None) is False
    assert supports_triton_pdl(True) is False
    assert supports_triton_pdl("cpu") is False
    assert supports_triton_pdl(torch.device("cpu")) is False
    assert supports_triton_pdl("invalid") is False
    assert supports_triton_pdl(-1) is False
    assert supports_triton_pdl("cuda:-1") is False
    assert supports_triton_pdl(object()) is False

    def _raise_invalid_ordinal(_dev):
        raise AssertionError("Invalid device id")

    monkeypatch.setattr(torch.cuda, "get_device_capability", _raise_invalid_ordinal)
    assert supports_triton_pdl(99) is False
    assert supports_triton_pdl("cuda:99") is False

    def _raise_runtime_ordinal(_dev):
        raise RuntimeError("CUDA error: invalid device ordinal")

    monkeypatch.setattr(torch.cuda, "get_device_capability", _raise_runtime_ordinal)
    assert supports_triton_pdl("cuda:99") is False

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (12, 0))
    monkeypatch.setattr(torch.version, "hip", "6.2")
    assert supports_triton_pdl("cuda:0") is False

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert supports_triton_pdl("cuda:0") is False


def test_pdl_compile_options_merges_without_mutating_base(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (12, 0))

    assert pdl_compile_options("cuda:0") == {"triton.enable_pdl": True}

    base = {"reorder_for_peak_memory": False}
    merged = pdl_compile_options("cuda:0", base)
    assert merged == {"reorder_for_peak_memory": False, "triton.enable_pdl": True}
    assert base == {"reorder_for_peak_memory": False}

    explicit_off = {"triton.enable_pdl": False, "reorder_for_peak_memory": False}
    assert pdl_compile_options("cuda:0", explicit_off) == explicit_off


def test_pdl_compile_options_leaves_unsupported_devices_unchanged(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (8, 7))

    assert pdl_compile_options("cuda:0") is None
    base = {"reorder_for_peak_memory": False}
    merged = pdl_compile_options("cuda:0", base)
    assert merged == {"reorder_for_peak_memory": False}
    assert merged is not base


def test_capture_forwards_preserves_default_options_and_isolates_pdl_cache_root(monkeypatch, tmp_path):
    from ignition.preparation import capture, compilation
    from ignition.preparation.execution import GraphSignature

    stream = SimpleNamespace(wait_stream=lambda other: None, synchronize=lambda: None)
    for name, value in {
        "is_available": lambda: True,
        "get_device_capability": lambda dev: (12, 0),
        "get_device_properties": lambda dev: SimpleNamespace(
            name="Test SM120", major=12, minor=0, multi_processor_count=128
        ),
        "current_stream": lambda device: stream,
        "stream": lambda stream: nullcontext(),
        "CUDAGraph": lambda **options: SimpleNamespace(),
        "graph": lambda *args, **options: nullcontext(),
        "synchronize": lambda device: None,
        "mem_get_info": lambda device: (1024, 2048),
        "memory_allocated": lambda device: 0,
        "memory_reserved": lambda device: 0,
    }.items():
        monkeypatch.setattr(torch.cuda, name, value)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(capture, "_warmup_stream", lambda device: stream)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda stream, device: None)
    monkeypatch.setattr(capture, "_check_capture_stream_available", lambda *, device, stream: None)
    monkeypatch.setattr(capture, "_register_captured_graph", lambda *args, **kwargs: None)
    monkeypatch.setattr(capture, "_record_captured_pool", lambda *args, **kwargs: None)
    monkeypatch.setattr(capture.torch.distributed, "is_initialized", lambda: False)

    real_forward_cache = capture.ForwardCache
    observed: list[tuple[dict[str, object], object]] = []

    class _CachedForward:
        cache_hit = True
        capture_allocation_sizes = ()

        def prepare_capture(self):
            return 0

        def retire_after_capture(self):
            pass

        def __call__(self):
            pass

    class _InspectingForwardCache(real_forward_cache):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            observed.append((dict(self.options), self.root))

        def _publication_lock(self, *args, **kwargs):
            return nullcontext()

        def prepare_many(self, forwards, signatures, **kwargs):
            return {name: _CachedForward() for name in forwards}

    monkeypatch.setattr(capture, "ForwardCache", _InspectingForwardCache)

    signatures = {"decode1": GraphSignature("decode", 1, 1)}

    def _run_capture(compile_options):
        session = SimpleNamespace(
            namespace=SimpleNamespace(to_dict=lambda: {"recipe": "pdl-contract"}),
            capture=nullcontext,
            autotune=False,
        )
        capture.capture_forwards(
            {"decode1": lambda: None},
            signatures,
            session=session,
            device=torch.device("cuda", 0),
            stream=stream,
            pool=None,
            compile_decoder=True,
            cache_root=tmp_path,
            compile_options=compile_options,
        )

    _run_capture(None)
    _run_capture(pdl_compile_options(torch.device("cuda", 0)))
    _run_capture(pdl_compile_options(torch.device("cuda", 0), {"reorder_for_peak_memory": False}))

    base_opts, base_root = observed[0]
    pdl_opts, pdl_root = observed[1]
    combined_opts, combined_root = observed[2]

    assert base_opts == dict(compilation._OPTIONS)
    assert pdl_opts == {**compilation._OPTIONS, "triton.enable_pdl": True}
    assert pdl_opts["emulate_precision_casts"] is True
    assert pdl_opts["memory_pool"] == "combined"
    assert combined_opts == {
        **compilation._OPTIONS,
        "reorder_for_peak_memory": False,
        "triton.enable_pdl": True,
    }
    assert pdl_root != base_root
    assert combined_root != pdl_root

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (8, 7))
    _run_capture(pdl_compile_options(torch.device("cuda", 0)))
    sm87_opts, sm87_root = observed[3]
    assert sm87_opts == base_opts
    assert sm87_root == base_root
