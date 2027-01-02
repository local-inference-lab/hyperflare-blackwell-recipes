# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU two-polarity capture/device-scoping and tracing-safety tests for sm103_mhc_overlap."""

from __future__ import annotations

from contextlib import contextmanager
import sys
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode

from hyperflare_recipes.components import sm103_mhc_overlap as mhc_mod
from hyperflare_recipes.components import sm103_swizzle_kernel


class _FakeCudaTensor:
    """Minimal concrete CUDA-like tensor descriptor for CPU multi-ordinal tests."""

    def __init__(
        self,
        shape: tuple[int, ...] = (4, 5120),
        dtype: torch.dtype = torch.bfloat16,
        *,
        device: str = "cuda:1",
        contiguous: bool = True,
    ):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.is_meta = False
        self._contiguous = contiguous

    def is_contiguous(self) -> bool:
        return self._contiguous

    def view(self, *shape):
        return _FakeCudaTensor(shape, self.dtype, device=str(self.device), contiguous=self._contiguous)


class _MultiOrdinalEnv:
    """Simulated two-GPU environment tracking active CUDA device and capture queries."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        ambient: int = 0,
        capturing: dict[int, bool] | None = None,
        capabilities: dict[int, tuple[int, int]] | None = None,
    ):
        self.active = ambient
        self.capturing = {0: False, 1: False} if capturing is None else dict(capturing)
        self.capabilities = {0: (10, 3), 1: (10, 3)} if capabilities is None else dict(capabilities)
        self.capture_query_devices: list[int] = []
        self.device_enters: list[int] = []

        @contextmanager
        def _fake_device(dev):
            idx = self._resolve(dev)
            prev = self.active
            self.active = idx
            self.device_enters.append(idx)
            try:
                yield
            finally:
                self.active = prev

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: self.active)
        monkeypatch.setattr(torch.cuda, "device", _fake_device)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", self._is_capturing)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: self.capabilities[self._resolve(dev)])

    def _resolve(self, dev) -> int:
        if dev is None:
            return self.active
        if isinstance(dev, int) and not isinstance(dev, bool):
            return dev
        parsed = torch.device(dev)
        if parsed.type != "cuda":
            raise AssertionError(f"unexpected non-CUDA device passed to torch.cuda: {parsed!r}")
        return self.active if parsed.index is None else int(parsed.index)

    def _is_capturing(self) -> bool:
        self.capture_query_devices.append(self.active)
        return self.capturing[self.active]


def test_get_mhc_aux_scratch_rejects_non_cuda_and_scopes_both_capture_polarities(monkeypatch):
    """_get_mhc_aux_scratch rejects non-CUDA and scopes capture check + persistent alloc to target ordinal."""
    monkeypatch.setattr(mhc_mod, "_AUX_SCRATCH_BY_STREAM", {})

    with pytest.raises(ValueError, match="CUDA device"):
        mhc_mod._get_mhc_aux_scratch(torch.device("cpu"), 0x100)

    # Polarity 1: ambient cuda:0 idle, target cuda:1 capturing -> must fail closed on cuda:1 without allocating.
    env_cap = _MultiOrdinalEnv(monkeypatch, ambient=0, capturing={0: False, 1: True})
    alloc_events: list[tuple[str, int, torch.device]] = []

    import ignition.preparation.persistent as persistent_mod

    monkeypatch.setattr(
        persistent_mod,
        "persistent_empty",
        lambda shape, *, dtype, device: alloc_events.append(("empty", env_cap.active, torch.device(device))) or ("ws", shape),
    )
    monkeypatch.setattr(
        persistent_mod,
        "persistent_zeros",
        lambda shape, *, dtype, device: alloc_events.append(("zeros", env_cap.active, torch.device(device))) or ("bar", shape),
    )

    with pytest.raises(RuntimeError, match="must be pre-allocated before CUDA graph capture"):
        mhc_mod._get_mhc_aux_scratch(torch.device("cuda:1"), 0x200)
    assert env_cap.capture_query_devices == [1]
    assert alloc_events == []
    assert env_cap.active == 0

    # Polarity 2: ambient cuda:0 capturing, target cuda:1 idle -> must allocate on cuda:1 and restore ambient cuda:0.
    env_eager = _MultiOrdinalEnv(monkeypatch, ambient=0, capturing={0: True, 1: False})
    alloc_eager: list[tuple[str, int, torch.device]] = []
    monkeypatch.setattr(
        persistent_mod,
        "persistent_empty",
        lambda shape, *, dtype, device: alloc_eager.append(("empty", env_eager.active, torch.device(device))) or ("ws", shape),
    )
    monkeypatch.setattr(
        persistent_mod,
        "persistent_zeros",
        lambda shape, *, dtype, device: alloc_eager.append(("zeros", env_eager.active, torch.device(device))) or ("bar", shape),
    )

    ws, bar = mhc_mod._get_mhc_aux_scratch(torch.device("cuda:1"), 0x200)
    assert ws[0] == "ws" and bar[0] == "bar"
    assert env_eager.capture_query_devices == [1]
    assert alloc_eager == [
        ("empty", 1, torch.device("cuda", 1)),
        ("zeros", 1, torch.device("cuda", 1)),
    ]
    assert env_eager.active == 0


def test_get_mhc_aux_scratch_tracing_and_fake_tensor_safety(monkeypatch):
    """FakeTensorMode, FunctionalTensor(FakeTensor), and make_fx never switch devices, query capture, or pollute cache."""
    monkeypatch.setattr(mhc_mod, "_AUX_SCRATCH_BY_STREAM", {})

    def _forbid(*_args, **_kwargs):
        raise AssertionError("CUDA device switch or capture query must not run on fake/proxy tensors")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", _forbid)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", _forbid)

    import ignition.preparation.persistent as persistent_mod

    monkeypatch.setattr(persistent_mod, "persistent_empty", lambda shape, *, dtype, device: torch.empty(shape, dtype=dtype, device=device))
    monkeypatch.setattr(persistent_mod, "persistent_zeros", lambda shape, *, dtype, device: torch.zeros(shape, dtype=dtype, device=device))

    with FakeTensorMode():
        fake_t = torch.empty((4, 5120), dtype=torch.bfloat16, device="cuda:1")
        ws1, bar1 = mhc_mod._get_mhc_aux_scratch(fake_t.device, 0x300)
        assert ws1.device == torch.device("cuda", 1)
        assert bar1.device == torch.device("cuda", 1)
        with FunctionalTensorMode():
            func_fake = FunctionalTensor.to_functional(fake_t)
            ws2, bar2 = mhc_mod._get_mhc_aux_scratch(func_fake.device, 0x300, tensor=func_fake)
            assert ws2.device == torch.device("cuda", 1)
            assert bar2.device == torch.device("cuda", 1)

    from torch.fx.experimental.proxy_tensor import make_fx

    def _traced(x):
        ws, bar = mhc_mod._get_mhc_aux_scratch(x.device, 0x300, tensor=x)
        return ws.sum() + bar.sum().to(ws.dtype)

    with FakeTensorMode():
        fake_x = torch.empty((4, 5120), dtype=torch.bfloat16, device="cuda:1")
        make_fx(_traced)(fake_x)

    assert mhc_mod._AUX_SCRATCH_BY_STREAM == {}


def test_launch_mhc_aux_scopes_launcher_and_fallback_to_target_device(monkeypatch):
    """_launch_mhc_aux scopes both pdl_lib.launch_mhc_aux_5120_pdl and deep_gemm.mega_mhc fallback to x.device."""
    monkeypatch.setattr(mhc_mod, "_AUX_SCRATCH_BY_STREAM", {(1, 0x400): ("ws", "bar")})
    env = _MultiOrdinalEnv(monkeypatch, ambient=0, capturing={0: True, 1: False})

    pdl_devices: list[int] = []
    pdl_lib = SimpleNamespace(launch_mhc_aux_5120_pdl=lambda *args: pdl_devices.append(env.active))
    x = _FakeCudaTensor((4, 5120), device="cuda:1")
    res = _FakeCudaTensor((4, 4, 5120), device="cuda:1")
    mix = _FakeCudaTensor((4, 4, 1), device="cuda:1", dtype=torch.float32)
    comb = _FakeCudaTensor((4, 4, 4), device="cuda:1", dtype=torch.float32)
    w = _FakeCudaTensor((5120,), device="cuda:1")

    mhc_mod._launch_mhc_aux(
        pdl_lib,
        x, res, mix, mix, comb,
        w, w, w, 4,
        1e-6, 1e-6, 1.0, 1e-6, 20,
        w, 1e-6, 1.0,
        res, mix, mix, comb, x,
        0x400,
    )
    assert pdl_devices == [1]
    assert env.active == 0

    fallback_devices: list[int] = []
    monkeypatch.setitem(
        sys.modules,
        "deep_gemm",
        SimpleNamespace(mega_mhc=lambda *args, **kwargs: fallback_devices.append(env.active)),
    )
    mhc_mod._launch_mhc_aux(
        None,
        x, res, mix, mix, comb,
        w, w, w, 4,
        1e-6, 1e-6, 1.0, 1e-6, 20,
        w, 1e-6, 1.0,
        res, mix, mix, comb, x,
        0x400,
    )
    assert fallback_devices == [1]
    assert env.active == 0


def test_sm103_mhc_overlap_prepare_swizzle_and_engram_ops_scope_target_device(monkeypatch):
    """PreparedMHCSeam, PreparedRMSNormF8, and _engram_mhc_post_gate pass target device and scope launches."""
    env = _MultiOrdinalEnv(monkeypatch, ambient=0, capturing={0: True, 1: False})
    prepare_calls: list[tuple[object, object, int]] = []
    launch_devices: list[int] = []

    fake_lib = SimpleNamespace(
        launch_engram_mhc_post_gate_seam_pdl=lambda *args: launch_devices.append(env.active),
    )

    def _fake_prepare(cache=None, device=None):
        prepare_calls.append((cache, device, env.active))
        return fake_lib

    monkeypatch.setattr(sm103_swizzle_kernel, "prepare", _fake_prepare)

    seam = mhc_mod.PreparedMHCSeam(
        mhc_mod.MHCSeamQuery(rows=4, hidden_size=5120, mode=0, shared_block_m=0),
        4,
        torch.device("cuda:1"),
    )
    assert seam.pdl_lib is fake_lib
    norm = mhc_mod.PreparedRMSNormF8(mhc_mod.RMSNormF8Query(rows=4, hidden_size=5120, return_bf16=True), 4, torch.device("cuda:1"))
    assert norm.pdl_lib is fake_lib

    t = _FakeCudaTensor((4, 5120), device="cuda:1")
    mhc_mod._engram_mhc_post_gate._init_fn(t, t, t, t, t, t, None, t, 1e-6, 1.0, "")

    assert prepare_calls == [
        (None, torch.device("cuda", 1), 0),
        (None, torch.device("cuda", 1), 0),
        (None, torch.device("cuda", 1), 1),
    ]
    assert launch_devices == [1]
    assert env.active == 0
