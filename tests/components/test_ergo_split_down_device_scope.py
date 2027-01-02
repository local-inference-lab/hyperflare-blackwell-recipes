# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU two-polarity capture-scoping and device-validation tests for ergo_split_down.prepare."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import ergo_split_down as esd


class _MultiOrdinalEnv:
    """Simulated two-GPU environment tracking active device and capture queries."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        ambient: int = 0,
        capturing: dict[int, bool],
    ):
        self.active = ambient
        self.capturing = dict(capturing)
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


def _reset_esd(monkeypatch: pytest.MonkeyPatch) -> None:
    esd._prepare_cached.cache_clear()
    monkeypatch.setattr(esd, "_LOADED_MODULE", None)


def test_prepare_rejects_non_cuda_and_bool_device_before_compiling(monkeypatch, tmp_path):
    """Non-CUDA and bool device arguments raise ValueError before _prepare_cached compiles."""
    _reset_esd(monkeypatch)
    compile_calls: list[str] = []
    monkeypatch.setattr(esd, "_prepare_cached", lambda cache: compile_calls.append(cache) or SimpleNamespace())

    for bad_device in (torch.device("cpu"), "cpu", "meta", True, False, -1):
        with pytest.raises(ValueError, match="CUDA device"):
            esd.prepare(tmp_path, device=bad_device)
    assert compile_calls == []


def test_prepare_cold_and_warm_capture_check_polarity_ambient_idle_target_capturing(monkeypatch, tmp_path):
    """Ambient cuda:0 idle + target cuda:1 capturing fails closed on both cold compile and warm per-device setup."""
    _reset_esd(monkeypatch)
    env = _MultiOrdinalEnv(monkeypatch, ambient=0, capturing={0: False, 1: True})
    load_calls: list[int] = []
    prefill_setup_calls: list[tuple[int, int]] = []
    fake_mod = SimpleNamespace(
        prepare_persistent_prefill=lambda ordinal: prefill_setup_calls.append((ordinal, env.active))
    )

    import torch.utils.cpp_extension as cpp_ext

    monkeypatch.setattr(cpp_ext, "load", lambda **_kw: load_calls.append(env.active) or fake_mod)

    # 1. Cold compile path must query cuda:1 (capturing=True) and refuse to compile.
    with pytest.raises(RuntimeError, match="must be compiled before graph capture"):
        esd.prepare(tmp_path, device="cuda:1")
    assert env.capture_query_devices == [1]
    assert load_calls == []
    assert prefill_setup_calls == []
    assert env.active == 0

    # 2. Warm extension (already compiled while idle) + cuda:1 capturing must refuse prepare_persistent_prefill.
    env.capturing[1] = False
    esd.prepare(tmp_path, device=1)
    assert load_calls == [1]
    assert prefill_setup_calls == [(1, 1)]
    assert env.active == 0

    env.capture_query_devices.clear()
    env.capturing[1] = True
    with pytest.raises(RuntimeError, match="per-device setup must run before graph capture"):
        esd.prepare(tmp_path, device=torch.device("cuda:1"))
    assert env.capture_query_devices == [1]
    assert prefill_setup_calls == [(1, 1)]
    assert env.active == 0


def test_prepare_cold_and_warm_polarity_ambient_capturing_target_idle(monkeypatch, tmp_path):
    """Ambient cuda:0 capturing + target cuda:1 idle compiles and configures cuda:1 without spurious capture error."""
    _reset_esd(monkeypatch)
    env = _MultiOrdinalEnv(monkeypatch, ambient=0, capturing={0: True, 1: False})
    load_calls: list[int] = []
    prefill_setup_calls: list[tuple[int, int]] = []
    fake_mod = SimpleNamespace(
        prepare_persistent_prefill=lambda ordinal: prefill_setup_calls.append((ordinal, env.active))
    )

    import torch.utils.cpp_extension as cpp_ext

    monkeypatch.setattr(cpp_ext, "load", lambda **_kw: load_calls.append(env.active) or fake_mod)

    mod = esd.prepare(tmp_path, device="cuda:1")
    assert mod is fake_mod
    assert env.capture_query_devices == [1, 1]
    assert load_calls == [1]
    assert prefill_setup_calls == [(1, 1)]
    assert env.active == 0

    # Unindexed "cuda" resolves via current_device() (1 when active=1) and preserves device=None behavior.
    env.capture_query_devices.clear()
    env.active = 1
    mod2 = esd.prepare(tmp_path, device="cuda")
    assert mod2 is fake_mod
    assert env.capture_query_devices == [1]
    assert prefill_setup_calls == [(1, 1), (1, 1)]
    assert env.active == 1

    # device=None checks current device without calling prepare_persistent_prefill.
    _reset_esd(monkeypatch)
    env.capture_query_devices.clear()
    env.active = 0
    with pytest.raises(RuntimeError, match="must be compiled before graph capture"):
        esd.prepare(tmp_path, device=None)
    assert env.capture_query_devices == [0]
    assert prefill_setup_calls == [(1, 1), (1, 1)]
