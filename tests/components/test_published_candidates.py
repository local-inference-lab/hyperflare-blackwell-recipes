# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU lifecycle and schema tests for PublishedCandidateStorage."""

from __future__ import annotations

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components import published_candidates as pc


@pytest.mark.parametrize("exc_type", [RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize("fail_target", ["zeros", "zeros_like"])
def test_published_candidate_storage_does_not_leak_shared_pages_on_local_alloc_failure(
    monkeypatch, exc_type, fail_target
):
    shared_calls = []

    class _FakeSharedPages:
        def __init__(self, group, device, nbytes, *, ipc):
            shared_calls.append((group, device, nbytes, ipc))

        def close(self):
            raise AssertionError("SharedPages.close must not be called when SharedPages was not constructed")

    monkeypatch.setattr(pc, "SharedPages", _FakeSharedPages)
    real_fn = getattr(torch, fail_target)

    def _boom(*args, **kwargs):
        raise exc_type(f"injected {fail_target} failure")

    monkeypatch.setattr(torch, fail_target, _boom)
    try:
        with pytest.raises(exc_type, match=f"injected {fail_target} failure"):
            pc.PublishedCandidateStorage("group", torch.device("cpu"), 8, 16, ipc="ipc")
    finally:
        monkeypatch.setattr(torch, fail_target, real_fn)

    assert shared_calls == []


def test_published_candidate_storage_close_is_idempotent_and_retries_after_failure(monkeypatch):
    close_attempts = 0
    fail_first = True

    class _FakeSharedPages:
        def __init__(self, group, device, nbytes, *, ipc):
            self.group = group
            self.device = device
            self.nbytes = nbytes
            self.ipc = ipc

        def close(self):
            nonlocal close_attempts, fail_first
            close_attempts += 1
            if fail_first:
                fail_first = False
                raise RuntimeError("transient IPC unmap error")

    monkeypatch.setattr(pc, "SharedPages", _FakeSharedPages)
    storage = pc.PublishedCandidateStorage("group", torch.device("cpu"), 8, 16, ipc="ipc")
    assert storage.pages.nbytes == 8 * 16 * 8
    assert storage.zero.shape == (1, 8)
    assert storage.zero.dtype == torch.bfloat16
    assert storage.ready.shape == (1, 8)
    assert storage.ready.dtype == torch.bfloat16

    # A failing close must propagate and leave the storage retryable.
    with pytest.raises(RuntimeError, match="transient IPC unmap error"):
        storage.close()
    assert close_attempts == 1

    # Retry succeeds, and subsequent calls become idempotent no-ops.
    storage.close()
    assert close_attempts == 2
    storage.close()
    storage.close()
    assert close_attempts == 2


def test_publish_candidate_rows_schema_and_fake_tensor_tracing():
    schema = torch.ops.flare.publish_candidate_rows.default._schema
    mutated = {arg.name for arg in schema.arguments if arg.alias_info is not None and arg.alias_info.is_write}
    readonly = {arg.name for arg in schema.arguments if arg.alias_info is None or not arg.alias_info.is_write}
    assert mutated == {"stage", "ready"}
    assert readonly == {"packed", "zero", "dependencies", "handle"}

    with FakeTensorMode():
        packed = torch.empty((4, 16, 2), dtype=torch.float32)
        stage = torch.empty((4 * 16 * 8,), dtype=torch.uint8)
        zero = torch.empty((1, 8), dtype=torch.bfloat16)
        ready = torch.empty((1, 8), dtype=torch.bfloat16)
        pc._publish(packed, stage, zero, ready, [], 0)
