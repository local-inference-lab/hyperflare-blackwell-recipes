# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify strict transient scoping across cuBLAS handle initialization and quantized prompt scoring."""

from __future__ import annotations

from contextlib import contextmanager
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


def test_transient_storage_context_clears_cublas_workspaces_before_transient_exit():
    """transient_storage_context clears lazy cuBLAS workspaces inside the active transient block."""
    from hyperflare_recipes.components.weights import transient_storage_context

    events: list[str] = []

    class _FakeStorage:
        @contextmanager
        def transient(self):
            events.append("enter_transient")
            try:
                yield
            finally:
                events.append("assert_no_pinned_and_exit")

    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch._C, "_cuda_clearCublasWorkspaces", side_effect=lambda: events.append("clear_cublas"), create=True),
    ):
        with transient_storage_context(_FakeStorage()):
            events.append("body")

    assert events == [
        "enter_transient",
        "body",
        "clear_cublas",
        "assert_no_pinned_and_exit",
    ]

    # When CoreStorage natively implements _release_ephemeral_cublas_workspaces
    # (hyperflare-inference#948), transient_storage_context delegates directly.
    events.clear()

    class _NativeStorage(_FakeStorage):
        _release_ephemeral_cublas_workspaces = staticmethod(lambda pinned, snapshot: (True, False))

    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch._C, "_cuda_clearCublasWorkspaces", side_effect=lambda: events.append("clear_cublas"), create=True),
    ):
        with transient_storage_context(_NativeStorage()):
            events.append("body")

    assert events == [
        "enter_transient",
        "body",
        "assert_no_pinned_and_exit",
    ]


def test_prompt_scoring_forwards_workspace_to_quantized_projection(monkeypatch):
    """PreparedPromptScoring passes the supplied ScratchArena workspace to each QuantizedProjection chunk."""
    import hyperflare_recipes.components.prompt_logprobs as pl_mod

    recorded_kwargs: list[dict[str, object]] = []

    class _StubQuantizedProjection:
        def __init__(self, view, weight, out, *, session, name, **kwargs):
            recorded_kwargs.append({"name": name, "rows": view.shape[0], **kwargs})

        def functional(self, *, session):
            return lambda x: torch.zeros((x.shape[0], 128), dtype=torch.bfloat16, device=x.device)

    class _StubReduction:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, *, session):
            return lambda logits: None

    monkeypatch.setattr(pl_mod, "QuantizedProjection", _StubQuantizedProjection)
    monkeypatch.setattr(pl_mod, "PreparedPromptReduction", _StubReduction)
    monkeypatch.setattr(pl_mod, "persistent_copy", lambda t: t)

    cfg = SimpleNamespace(prompt_logprobs=True, prefill_chunk_size=192)
    buffers: dict[str, torch.Tensor] = {}
    frame = torch.zeros(1, dtype=torch.int32)
    scoring = pl_mod.PromptScoring.allocate(cfg, torch.device("cpu"), buffers, frame=frame)
    assert scoring is not None

    fake_weight = SimpleNamespace(out_features=128)
    sentinel_workspace = object()
    source = torch.zeros((192, 64), dtype=torch.bfloat16)
    fn = scoring.prepare(
        source,
        fake_weight,
        vocabulary=128,
        session=object(),
        coordinator=None,
        name="prefill192.prompt",
        workspace=sentinel_workspace,
    )
    assert callable(fn)
    assert len(recorded_kwargs) == 3
    for idx, entry in enumerate(recorded_kwargs):
        assert entry["name"] == f"prefill192.prompt.head{idx * 64}"
        assert entry["rows"] == 64
        assert entry["activation_mode"] == "auto"
        assert entry["workspace"] is sentinel_workspace


def test_quantized_projection_retains_prepare_workspace_without_retaining_benchmark_trials(monkeypatch):
    """When workspace is None, prepare_call enters retained_storage_context while benchmark_call and functional finalizers do not."""
    import hyperflare_recipes.components.linear as lin_mod
    import hyperflare_recipes.components.weights as weights_mod

    in_retained = False
    alloc_contexts: list[tuple[str, bool]] = []
    current_caller = "none"
    declared_requests = []
    finalizers = []

    @contextmanager
    def _fake_retained():
        nonlocal in_retained
        prev = in_retained
        in_retained = True
        try:
            yield
        finally:
            in_retained = prev

    class _FakePlan:
        def memory_requirements(self):
            return SimpleNamespace(scratch_nbytes=256)

        def request(self, **kwargs):
            return SimpleNamespace(**kwargs)

    monkeypatch.setattr(weights_mod, "retained_storage_context", _fake_retained)
    monkeypatch.setattr(lin_mod, "sm103_projection", SimpleNamespace(is_sm103=lambda dev: False))
    monkeypatch.setattr(lin_mod.blockscaled, "query_from_call", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(lin_mod, "replace", lambda obj, **k: obj)
    monkeypatch.setattr(lin_mod.blockscaled, "plan", lambda q: _FakePlan())
    monkeypatch.setattr(
        lin_mod.blockscaled,
        "weight_parts",
        lambda w: (
            torch.zeros((32, 16), dtype=torch.uint8),
            torch.zeros((32, 1), dtype=torch.uint8),
            None,
            False,
        ),
    )
    monkeypatch.setattr(lin_mod, "record_numeric_tensor", lambda t: None)
    monkeypatch.setattr(
        lin_mod,
        "input_factory",
        lambda *a, **k: (
            lambda: SimpleNamespace(
                source=torch.zeros((4, 32), dtype=torch.bfloat16),
                output=torch.zeros((4, 32), dtype=torch.bfloat16),
                produce=lambda: None,
            )
        ),
    )

    def _fake_scratch(ws, *, nbytes, device):
        del ws
        alloc_contexts.append((current_caller, in_retained))
        return torch.empty(nbytes, dtype=torch.uint8, device=device)

    monkeypatch.setattr(lin_mod, "scratch_storage", _fake_scratch)
    monkeypatch.setattr(lin_mod, "declare", lambda session, reqs: declared_requests.extend(reqs))
    monkeypatch.setattr(lin_mod, "register_finalizer", lambda session, fn, workspace=None: finalizers.append(fn))

    source = torch.zeros((4, 32), dtype=torch.bfloat16)
    output = torch.zeros((4, 32), dtype=torch.bfloat16)
    fake_weight = SimpleNamespace(in_features=32, out_features=32, recipe="mxfp8")
    session = SimpleNamespace(device=torch.device("cpu"))

    proj = lin_mod.QuantizedProjection(
        source,
        fake_weight,
        output,
        session=session,
        name="test_proj",
        workspace=None,
    )
    assert len(declared_requests) == 1
    req = declared_requests[0]
    state = SimpleNamespace(required_workspace=256, run=lambda *a, **k: None)

    current_caller = "benchmark_call"
    req.benchmark_call(state)
    current_caller = "prepare_call"
    req.prepare_call(state)

    # Functional transition sets self.output = None; running finalizers must not allocate a retained buffer.
    proj.functional(session=session)
    current_caller = "finalizers_after_functional"
    for fn in list(finalizers):
        fn()

    assert alloc_contexts == [
        ("benchmark_call", False),
        ("prepare_call", True),
    ]
    assert proj.workspace is None
    assert proj.workspace_nbytes == 256


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="explicit CUDA assignment required",
)
def test_cublas_and_mxfp8_prompt_scoring_exit_strict_transient_cleanly():
    """cuBLAS matmul and MXFP8 PromptScoring exit strict CoreStorage.transient() with zero pinned blocks."""
    script = """
from types import SimpleNamespace
import torch
from b12x.gemm.blockscaled import pack_weight
from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession
from hyperflare_recipes.components.prompt_logprobs import PromptScoring
from hyperflare_recipes.components.weights import transient_storage_context

device = torch.device("cuda", 0)
torch.cuda.set_device(device)
storage = CoreStorage(device=0)
try:
    with storage:
        # 0. Negative control: retaining a live tensor inside strict CoreStorage.transient() raises.
        leaked = []
        failed_as_expected = False
        try:
            with storage.transient():
                leaked.append(torch.empty(4096, dtype=torch.uint8, device=device))
        except RuntimeError as exc:
            assert "pinned allocation" in str(exc)
            failed_as_expected = True
        finally:
            leaked.clear()
        assert failed_as_expected

        # 1. Lazy 32 MiB cuBLAS handle workspace inside transient_storage_context exits cleanly.
        lhs = torch.randn((64, 64), dtype=torch.bfloat16, device=device)
        rhs = torch.randn((64, 64), dtype=torch.bfloat16, device=device)
        with transient_storage_context(storage):
            prod = torch.mm(lhs, rhs)
            del prod

        # 2. MXFP8 PromptScoring with shared ScratchArena AND with workspace=None both exit strict
        # transient_storage_context cleanly during session.tune() and produce identical outputs.
        torch.manual_seed(0)
        raw_head = torch.randn((256, 128), dtype=torch.bfloat16, device=device) * 0.02
        mx_rows = quantize_mxfp8_rows_torch(raw_head)
        scales_u8 = mx_rows.scale_rows.view(torch.uint8).reshape(256, -1)
        mxfp8_head = pack_weight(mx_rows.values, scales_u8, recipe="mxfp8", allocate=persistent_empty)
        del raw_head, mx_rows, scales_u8

        shared_source = torch.randn((128, 128), dtype=torch.bfloat16, device=device)
        results = {}
        for use_arena in (True, False):
            cfg = SimpleNamespace(prompt_logprobs=True, prefill_chunk_size=128)
            buffers = {}
            frame = torch.zeros(1, dtype=torch.int32, device=device)
            scoring = PromptScoring.allocate(cfg, device, buffers, frame=frame)
            arena = ScratchArena(device) if use_arena else None
            session = RecordedPreparationSession(
                device=device,
                checkpoint=f"strict-prompt-scoring-{use_arena}",
                workload_schema="strict-prompt-scoring-test",
                numerical_policy="default",
                autotune_effort="off",
                benchmark_storage=storage,
            )
            with session:
                op = scoring.prepare(
                    shared_source,
                    mxfp8_head,
                    vocabulary=256,
                    session=session,
                    coordinator=None,
                    name=f"prefill128.prompt.{use_arena}",
                    workspace=arena,
                )
                if arena is not None:
                    session.register_scratch(arena)
                with transient_storage_context(storage):
                    session.tune(show_progress=False)
                if arena is not None:
                    arena.release_preparation()
            scoring.outputs.targets.copy_(torch.arange(128, dtype=torch.int32, device=device))
            op(shared_source)
            torch.cuda.synchronize(device)
            assert torch.isfinite(scoring.outputs.values[0, :, 1].view(torch.float32)).all()
            results[use_arena] = scoring.outputs.values.clone()
        assert torch.equal(results[True], results[False])
finally:
    storage.close()
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=90)
