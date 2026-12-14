# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from hyperflare_recipes.components import speculation
from hyperflare_recipes.components.speculation import PreparedSpeculativeDistributions
from ignition.components.sampling import DeviceRequestState, RUNNING


def _make_state(capacity: int, vocab: int) -> DeviceRequestState:
    state = DeviceRequestState.allocate(torch.device("cpu"), vocab_size=vocab, capacity=capacity)
    state.status.fill_(RUNNING)
    state.generation.fill_(3)
    state.top_k.fill_(vocab)
    state.parameters[:, 0] = 1.0  # temperature
    state.parameters[:, 1] = 1.0  # top_p
    state.parameters[:, 2] = 0.0  # min_p
    state.parameters[:, 3] = 1.0  # repetition_penalty
    state.parameters[:, 4] = 0.0  # presence_penalty
    state.parameters[:, 5] = 0.0  # frequency_penalty
    return state


def test_filter_batch_layout_validation_and_shrink(monkeypatch):
    monkeypatch.setattr(speculation, "probability_filter_workspace_size", lambda rows, vocab: rows * 16)
    full = PreparedSpeculativeDistributions.scratch_layout(128, 8, 128)
    chunked = PreparedSpeculativeDistributions.scratch_layout(128, 8, 128, filter_batch=32)
    assert full["scores"] == ((128, 8, 128), torch.float32)
    assert chunked["scores"] == ((32, 8, 128), torch.float32)
    assert chunked["probabilities"] == full["probabilities"]
    assert chunked["top_p_workspace"] == ((32 * 8 * 16,), torch.uint8)

    with pytest.raises(ValueError, match="filter_batch must be a positive integer"):
        PreparedSpeculativeDistributions.scratch_layout(8, 4, 64, filter_batch=0)
    with pytest.raises(ValueError, match="cannot both slice below full geometry"):
        PreparedSpeculativeDistributions.scratch_layout(8, 4, 64, chunk_width=2, filter_batch=4)


@pytest.mark.parametrize("reuses_scores", [True, False])
def test_filter_batch_matches_full_batch_with_tail_slice(monkeypatch, reuses_scores):
    monkeypatch.setattr(speculation, "probability_filter_workspace_size", lambda rows, vocab: max(64, rows * 16))
    batch, width, vocab = 8, 4, 32
    torch.manual_seed(42)
    logits = torch.randn((batch, width, vocab), dtype=torch.float32)
    state = _make_state(capacity=16, vocab=vocab)
    slots = torch.arange(batch, dtype=torch.int32)
    generations = torch.full((batch,), 3, dtype=torch.int64)
    live_rows = torch.tensor([batch], dtype=torch.int32)
    candidates = torch.zeros((batch, width), dtype=torch.int64)

    def fake_filter(scores_flat, top_k, top_p, row_states, softmax_ws, out_flat, top_p_ws):
        probs = torch.softmax(scores_flat, dim=-1)
        if reuses_scores:
            scores_flat.copy_(probs)
            # Poison out_flat so reading the wrong plane fails deterministically.
            out_flat.fill_(float("nan"))
        else:
            out_flat.copy_(probs)
            # Poison scores_flat so reading the wrong plane fails deterministically.
            scores_flat.fill_(float("nan"))

    def run_case(filter_batch):
        op = PreparedSpeculativeDistributions(
            logits.clone(), state, slots, generations, live_rows, candidates,
            filter_batch=filter_batch,
        )
        op._prepared = True
        op.library_scratch = (torch.zeros(64, dtype=torch.uint8), torch.zeros(64, dtype=torch.uint8))
        calls = []
        orig_prepare = op._prepare_scores

        def counted_prepare(*args, **kwargs):
            calls.append(kwargs.get("scores_out") is not None)
            return orig_prepare(*args, **kwargs)

        monkeypatch.setattr(op, "_prepare_scores", counted_prepare)
        chunk_rows = []

        def counted_filter(scores_flat, *rest):
            chunk_rows.append(scores_flat.shape[0])
            return fake_filter(scores_flat, *rest)

        monkeypatch.setattr(
            op.normalization,
            "run",
            lambda src, params, dst, valid: dst.copy_(
                torch.where(valid[:, :, None], src / src.sum(dim=-1, keepdim=True), 0.0)
            ),
        )
        scratch = {name: getattr(op, name) for name in op.layout}
        out = op._run(scratch, logits.clone(), counted_filter, reuses_scores=reuses_scores)
        return out.clone(), calls, chunk_rows

    ref, ref_calls, ref_chunks = run_case(None)
    got, got_calls, got_chunks = run_case(3)
    assert ref_calls == [False]
    assert got_calls == [True]
    assert ref_chunks == [batch * width]
    assert got_chunks == [3 * width, 3 * width, 2 * width]
    assert torch.equal(got, ref)


def test_tiled_markov_row_live_across_tile_boundary_in_interpreter():
    script = """
import torch
import triton
import triton.language as tl
from hyperflare_recipes.components.markov_sampling import _row_live

@triton.jit
def _probe(Slots, Generations, LiveRows, Generation, Status, Out,
           CAPACITY: tl.constexpr, BATCH: tl.constexpr, RUNNING: tl.constexpr):
    row = tl.program_id(0)
    live = _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
    tl.store(Out + row, live.to(tl.int32))

batch, cap, running = 130, 256, 1
slots = torch.arange(batch, dtype=torch.int32)
slots[70] = 5    # duplicate across 64-row tile boundary
slots[129] = 5   # past live_rows (ignored)
slots[10] = 2
generation = torch.full((cap,), 9, dtype=torch.int64)
req_gen = torch.full((batch,), 9, dtype=torch.int64)
req_gen[10] = 8  # stale generation (ignored)
status = torch.full((cap,), running, dtype=torch.int32)
live_rows = torch.tensor(129, dtype=torch.int32)
out = torch.empty(batch, dtype=torch.int32)
_probe[(batch,)](slots, req_gen, live_rows, generation, status, out, CAPACITY=cap, BATCH=batch, RUNNING=running)
assert int(out[5]) == 0
assert int(out[70]) == 0
assert int(out[2]) == 1
assert int(out[10]) == 0
assert int(out[12]) == 1
assert int(out[128]) == 1
assert int(out[129]) == 0
"""
    repo_root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(repo_root)
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_prepare_scores_rejects_filter_batch_below_row_bound(monkeypatch):
    monkeypatch.setattr(speculation, "probability_filter_workspace_size", lambda rows, vocab: max(64, rows * 16))
    batch, width, vocab = 8, 4, 32
    state = _make_state(capacity=16, vocab=vocab)
    slots = torch.arange(batch, dtype=torch.int32)
    generations = torch.full((batch,), 3, dtype=torch.int64)
    live_rows = torch.tensor([batch], dtype=torch.int32)
    candidates = torch.zeros((batch, width), dtype=torch.int64)

    dense_op = PreparedSpeculativeDistributions(
        torch.randn((batch, width, vocab), dtype=torch.float32),
        state, slots, generations, live_rows, candidates,
        filter_batch=3,
    )
    with pytest.raises(ValueError, match="prepare_scores\\(\\) is not supported when filter_batch < row_bound"):
        dense_op.prepare_scores()

    compact_rows = 6
    token_requests = torch.tensor([0, 0, 1, 1, 2, 3], dtype=torch.int64)
    qsl = torch.tensor([0, 2, 4, 5, 6, 6, 6, 6, 6], dtype=torch.int32)
    sample_indices = torch.zeros((batch * width,), dtype=torch.int64)
    sample_limits = torch.tensor([2, 2, 1, 1, 0, 0, 0, 0], dtype=torch.int32)
    compact_op = PreparedSpeculativeDistributions(
        torch.randn((compact_rows, vocab), dtype=torch.float32),
        state, slots, generations, live_rows, candidates,
        filter_batch=4,
        compact_batch=batch, compact_width=width,
        token_requests=token_requests, query_start_loc=qsl,
        sample_indices=sample_indices, sample_limits=sample_limits,
    )
    with pytest.raises(ValueError, match="prepare_scores\\(\\) is not supported when filter_batch < row_bound"):
        compact_op.prepare_scores()


def test_filter_probabilities_reuse_capability_resolved_once_and_dispatches_both_paths(monkeypatch):
    """Capability is resolved once in prepare(), checks all 3 ops, honors dynamic device_support_pdl, and dispatches cleanly."""
    from types import SimpleNamespace
    from flashinfer import sampling as fi_sampling
    from ignition.components import flashinfer_sampling
    from hyperflare_recipes.components import speculation as spec_mod

    monkeypatch.setattr(spec_mod, "probability_filter_workspace_size", lambda rows, vocab: max(64, rows * 16))
    probe_calls = 0

    def _fake_get_sampling_module():
        nonlocal probe_calls
        probe_calls += 1
        return SimpleNamespace(softmax=lambda workspace, tensor, *a: torch.empty_like(tensor))

    monkeypatch.setattr(fi_sampling, "get_sampling_module", _fake_get_sampling_module)
    assert spec_mod._supports_flashinfer_reuse_out(torch.device("cpu")) is False
    assert probe_calls == 0

    # Verify all three private FlashInfer ops must be present on torch.ops.flashinfer.
    fake_ops = SimpleNamespace(top_k_mask_logits_out=object(), top_p_renorm_probs_out=object())
    monkeypatch.setattr(torch.ops, "flashinfer", fake_ops, raising=False)
    assert spec_mod._supports_flashinfer_reuse_out(torch.device("cuda")) is False
    assert probe_calls == 1

    fake_ops.softmax_out = object()
    assert spec_mod._supports_flashinfer_reuse_out(torch.device("cuda")) is True
    assert probe_calls == 2

    del fake_ops.top_k_mask_logits_out
    assert spec_mod._supports_flashinfer_reuse_out(torch.device("cuda")) is False
    assert probe_calls == 3

    # Exercise the real _filter_probabilities_reuse_out path end-to-end with stubbed ops
    # and verify dynamic lookup of ignition.components.flashinfer_sampling.device_support_pdl.
    pdl_seen = []
    monkeypatch.setattr(flashinfer_sampling, "device_support_pdl", lambda dev: pdl_seen.append(dev) or False)

    def _stub_topk(src, dst, top_k, _val, _row_states):
        dst.copy_(src)

    def _stub_softmax(_ws, src, dst, _temp_arr, _temp_val, enable_pdl):
        assert enable_pdl is False
        # Write intermediate softmax into dst (out_flat) and poison src so top_p must read dst.
        probs = torch.softmax(src, dim=-1)
        dst.copy_(probs)
        src.fill_(float("nan"))

    def _stub_topp(src, dst, _top_p, _min_p, _det, _ws):
        # Write final normalized output back into dst (scores_flat) and poison src (out_flat).
        dst.copy_(src)
        src.fill_(float("nan"))

    monkeypatch.setattr(
        torch.ops,
        "flashinfer",
        SimpleNamespace(
            top_k_mask_logits_out=_stub_topk,
            softmax_out=_stub_softmax,
            top_p_renorm_probs_out=_stub_topp,
        ),
        raising=False,
    )

    batch, width, vocab = 4, 3, 16
    torch.manual_seed(7)
    logits = torch.randn((batch, width, vocab), dtype=torch.float32)
    state = _make_state(capacity=8, vocab=vocab)
    slots = torch.arange(batch, dtype=torch.int32)
    generations = torch.full((batch,), 3, dtype=torch.int64)
    live_rows = torch.tensor([batch], dtype=torch.int32)
    candidates = torch.zeros((batch, width), dtype=torch.int64)

    op = PreparedSpeculativeDistributions(
        logits.clone(), state, slots, generations, live_rows, candidates,
        filter_batch=2,
    )
    op._prepared = True
    op._use_reuse_filter = True
    op.library_scratch = (torch.zeros(64, dtype=torch.uint8), torch.zeros(64, dtype=torch.uint8))
    monkeypatch.setattr(
        op.normalization,
        "run",
        lambda src, params, dst, valid: dst.copy_(
            torch.where(valid[:, :, None], src / src.sum(dim=-1, keepdim=True), 0.0)
        ),
    )

    # run() must NOT call get_sampling_module() or _supports_flashinfer_reuse_out().
    monkeypatch.setattr(
        spec_mod,
        "_supports_flashinfer_reuse_out",
        lambda _dev: (_ for _ in ()).throw(AssertionError("run() must not re-probe FlashInfer capability")),
    )
    probe_before = probe_calls
    scratch = {name: getattr(op, name) for name in op.layout}
    out = op.run(scratch, logits.clone())
    assert probe_calls == probe_before
    assert len(pdl_seen) == 2  # 4 batch rows / filter_batch 2 -> 2 chunks
    assert not torch.isnan(out).any()
    torch.testing.assert_close(out, torch.softmax(logits, dim=-1))

    # Fallback path (_use_reuse_filter=False) dispatches to filter_probabilities_out without probing.
    seen = {}
    op_fallback = object.__new__(spec_mod.PreparedSpeculativeDistributions)
    op_fallback._use_reuse_filter = False
    op_fallback._run = lambda scratch, logits, filter_fn, *, reuses_scores=False, **kw: (
        seen.update(filter_fn=filter_fn, reuses_scores=reuses_scores) or "ok"
    )
    assert op_fallback.run({}, torch.empty((2, 2, 8))) == "ok"
    assert seen["filter_fn"] is spec_mod.filter_probabilities_out
    assert seen["reuses_scores"] is False
