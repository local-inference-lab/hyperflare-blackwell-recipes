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
    op_fallback.full_batch = 2
    op_fallback._run = lambda scratch, logits, filter_fn, *, reuses_scores=False, **kw: (
        seen.update(filter_fn=filter_fn, reuses_scores=reuses_scores) or "ok"
    )
    assert op_fallback.run({}, torch.empty((2, 2, 8))) == "ok"
    assert seen["filter_fn"] is spec_mod.filter_probabilities_out
    assert seen["reuses_scores"] is False
    seen.clear()
    assert op_fallback.run_chunk({}, torch.empty((2, 2, 8)), row_offset=0) == "ok"
    assert seen["filter_fn"] is spec_mod.filter_probabilities_out
    assert seen["reuses_scores"] is False


def test_chunk_batch_and_inplace_compact_layouts_and_dense_chunk_policy(monkeypatch):
    from hyperflare_recipes.components.parallel_draft import _dense_head_chunk_batch

    monkeypatch.setattr(speculation, "probability_filter_workspace_size", lambda rows, vocab: rows * 16)

    # Dense batch-chunked layout shrinks both probabilities and scores to chunk_batch (and filter_batch <= chunk_batch).
    chunked = PreparedSpeculativeDistributions.scratch_layout(
        256, 8, 129280, chunk_batch=64, filter_batch=8,
    )
    assert chunked["probabilities"] == ((64, 8, 129280), torch.float32)
    assert chunked["scores"] == ((8, 8, 129280), torch.float32)
    assert chunked["valid"] == ((64, 8), torch.bool)
    assert chunked["top_p_workspace"] == ((8 * 8 * 16,), torch.uint8)

    # Compact in-place layout omits probabilities completely and sizes scores to filter_batch rows.
    inplace = PreparedSpeculativeDistributions.scratch_layout(
        256, 8, 129280, compact_rows=1536, inplace_probabilities=True, filter_batch=64,
    )
    assert "probabilities" not in inplace
    assert inplace["scores"] == ((64, 129280), torch.float32)
    assert inplace["valid"] == ((256, 8), torch.bool)
    assert inplace["top_p_workspace"] == ((64 * 16,), torch.uint8)

    # Invalid combinations are rejected cleanly.
    with pytest.raises(ValueError, match="chunk_batch"):
        PreparedSpeculativeDistributions.scratch_layout(256, 8, 128, chunk_batch=60)
    with pytest.raises(ValueError, match="compact_rows"):
        PreparedSpeculativeDistributions.scratch_layout(256, 8, 128, compact_rows=128, chunk_batch=64)
    with pytest.raises(ValueError, match="inplace_probabilities"):
        PreparedSpeculativeDistributions.scratch_layout(256, 8, 128, inplace_probabilities=True)

    # Dense head chunk policy stays >= 128 rows (0-ULP bit-exact bf16_gemv.mm threshold).
    assert _dense_head_chunk_batch(256, 8) == 64   # 512 rows
    assert _dense_head_chunk_batch(128, 8) == 32   # 256 rows
    assert _dense_head_chunk_batch(256, 6) == 64   # 384 rows (D=5 / W=6)
    assert _dense_head_chunk_batch(64, 8) == 32    # 256 rows
    assert _dense_head_chunk_batch(32, 8) is None  # 256 rows total: no chunking needed
    assert _dense_head_chunk_batch(1, 8) is None


def test_inplace_distributions_prepare_no_clone_and_prepare_scores_and_chunk_broadcast_guard(monkeypatch):
    """no clone spike in __call__, prepare_scores inplace, run_chunk broadcast guard."""
    from types import SimpleNamespace

    from hyperflare_recipes.components.parallel_draft import prepare_sampling_broadcasts
    from hyperflare_recipes.components.speculation import PreparedStochasticVerification

    # PreparedStochasticVerification.run_chunk fails closed on non-local result broadcasts
    # (including opaque broadcast stubs without `.single`) and rejects non-local broadcast
    # wiring at prepare_broadcast without mutating self.broadcast.
    v = object.__new__(PreparedStochasticVerification)
    v._prepared = True
    v.broadcast = SimpleNamespace(single=False)
    v.chunk_batch = 4
    v._direct_cuda = True
    with pytest.raises(ValueError, match="broadcast"):
        v.run_chunk({}, None, None, None, row_offset=0, out=None)

    v.broadcast = object()
    with pytest.raises(ValueError, match="broadcast"):
        v.run_chunk({}, None, None, None, row_offset=0, out=None)

    v.broadcast = None
    v.output = SimpleNamespace(token_ids=torch.zeros(1, dtype=torch.int32))
    with pytest.raises(ValueError, match="broadcast"):
        prepare_sampling_broadcasts(
            (), v,
            collectives={"vocabulary_runtime": None, "coordinator": None},
            session=None, name="verify", result_runtime=object(),
        )
    assert v.broadcast is None

    # The chunked path is only selected without vocabulary/result runtimes, where the verify wiring
    # still attaches a rank-local (single) broadcast; run_chunk must accept it before and after
    # broadcast.functional().
    prepare_sampling_broadcasts((), v, collectives={"vocabulary_runtime": None, "coordinator": None},
        session=None, name="verify")
    assert v.broadcast.single is True
    assert v.broadcast.functional(session=None) is v.broadcast
    assert v.broadcast.single is True
    v.chunk_batch = None
    with pytest.raises(RuntimeError, match="requires chunk_batch"):
        v.run_chunk({}, None, None, None, row_offset=0, out=None)

    # Notes 5 & 6: PreparedSpeculativeDistributions(inplace_probabilities=True) must:
    # - pass `self.logits` directly (no `.clone()`) in `__call__()`, and
    # - resolve `scores_out = self.logits` in `prepare_scores()` instead of KeyError('probabilities').
    op = object.__new__(PreparedSpeculativeDistributions)
    op.layout = {"scores": ((4, 32), torch.float32)}
    op.scores = torch.zeros((4, 32), dtype=torch.float32)
    op.logits = torch.zeros((16, 32), dtype=torch.float32)
    op.compact_rows = 16
    op.batch = 4
    op.width = 4
    op.chunk_width = 4
    op.filter_batch = 4
    op.inplace_probabilities = True
    op.chunk_batch = None

    seen_run = {}

    def fake_run(scratch, logits, *, probabilities_out=None):
        seen_run["same_ptr"] = (probabilities_out is op.logits)
        return "ok"

    seen_scores = {}

    def fake_prepare_scores_compact(scratch, logits, *, scores_out=None):
        seen_scores["same_ptr"] = (scores_out is op.logits)
        return "scores_ok"

    op.run = fake_run
    op._prepare_scores_compact = fake_prepare_scores_compact

    assert op() == "ok"
    assert seen_run["same_ptr"] is True
    # filter_batch < row_bound fails closed; full-row filter_batch writes scores directly into self.logits.
    with pytest.raises(ValueError, match="filter_batch"):
        op.prepare_scores()
    op.filter_batch = 16
    assert op.prepare_scores() == "scores_ok"
    assert seen_scores["same_ptr"] is True


def test_finalize_staged_logprobs_duplicate_token_ids_in_interpreter():
    """Duplicate requested token_ids must not sum chosen_lp multiple times."""
    script = """
import struct
import torch
from ignition.components.completion import (
    EMITTED_COUNT_FIELD,
    LOGPROB_FIELDS,
    LOGPROB_PAIR_FIELDS,
    MAX_LOGPROB_TOKEN_IDS,
    MAX_TOP_LOGPROBS,
    VECTOR_TOKENS_FIELD,
)
from hyperflare_recipes.components.vocabulary_logprobs import _finalize_staged_logprobs

batch, width, slots_cap, out_tokens = 1, 2, 4, 2
fields = VECTOR_TOKENS_FIELD + out_tokens
records = torch.zeros((1, slots_cap, fields), dtype=torch.int64)
records[0, 2, 0] = 11  # epoch
records[0, 2, EMITTED_COUNT_FIELD] = 1
records[0, 2, VECTOR_TOKENS_FIELD] = 7  # chosen token = 7

frame = torch.tensor(0, dtype=torch.int32)
requested = torch.zeros((slots_cap,), dtype=torch.int32)
requested[2] = 1
slots = torch.tensor([2], dtype=torch.int32)
epochs = torch.tensor([11], dtype=torch.int64)
live = torch.tensor(1, dtype=torch.int32)
counts = torch.zeros((slots_cap,), dtype=torch.int32)
counts[2] = 4  # 3 duplicates of token 7 plus an unrelated NaN lane

staged = torch.zeros((batch, width, LOGPROB_FIELDS), dtype=torch.int32)
lp_bits = struct.unpack("<i", struct.pack("<f", -1.25))[0]
nan_bits = struct.unpack("<i", struct.pack("<f", float("nan")))[0]
for lane, (tid, bits) in enumerate([(7, lp_bits), (9, nan_bits), (7, lp_bits), (7, lp_bits)]):
    staged[0, 0, (1 + lane) * LOGPROB_PAIR_FIELDS] = tid
    staged[0, 0, (1 + lane) * LOGPROB_PAIR_FIELDS + 1] = bits

output = torch.zeros((1, slots_cap, out_tokens, LOGPROB_FIELDS), dtype=torch.int32)
gate = torch.tensor([1], dtype=torch.int32)
lse_out = torch.zeros((batch, width), dtype=torch.float32)
drafts = torch.tensor([[3]], dtype=torch.int32)  # does not match chosen token 7
draft_logits_out = torch.zeros((batch, width - 1), dtype=torch.float32)
hidden = torch.zeros((1, 16), dtype=torch.float32)
head_weight = torch.zeros((16, 16), dtype=torch.float32)
sample_indices = torch.zeros((batch, width), dtype=torch.int32)

_finalize_staged_logprobs[(batch, width)](
    records, frame, requested, slots, epochs, live, counts,
    staged, output, gate,
    lse_out, drafts, draft_logits_out, hidden, head_weight, sample_indices,
    WIDTH=width, SLOTS=slots_cap, FIELDS=fields,
    TOP=MAX_TOP_LOGPROBS, IDS=MAX_LOGPROB_TOKEN_IDS,
    OUTPUT_TOKENS=out_tokens, OUTPUT_FIELDS=LOGPROB_FIELDS, PAIR_FIELDS=LOGPROB_PAIR_FIELDS,
    HIDDEN_DIM=16, COMPACT_ROWS=1, HAS_PRECOMPUTED_CHOSEN=False,
)

got_tok = int(output[0, 2, 0, 0])
got_lp = struct.unpack("<f", struct.pack("<i", int(output[0, 2, 0, 1])))[0]
assert got_tok == 7, got_tok
assert abs(got_lp - (-1.25)) < 1e-6, f"expected -1.25, got {got_lp}"
"""
    repo_root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(repo_root)
    )
    proc = subprocess.run([sys.executable, "-c", script], cwd=repo_root, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_staged_logprobs_cand_tiles_preserves_trailing_vocab_tokens():
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from hyperflare_recipes.components.vocabulary_logprobs import PreparedStagedLogprobs

    comp = CompletionOutputs.allocate((2, 4, VECTOR_TOKENS_FIELD + 2), device="cpu")
    slots = torch.arange(2, dtype=torch.int32)
    epochs = torch.ones(2, dtype=torch.int64)
    live = torch.tensor([2], dtype=torch.int32)
    frame = torch.zeros((1,), dtype=torch.int32)

    for vocab, expected_tiles in ((512, 1), (961, 3), (992, 3), (129280, 270), (131072, 274)):
        slp = PreparedStagedLogprobs(comp, slots, epochs, live, frame, batch=2, width=2, vocabulary=vocab)
        assert slp.cand_tiles == expected_tiles
        covered = 512 if slp.cand_tiles == 1 else slp.cand_tiles * 480
        assert covered >= vocab

    script = """
import torch
import triton
import triton.language as tl
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from hyperflare_recipes.components import vocabulary_logprobs
from hyperflare_recipes.components.vocabulary_logprobs import PreparedStagedLogprobs

# Triton 3.8 CPU interpreter lacks unary ~ on uint32; xor 0xFFFFFFFF is bitwise identical.
@triton.jit
def _interp_sort_key(value, ids):
    bits = tl.where(value == 0., 0., value).to(tl.uint32, bitcast=True)
    ordered = tl.where((bits & 0x80000000) != 0, bits ^ 0xFFFFFFFF, bits ^ 0x80000000)
    return (ordered.to(tl.uint64) << 32) | (0xFFFFFFFF - ids.to(tl.uint32)).to(tl.uint64)

@triton.jit
def _interp_sort_pair(keys):
    ordered = (keys >> 32).to(tl.uint32)
    bits = tl.where((ordered & 0x80000000) != 0, ordered ^ 0x80000000, ordered ^ 0xFFFFFFFF)
    return (0xFFFFFFFF - (keys & 0xFFFFFFFF)).to(tl.int32), bits.to(tl.float32, bitcast=True)

vocabulary_logprobs._sort_key = _interp_sort_key
vocabulary_logprobs._sort_pair = _interp_sort_pair

for vocab in (961, 992):
    comp = CompletionOutputs.allocate((2, 2, VECTOR_TOKENS_FIELD + 2), device="cpu")
    comp.requested[0] = 1
    slots = torch.tensor([0], dtype=torch.int32)
    epochs = torch.tensor([1], dtype=torch.int64)
    live = torch.tensor([1], dtype=torch.int32)
    frame = torch.zeros((1,), dtype=torch.int32)
    slp = PreparedStagedLogprobs(comp, slots, epochs, live, frame, batch=1, width=1, vocabulary=vocab)
    logits = torch.full((1, 1, vocab), -10.0, dtype=torch.float32)
    logits[0, 0, vocab - 1] = 25.0  # trailing token inside [960, vocab) must never be dropped
    logits[0, 0, 5] = 10.0
    chosen = torch.tensor([[vocab - 1]], dtype=torch.int64)
    staged = slp.allocate_staging("cpu")
    scratch = slp.allocate_chunk_scratch("cpu")
    slp.stage_chunk(logits, chosen, 0, staged, scratch)
    top1_id = int(staged[0, 0, 2])
    top2_id = int(staged[0, 0, 4])
    assert top1_id == vocab - 1, f"vocab={vocab}: expected top-1 token {vocab - 1}, got {top1_id}"
    assert top2_id == 5, f"vocab={vocab}: expected top-2 token 5, got {top2_id}"
"""
    repo_root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(repo_root)
    )
    proc = subprocess.run([sys.executable, "-c", script], cwd=repo_root, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_prepare_scores_rejects_chunk_batch_and_run_chunk_forwards_dummy(monkeypatch):
    from hyperflare_recipes.components.speculation import (
        PreparedStochasticVerification,
        SpeculativeAcceptance,
        SpeculativeRngState,
    )

    vocab = 32
    state = _make_state(capacity=8, vocab=vocab)
    slots = torch.arange(4, dtype=torch.int32)
    epochs = torch.full((4,), 3, dtype=torch.int64)
    live = torch.tensor([4], dtype=torch.int32)
    cands = torch.zeros((4, 3), dtype=torch.int64)
    chunk_logits = torch.zeros((2, 3, vocab), dtype=torch.float32)
    dist = PreparedSpeculativeDistributions(
        chunk_logits, state, slots, epochs, live, cands, chunk_batch=2,
    )
    with pytest.raises(ValueError, match="chunk_batch"):
        dist.prepare_scores()

    # Non-functional run_chunk forwards self.dummy (and explicit dummy= override) plus sliced slots.
    op = object.__new__(PreparedStochasticVerification)
    op._prepared = True
    op._functional = False
    op._direct_cuda = True
    op.broadcast = None
    op.chunk_batch = 2
    op.batch_size = 2
    op.full_batch = 4
    op.verify_width = 3
    op.vocab_size = vocab
    op.state = state
    op.slots = slots
    op.generations = epochs
    op.live_rows = live
    op.token_limits = None
    op._has_token_limits = False
    op.draft_block_scales = None
    op.has_draft_block_scales = False
    op.draft_prob_dtype = torch.float32
    op.draft_scale_block = 128
    op.draft_scale_blocks = 1
    op.drafts = torch.zeros((4, 2), dtype=torch.int64)
    op.draft_valid = torch.ones((4, 2), dtype=torch.bool)
    op.rows = torch.arange(4)
    op.columns = torch.arange(3)
    op.rng = SpeculativeRngState.allocate("cpu", capacity=8)
    sentinel_dummy = torch.full((vocab,), 1.0 / vocab, dtype=torch.float32)
    op.dummy = sentinel_dummy
    monkeypatch.setattr(torch.library, "wrap_triton", lambda _k: type("_L", (), {"__getitem__": lambda s, g: lambda *a, **kw: None})())
    seen = {}
    op._run_direct_cuda_verify = lambda *args, **kwargs: seen.update(dummy=args[10], slots=kwargs.get("slots"))
    out = SpeculativeAcceptance.allocate(4, 3, "cpu")
    op.run_chunk(
        {},
        torch.full((4, 2, vocab), 1.0 / vocab),
        torch.full((2, 3, vocab), 1.0 / vocab),
        torch.ones((2, 3), dtype=torch.bool),
        row_offset=2,
        out=out,
    )
    assert seen["dummy"] is sentinel_dummy
    assert torch.equal(seen["slots"], slots[2:4])
