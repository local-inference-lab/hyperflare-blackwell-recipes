# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and Triton-interpreter contract tests for vocabulary_sampling."""

from __future__ import annotations

from functools import partial
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch


def _fake_request_state(batch: int, vocab: int, *, grammar_delivery=None):
    from ignition.components.sampling import DeviceRequestState, RUNNING

    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=max(batch, 4))
    state.status.fill_(RUNNING)
    state.generation.fill_(7)
    state.seed[:batch].copy_(torch.arange(batch, dtype=torch.int64) + 1001)
    state.parameters[:batch].copy_(torch.tensor([0.8, 1.0, 0.0, 1.0, 0.0, 0.0]))
    state.top_k.fill_(-1)
    if grammar_delivery is not None:
        state.grammar_delivery = grammar_delivery
    return state


def _stub_prepare_triton(kernel, args, grid, **options):
    return SimpleNamespace(kernel=kernel, compiled=object(), args=args, grid=grid, options=options)


def test_grammar_delivery_opt_out_validation_and_stride(monkeypatch):
    from hyperflare_recipes.components import vocabulary_sampling as vs
    import ignition.components.grammar_delivery as gd_mod

    batch, width, vocab = 2, 3, 64
    # Stride > shape[1] verifies ASYNC_MASK_WORDS reads masks.stride(0), not masks.shape[1].
    padded_masks = torch.full((batch * width, 4), -1, dtype=torch.int32)
    strided_masks = padded_masks[:, :2]
    assert strided_masks.shape == (batch * width, 2) and strided_masks.stride(0) == 4
    gd = SimpleNamespace(
        row_mask_index=torch.full((batch * width,), -1, dtype=torch.int32),
        masks=strided_masks,
        mask_words=2,
        max_packed_rows=batch * width,
        ready=SimpleNamespace(cuda_event=12345),
        timings=None,
        readiness_interval=None,
    )
    waits: list[object] = []

    class _FakeGrammarWait:
        def __init__(self, state):
            self.state = state

        def __call__(self, source):
            waits.append((self.state, source))

    monkeypatch.setattr(gd_mod, "PreparedGrammarWait", _FakeGrammarWait)
    monkeypatch.setattr(vs, "prepare_triton", _stub_prepare_triton)

    state = _fake_request_state(batch, vocab, grammar_delivery=gd)
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    drafts = torch.zeros((batch, width - 1), dtype=torch.int64)
    logits = torch.zeros((batch, width, vocab), dtype=torch.float32)
    probs = torch.empty_like(logits)
    valid = torch.empty((batch, width), dtype=torch.bool)

    target = vs.PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, gens, live, drafts,
        start=0, runtime=None, session=None, coordinator=None, name="gd.target",
    )
    assert target.grammar_delivery is gd
    assert isinstance(target._grammar_wait, _FakeGrammarWait)
    target.prepare()
    assert target.steps[0][0].options["ASYNC_MASK_WORDS"] == 4

    # Verify _grammar_wait fires before _score_tiles on CUDA-typed logits.
    events: list[str] = []

    class _RecordingWait:
        def __call__(self, source):
            events.append("wait")

    target._grammar_wait = _RecordingWait()
    fake_cuda_logits = SimpleNamespace(
        device=SimpleNamespace(type="cuda"),
        stride=lambda dim: logits.stride(dim),
        shape=logits.shape,
    )
    monkeypatch.setattr(vs, "_launch_op", lambda op, args: events.append(op.kernel.__name__))
    monkeypatch.setattr(vs, "_call_exchange", lambda ex, pkt, output=None, gate=None: output)
    target.logits = fake_cuda_logits
    target()
    assert events[0] == "wait" and events[1] == "_score_tiles"
    events.clear()
    target.functional()
    monkeypatch.setattr(
        target,
        "_allocate_scratch",
        lambda _dev: {k: torch.empty(shape, dtype=dtype) for k, (shape, dtype) in target.scratch_spec.items()},
    )
    target.run(fake_cuda_logits, drafts, probabilities=probs, valid=valid)
    assert events[0] == "wait" and events[1] == "_score_tiles"

    # Proposal mode opts out of state.grammar_delivery automatically.
    prop_logits = torch.zeros((batch, width - 1, vocab), dtype=torch.float32)
    prop_probs = torch.empty_like(prop_logits)
    prop_valid = torch.empty((batch, width - 1), dtype=torch.bool)
    proposal = vs.PreparedVocabularySoftmax(
        prop_logits, prop_probs, prop_valid, state, slots, gens, live, drafts,
        start=0, runtime=None, session=None, coordinator=None, name="gd.proposal",
        seeds=torch.zeros(batch, dtype=torch.int64),
        offsets=torch.zeros(batch, dtype=torch.int64),
        tokens=drafts,
    )
    assert proposal.grammar_delivery is None
    assert proposal._grammar_wait is None

    # Undersized mask_words is rejected.
    bad_gd = SimpleNamespace(
        row_mask_index=gd.row_mask_index,
        masks=padded_masks[:, :1],
        mask_words=1,
        max_packed_rows=gd.max_packed_rows,
        ready=gd.ready,
        timings=None,
        readiness_interval=None,
    )
    with pytest.raises(ValueError, match="mask_words"):
        vs.PreparedVocabularySoftmax(
            logits, probs, valid, state, slots, gens, live, drafts,
            start=0, runtime=None, session=None, coordinator=None, name="gd.bad",
            grammar_delivery=bad_gd,
        )


def test_gather_gating_options_purity_feature_combos_and_verification_attrs(monkeypatch):
    from hyperflare_recipes.components import vocabulary_sampling as vs
    from hyperflare_recipes.components.speculation import SpeculativeRngState

    created_gathers: list[dict] = []

    class _FakeAllGather:
        def __init__(self, source, output, *, runtime, session, coordinator, name, has_gate=False):
            self.gated = bool(has_gate)
            self.name = name
            self.functional_called = False
            created_gathers.append(dict(name=name, has_gate=has_gate))

        def functional(self, *, session=None):
            self.functional_called = True
            return self

    monkeypatch.setattr(vs, "PreparedAllGather", _FakeAllGather)
    monkeypatch.setattr(vs, "prepare_triton", _stub_prepare_triton)

    batch, depth, vocab, rank = 4, 3, 64, 64
    width = depth + 1
    runtime = SimpleNamespace(world_size=2)
    state = _fake_request_state(batch, vocab)
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    drafts = torch.zeros((batch, depth), dtype=torch.int64)
    limits = torch.full((batch,), width, dtype=torch.int32)
    pending = torch.zeros(batch, dtype=torch.int64)
    seeds = torch.arange(batch, dtype=torch.int64)
    offsets = torch.zeros(batch, dtype=torch.int64)
    emb = torch.zeros((vocab, rank), dtype=torch.bfloat16)
    head = torch.zeros((vocab // 2, rank), dtype=torch.bfloat16)

    q_logits = torch.zeros((batch, depth, vocab // 2), dtype=torch.bfloat16)
    q_probs = torch.empty((batch, depth, vocab // 2), dtype=torch.float32)
    q_valid = torch.empty((batch, depth), dtype=torch.bool)
    p_logits = torch.zeros((batch, width, vocab // 2), dtype=torch.float32)
    p_probs = torch.empty((batch, width, vocab // 2), dtype=torch.float32)
    p_valid = torch.empty((batch, width), dtype=torch.bool)

    # Proposal with step gating -> gather.gated is True, scratch["step_gates"] present, no tensors in options.
    prop = vs.PreparedVocabularySoftmax(
        q_logits, q_probs, q_valid, state, slots, gens, live, drafts,
        start=0, runtime=runtime, session=None, coordinator=None, name="prop",
        embedding=emb, head=head, pending=pending, seeds=seeds, offsets=offsets,
        tokens=drafts, token_limits=limits, stage_rows=True,
    )
    assert prop.step_gated and prop.gather.gated
    assert "step_gates" in prop.scratch
    prop.prepare()
    for step_ops in prop.steps:
        for op in step_ops:
            if op is not None:
                assert not any(isinstance(v, torch.Tensor) for v in op.options.values())
    for op in (*prop._extract_ops, prop._batched_finish_op, prop._gate_prep_op, prop._stage_pending_op):
        assert op is not None
        assert not any(isinstance(v, torch.Tensor) for v in op.options.values())

    # Unfiltered target -> gather.gated is False; filtered target -> gather.gated is True.
    tgt_plain = vs.PreparedVocabularySoftmax(
        p_logits, p_probs, p_valid, state, slots, gens, live, drafts,
        start=0, runtime=runtime, session=None, coordinator=None, name="tgt.plain",
        token_limits=limits,
    )
    assert not tgt_plain.step_gated and not tgt_plain.gather.gated
    tgt_filt = vs.PreparedVocabularySoftmax(
        p_logits, p_probs, p_valid, state, slots, gens, live, drafts,
        start=0, runtime=runtime, session=None, coordinator=None, name="tgt.filt",
        apply_filters=True, token_limits=limits,
    )
    assert tgt_filt.gather.gated

    # Deferred Markov without stage_rows skips _extract_ops compilation.
    q_ns = torch.empty((batch, depth, vs.NORM_STATS_WORDS), dtype=torch.float32)
    prop_def = vs.PreparedVocabularySoftmax(
        q_logits, q_probs, q_valid, state, slots, gens, live, drafts,
        start=0, runtime=None, session=None, coordinator=None, name="prop.def",
        embedding=emb, head=head, pending=pending, seeds=seeds, offsets=offsets,
        tokens=drafts, norm_stats=q_ns, stage_rows=False,
    )
    assert prop_def.use_batched_markov and not prop_def.batched_finish
    prop_def.prepare()
    assert prop_def._extract_ops == ()

    # Batched Markov disabled when raw_lse, apply_filters, or sample_indices is active.
    prop_raw = vs.PreparedVocabularySoftmax(
        q_logits, q_probs, q_valid, state, slots, gens, live, drafts,
        start=0, runtime=None, session=None, coordinator=None, name="prop.raw",
        embedding=emb, head=head, pending=pending, seeds=seeds, offsets=offsets,
        tokens=drafts, raw_lse=torch.empty((batch, depth)),
    )
    assert not prop_raw.use_batched_markov and not prop_raw.batched_finish
    prop_filt = vs.PreparedVocabularySoftmax(
        q_logits, q_probs, q_valid, state, slots, gens, live, drafts,
        start=0, runtime=None, session=None, coordinator=None, name="prop.filt",
        embedding=emb, head=head, pending=pending, seeds=seeds, offsets=offsets,
        tokens=drafts, apply_filters=True,
    )
    assert not prop_filt.use_batched_markov and not prop_filt.batched_finish

    # active_steps == 0 prepare() is idempotent and functional() succeeds.
    prop_zero = vs.PreparedVocabularySoftmax(
        q_logits, q_probs, q_valid, state, slots, gens, live, drafts,
        start=0, runtime=None, session=None, coordinator=None, name="prop.zero",
        seeds=seeds, offsets=offsets, tokens=drafts, active_steps=0,
    )
    calls = 0

    def _counting_prepare(kernel, args, grid, **options):
        nonlocal calls
        calls += 1
        return _stub_prepare_triton(kernel, args, grid, **options)

    monkeypatch.setattr(vs, "prepare_triton", _counting_prepare)
    prop_zero.prepare()
    prop_zero.prepare()
    assert prop_zero._prepared and calls == 0
    prop_zero.functional()

    # width == 1 proposal with token_limits prepares _gate_prep_op so raw JIT is never needed.
    w1_logits = torch.zeros((batch, 1, vocab // 2), dtype=torch.float32)
    w1_probs = torch.empty_like(w1_logits)
    w1_valid = torch.empty((batch, 1), dtype=torch.bool)
    w1_drafts = torch.zeros((batch, 1), dtype=torch.int64)
    prop_w1 = vs.PreparedVocabularySoftmax(
        w1_logits, w1_probs, w1_valid, state, slots, gens, live, w1_drafts,
        start=0, runtime=None, session=None, coordinator=None, name="prop.w1",
        seeds=seeds, offsets=offsets, tokens=w1_drafts, token_limits=limits,
    )
    assert not prop_w1.step_gated
    prop_w1.prepare()
    assert prop_w1._gate_prep_op is not None

    # PreparedVocabularyBlockVerification exposes kernels, summary_words, selected_summary,
    # pure options, and clears op.args on functional().
    rng = SpeculativeRngState.allocate("cpu", capacity=max(batch, 4))
    verify = vs.PreparedVocabularyBlockVerification(
        q_probs, drafts, p_probs, state, slots, gens, live,
        start=0, runtime=runtime, session=None, coordinator=None, name="verify",
        rng=rng, draft_valid=q_valid, target_valid=p_valid, token_limits=limits,
    )
    assert verify.summary_words == vs.verification_summary_words(width)
    assert "selected_summary" in verify.scratch
    verify.prepare()
    assert len(verify.kernels) == 5
    assert verify.kernels[2] is verify._corr_op
    for op in verify.kernels:
        assert not any(isinstance(v, torch.Tensor) for v in op.options.values())
    verify.functional()
    for op in verify.kernels:
        assert op.args == ()
    prop.functional()
    for step_ops in prop.steps:
        for op in step_ops:
            if op is not None:
                assert op.args == ()


def test_cuda_persistent_allocator_signatures(monkeypatch):
    from hyperflare_recipes.components import vocabulary_sampling as vs
    from hyperflare_recipes.components.speculation import SpeculativeAcceptance, SpeculativeRngState

    fake_cuda = SimpleNamespace(type="cuda", index=0)
    copy_calls: list[tuple[object, object]] = []
    zeros_calls: list[tuple[tuple[int, ...], torch.dtype, object]] = []

    class _FakeCudaTensor:
        def __init__(self, shape, dtype, device=fake_cuda):
            self.shape = tuple(shape)
            self.dtype = dtype
            self.device = device
            self.ndim = len(self.shape)

        def stride(self, dim):
            s = 1
            for d in reversed(self.shape[dim + 1:]):
                s *= d
            return s

    def _strict_persistent_copy(tensor, *, alignment=256, preserve_host: bool = False):
        assert getattr(tensor, "device", None) is fake_cuda
        copy_calls.append((tensor, (alignment, preserve_host)))
        return tensor

    def _strict_persistent_zeros(shape, dtype, device, *, stride=None, alignment=256):
        assert device is fake_cuda
        zeros_calls.append((tuple(shape), dtype, device))
        return _FakeCudaTensor(shape, dtype, device)

    orig_tensor = torch.tensor
    orig_ones = torch.ones

    def _intercept_tensor(data, *args, **kwargs):
        if kwargs.get("device") is fake_cuda:
            return _FakeCudaTensor((len(data),), kwargs.get("dtype", torch.int32), fake_cuda)
        return orig_tensor(data, *args, **kwargs)

    def _intercept_ones(size, *args, **kwargs):
        if kwargs.get("device") is fake_cuda:
            return _FakeCudaTensor(size, kwargs.get("dtype", torch.int32), fake_cuda)
        return orig_ones(size, *args, **kwargs)

    def _fake_bind_scratch(spec, *, device, workspace=None):
        assert device is fake_cuda
        return {k: _FakeCudaTensor(shape, dtype, fake_cuda) for k, (shape, dtype) in spec.items()}

    monkeypatch.setattr(vs, "persistent_copy", _strict_persistent_copy)
    monkeypatch.setattr(vs, "persistent_zeros", _strict_persistent_zeros)
    monkeypatch.setattr(vs, "bind_scratch", _fake_bind_scratch)
    monkeypatch.setattr(torch, "tensor", _intercept_tensor)
    monkeypatch.setattr(torch, "ones", _intercept_ones)
    monkeypatch.setattr(
        SpeculativeAcceptance,
        "allocate",
        classmethod(
            lambda cls, batch, width, device: SimpleNamespace(
                token_ids=_FakeCudaTensor((batch, width), torch.int64, device),
                proposed_count=_FakeCudaTensor((batch,), torch.int32, device),
                accepted_drafts=_FakeCudaTensor((batch,), torch.int32, device),
                offered_drafts=_FakeCudaTensor((batch,), torch.int32, device),
                valid=_FakeCudaTensor((batch,), torch.bool, device),
                rng_increment=_FakeCudaTensor((batch,), torch.int32, device),
                survival=_FakeCudaTensor((batch, max(width - 1, 1)), torch.float32, device),
            )
        ),
    )

    batch, width, vocab = 2, 3, 64
    state = _fake_request_state(batch, vocab)
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    drafts = torch.zeros((batch, width - 1), dtype=torch.int64)
    seeds = torch.zeros((batch,), dtype=torch.int64)
    offsets = torch.zeros((batch,), dtype=torch.int64)
    limits = torch.full((batch,), width, dtype=torch.int32)

    cuda_logits = _FakeCudaTensor((batch, width - 1, vocab), torch.float32)
    cuda_probs = _FakeCudaTensor((batch, width - 1, vocab), torch.float32)
    cuda_valid = _FakeCudaTensor((batch, width - 1), torch.bool)
    prop = vs.PreparedVocabularySoftmax(
        cuda_logits, cuda_probs, cuda_valid, state, slots, gens, live, drafts,
        start=0, runtime=None, session=object(), coordinator=None, name="cuda.prop",
        seeds=seeds, offsets=offsets, tokens=drafts, token_limits=limits,
        fused_summary=True,
    )
    assert prop.step_gated and prop.fused_summary
    assert len(copy_calls) == 2  # offset_tensor and _always_open_gates
    assert len(zeros_calls) == 1 and zeros_calls[0] == ((batch,), torch.int32, fake_cuda)

    rng = SpeculativeRngState.allocate("cpu", capacity=max(batch, 4))
    cuda_target = _FakeCudaTensor((batch, width, vocab), torch.float32)
    cuda_tvalid = _FakeCudaTensor((batch, width), torch.bool)
    verify = vs.PreparedVocabularyBlockVerification(
        cuda_probs, drafts, cuda_target, state, slots, gens, live,
        start=0, runtime=None, session=object(), coordinator=None, name="cuda.verify",
        rng=rng, draft_valid=cuda_valid, target_valid=cuda_tvalid, token_limits=limits,
    )
    assert verify.offset_tensor.device is fake_cuda
    assert len(copy_calls) == 3  # + verify.offset_tensor


def test_run_and_run_step_fail_closed_contract_validation(monkeypatch):
    from hyperflare_recipes.components import vocabulary_sampling as vs
    import ignition.components.grammar_delivery as gd_mod

    monkeypatch.setattr(vs, "prepare_triton", _stub_prepare_triton)
    monkeypatch.setattr(gd_mod, "PreparedGrammarWait", lambda state: (lambda src: None))

    batch, width, vocab = 2, 3, 64
    gd = SimpleNamespace(
        row_mask_index=torch.full((batch * width,), -1, dtype=torch.int32),
        masks=torch.full((batch * width, 2), -1, dtype=torch.int32),
        mask_words=2,
        max_packed_rows=batch * width,
        ready=SimpleNamespace(cuda_event=0),
        timings=None,
        readiness_interval=None,
    )
    state = _fake_request_state(batch, vocab, grammar_delivery=gd)
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    drafts = torch.zeros((batch, width - 1), dtype=torch.int64)
    logits = torch.zeros((batch, width, vocab), dtype=torch.float32)
    probs = torch.empty_like(logits)
    valid = torch.empty((batch, width), dtype=torch.bool)
    row_offsets = torch.arange(batch, dtype=torch.int32) * width

    # Prepared with row_offsets: missing row_offsets fails closed in _grammar_runtime_args, run(), and run_step().
    op_ro = vs.PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, gens, live, drafts,
        start=0, runtime=None, session=None, coordinator=None, name="contract.ro",
        row_offsets=row_offsets,
    )
    op_ro.prepare()
    op_ro.functional()
    with pytest.raises(ValueError, match="row_offsets"):
        op_ro._grammar_runtime_args(None)
    with pytest.raises(ValueError, match="row_offsets"):
        op_ro.run(logits, drafts, probabilities=probs, valid=valid)
    with pytest.raises(ValueError, match="row_offsets"):
        op_ro.run_step(0, logits, drafts, probabilities=probs, valid=valid)

    # Prepared without row_offsets: passing row_offsets fails closed in run().
    op_no_ro = vs.PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, gens, live, drafts,
        start=0, runtime=None, session=None, coordinator=None, name="contract.noro",
    )
    op_no_ro.prepare()
    op_no_ro.functional()
    with pytest.raises(ValueError, match="row_offsets"):
        op_no_ro.run(logits, drafts, probabilities=probs, valid=valid, row_offsets=row_offsets)

    # Prepared with sample_indices/sample_limits: mismatches fail in run(), and run_step() rejects has_indices.
    compact_logits = torch.zeros((batch * width, vocab), dtype=torch.float32)
    compact_probs = torch.empty_like(compact_logits)
    sample_indices = torch.arange(batch * width, dtype=torch.int64)
    sample_limits = torch.full((batch,), width, dtype=torch.int32)
    op_idx = vs.PreparedVocabularySoftmax(
        compact_logits, compact_probs, valid, state, slots, gens, live, drafts,
        start=0, runtime=None, session=None, coordinator=None, name="contract.idx",
        sample_indices=sample_indices, sample_limits=sample_limits,
        grammar_delivery=False,
    )
    op_idx.prepare()
    op_idx.functional()
    with pytest.raises(ValueError, match="sample_indices"):
        op_idx.run(compact_logits, drafts, probabilities=compact_probs, valid=valid, sample_limits=sample_limits)
    with pytest.raises(ValueError, match="sample_limits"):
        op_idx.run(compact_logits, drafts, probabilities=compact_probs, valid=valid, sample_indices=sample_indices)
    with pytest.raises(ValueError, match="sample_indices"):
        op_idx.run_step(0, compact_logits, drafts, probabilities=compact_probs, valid=valid)

    # Prepared without sample_indices: passing sample_indices or sample_limits fails closed in run().
    with pytest.raises(ValueError, match="sample_indices"):
        op_no_ro.run(logits, drafts, probabilities=probs, valid=valid, sample_indices=sample_indices)
    with pytest.raises(ValueError, match="sample_limits"):
        op_no_ro.run(logits, drafts, probabilities=probs, valid=valid, sample_limits=sample_limits)

    # Prepared with raw_lse: run_step() fails closed.
    raw_lse = torch.empty((batch, width), dtype=torch.float32)
    op_lse = vs.PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, gens, live, drafts,
        start=0, runtime=None, session=None, coordinator=None, name="contract.lse",
        raw_lse=raw_lse, grammar_delivery=False,
    )
    op_lse.prepare()
    op_lse.functional()
    with pytest.raises(ValueError, match="raw_lse"):
        op_lse.run_step(0, logits, drafts, probabilities=probs, valid=valid)

    # Prepared without token_limits: passing token_limits fails closed in run() and run_step().
    limits = torch.full((batch,), width, dtype=torch.int32)
    with pytest.raises(ValueError, match="token_limits"):
        op_no_ro.run(logits, drafts, probabilities=probs, valid=valid, token_limits=limits)
    with pytest.raises(ValueError, match="token_limits"):
        op_no_ro.run_step(0, logits, drafts, probabilities=probs, valid=valid, token_limits=limits)

    # Prepared proposal with token_limits + Markov + stage_rows: missing required operands fail closed.
    rank = 16
    emb = torch.zeros((vocab, rank), dtype=torch.bfloat16)
    head = torch.zeros((vocab, rank), dtype=torch.bfloat16)
    pending = torch.zeros((batch,), dtype=torch.int64)
    seeds = torch.zeros((batch,), dtype=torch.int64)
    offsets = torch.zeros((batch,), dtype=torch.int64)
    tokens = torch.zeros((batch, width), dtype=torch.int64)
    staged = torch.zeros((width, batch, rank), dtype=torch.bfloat16)
    op_prop = vs.PreparedVocabularySoftmax(
        logits.bfloat16(), probs, valid, state, slots, gens, live, tokens,
        start=0, runtime=None, session=None, coordinator=None, name="contract.prop",
        embedding=emb, head=head, pending=pending, seeds=seeds, offsets=offsets,
        tokens=tokens, token_limits=limits, stage_rows=True,
    )
    op_prop.prepare()
    op_prop.functional()
    with pytest.raises(ValueError, match="token_limits"):
        op_prop.run(logits.bfloat16(), tokens, pending=pending, seeds=seeds, offsets=offsets)
    with pytest.raises(ValueError, match="token_limits"):
        op_prop.run_step(0, logits.bfloat16(), tokens, pending=pending, seeds=seeds, offsets=offsets, tokens=tokens, staged=staged)
    with pytest.raises(ValueError, match="seeds"):
        op_prop.run(logits.bfloat16(), tokens, pending=pending, offsets=offsets, token_limits=limits)
    with pytest.raises(ValueError, match="offsets"):
        op_prop.run(logits.bfloat16(), tokens, pending=pending, seeds=seeds, token_limits=limits)
    with pytest.raises(ValueError, match="pending"):
        op_prop.run(logits.bfloat16(), tokens, seeds=seeds, offsets=offsets, token_limits=limits)
    with pytest.raises(ValueError, match="seeds"):
        op_prop.run_step(0, logits.bfloat16(), tokens, pending=pending, offsets=offsets, tokens=tokens, token_limits=limits, staged=staged)
    with pytest.raises(ValueError, match="offsets"):
        op_prop.run_step(0, logits.bfloat16(), tokens, pending=pending, seeds=seeds, tokens=tokens, token_limits=limits, staged=staged)
    with pytest.raises(ValueError, match="tokens"):
        op_prop.run_step(0, logits.bfloat16(), tokens, pending=pending, seeds=seeds, offsets=offsets, token_limits=limits, staged=staged)
    with pytest.raises(ValueError, match="pending"):
        op_prop.run_step(0, logits.bfloat16(), tokens, seeds=seeds, offsets=offsets, tokens=tokens, token_limits=limits, staged=staged)
    with pytest.raises(ValueError, match="staged"):
        op_prop.run_step(0, logits.bfloat16(), tokens, pending=pending, seeds=seeds, offsets=offsets, tokens=tokens, token_limits=limits)

    # PreparedVocabularyBlockVerification.run() fails closed on prepared-contract mismatches.
    from hyperflare_recipes.components.speculation import SpeculativeRngState

    rng = SpeculativeRngState.allocate("cpu", capacity=max(batch, 4))
    draft_probs = torch.zeros((batch, width - 1, vocab), dtype=torch.float32)
    draft_valid = torch.ones((batch, width - 1), dtype=torch.bool)
    target_valid = torch.ones((batch, width), dtype=torch.bool)
    target_ns = torch.zeros((batch, width, vs.NORM_STATS_WORDS), dtype=torch.float32)
    draft_ns = torch.zeros((batch, width - 1, vs.NORM_STATS_WORDS), dtype=torch.float32)
    target_tm = torch.zeros((batch, width, 1), dtype=torch.float32)
    draft_tm = torch.zeros((batch, width - 1, 1), dtype=torch.float32)

    v_plain = vs.PreparedVocabularyBlockVerification(
        draft_probs, drafts, probs, state, slots, gens, live,
        start=0, runtime=None, session=None, coordinator=None, name="verify.contract.plain",
        rng=rng, draft_valid=draft_valid, target_valid=target_valid,
    )
    v_plain.prepare()
    v_plain.functional()
    with pytest.raises(ValueError, match="sample_indices"):
        v_plain.run(draft_probs, drafts, probs, draft_valid, target_valid, sample_indices=sample_indices)
    with pytest.raises(ValueError, match="sample_limits"):
        v_plain.run(draft_probs, drafts, probs, draft_valid, target_valid, sample_limits=sample_limits)
    with pytest.raises(ValueError, match="token_limits"):
        v_plain.run(draft_probs, drafts, probs, draft_valid, target_valid, token_limits=limits)
    with pytest.raises(ValueError, match="target_norm_stats"):
        v_plain.run(draft_probs, drafts, probs, draft_valid, target_valid, target_norm_stats=target_ns)
    with pytest.raises(ValueError, match="draft_probabilities"):
        v_plain.run(None, drafts, probs, draft_valid, target_valid)

    v_full = vs.PreparedVocabularyBlockVerification(
        draft_probs, drafts, compact_probs, state, slots, gens, live,
        start=0, runtime=None, session=None, coordinator=None, name="verify.contract.full",
        rng=rng, draft_valid=draft_valid, target_valid=target_valid,
        token_limits=limits, draft_norm_stats=draft_ns, target_norm_stats=target_ns,
        sample_indices=sample_indices, sample_limits=sample_limits,
    )
    v_full.prepare()
    v_full.functional()
    with pytest.raises(ValueError, match="sample_indices"):
        v_full.run(
            draft_probs, drafts, compact_probs, draft_valid, target_valid,
            token_limits=limits, draft_norm_stats=draft_ns, target_norm_stats=target_ns,
            sample_limits=sample_limits,
        )
    with pytest.raises(ValueError, match="sample_limits"):
        v_full.run(
            draft_probs, drafts, compact_probs, draft_valid, target_valid,
            token_limits=limits, draft_norm_stats=draft_ns, target_norm_stats=target_ns,
            sample_indices=sample_indices,
        )
    with pytest.raises(ValueError, match="token_limits"):
        v_full.run(
            draft_probs, drafts, compact_probs, draft_valid, target_valid,
            draft_norm_stats=draft_ns, target_norm_stats=target_ns,
            sample_indices=sample_indices, sample_limits=sample_limits,
        )
    with pytest.raises(ValueError, match="target_norm_stats"):
        v_full.run(
            draft_probs, drafts, compact_probs, draft_valid, target_valid,
            token_limits=limits, draft_norm_stats=draft_ns,
            sample_indices=sample_indices, sample_limits=sample_limits,
        )
    with pytest.raises(ValueError, match="draft_norm_stats"):
        v_full.run(
            draft_probs, drafts, compact_probs, draft_valid, target_valid,
            token_limits=limits, target_norm_stats=target_ns,
            sample_indices=sample_indices, sample_limits=sample_limits,
        )

    v_masses = vs.PreparedVocabularyBlockVerification(
        draft_probs, drafts, probs, state, slots, gens, live,
        start=0, runtime=None, session=None, coordinator=None, name="verify.contract.masses",
        rng=rng, draft_valid=draft_valid, target_valid=target_valid,
        draft_tile_masses=draft_tm, target_tile_masses=target_tm,
    )
    assert v_masses.precomputed_masses
    v_masses.prepare()
    v_masses.functional()
    with pytest.raises(ValueError, match="target_tile_masses"):
        v_masses.run(draft_probs, drafts, probs, draft_valid, target_valid, draft_tile_masses=draft_tm)
    with pytest.raises(ValueError, match="draft_tile_masses"):
        v_masses.run(draft_probs, drafts, probs, draft_valid, target_valid, target_tile_masses=target_tm)

    # point_mass_proposal=True and width == 1 do not require draft operands in run().
    monkeypatch.setattr(vs, "_launch_op", lambda kernel_op, args: None)
    monkeypatch.setattr(vs, "_call_exchange", lambda ex, pkt, output=None, gate=None: output)
    v_pm = vs.PreparedVocabularyBlockVerification(
        None, drafts, probs, state, slots, gens, live,
        start=0, runtime=None, session=None, coordinator=None, name="verify.contract.pm",
        rng=rng, draft_valid=draft_valid, target_valid=target_valid,
        target_tile_masses=target_tm, point_mass_proposal=True,
    )
    v_pm.prepare()
    v_pm.functional()
    v_pm.run(None, drafts, probs, draft_valid, target_valid, target_tile_masses=target_tm)
    with pytest.raises(ValueError, match="target_tile_masses"):
        v_pm.run(None, drafts, probs, draft_valid, target_valid)

    w1_probs = torch.zeros((batch, 1, vocab), dtype=torch.float32)
    w1_drafts = torch.zeros((batch, 0), dtype=torch.int64)
    w1_dvalid = torch.ones((batch, 0), dtype=torch.bool)
    w1_tvalid = torch.ones((batch, 1), dtype=torch.bool)
    w1_tns = torch.zeros((batch, 1, vs.NORM_STATS_WORDS), dtype=torch.float32)
    v_w1 = vs.PreparedVocabularyBlockVerification(
        None, w1_drafts, w1_probs, state, slots, gens, live,
        start=0, runtime=None, session=None, coordinator=None, name="verify.contract.w1",
        rng=rng, draft_valid=w1_dvalid, target_valid=w1_tvalid,
        target_norm_stats=w1_tns,
    )
    v_w1.prepare()
    v_w1.functional()
    v_w1.run(None, w1_drafts, w1_probs, w1_dvalid, w1_tvalid, target_norm_stats=w1_tns)


def test_functional_scratch_excludes_step_gates_and_raw_lse_stage_rows_guard(monkeypatch):
    from hyperflare_recipes.components import vocabulary_sampling as vs

    monkeypatch.setattr(vs, "prepare_triton", _stub_prepare_triton)

    batch, width, vocab, rank = 2, 3, 64, 16
    state = _fake_request_state(batch, vocab)
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    drafts = torch.zeros((batch, width), dtype=torch.int64)
    logits = torch.zeros((batch, width, vocab), dtype=torch.float32)
    probs = torch.empty_like(logits)
    valid = torch.empty((batch, width), dtype=torch.bool)
    seeds = torch.zeros((batch,), dtype=torch.int64)
    offsets = torch.zeros((batch,), dtype=torch.int64)
    limits = torch.full((batch,), width + 1, dtype=torch.int32)
    emb = torch.zeros((vocab, rank), dtype=torch.bfloat16)
    head = torch.zeros((vocab, rank), dtype=torch.bfloat16)
    pending = torch.zeros((batch,), dtype=torch.int64)
    norm_stats = torch.empty((batch, width, vs.NORM_STATS_WORDS), dtype=torch.float32)
    raw_lse = torch.empty((batch, width), dtype=torch.float32)

    op = vs.PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, gens, live, drafts,
        start=0, runtime=None, session=None, coordinator=None, name="guard.combo",
        embedding=emb, head=head, pending=pending, seeds=seeds, offsets=offsets,
        tokens=drafts, token_limits=limits, norm_stats=norm_stats,
        raw_lse=raw_lse, stage_rows=True,
    )
    assert "step_gates" in op.scratch_spec
    assert "step_gates" in op.scratch
    op.prepare()
    # Combining stage_rows + deferred_norm + raw_lse must keep WRITE_NORM_STATS=False on extract
    # and run _finalize_distribution_stats so raw_lse is not silently skipped.
    assert op._extract_ops and all(not e.options["WRITE_NORM_STATS"] for e in op._extract_ops)

    launched: list[str] = []
    monkeypatch.setattr(vs, "_launch_op", lambda kernel_op, args: launched.append(kernel_op.kernel.__name__))
    monkeypatch.setattr(vs, "_call_exchange", lambda ex, pkt, output=None, gate=None: output)
    op()
    assert "_finalize_distribution_stats" in launched

    op.functional()
    func_scratch = op._allocate_scratch(torch.device("cpu"))
    assert "step_gates" not in func_scratch


def test_vocabulary_sampling_sm120_ptx_compilation_and_div_rn(monkeypatch):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")
    import inspect
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile
    from hyperflare_recipes.components import vocabulary_sampling as vs
    from hyperflare_recipes.components.markov_sampling import RowScaledFP8MarkovWeight
    from hyperflare_recipes.components.speculation import SpeculativeRngState

    target = GPUTarget("cuda", 120, 32)
    dtype_map = {
        torch.float32: "*fp32",
        torch.bfloat16: "*bf16",
        torch.float16: "*fp16",
        torch.float8_e4m3fn: "*fp8e4nv",
        torch.int32: "*i32",
        torch.int64: "*i64",
        torch.bool: "*i1",
        torch.uint8: "*u8",
        torch.uint16: "*u16",
        torch.uint32: "*u32",
        torch.uint64: "*u64",
    }
    compiled: dict[str, list[tuple[bool, bool, bool]]] = {}

    def _compile_offline(kernel, args, grid, **options):
        meta_keys = {"num_warps", "num_stages", "num_ctas", "enable_fp_fusion"}
        compile_opts = {k: v for k, v in options.items() if k in meta_keys}
        constexprs = {k: v for k, v in options.items() if k not in meta_keys}
        sig = {}
        params = inspect.signature(kernel.fn).parameters
        for idx, name in enumerate(kernel.arg_names):
            if name in constexprs:
                continue
            if idx < len(args):
                val = args[idx]
                if val is None:
                    constexprs[name] = None
                elif isinstance(val, torch.Tensor):
                    sig[name] = dtype_map[val.dtype]
                elif isinstance(val, bool):
                    sig[name] = "i1"
                elif isinstance(val, int):
                    sig[name] = "i32"
                else:
                    raise TypeError(f"Unsupported argument type for {name}: {type(val)}")
            else:
                default = params[name].default
                if default is None or isinstance(default, (int, bool)):
                    constexprs[name] = default
        res = triton_compile(ASTSource(fn=kernel, signature=sig, constexprs=constexprs), target=target, options=compile_opts)
        ptx = res.asm["ptx"]
        has_div_rn = "div.rn.f32" in ptx
        has_div_approx = ("div.full.f32" in ptx) or ("div.approx.f32" in ptx)
        has_gpu_fence = "fence.acq_rel.gpu" in ptx
        assert not has_div_approx, f"{kernel.__name__} emitted approximate FP32 division in SM120 PTX"
        compiled.setdefault(kernel.__name__, []).append((has_div_rn, has_div_approx, has_gpu_fence))
        return SimpleNamespace(kernel=kernel, compiled=res, args=args, grid=grid, options=options)

    monkeypatch.setattr(vs, "prepare_triton", _compile_offline)
    monkeypatch.setattr(vs, "_make_exchange", lambda *a, **kw: None)

    batch, vocab, rank = 2, 64, 64
    state = _fake_request_state(batch, vocab)
    rng = SpeculativeRngState.allocate("cpu", capacity=4)
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    tp4_runtime = SimpleNamespace(world_size=4)

    # Target softmax: eager, deferred, raw_lse, confidence, TP world=4, compact indices, async grammar.
    for deferred, rt, fused in (
        (False, None, False),
        (True, tp4_runtime, False),
        (False, None, True),
        (True, tp4_runtime, True),
    ):
        logits = torch.zeros((batch, 3, vocab), dtype=torch.float32)
        probs = torch.empty_like(logits)
        valid = torch.empty((batch, 3), dtype=torch.bool)
        drafts = torch.zeros((batch, 2), dtype=torch.int64)
        ns = torch.empty((batch, 3, vs.NORM_STATS_WORDS), dtype=torch.float32) if deferred else None
        conf = torch.empty((batch, 3), dtype=torch.float32)
        raw_lse = torch.empty((batch, 3), dtype=torch.float32)
        lp_req = torch.ones((batch,), dtype=torch.int32)
        op = vs.PreparedVocabularySoftmax(
            logits, probs, valid, state, slots, gens, live, drafts,
            start=0, runtime=rt, session=None, coordinator=None,
            name=f"ptx.target.d{int(deferred)}.f{int(fused)}",
            norm_stats=ns, confidence=conf, raw_lse=raw_lse, logprob_requested=lp_req,
            fused_summary=fused,
        )
        op.prepare()

    # Target softmax fused_summary=True + raw_lse with BLOCKS > 512 (exercises chunked reduction loop).
    big_vocab = 135168
    big_state = _fake_request_state(1, big_vocab)
    big_logits = torch.zeros((1, 1, big_vocab), dtype=torch.float32)
    op_big_fused = vs.PreparedVocabularySoftmax(
        big_logits, torch.empty_like(big_logits), torch.empty((1, 1), dtype=torch.bool),
        big_state, torch.zeros((1,), dtype=torch.int32), torch.full((1,), 7, dtype=torch.int64),
        torch.tensor([1], dtype=torch.int32), None,
        start=0, runtime=None, session=None, coordinator=None, name="ptx.target.raw_lse.gt512",
        norm_stats=torch.empty((1, 1, vs.NORM_STATS_WORDS), dtype=torch.float32),
        raw_lse=torch.empty((1, 1), dtype=torch.float32),
        logprob_requested=torch.ones((1,), dtype=torch.int32),
        fused_summary=True,
    )
    assert op_big_fused.blocks > 512
    op_big_fused.prepare()

    fake_gd = SimpleNamespace(
        mask_words=(vocab + 31) // 32,
        max_packed_rows=16,
        row_mask_index=torch.full((16,), -1, dtype=torch.int32),
        masks=torch.zeros((4, (vocab + 31) // 32), dtype=torch.int32),
        ready=SimpleNamespace(cuda_event=0),
        timings=None,
        readiness_interval=None,
    )
    op_cmp = vs.PreparedVocabularySoftmax(
        torch.zeros((5, vocab), dtype=torch.float32),
        torch.empty((5, vocab), dtype=torch.float32),
        torch.empty((batch, 3), dtype=torch.bool),
        state, slots, gens, live, torch.zeros((batch, 2), dtype=torch.int64),
        start=0, runtime=None, session=None, coordinator=None, name="ptx.target.cmp",
        sample_indices=torch.zeros((batch * 3,), dtype=torch.int64),
        sample_limits=torch.full((batch,), 2, dtype=torch.int32),
        row_offsets=torch.zeros((batch,), dtype=torch.int32),
        grammar_delivery=fake_gd,
    )
    op_cmp.prepare()

    # Markov proposals: batched BF16/FP8 (opt=0 and opt=3), deferred stage_rows, single-row FP8, fused summary.
    emb = torch.zeros((vocab, rank), dtype=torch.bfloat16)
    head_bf16 = torch.zeros((vocab, rank), dtype=torch.bfloat16)
    head_fp8 = RowScaledFP8MarkovWeight(
        values=torch.zeros((vocab, rank), dtype=torch.float8_e4m3fn),
        scale=torch.ones((vocab,), dtype=torch.float32),
    )
    pending = torch.zeros((batch,), dtype=torch.int64)
    seeds = torch.zeros((batch,), dtype=torch.int64)
    offsets = torch.zeros((batch,), dtype=torch.int64)
    limits = torch.full((batch,), 4, dtype=torch.int32)
    for deferred, opt, head in ((False, 0, head_bf16), (False, 3, head_fp8), (True, 3, head_bf16)):
        toks = torch.zeros((batch, 3), dtype=torch.int64)
        op = vs.PreparedVocabularySoftmax(
            torch.zeros((batch, 3, vocab), dtype=torch.bfloat16),
            torch.empty((batch, 3, vocab), dtype=torch.float32),
            torch.empty((batch, 3), dtype=torch.bool),
            state, slots, gens, live, toks,
            start=0, runtime=tp4_runtime, session=None, coordinator=None, name=f"ptx.markov.d{int(deferred)}.o{opt}",
            embedding=emb, head=head, pending=pending, seeds=seeds, offsets=offsets,
            tokens=toks,
            tile_masses=None if deferred else torch.empty((batch, 3, 1), dtype=torch.float32),
            token_limits=limits,
            norm_stats=torch.empty((batch, 3, vs.NORM_STATS_WORDS), dtype=torch.float32) if deferred else None,
            confidence=torch.empty((batch, 3), dtype=torch.float32),
            stage_rows=True, markov_batched_opt=opt, fused_summary=True,
        )
        op.prepare()

    # Block verification: width=1 with None draft operands (eager & deferred), width=4 (eager, deferred, point_mass, TP4).
    w1_probs = torch.zeros((batch, 1, vocab), dtype=torch.float32)
    w1_drafts = torch.zeros((batch, 0), dtype=torch.int64)
    w1_dv = torch.ones((batch, 0), dtype=torch.bool)
    w1_tv = torch.ones((batch, 1), dtype=torch.bool)
    w1_tns = torch.zeros((batch, 1, vs.NORM_STATS_WORDS), dtype=torch.float32)
    for tns in (None, w1_tns):
        v = vs.PreparedVocabularyBlockVerification(
            None, w1_drafts, w1_probs, state, slots, gens, live,
            start=0, runtime=None, session=None, coordinator=None, name=f"ptx.v.w1.{tns is not None}",
            rng=rng, draft_valid=w1_dv, target_valid=w1_tv, target_norm_stats=tns,
        )
        v.prepare()

    w4_tp = torch.zeros((batch, 4, vocab), dtype=torch.float32)
    w4_dp = torch.zeros((batch, 3, vocab), dtype=torch.float32)
    w4_d = torch.zeros((batch, 3), dtype=torch.int64)
    w4_dv = torch.ones((batch, 3), dtype=torch.bool)
    w4_tv = torch.ones((batch, 4), dtype=torch.bool)
    w4_tns = torch.zeros((batch, 4, vs.NORM_STATS_WORDS), dtype=torch.float32)
    w4_dns = torch.zeros((batch, 3, vs.NORM_STATS_WORDS), dtype=torch.float32)
    w4_ttm = torch.zeros((batch, 4, 1), dtype=torch.float32)
    w4_dtm = torch.zeros((batch, 3, 1), dtype=torch.float32)
    for dp, tns, dns, ttm, dtm, pm, rt in (
        (w4_dp, None, None, None, None, False, None),
        (w4_dp, None, None, w4_ttm, w4_dtm, False, tp4_runtime),
        (w4_dp, w4_tns, w4_dns, None, None, False, tp4_runtime),
        (w4_dp, w4_tns, None, None, w4_dtm, False, None),
        (None, None, None, None, None, True, None),
        (None, w4_tns, None, None, None, True, None),
    ):
        v = vs.PreparedVocabularyBlockVerification(
            dp, w4_d, w4_tp, state, slots, gens, live,
            start=0, runtime=rt, session=None, coordinator=None, name="ptx.v.w4",
            rng=rng, draft_valid=w4_dv, target_valid=w4_tv, token_limits=limits,
            target_norm_stats=tns, draft_norm_stats=dns,
            target_tile_masses=ttm, draft_tile_masses=dtm,
            point_mass_proposal=pm,
        )
        v.prepare()

    # Compile Stage-2 verification for each validated correction_block on a full >=2048 shard
    # across unfused and fused_summary (BLOCKS == 1 and BLOCKS > 1, deferred and eager).
    large_local = 2048
    large_state = _fake_request_state(batch, large_local)
    large_tp = torch.zeros((batch, 3, large_local), dtype=torch.float32)
    large_dp = torch.zeros((batch, 2, large_local), dtype=torch.float32)
    large_d = torch.zeros((batch, 2), dtype=torch.int64)
    large_dv = torch.ones((batch, 2), dtype=torch.bool)
    large_tv = torch.ones((batch, 3), dtype=torch.bool)
    large_tns = torch.zeros((batch, 3, vs.NORM_STATS_WORDS), dtype=torch.float32)
    large_dns = torch.zeros((batch, 2, vs.NORM_STATS_WORDS), dtype=torch.float32)
    for cb in vs.ALLOWED_VERIFY_CORRECTION_BLOCKS:
        for fused in (False, True):
            v_cb = vs.PreparedVocabularyBlockVerification(
                large_dp, large_d, large_tp, large_state, slots, gens, live,
                start=0, runtime=None, session=None, coordinator=None,
                name=f"ptx.v.cb{cb}.f{int(fused)}",
                rng=rng, draft_valid=large_dv, target_valid=large_tv,
                target_norm_stats=large_tns, draft_norm_stats=large_dns,
                correction_block=cb, fused_summary=fused,
            )
            assert v_cb._stage2_block == cb
            v_cb.prepare()

    # Also compile multi-chunk fused_summary (BLOCKS > RED_CHUNK = 128) with BLOCK=256 on 33024-token shard.
    chunk_local = 33024
    chunk_state = _fake_request_state(batch, chunk_local)
    chunk_tp = torch.zeros((batch, 2, chunk_local), dtype=torch.float32)
    chunk_dp = torch.zeros((batch, 1, chunk_local), dtype=torch.float32)
    chunk_d = torch.zeros((batch, 1), dtype=torch.int64)
    chunk_dv = torch.ones((batch, 1), dtype=torch.bool)
    chunk_tv = torch.ones((batch, 2), dtype=torch.bool)
    chunk_tns = torch.zeros((batch, 2, vs.NORM_STATS_WORDS), dtype=torch.float32)
    chunk_dns = torch.zeros((batch, 1, vs.NORM_STATS_WORDS), dtype=torch.float32)
    v_chunk = vs.PreparedVocabularyBlockVerification(
        chunk_dp, chunk_d, chunk_tp, chunk_state, slots, gens, live,
        start=0, runtime=None, session=None, coordinator=None, name="ptx.v.chunk_fused",
        rng=rng, draft_valid=chunk_dv, target_valid=chunk_tv,
        target_norm_stats=chunk_tns, draft_norm_stats=chunk_dns,
        correction_block=256, fused_summary=True,
    )
    assert v_chunk._corr_blocks == 129
    v_chunk.prepare()

    expected_div_rn_kernels = {
        "_score_tiles",
        "_score_tiles_markov_batched",
        "_vocab_score_tiles_markov_tc",
        "_finish_distribution",
        "_finalize_distribution_stats",
        "_extract_and_stage_markov",
        "_finish_distribution_batched",
        "_verify_stage1_selected_kernel",
        "_verify_stage2_residual_tiles_kernel",
        "_verify_stage3_complete_kernel",
    }
    for kname in expected_div_rn_kernels:
        assert kname in compiled, f"Missing SM120 PTX compilation for {kname}"
        assert any(rn for rn, _, _ in compiled[kname]), f"{kname} did not emit div.rn.f32 in SM120 PTX"
    assert any(
        fence for _, _, fence in compiled["_verify_stage2_residual_tiles_kernel"]
    ), "_verify_stage2_residual_tiles_kernel with FUSE_SUMMARY=True did not emit fence.acq_rel.gpu in SM120 PTX"


def test_vocabulary_sampling_interpreter_contracts():
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


class _InterpreterLaunch:
    def __init__(self, op):
        self.op = op

    def __getitem__(self, grid):
        return partial(self.op.kernel[grid], **self.op.options)


def _bind_interpreter_ops(obj):
    if hasattr(obj, "steps"):
        for step_ops in obj.steps:
            for op in step_ops:
                if op is not None:
                    op.compiled = _InterpreterLaunch(op)
        for op in getattr(obj, "_extract_ops", ()):
            op.compiled = _InterpreterLaunch(op)
        for attr in ("_batched_finish_op", "_gate_prep_op", "_stage_pending_op"):
            op = getattr(obj, attr, None)
            if op is not None:
                op.compiled = _InterpreterLaunch(op)
    if hasattr(obj, "kernels"):
        for op in obj.kernels:
            op.compiled = _InterpreterLaunch(op)


def _run_interpreter_checks():
    import triton.language as tl

    # Match test_inkling2_parallax_contracts.py CPU-interpreter shim for libdevice.log1p.
    tl.extra.cuda.libdevice.log1p = lambda x: tl.log(1.0 + x)

    from hyperflare_recipes.components import vocabulary_sampling as vs
    from hyperflare_recipes.components.speculation import (
        DRAFT_RNG_DOMAIN,
        SpeculativeRngState,
        TARGET_RNG_DOMAIN,
    )

    vs._TARGET_DOMAIN = TARGET_RNG_DOMAIN

    def _fake_prepare(kernel, args, grid, **options):
        if "EMIT_GPU_FENCE" in options:
            options = dict(options, EMIT_GPU_FENCE=False)
        op = SimpleNamespace(kernel=kernel, compiled=None, args=args, grid=grid, options=options)
        op.compiled = _InterpreterLaunch(op)
        return op

    orig_prepare = vs.prepare_triton
    vs.prepare_triton = _fake_prepare
    try:
        _check_gumbel_clamping_and_proposal_rng(vs, DRAFT_RNG_DOMAIN)
        _check_causal_markov_staged_and_step_gates(vs, DRAFT_RNG_DOMAIN)
        _check_functional_proposal_uses_sampled_tokens(vs, DRAFT_RNG_DOMAIN)
        _check_run_step_bidirectional_gate_abi(vs, DRAFT_RNG_DOMAIN)
        _check_compact_verification_fail_closed(vs, SpeculativeRngState)
        _check_nan_temp_filter_policy_and_logprob_requested(vs)
        _check_point_mass_distribution_masses(vs, SpeculativeRngState)
        _check_width_one_none_draft_verification(vs, SpeculativeRngState)
        _check_run_step_bound_defaults_and_functional_fail_closed(vs, DRAFT_RNG_DOMAIN)
        _check_sun_clamped_prefix_ratio_and_bad_pq(vs, SpeculativeRngState)
        _check_staged_pending_oob_fail_closed(vs, DRAFT_RNG_DOMAIN)
        _check_batched_markov_explicit_grammar_delivery(vs, DRAFT_RNG_DOMAIN)
        _check_mixed_verification_functional_run_and_residual_layout(vs, SpeculativeRngState)
        _check_non_tc_batched_markov_tp1_fused_deferred(vs, DRAFT_RNG_DOMAIN)
        _check_block_verification_fused_summary_and_greedy_fastpath(vs, DRAFT_RNG_DOMAIN, SpeculativeRngState)
    finally:
        vs.prepare_triton = orig_prepare


def _check_gumbel_clamping_and_proposal_rng(vs, draft_domain):
    import triton
    import triton.language as tl
    from hyperflare_recipes.components.vocabulary_sampling import (
        _GUMBEL_COUNTER_DOMAIN,
        _philox_gumbel_f32,
    )

    globals()["_GUMBEL_COUNTER_DOMAIN"] = _GUMBEL_COUNTER_DOMAIN
    globals()["_philox_gumbel_f32"] = _philox_gumbel_f32

    @triton.jit
    def _test_gumbel_kernel(Out, Seed, Offset, N: tl.constexpr):
        tok = tl.arange(0, N)
        seed = tl.load(Seed).to(tl.int64)
        draw = tl.load(Offset).to(tl.uint64)
        g = _philox_gumbel_f32(
            seed,
            tok.to(tl.uint32),
            draw.to(tl.uint32),
            (draw >> 32).to(tl.uint32),
            tl.full((), _GUMBEL_COUNTER_DOMAIN, tl.uint32),
        )
        tl.store(Out + tok, g)

    @triton.jit
    def _test_max_bits_clamp(Out):
        # Verify bits = 0xFFFFFFFF (which rounds raw uniform to 1.0 in FP32) clamps below 1.0 -> finite Gumbel.
        bits = tl.full((1,), 0xFFFFFFFF, tl.uint32)
        u_raw = ((bits >> 16).to(tl.float32) * 65536.0 + (bits & 65535).to(tl.float32) + 0.5) * 2.3283064365386963e-10
        u = tl.minimum(u_raw, 0.9999999403953552)
        g = -tl.log(-tl.extra.cuda.libdevice.log1p(-u))
        tl.store(Out + tl.arange(0, 1), g)

    max_g = torch.empty((1,), dtype=torch.float32)
    _test_max_bits_clamp[(1,)](max_g)
    assert torch.isfinite(max_g).all()

    vocab = 64
    out_g = torch.empty((vocab,), dtype=torch.float32)
    seed_val = 424242 ^ draft_domain
    draw_val = 123456
    _test_gumbel_kernel[(1,)](
        out_g,
        torch.tensor([seed_val], dtype=torch.int64),
        torch.tensor([draw_val], dtype=torch.int64),
        N=vocab,
    )
    assert torch.isfinite(out_g).all()

    # Check proposal _score_tiles picks exact argmax(logits / temp + gumbel) matching _philox_gumbel_f32.
    batch, depth = 1, 1
    state = _fake_request_state(batch, vocab)
    state.parameters[0, 0] = 1.0
    logits = torch.randn((batch, depth, vocab), generator=torch.Generator().manual_seed(77), dtype=torch.float32)
    probs = torch.empty_like(logits)
    valid = torch.empty((batch, depth), dtype=torch.bool)
    tokens = torch.zeros((batch, depth), dtype=torch.int64)
    slots = torch.zeros((batch,), dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    seeds = torch.tensor([seed_val], dtype=torch.int64)
    offsets = torch.tensor([draw_val], dtype=torch.int64)

    op = vs.PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, gens, live, tokens,
        start=0, runtime=None, session=None, coordinator=None, name="gumbel.parity",
        seeds=seeds, offsets=offsets, tokens=tokens,
    )
    op.prepare()
    op()
    expected_tok = int((logits[0, 0] + out_g).argmax().item())
    assert int(tokens[0, 0].item()) == expected_tok


def _check_causal_markov_staged_and_step_gates(vs, draft_domain):
    batch, depth, vocab, rank = 4, 4, 64, 64
    blocks = (vocab + 255) // 256
    gen = torch.Generator().manual_seed(313)
    state = _fake_request_state(batch, vocab)
    state.parameters[:batch, 0] = 0.0  # greedy for deterministic check
    state.status[3] = 0  # row 3 non-live -> staged[0, 3] must be Embedding[0]
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)

    emb = (torch.randn((vocab, rank), generator=gen) * 0.2).to(torch.bfloat16)
    head = (torch.randn((vocab, rank), generator=gen) * 0.2).to(torch.bfloat16)
    logits = (torch.randn((batch, depth, vocab), generator=gen) * 0.5).to(torch.bfloat16)
    pending = torch.tensor([5, 11, 23, 41], dtype=torch.int64)
    seeds = state.seed[:batch] ^ draft_domain
    offsets = torch.full((batch,), 16, dtype=torch.int64)
    # Max active drafts across live rows is 2 (row 0 limit=3 -> 2 drafts; row 3 non-live).
    limits = torch.tensor([3, 2, 1, 5], dtype=torch.int32)

    probs = torch.full((batch, depth, vocab), -99.0, dtype=torch.float32)
    valid = torch.ones((batch, depth), dtype=torch.bool)
    tokens = torch.full((batch, depth), -7, dtype=torch.int64)
    masses = torch.full((batch, depth, blocks), -55.0, dtype=torch.float32)
    conf = torch.full((batch, depth), -33.0, dtype=torch.float32)

    op = vs.PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, gens, live, tokens,
        start=0, runtime=None, session=None, coordinator=None, name="staged.gated",
        embedding=emb, head=head, pending=pending, seeds=seeds, offsets=offsets,
        tokens=tokens, tile_masses=masses, token_limits=limits, confidence=conf,
        stage_rows=True,
    )
    assert op.use_batched_markov and op.batched_finish and op.step_gated and op.stage_rows
    op.prepare()
    op()

    # Step gates: steps 0, 1 open; steps 2, 3 closed.
    assert op.scratch["step_gates"][:, 0].tolist() == [1, 1, 0, 0]
    # Inactive steps >= 2 must not touch tile_masses (sentinel preserved).
    assert (masses[:, 2:] == -55.0).all()
    assert not valid[:, 2:].any()
    assert (tokens[:, 2:] == 0).all()
    assert (conf[:, 2:] == 0.0).all()

    # Check causal staged alignment for all executed steps (0, 1, and staged[2] from step 1):
    staged = op.scratch["staged"]
    # staged[0] holds Embedding[pending] for live rows 0..2, Embedding[0] for non-live row 3.
    torch.testing.assert_close(staged[0, :3], emb[pending[:3]])
    torch.testing.assert_close(staged[0, 3], emb[0])
    # staged[1] holds Embedding[draft_0] (row 0, 1 valid; rows 2, 3 invalid -> token 0).
    torch.testing.assert_close(staged[1], emb[tokens[:, 0]])
    # staged[2] holds Embedding[draft_1] (row 0 valid; rows 1..3 invalid -> token 0).
    torch.testing.assert_close(staged[2], emb[tokens[:, 1]])

    # Also test full-depth functional run() with external `staged` buffer matching PreparedDraftConfidence.
    limits_full = torch.full((batch,), depth + 1, dtype=torch.int32)
    op.functional()
    ext_staged = torch.zeros((depth, batch, rank), dtype=torch.bfloat16)
    out_q, out_v, out_t = op.run(
        logits, torch.zeros_like(tokens), pending=pending, seeds=seeds, offsets=offsets,
        token_limits=limits_full, staged=ext_staged,
    )
    assert out_v[:3].all() and not out_v[3].any()
    torch.testing.assert_close(ext_staged[0, :3], emb[pending[:3]])
    torch.testing.assert_close(ext_staged[0, 3], emb[0])
    for s in range(1, depth):
        torch.testing.assert_close(ext_staged[s], emb[out_t[:, s - 1]])


def _check_functional_proposal_uses_sampled_tokens(vs, draft_domain):
    vocab, depth, rank = 64, 3, 64
    gen = torch.Generator().manual_seed(919)

    # Case 1: markov=True, stage_rows=False for both single-row (_score_tiles) and batched
    # (_score_tiles_markov_batched) paths with distinct/zero candidates and tokens=None.
    emb = (torch.randn((vocab, rank), generator=gen) * 1.5).to(torch.bfloat16)
    head = (torch.randn((vocab, rank), generator=gen) * 1.5).to(torch.bfloat16)
    for batch in (1, 2):
        state = _fake_request_state(batch, vocab)
        state.parameters[:batch, 0] = 0.0  # greedy for exact deterministic parity
        slots = torch.arange(batch, dtype=torch.int32)
        gens = torch.full((batch,), 7, dtype=torch.int64)
        live = torch.tensor([batch], dtype=torch.int32)
        logits = (torch.randn((batch, depth, vocab), generator=gen) * 0.1).to(torch.bfloat16)
        pending = torch.arange(batch, dtype=torch.int64) + 5
        seeds = state.seed[:batch] ^ draft_domain
        offsets = torch.full((batch,), 12, dtype=torch.int64)
        probs = torch.empty((batch, depth, vocab), dtype=torch.float32)
        valid = torch.empty((batch, depth), dtype=torch.bool)
        tokens = torch.zeros((batch, depth), dtype=torch.int64)
        # Intentionally pass a narrower dummy candidates tensor to verify drafts_cols derives from tokens.
        dummy_candidates = torch.zeros((batch, 1), dtype=torch.int64)

        op = vs.PreparedVocabularySoftmax(
            logits, probs, valid, state, slots, gens, live, dummy_candidates,
            start=0, runtime=None, session=None, coordinator=None, name=f"func.markov.b{batch}",
            embedding=emb, head=head, pending=pending, seeds=seeds, offsets=offsets,
            tokens=tokens, stage_rows=False,
        )
        assert op.drafts_cols == depth
        assert not op.stage_rows
        op.prepare()
        op()
        expected_q = probs.clone()
        expected_v = valid.clone()
        expected_t = tokens.clone()
        assert (expected_t[:, 0] != 0).any() and (expected_t[:, 0] != vocab - 1).any()

        op.functional()
        stale_zeros = torch.zeros_like(expected_t)
        out_q, out_v, out_t = op.run(
            logits, stale_zeros, pending=pending, seeds=seeds, offsets=offsets,
        )
        torch.testing.assert_close(out_q, expected_q, rtol=0, atol=0)
        assert torch.equal(out_v, expected_v)
        assert torch.equal(out_t, expected_t)

        # Also verify run_step() when candidates is distinct and poisoned from tokens.
        poison = torch.full_like(expected_t, vocab - 1)
        step_q = torch.empty_like(expected_q)
        step_v = torch.empty_like(expected_v)
        step_t = torch.full_like(expected_t, -1)
        for s in range(depth):
            op.run_step(
                s, logits, poison, pending=pending, seeds=seeds, offsets=offsets,
                probabilities=step_q, valid=step_v, tokens=step_t,
            )
        assert torch.equal(step_v, expected_v)
        assert torch.equal(step_t, expected_t)

    # Case 2: non-neutral presence penalty across steps with tokens=None and stale candidates
    # (both markov=False and markov=True with stage_rows=True).
    batch = 2
    for use_markov in (False, True):
        state = _fake_request_state(batch, vocab)
        state.parameters[:batch, 0] = 0.0  # greedy
        state.parameters[:batch, 4] = 8.0  # strong presence penalty forces distinct tokens each step
        slots = torch.arange(batch, dtype=torch.int32)
        gens = torch.full((batch,), 7, dtype=torch.int64)
        live = torch.tensor([batch], dtype=torch.int32)
        base_row = torch.linspace(0.0, 2.0, vocab, dtype=torch.float32)
        logits = base_row.view(1, 1, vocab).expand(batch, depth, vocab).contiguous()
        if use_markov:
            logits = logits.to(torch.bfloat16)
        pending = torch.zeros((batch,), dtype=torch.int64)
        seeds = state.seed[:batch] ^ draft_domain
        offsets = torch.zeros((batch,), dtype=torch.int64)
        probs = torch.empty((batch, depth, vocab), dtype=torch.float32)
        valid = torch.empty((batch, depth), dtype=torch.bool)
        tokens = torch.zeros((batch, depth), dtype=torch.int64)
        zero_emb = torch.zeros((vocab, rank), dtype=torch.bfloat16) if use_markov else None
        zero_head = torch.zeros((vocab, rank), dtype=torch.bfloat16) if use_markov else None

        op = vs.PreparedVocabularySoftmax(
            logits, probs, valid, state, slots, gens, live, tokens,
            start=0, runtime=None, session=None, coordinator=None, name=f"func.pen.m{int(use_markov)}",
            embedding=zero_emb, head=zero_head, pending=pending if use_markov else None,
            seeds=seeds, offsets=offsets, tokens=tokens, stage_rows=use_markov,
        )
        op.prepare()
        op()
        expected_q = probs.clone()
        expected_v = valid.clone()
        expected_t = tokens.clone()
        # With strong presence penalty and identical base logits, step 0..2 must pick distinct tokens.
        assert expected_t[0, 0].item() != expected_t[0, 1].item()
        assert expected_t[0, 1].item() != expected_t[0, 2].item()

        op.functional()
        out_q, out_v, out_t = op.run(
            logits, torch.zeros_like(expected_t),
            pending=pending if use_markov else None,
            seeds=seeds, offsets=offsets,
        )
        torch.testing.assert_close(out_q, expected_q, rtol=0, atol=0)
        assert torch.equal(out_v, expected_v)
        assert torch.equal(out_t, expected_t)


def _check_run_step_bidirectional_gate_abi(vs, draft_domain):
    batch, vocab = 2, 64
    state = _fake_request_state(batch, vocab)
    state.parameters[:batch, 0] = 0.0
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    seeds = state.seed[:batch] ^ draft_domain
    offsets = torch.zeros((batch,), dtype=torch.int64)

    # Direction A: step_gated=True (width=3) called with run_step(..., step_gates=None).
    width = 3
    logits = torch.randn((batch, width, vocab), generator=torch.Generator().manual_seed(19))
    probs = torch.empty_like(logits)
    valid = torch.empty((batch, width), dtype=torch.bool)
    drafts = torch.zeros((batch, width), dtype=torch.int64)
    limits = torch.tensor([4, 2], dtype=torch.int32)
    op_gated = vs.PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, gens, live, drafts,
        start=0, runtime=None, session=None, coordinator=None, name="abi.gated",
        seeds=seeds, offsets=offsets, tokens=drafts, token_limits=limits,
    )
    assert op_gated.step_gated
    op_gated.prepare()
    op_gated.functional()
    out_p = torch.empty_like(logits)
    out_v = torch.empty_like(valid)
    out_t = torch.zeros_like(drafts)
    for step in range(width):
        op_gated.run_step(
            step, logits, out_t, seeds=seeds, offsets=offsets,
            probabilities=out_p, valid=out_v, tokens=out_t, token_limits=limits,
        )
    assert out_v[0].tolist() == [True, True, True]
    assert out_v[1].tolist() == [True, False, False]

    # Direction B: step_gated=False (width=1) called with prepare_proposal_step_gates + run_step(..., step_gates=gates).
    logits1 = logits[:, :1].contiguous()
    probs1 = torch.empty_like(logits1)
    valid1 = torch.empty((batch, 1), dtype=torch.bool)
    drafts1 = torch.zeros((batch, 1), dtype=torch.int64)
    limits1 = torch.tensor([2, 1], dtype=torch.int32)
    op_w1 = vs.PreparedVocabularySoftmax(
        logits1, probs1, valid1, state, slots, gens, live, drafts1,
        start=0, runtime=None, session=None, coordinator=None, name="abi.w1",
        seeds=seeds, offsets=offsets, tokens=drafts1, token_limits=limits1,
    )
    assert not op_w1.step_gated
    op_w1.prepare()
    op_w1.functional()
    out_p1 = torch.empty_like(logits1)
    out_v1 = torch.ones_like(valid1)
    out_t1 = torch.full_like(drafts1, -1)
    gates1 = op_w1.prepare_proposal_step_gates(limits1, valid=out_v1, tokens=out_t1)
    op_w1.run_step(
        0, logits1, out_t1, seeds=seeds, offsets=offsets,
        probabilities=out_p1, valid=out_v1, tokens=out_t1,
        token_limits=limits1, step_gates=gates1,
    )
    assert out_v1[:, 0].tolist() == [True, False]
    assert int(out_t1[1, 0].item()) == 0


def _check_compact_verification_fail_closed(vs, SpeculativeRngState):
    batch, width, tokens, vocab = 2, 8, 5, 64
    active_steps = 4
    blocks = 1
    state = _fake_request_state(batch, vocab)
    state.parameters[:batch, 0] = 1.0
    rng = SpeculativeRngState.allocate("cpu", capacity=4)
    rng.generation[:batch].fill_(7)
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)

    for query_limit, sample_limit, expect_valid in ((5, 5, True), (6, 5, False)):
        q_limits = torch.tensor([query_limit, 0], dtype=torch.int32)
        s_limits = torch.tensor([sample_limit, 0], dtype=torch.int32)
        sample_indices = torch.full((batch * width,), -1, dtype=torch.int64)
        sample_indices[:sample_limit] = torch.arange(sample_limit, dtype=torch.int64)

        compact_logits = torch.randn((tokens, vocab), generator=torch.Generator().manual_seed(90 + query_limit))
        draft_probs = torch.full((batch, width - 1, vocab), float("nan"))
        draft_probs[0, :active_steps] = torch.softmax(
            torch.randn((active_steps, vocab), generator=torch.Generator().manual_seed(11)), dim=-1
        )
        draft_masses = draft_probs.sum(dim=-1, keepdim=True)
        drafts = torch.zeros((batch, width - 1), dtype=torch.int64)
        draft_valid = torch.zeros((batch, width - 1), dtype=torch.bool)
        draft_valid[0, :active_steps] = True

        cmp_probs = torch.empty((tokens, vocab), dtype=torch.float32)
        cmp_valid = torch.empty((batch, width), dtype=torch.bool)
        cmp_masses = torch.empty((batch, width, blocks), dtype=torch.float32)

        t_op = vs.PreparedVocabularySoftmax(
            compact_logits, cmp_probs, cmp_valid, state, slots, gens, live, drafts,
            start=0, runtime=None, session=None, coordinator=None, name="compact.t",
            tile_masses=cmp_masses, token_limits=q_limits,
            sample_indices=sample_indices, sample_limits=s_limits,
        )
        t_op.prepare()
        v_op = vs.PreparedVocabularyBlockVerification(
            draft_probs, drafts, cmp_probs, state, slots, gens, live,
            start=0, runtime=None, session=None, coordinator=None, name="compact.v",
            rng=rng, draft_valid=draft_valid, target_valid=cmp_valid, token_limits=q_limits,
            draft_tile_masses=draft_masses, target_tile_masses=cmp_masses,
            sample_indices=sample_indices, sample_limits=s_limits,
        )
        v_op.prepare()
        t_op()
        out = v_op()
        summary = v_op.scratch["selected_summary"]
        assert torch.isfinite(summary).all()
        assert bool(out.valid[0].item()) is expect_valid
        if expect_valid:
            assert int(out.offered_drafts[0].item()) == active_steps
        else:
            assert int(out.offered_drafts[0].item()) == 0


def _check_nan_temp_filter_policy_and_logprob_requested(vs):
    batch, width, vocab = 4, 2, 64
    state = _fake_request_state(batch, vocab)
    # Row 0: valid + logprob requested; Row 1: valid + logprob NOT requested;
    # Row 2: NaN temperature; Row 3: out-of-range top_p (-0.1).
    state.parameters[0] = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    state.parameters[1] = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    state.parameters[2] = torch.tensor([float("nan"), 1.0, 0.0, 1.0, 0.0, 0.0])
    state.parameters[3] = torch.tensor([1.0, -0.1, 0.0, 1.0, 0.0, 0.0])

    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    drafts = torch.zeros((batch, width - 1), dtype=torch.int64)
    logits = torch.randn((batch, width, vocab), generator=torch.Generator().manual_seed(505))
    lp_req = torch.tensor([1, 0, 1, 1], dtype=torch.int32)

    # Eager + deferred target checks.
    for deferred in (False, True):
        probs = torch.empty_like(logits)
        valid = torch.empty((batch, width), dtype=torch.bool)
        raw_lse = torch.full((batch, width), -99.0, dtype=torch.float32)
        ns = torch.empty((batch, width, vs.NORM_STATS_WORDS), dtype=torch.float32) if deferred else None
        op = vs.PreparedVocabularySoftmax(
            logits, probs, valid, state, slots, gens, live, drafts,
            start=0, runtime=None, session=None, coordinator=None, name=f"nan.d{int(deferred)}",
            norm_stats=ns, raw_lse=raw_lse, logprob_requested=lp_req,
        )
        op.prepare()
        op()
        assert valid[0].all() and valid[1].all()
        assert not valid[2].any() and not valid[3].any()
        expected_lse0 = torch.logsumexp(logits[0].double(), dim=-1).float()
        torch.testing.assert_close(raw_lse[0], expected_lse0, rtol=1e-5, atol=1e-5)
        assert (raw_lse[1] == 0.0).all()

    # Batched Markov proposal (eager _finish_distribution_batched + _extract_and_stage_markov).
    emb = torch.zeros((vocab, 64), dtype=torch.bfloat16)
    head = torch.zeros((vocab, 64), dtype=torch.bfloat16)
    pending = torch.zeros(batch, dtype=torch.int64)
    seeds = torch.arange(batch, dtype=torch.int64)
    offsets = torch.zeros(batch, dtype=torch.int64)
    for deferred in (False, True):
        p_logits = logits[:, :width].contiguous().bfloat16()
        p_probs = torch.empty((batch, width, vocab), dtype=torch.float32)
        p_valid = torch.empty((batch, width), dtype=torch.bool)
        p_toks = torch.zeros((batch, width), dtype=torch.int64)
        p_ns = torch.empty((batch, width, vs.NORM_STATS_WORDS), dtype=torch.float32) if deferred else None
        op_m = vs.PreparedVocabularySoftmax(
            p_logits, p_probs, p_valid, state, slots, gens, live, p_toks,
            start=0, runtime=None, session=None, coordinator=None, name=f"markov.nan.d{int(deferred)}",
            embedding=emb, head=head, pending=pending, seeds=seeds, offsets=offsets,
            tokens=p_toks, norm_stats=p_ns, stage_rows=True,
        )
        assert op_m.use_batched_markov
        op_m.prepare()
        op_m()
        assert p_valid[0].all() and p_valid[1].all()
        assert not p_valid[2].any() and not p_valid[3].any()


def _check_point_mass_distribution_masses(vs, SpeculativeRngState):
    batch, width, vocab = 2, 3, 64
    state = _fake_request_state(batch, vocab)
    state.parameters[:batch, 0] = 1.0
    rng = SpeculativeRngState.allocate("cpu", capacity=4)
    rng.generation[:batch].fill_(7)
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)

    target_probs = torch.softmax(
        torch.randn((batch, width, vocab), generator=torch.Generator().manual_seed(777)), dim=-1
    )
    drafts = torch.tensor([[3, 7], [11, 15]], dtype=torch.int64)
    draft_valid = torch.ones((batch, width - 1), dtype=torch.bool)
    target_valid = torch.ones((batch, width), dtype=torch.bool)

    # point_mass_proposal=True with draft_probabilities=None and neither target_tile_masses nor
    # target_norm_stats must compile and execute _distribution_masses without touching DraftProbs.
    verify = vs.PreparedVocabularyBlockVerification(
        None, drafts, target_probs, state, slots, gens, live,
        start=0, runtime=None, session=None, coordinator=None, name="pm.masses",
        rng=rng, draft_valid=draft_valid, target_valid=target_valid,
        point_mass_proposal=True,
    )
    assert not verify.deferred_norm and not verify.precomputed_masses
    verify.prepare()
    assert verify._mass_op is not None
    assert verify._mass_op.options["POINT_MASS_PROPOSAL"] is True
    # Exercise _distribution_masses directly before _correction_tiles reuses scratch["partials"].
    verify.scratch["partials"].fill_(float("nan"))
    vs._launch_op(
        verify._mass_op,
        (target_probs, None, verify.scratch["partials"], None, None, None),
    )
    assert torch.isfinite(verify.scratch["partials"]).all()
    torch.testing.assert_close(
        verify.scratch["partials"][:, :, 0, 0],
        target_probs.sum(dim=-1),
        rtol=1e-5,
        atol=1e-5,
    )
    assert (verify.scratch["partials"][:, :, 1, 0] == 0.0).all()

    out = verify()
    assert out.valid.all()
    plane = verify.summary_words // 4
    sel = verify.scratch["selected_summary"]
    torch.testing.assert_close(sel[:, 2 * plane:2 * plane + width], target_probs.sum(dim=-1), rtol=1e-5, atol=1e-5)
    assert (sel[:, 3 * plane:3 * plane + (width - 1)] == 1.0).all()

    verify.functional()
    out_func = verify.run(None, drafts, target_probs, draft_valid, target_valid)
    assert out_func.valid.all()


def _check_width_one_none_draft_verification(vs, SpeculativeRngState):
    batch, width, vocab = 2, 1, 64
    state = _fake_request_state(batch, vocab)
    state.parameters[0, 0] = 1.0  # stochastic bonus draw
    state.parameters[1, 0] = 0.0  # greedy bonus draw
    rng = SpeculativeRngState.allocate("cpu", capacity=4)
    rng.generation[:batch].fill_(7)
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)

    logits = torch.randn((batch, width, vocab), generator=torch.Generator().manual_seed(808))
    greedy_expected = int(logits[1, 0].argmax().item())
    drafts = torch.zeros((batch, 0), dtype=torch.int64)
    draft_valid = torch.ones((batch, 0), dtype=torch.bool)

    # 1. Eager path with point_mass_proposal=False and draft_probabilities=None.
    eager_probs = torch.empty_like(logits)
    eager_valid = torch.empty((batch, width), dtype=torch.bool)
    soft_eager = vs.PreparedVocabularySoftmax(
        logits, eager_probs, eager_valid, state, slots, gens, live, drafts,
        start=0, runtime=None, session=None, coordinator=None, name="w1.soft.eager",
    )
    soft_eager.prepare()
    soft_eager()

    v_eager = vs.PreparedVocabularyBlockVerification(
        None, drafts, eager_probs, state, slots, gens, live,
        start=0, runtime=None, session=None, coordinator=None, name="w1.verify.eager",
        rng=rng, draft_valid=draft_valid, target_valid=eager_valid,
    )
    assert not v_eager.deferred_norm and not v_eager.precomputed_masses and not v_eager.point_mass_proposal
    v_eager.prepare()
    assert v_eager._mass_op is not None
    v_eager.scratch["partials"].fill_(float("nan"))
    vs._launch_op(v_eager._mass_op, (eager_probs, None, v_eager.scratch["partials"], None, None, None))
    assert torch.isfinite(v_eager.scratch["partials"]).all()
    torch.testing.assert_close(v_eager.scratch["partials"][:, :, 0, 0], eager_probs.sum(dim=-1), rtol=1e-5, atol=1e-5)
    assert (v_eager.scratch["partials"][:, :, 1, 0] == 0.0).all()

    out_eager = v_eager()
    assert out_eager.valid.all()
    assert (out_eager.proposed_count == 1).all()
    assert (out_eager.accepted_drafts == 0).all()
    assert (out_eager.offered_drafts == 0).all()
    assert 0 <= int(out_eager.token_ids[0, 0].item()) < vocab
    assert int(out_eager.token_ids[1, 0].item()) == greedy_expected

    v_eager.functional()
    out_eager_func = v_eager.run(None, drafts, eager_probs, draft_valid, eager_valid)
    assert out_eager_func.valid.all()
    assert torch.equal(out_eager_func.token_ids, out_eager.token_ids)

    # 2. Eager precomputed-masses path with target_tile_masses and draft_tile_masses=None.
    eager_masses = eager_probs.sum(dim=-1, keepdim=True)
    v_pre = vs.PreparedVocabularyBlockVerification(
        None, drafts, eager_probs, state, slots, gens, live,
        start=0, runtime=None, session=None, coordinator=None, name="w1.verify.pre",
        rng=rng, draft_valid=draft_valid, target_valid=eager_valid,
        target_tile_masses=eager_masses,
    )
    assert v_pre.precomputed_masses and not v_pre.deferred_norm
    v_pre.prepare()
    out_pre = v_pre()
    assert out_pre.valid.all()
    assert torch.equal(out_pre.token_ids, out_eager.token_ids)
    v_pre.functional()
    out_pre_func = v_pre.run(
        None, drafts, eager_probs, draft_valid, eager_valid, target_tile_masses=eager_masses,
    )
    assert out_pre_func.valid.all()
    assert torch.equal(out_pre_func.token_ids, out_eager.token_ids)

    # 3. Deferred path with draft_probabilities=None and draft_norm_stats=None.
    def_scores = torch.empty_like(logits)
    def_valid = torch.empty((batch, width), dtype=torch.bool)
    def_ns = torch.empty((batch, width, vs.NORM_STATS_WORDS), dtype=torch.float32)
    soft_def = vs.PreparedVocabularySoftmax(
        logits, def_scores, def_valid, state, slots, gens, live, drafts,
        start=0, runtime=None, session=None, coordinator=None, name="w1.soft.deferred",
        norm_stats=def_ns,
    )
    soft_def.prepare()
    soft_def()

    v_def = vs.PreparedVocabularyBlockVerification(
        None, drafts, def_scores, state, slots, gens, live,
        start=0, runtime=None, session=None, coordinator=None, name="w1.verify.deferred",
        rng=rng, draft_valid=draft_valid, target_valid=def_valid,
        target_norm_stats=def_ns,
    )
    assert v_def.deferred_norm and not v_def.point_mass_proposal
    v_def.prepare()
    out_def = v_def()
    assert out_def.valid.all()
    assert (out_def.proposed_count == 1).all()
    assert (out_def.accepted_drafts == 0).all()
    assert (out_def.offered_drafts == 0).all()
    assert torch.equal(out_def.token_ids, out_eager.token_ids)

    v_def.functional()
    out_def_func = v_def.run(
        None, drafts, def_scores, draft_valid, def_valid, target_norm_stats=def_ns,
    )
    assert out_def_func.valid.all()
    assert torch.equal(out_def_func.token_ids, out_eager.token_ids)


def _check_run_step_bound_defaults_and_functional_fail_closed(vs, draft_domain):
    batch, depth, vocab = 2, 2, 64
    state = _fake_request_state(batch, vocab)
    state.parameters[:batch, 0] = 0.0
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    logits = torch.randn((batch, depth, vocab), generator=torch.Generator().manual_seed(911), dtype=torch.float32)
    probs = torch.empty_like(logits)
    valid = torch.empty((batch, depth), dtype=torch.bool)
    tokens = torch.zeros((batch, depth), dtype=torch.int64)
    pending = torch.tensor([1, 2], dtype=torch.int64)
    seeds = state.seed[:batch] ^ draft_domain
    offsets = torch.zeros(batch, dtype=torch.int64)

    op = vs.PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, gens, live, tokens,
        start=0, runtime=None, session=None, coordinator=None, name="runstep.defaults",
        pending=pending, seeds=seeds, offsets=offsets, tokens=tokens,
    )
    op.prepare()
    # Bound mode: omitting pending/seeds/offsets must fall back to bound tensors, never pass NULL.
    op.run_step(0, logits, tokens)
    assert valid[:, 0].all()
    assert torch.equal(tokens[:, 0], logits[:, 0].argmax(dim=-1))

    # Functional mode: omitting seeds/offsets must fail closed with ValueError instead of NULL deref.
    op.functional()
    try:
        op.run_step(0, logits, tokens)
    except ValueError:
        pass
    else:
        raise AssertionError("functional run_step without seeds/offsets must raise ValueError")


def _check_sun_clamped_prefix_ratio_and_bad_pq(vs, SpeculativeRngState):
    batch, width, vocab = 2, 4, 64
    state = _fake_request_state(batch, vocab)
    state.parameters[:batch, 0] = 1.0
    rng = SpeculativeRngState.allocate("cpu", capacity=4)
    rng.generation[:batch].fill_(7)
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)

    # Row 0: at s=0, draft selects token 5 with p_0[5] = 0.5 > 0 and q_0[5] = 0.0 ->
    # Sun et al. clamped prefix ratio at pos=1 MUST stay 1.0 (not collapse to 0.0), so
    # pos=1 residual max(1.0 * p_1 - q_1, 0) remains strictly positive and row 0 stays valid.
    # Row 1: has a negative non-selected probability in target_probs -> Stage 2 bad_pq rejects it.
    target_probs = torch.full((batch, width, vocab), 0.0, dtype=torch.float32)
    draft_probs = torch.full((batch, width - 1, vocab), 0.0, dtype=torch.float32)

    target_probs[0, 0, 5] = 0.5
    target_probs[0, 0, 6] = 0.5
    draft_probs[0, 0, 5] = 0.0
    draft_probs[0, 0, 7] = 1.0

    target_probs[0, 1, 10] = 0.8
    target_probs[0, 1, 11] = 0.2
    draft_probs[0, 1, 10] = 0.2
    draft_probs[0, 1, 11] = 0.8

    target_probs[0, 2, 12] = 1.0
    draft_probs[0, 2, 12] = 1.0
    target_probs[0, 3, 13] = 1.0

    # Row 1: normalized sum == 1.0, selected entries positive, but non-selected token 20 is negative.
    target_probs[1, :, 1] = 1.2
    target_probs[1, :, 20] = -0.2
    draft_probs[1, :, 1] = 1.0

    drafts = torch.tensor([[5, 10, 12], [1, 1, 1]], dtype=torch.int64)
    draft_valid = torch.ones((batch, width - 1), dtype=torch.bool)
    target_valid = torch.ones((batch, width), dtype=torch.bool)

    verify = vs.PreparedVocabularyBlockVerification(
        draft_probs, drafts, target_probs, state, slots, gens, live,
        start=0, runtime=None, session=None, coordinator=None, name="sun.badpq",
        rng=rng, draft_valid=draft_valid, target_valid=target_valid,
    )
    verify.prepare()
    out = verify()
    assert bool(out.valid[0].item())
    # Because rho_1 == 1.0 (clamped) and p_1[10]=0.8 > q_1[10]=0.2, pos=1 residual sum must be > 0.
    plane = verify.summary_words // 4
    res_pos1 = float(verify.scratch["residual_summary"][0, 1].item())
    assert abs(res_pos1 - 0.6) < 1e-4, f"expected clamped prefix ratio 1.0 -> residual 0.6, got {res_pos1}"
    # Row 1 must be invalidated by Stage-2 bad_pq detection (negative non-selected probability).
    assert not bool(out.valid[1].item())
    assert int(out.accepted_drafts[1].item()) == 0
    assert int(out.proposed_count[1].item()) == 0
    assert float(verify.scratch["residual_summary"][1, 3 * plane].item()) != 0.0


def test_correction_block_grammar_delivery_tc_dtype_and_mixed_verify_run_contracts(monkeypatch):
    from hyperflare_recipes.components import vocabulary_sampling as vs
    from hyperflare_recipes.components.markov_sampling import RowScaledFP8MarkovWeight
    from hyperflare_recipes.components.speculation import SpeculativeRngState

    monkeypatch.setattr(vs, "prepare_triton", _stub_prepare_triton)
    monkeypatch.setattr(vs, "_launch_op", lambda kernel_op, args: None)
    monkeypatch.setattr(vs, "_call_exchange", lambda ex, pkt, output=None, gate=None: output)

    assert vs.DEFAULT_VERIFY_CORRECTION_BLOCK == 1024

    batch, width, rank = 4, 3, 64
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    rng = SpeculativeRngState.allocate("cpu", capacity=max(batch, 4))

    # 1. correction_block must be honored on large shards and capped to pow2(local, 64) on small shards.
    for local, cb, expected in (
        (2048, 256, 256),
        (2048, 512, 512),
        (2048, 1024, 1024),
        (300, 256, 256),
        (300, 1024, 512),
        (32, 1024, 64),
    ):
        st = _fake_request_state(batch, local)
        v = vs.PreparedVocabularyBlockVerification(
            torch.zeros((batch, width - 1, local), dtype=torch.float32),
            torch.zeros((batch, width - 1), dtype=torch.int64),
            torch.zeros((batch, width, local), dtype=torch.float32),
            st, slots, gens, live,
            start=0, runtime=None, session=None, coordinator=None, name=f"cb.{local}.{cb}",
            rng=rng,
            draft_valid=torch.ones((batch, width - 1), dtype=torch.bool),
            target_valid=torch.ones((batch, width), dtype=torch.bool),
            correction_block=cb,
        )
        assert v._stage2_block == expected
        assert v._corr_blocks == (local + expected - 1) // expected

    # 2. Explicit grammar_delivery on batched Markov proposal disables batched/TC Markov bypass.
    vocab = 64
    state = _fake_request_state(batch, vocab)
    fake_gd = SimpleNamespace(
        mask_words=(vocab + 31) // 32,
        max_packed_rows=batch * width,
        row_mask_index=torch.full((batch * width,), -1, dtype=torch.int32),
        masks=torch.zeros((4, (vocab + 31) // 32), dtype=torch.int32),
        ready=SimpleNamespace(cuda_event=0),
        timings=None,
        readiness_interval=None,
    )
    logits = torch.zeros((batch, width - 1, vocab), dtype=torch.bfloat16)
    probs = torch.empty((batch, width - 1, vocab), dtype=torch.float32)
    valid = torch.empty((batch, width - 1), dtype=torch.bool)
    tokens = torch.zeros((batch, width - 1), dtype=torch.int64)
    pending = torch.zeros((batch,), dtype=torch.int64)
    seeds = torch.zeros((batch,), dtype=torch.int64)
    offsets = torch.zeros((batch,), dtype=torch.int64)
    emb_bf16 = torch.zeros((vocab, rank), dtype=torch.bfloat16)
    head_bf16 = torch.zeros((vocab, rank), dtype=torch.bfloat16)
    head_fp8 = RowScaledFP8MarkovWeight(
        values=torch.zeros((vocab, rank), dtype=torch.float8_e4m3fn),
        scale=torch.ones((vocab,), dtype=torch.float32),
    )

    op_gd = vs.PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, gens, live, tokens,
        start=0, runtime=None, session=None, coordinator=None, name="markov.gd",
        embedding=emb_bf16, head=head_bf16, pending=pending, seeds=seeds, offsets=offsets,
        tokens=tokens, grammar_delivery=fake_gd,
    )
    assert op_gd.grammar_delivery is fake_gd
    assert not op_gd.use_batched_markov
    assert not op_gd.use_tiled_markov
    assert not op_gd._use_tc_markov
    op_gd.prepare()
    assert op_gd.steps[0][0].kernel is vs._score_tiles
    assert op_gd.steps[0][0].options["HAS_ASYNC_GRAMMAR"] is True

    # 3. _use_tc_markov enables BF16/FP8 Markov weights and refuses FP32 weights to avoid silent downcast.
    assert "step" in vs._vocab_score_tiles_markov_tc.do_not_specialize

    op_bf16 = vs.PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, gens, live, tokens,
        start=0, runtime=None, session=None, coordinator=None, name="markov.bf16",
        embedding=emb_bf16, head=head_bf16, pending=pending, seeds=seeds, offsets=offsets,
        tokens=tokens,
    )
    assert op_bf16._use_tc_markov is True
    op_fp8 = vs.PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, gens, live, tokens,
        start=0, runtime=None, session=None, coordinator=None, name="markov.fp8",
        embedding=emb_bf16, head=head_fp8, pending=pending, seeds=seeds, offsets=offsets,
        tokens=tokens,
    )
    assert op_fp8._use_tc_markov is True
    op_fp32_emb = vs.PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, gens, live, tokens,
        start=0, runtime=None, session=None, coordinator=None, name="markov.fp32emb",
        embedding=emb_bf16.float(), head=head_bf16, pending=pending, seeds=seeds, offsets=offsets,
        tokens=tokens,
    )
    assert op_fp32_emb._use_tc_markov is False
    op_fp32_head = vs.PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, gens, live, tokens,
        start=0, runtime=None, session=None, coordinator=None, name="markov.fp32head",
        embedding=emb_bf16, head=head_bf16.float(), pending=pending, seeds=seeds, offsets=offsets,
        tokens=tokens,
    )
    assert op_fp32_head._use_tc_markov is False

    # 3b. _direct_tp1_deferred requires a scoring kernel implementing DIRECT_TP1_FINALIZE.
    ns_markov = torch.empty((batch, width - 1, vs.NORM_STATS_WORDS), dtype=torch.float32)
    op_tc_direct = vs.PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, gens, live, tokens,
        start=0, runtime=None, session=None, coordinator=None, name="markov.tc.direct",
        embedding=emb_bf16, head=head_bf16, pending=pending, seeds=seeds, offsets=offsets,
        tokens=tokens, norm_stats=ns_markov, stage_rows=False, fused_summary=True,
    )
    assert op_tc_direct._use_tc_markov is True
    assert op_tc_direct._direct_tp1_deferred is True
    op_tc_direct.prepare()
    assert op_tc_direct.steps[0][2] is None

    for label, e_w, h_w, opt in (
        ("opt0", emb_bf16, head_bf16, 0),
        ("rank8", torch.zeros((vocab, 8), dtype=torch.bfloat16), torch.zeros((vocab, 8), dtype=torch.bfloat16), 3),
        ("fp32", emb_bf16.float(), head_bf16.float(), 3),
    ):
        op_nontc = vs.PreparedVocabularySoftmax(
            logits, probs, valid, state, slots, gens, live, tokens,
            start=0, runtime=None, session=None, coordinator=None, name=f"markov.nontc.{label}",
            embedding=e_w, head=h_w, pending=pending, seeds=seeds, offsets=offsets,
            tokens=tokens, norm_stats=ns_markov, stage_rows=False, fused_summary=True,
            markov_batched_opt=opt,
        )
        assert op_nontc._use_tc_markov is False
        assert op_nontc.use_batched_markov is True
        assert op_nontc._direct_tp1_deferred is False
        op_nontc.prepare()
        assert op_nontc.steps[0][2] is not None
        assert op_nontc.steps[0][2].kernel is vs._finalize_distribution_stats

    # 4. PreparedVocabularyBlockVerification.run() accepts mixed deferred/eager & precomputed/scanned contracts.
    dp = torch.zeros((batch, width - 1, vocab), dtype=torch.float32)
    tp = torch.zeros((batch, width, vocab), dtype=torch.float32)
    dr = torch.zeros((batch, width - 1), dtype=torch.int64)
    dv = torch.ones((batch, width - 1), dtype=torch.bool)
    tv = torch.ones((batch, width), dtype=torch.bool)
    tns = torch.zeros((batch, width, vs.NORM_STATS_WORDS), dtype=torch.float32)
    dns = torch.zeros((batch, width - 1, vs.NORM_STATS_WORDS), dtype=torch.float32)
    ttm = torch.zeros((batch, width, 1), dtype=torch.float32)
    dtm = torch.zeros((batch, width - 1, 1), dtype=torch.float32)

    mixed_cases = (
        ("tdef.deager", tns, None, None, None),
        ("tdef.dpre", tns, None, None, dtm),
        ("teager.ddef", None, dns, None, None),
        ("tpre.ddef", None, dns, ttm, None),
        ("tpre.dscan", None, None, ttm, None),
        ("tscan.dpre", None, None, None, dtm),
    )
    for label, c_tns, c_dns, c_ttm, c_dtm in mixed_cases:
        v_mix = vs.PreparedVocabularyBlockVerification(
            dp, dr, tp, state, slots, gens, live,
            start=0, runtime=None, session=None, coordinator=None, name=f"verify.mix.{label}",
            rng=rng, draft_valid=dv, target_valid=tv,
            target_norm_stats=c_tns, draft_norm_stats=c_dns,
            target_tile_masses=c_ttm, draft_tile_masses=c_dtm,
        )
        v_mix.prepare()
        v_mix.functional()
        # Exact prepared signature succeeds.
        v_mix.run(
            dp, dr, tp, dv, tv,
            target_norm_stats=c_tns, draft_norm_stats=c_dns,
            target_tile_masses=c_ttm, draft_tile_masses=c_dtm,
        )
        # Flipping draft_norm_stats fails closed.
        with pytest.raises(ValueError, match="draft_norm_stats"):
            v_mix.run(
                dp, dr, tp, dv, tv,
                target_norm_stats=c_tns, draft_norm_stats=(None if c_dns is not None else dns),
                target_tile_masses=c_ttm, draft_tile_masses=c_dtm,
            )
        # Flipping target_tile_masses fails closed.
        with pytest.raises(ValueError, match="target_tile_masses"):
            v_mix.run(
                dp, dr, tp, dv, tv,
                target_norm_stats=c_tns, draft_norm_stats=c_dns,
                target_tile_masses=(None if c_ttm is not None else ttm), draft_tile_masses=c_dtm,
            )
        # Flipping draft_tile_masses fails closed.
        with pytest.raises(ValueError, match="draft_tile_masses"):
            v_mix.run(
                dp, dr, tp, dv, tv,
                target_norm_stats=c_tns, draft_norm_stats=c_dns,
                target_tile_masses=c_ttm, draft_tile_masses=(None if c_dtm is not None else dtm),
            )

    # point_mass_proposal prepared with draft_tile_masses/draft_norm_stats accepts both None and the prepared arg.
    v_pm_tm = vs.PreparedVocabularyBlockVerification(
        dp, dr, tp, state, slots, gens, live,
        start=0, runtime=None, session=None, coordinator=None, name="verify.pm.tm",
        rng=rng, draft_valid=dv, target_valid=tv,
        target_tile_masses=ttm, draft_tile_masses=dtm, point_mass_proposal=True,
    )
    v_pm_tm.prepare()
    v_pm_tm.functional()
    v_pm_tm.run(dp, dr, tp, dv, tv, target_tile_masses=ttm, draft_tile_masses=dtm)
    v_pm_tm.run(None, dr, tp, dv, tv, target_tile_masses=ttm, draft_tile_masses=None)
    with pytest.raises(ValueError, match="draft_norm_stats"):
        v_pm_tm.run(None, dr, tp, dv, tv, target_tile_masses=ttm, draft_norm_stats=dns)


def _check_staged_pending_oob_fail_closed(vs, draft_domain):
    vocab, rank, width = 64, 16, 2
    gen = torch.Generator().manual_seed(701)
    emb = (torch.randn((vocab, rank), generator=gen) * 0.25).bfloat16()
    head = (torch.randn((vocab, rank), generator=gen) * 0.25).bfloat16()

    # Check single-row (_score_tiles), batched non-TC (opt=0), and batched TC (opt=3) with stage_rows=True.
    for batch, opt, pending_vals, expected_valid0 in (
        (1, 0, [-1], [False]),
        (1, 0, [vocab], [False]),
        (1, 0, [5], [True]),
        (3, 0, [5, -1, vocab], [True, False, False]),
        (3, 3, [5, -1, vocab], [True, False, False]),
    ):
        state = _fake_request_state(batch, vocab)
        state.parameters[:batch, 0] = 0.0
        slots = torch.arange(batch, dtype=torch.int32)
        gens = torch.full((batch,), 7, dtype=torch.int64)
        live = torch.tensor([batch], dtype=torch.int32)
        logits = torch.randn((batch, width, vocab), generator=gen).bfloat16()
        pending = torch.tensor(pending_vals, dtype=torch.int64)
        seeds = state.seed[:batch] ^ draft_domain
        offsets = torch.zeros((batch,), dtype=torch.int64)
        limits = torch.full((batch,), width + 1, dtype=torch.int32)

        for staged in (False, True):
            probs = torch.empty((batch, width, vocab), dtype=torch.float32)
            valid = torch.empty((batch, width), dtype=torch.bool)
            tokens = torch.zeros((batch, width), dtype=torch.int64)
            ns = torch.empty((batch, width, vs.NORM_STATS_WORDS), dtype=torch.float32)
            op = vs.PreparedVocabularySoftmax(
                logits, probs, valid, state, slots, gens, live, tokens,
                start=0, runtime=None, session=None, coordinator=None,
                name=f"oob.b{batch}.o{opt}.s{int(staged)}",
                embedding=emb, head=head, pending=pending, seeds=seeds, offsets=offsets,
                tokens=tokens, norm_stats=ns, token_limits=limits,
                stage_rows=staged, markov_batched_opt=opt,
            )
            op.prepare()
            op()
            assert valid[:, 0].tolist() == expected_valid0, (
                f"mismatch for batch={batch}, opt={opt}, staged={staged}: {valid[:, 0].tolist()} vs {expected_valid0}"
            )


def _check_batched_markov_explicit_grammar_delivery(vs, draft_domain):
    batch, width, vocab, rank = 3, 2, 64, 16
    state = _fake_request_state(batch, vocab)
    state.parameters[:batch, 0] = 0.0
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    emb = torch.zeros((vocab, rank), dtype=torch.bfloat16)
    head = torch.zeros((vocab, rank), dtype=torch.bfloat16)
    # Token 0 has the largest logit, but async grammar only allows token (10 + row) on step 0.
    logits = torch.zeros((batch, width, vocab), dtype=torch.bfloat16)
    logits[:, :, 0] = 20.0
    for r in range(batch):
        logits[r, 0, 10 + r] = 5.0
        logits[r, 1, 20 + r] = 5.0

    mask_words = (vocab + 31) // 32
    masks = torch.zeros((batch * width, mask_words), dtype=torch.int32)
    row_mask_index = torch.arange(batch * width, dtype=torch.int32)
    for r in range(batch):
        t0 = 10 + r
        t1 = 20 + r
        masks[r * width + 0, t0 // 32] = 1 << (t0 % 32)
        masks[r * width + 1, t1 // 32] = 1 << (t1 % 32)

    fake_gd = SimpleNamespace(
        mask_words=mask_words,
        max_packed_rows=batch * width,
        row_mask_index=row_mask_index,
        masks=masks,
        ready=SimpleNamespace(cuda_event=0),
        timings=None,
        readiness_interval=None,
    )
    probs = torch.empty((batch, width, vocab), dtype=torch.float32)
    valid = torch.empty((batch, width), dtype=torch.bool)
    tokens = torch.zeros((batch, width), dtype=torch.int64)
    pending = torch.zeros((batch,), dtype=torch.int64)
    seeds = state.seed[:batch] ^ draft_domain
    offsets = torch.zeros((batch,), dtype=torch.int64)

    op = vs.PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, gens, live, tokens,
        start=0, runtime=None, session=None, coordinator=None, name="markov.gd.interp",
        embedding=emb, head=head, pending=pending, seeds=seeds, offsets=offsets,
        tokens=tokens, grammar_delivery=fake_gd,
    )
    assert not op._use_tc_markov and not op.use_batched_markov
    op.prepare()
    op()
    assert valid.all()
    for r in range(batch):
        assert int(tokens[r, 0].item()) == 10 + r
        assert int(tokens[r, 1].item()) == 20 + r


def _check_mixed_verification_functional_run_and_residual_layout(vs, SpeculativeRngState):
    batch, width, vocab = 4, 3, 64
    state = _fake_request_state(batch, vocab)
    state.parameters[:batch, 0] = 1.0
    rng = SpeculativeRngState.allocate("cpu", capacity=max(batch, 4))
    rng.generation[:batch].fill_(7)
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)

    # Mixed contract: target deferred (log-scores + norm_stats) + draft eager probabilities.
    target_scores = torch.full((batch, width, vocab), -float("inf"), dtype=torch.float32)
    target_ns = torch.zeros((batch, width, vs.NORM_STATS_WORDS), dtype=torch.float32)
    draft_probs = torch.zeros((batch, width - 1, vocab), dtype=torch.float32)
    drafts = torch.full((batch, width - 1), 2, dtype=torch.int64)

    p0 = torch.tensor([0.5, 0.5], dtype=torch.float32)
    q0 = torch.tensor([0.5, 0.5], dtype=torch.float32)
    p1 = torch.tensor([0.8, 0.2], dtype=torch.float32)
    q1 = torch.tensor([0.2, 0.8], dtype=torch.float32)
    for r in range(batch):
        # pos 0: token 2 has p=0.5, q=0.5 -> rho_1 = 1.0.
        target_scores[r, 0, 2] = float(torch.log(p0[0]))
        target_scores[r, 0, 3] = float(torch.log(p0[1]))
        target_ns[r, 0] = torch.tensor([0.0, 1.0, 1.0, -1.0])
        draft_probs[r, 0, 2] = float(q0[0])
        draft_probs[r, 0, 3] = float(q0[1])
        # pos 1: token 2 has p=0.8, q=0.2 -> residual sum m_1 = max(1.0 * 0.8 - 0.2, 0) = 0.6.
        target_scores[r, 1, 2] = float(torch.log(p1[0]))
        target_scores[r, 1, 3] = float(torch.log(p1[1]))
        target_ns[r, 1] = torch.tensor([0.0, 1.0, 1.0, -1.0])
        draft_probs[r, 1, 2] = float(q1[0])
        draft_probs[r, 1, 3] = float(q1[1])
        # pos 2: one-hot target at token 4.
        target_scores[r, 2, 4] = 0.0
        target_ns[r, 2] = torch.tensor([0.0, 1.0, 1.0, -1.0])

    draft_valid = torch.ones((batch, width - 1), dtype=torch.bool)
    target_valid = torch.ones((batch, width), dtype=torch.bool)

    verify = vs.PreparedVocabularyBlockVerification(
        draft_probs, drafts, target_scores, state, slots, gens, live,
        start=0, runtime=None, session=None, coordinator=None, name="mix.res.layout",
        rng=rng, draft_valid=draft_valid, target_valid=target_valid,
        target_norm_stats=target_ns,
    )
    verify.prepare()
    # Single-channel layout: (batch, world * summary_words) with m_res[row, pos] at residual[row, pos].
    assert verify.scratch["residual"].shape == (batch, verify.summary_words)
    out_bound = verify()
    assert out_bound.valid.all()
    for r in range(batch):
        flat = verify.scratch["residual"].view(-1)
        m1 = float(flat[r * 32 + 1].item())
        assert abs(m1 - 0.6) < 1e-4, f"row {r}: expected residual[row * 32 + 1] == 0.6, got {m1}"

    # Functional replay with the exact same mixed target-deferred + draft-eager contract succeeds.
    verify.functional()
    out_func = verify.run(
        draft_probs, drafts, target_scores, draft_valid, target_valid,
        target_norm_stats=target_ns,
    )
    assert out_func.valid.all()
    assert torch.equal(out_func.token_ids, out_bound.token_ids)
    assert torch.equal(out_func.accepted_drafts, out_bound.accepted_drafts)


def _check_non_tc_batched_markov_tp1_fused_deferred(vs, draft_domain):
    batch, width, vocab = 2, 3, 64
    gen = torch.Generator().manual_seed(909)
    state = _fake_request_state(batch, vocab)
    state.parameters[:batch, 0] = 0.8
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    logits = torch.randn((batch, width, vocab), generator=gen, dtype=torch.float32)
    pending = torch.tensor([4, 19], dtype=torch.int64)
    seeds = state.seed[:batch] ^ draft_domain
    offsets = torch.full((batch,), 16, dtype=torch.int64)
    emb_bf16 = (torch.randn((vocab, 16), generator=gen) * 0.2).bfloat16()
    head_bf16 = (torch.randn((vocab, 16), generator=gen) * 0.2).bfloat16()
    emb_rank8 = (torch.randn((vocab, 8), generator=gen) * 0.2).bfloat16()
    head_rank8 = (torch.randn((vocab, 8), generator=gen) * 0.2).bfloat16()

    cases = (
        ("opt0", emb_bf16, head_bf16, 0),
        ("fp32", emb_bf16.float(), head_bf16.float(), 3),
        ("rank8", emb_rank8, head_rank8, 3),
    )
    for label, emb_w, head_w, opt in cases:
        results = {}
        for fused in (False, True):
            probs = torch.full((batch, width, vocab), float("nan"), dtype=torch.float32)
            valid = torch.zeros((batch, width), dtype=torch.bool)
            tokens = torch.full((batch, width), -1, dtype=torch.int64)
            ns = torch.full((batch, width, vs.NORM_STATS_WORDS), float("nan"), dtype=torch.float32)
            conf = torch.full((batch, width), float("nan"), dtype=torch.float32)
            op = vs.PreparedVocabularySoftmax(
                logits, probs, valid, state, slots, gens, live, tokens,
                start=0, runtime=None, session=None, coordinator=None,
                name=f"nontc.tp1.{label}.f{int(fused)}",
                embedding=emb_w, head=head_w, pending=pending, seeds=seeds, offsets=offsets,
                tokens=tokens, norm_stats=ns, confidence=conf,
                stage_rows=False, markov_batched_opt=opt, fused_summary=fused,
            )
            assert op._use_tc_markov is False
            assert op.use_batched_markov is True
            assert op._direct_tp1_deferred is False
            op.prepare()
            assert op.steps[0][2] is not None
            op()
            assert valid.all(), f"{label} fused={fused}: expected all valid rows"
            assert (tokens >= 0).all() and (tokens < vocab).all()
            assert torch.isfinite(ns).all()
            assert torch.isfinite(conf).all()
            results[fused] = (valid.clone(), tokens.clone(), ns.clone(), conf.clone())

        assert torch.equal(results[True][0], results[False][0]), f"{label}: valid mismatch"
        assert torch.equal(results[True][1], results[False][1]), f"{label}: tokens mismatch"
        torch.testing.assert_close(results[True][2], results[False][2], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(results[True][3], results[False][3], rtol=1e-6, atol=1e-6)


def _check_block_verification_fused_summary_and_greedy_fastpath(vs, draft_domain, SpeculativeRngState):
    """Verify bit-exact parity of fused Stage-2 summary and O(1) greedy fast path across multi-tile & single-tile."""
    from hyperflare_recipes.components.speculation import SpeculativeAcceptance

    batch, width, vocab = 6, 4, 600
    depth = width - 1
    gen = torch.Generator().manual_seed(4242)
    state = _fake_request_state(batch, vocab)
    # Row 0: greedy match then mismatch then bonus; Row 1: greedy limit=2; Row 2: stochastic;
    # Row 3: stochastic with compact bad_phys or limit=1; Row 4: greedy inactive via live_rows; Row 5: stochastic inactive.
    state.parameters[:batch, 0] = torch.tensor([0.0, 0.0, 0.8, 0.7, 0.0, 0.9])
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    token_limits = torch.tensor([4, 2, 3, 4, 4, 3], dtype=torch.int32)

    draft_logits = torch.randn((batch, depth, vocab), generator=gen) * 0.5
    draft_logits[0, 0].fill_(-5.0)
    draft_logits[0, 0, 17] = 5.0
    draft_logits[0, 1].fill_(-5.0)
    draft_logits[0, 1, 300] = 5.0
    draft_logits[0, 2].fill_(-5.0)
    draft_logits[0, 2, 580] = 5.0
    draft_logits[1, 0].fill_(-5.0)
    draft_logits[1, 0, 400] = 5.0

    expanded_target_logits = torch.randn((batch, width, vocab), generator=gen) * 0.5
    expanded_target_logits[0, 0].fill_(-5.0)
    expanded_target_logits[0, 0, 17] = 5.0
    expanded_target_logits[0, 1].fill_(-5.0)
    expanded_target_logits[0, 1, 590] = 5.0
    expanded_target_logits[0, 2].fill_(-5.0)
    expanded_target_logits[0, 2, 260] = 5.0
    expanded_target_logits[0, 3].fill_(-5.0)
    expanded_target_logits[0, 3, vocab - 1] = 5.0
    expanded_target_logits[1, 0].fill_(-5.0)
    expanded_target_logits[1, 0, 400] = 5.0
    expanded_target_logits[1, 1].fill_(-5.0)
    expanded_target_logits[1, 1, 513] = 5.0

    seeds = state.seed[:batch] ^ draft_domain
    offsets = torch.full((batch,), 32, dtype=torch.int64)
    draft_tokens = torch.zeros((batch, depth), dtype=torch.int64)
    draft_probs_def = torch.empty((batch, depth, vocab), dtype=torch.float32)
    draft_valid = torch.empty((batch, depth), dtype=torch.bool)
    draft_ns = torch.empty((batch, depth, vs.NORM_STATS_WORDS), dtype=torch.float32)
    prop = vs.PreparedVocabularySoftmax(
        draft_logits, draft_probs_def, draft_valid, state, slots, gens, live, draft_tokens,
        start=0, runtime=None, session=None, coordinator=None, name="verify_fused.prop",
        seeds=seeds, offsets=offsets, tokens=draft_tokens, norm_stats=draft_ns,
    )
    prop.prepare()
    prop()

    # Also compute eager normalized probabilities for non-deferred fused_summary parity.
    draft_probs_eager = torch.empty((batch, depth, vocab), dtype=torch.float32)
    draft_valid_eager = torch.empty((batch, depth), dtype=torch.bool)
    draft_tm_eager = torch.empty((batch, depth, 3), dtype=torch.float32)
    prop_e = vs.PreparedVocabularySoftmax(
        draft_logits, draft_probs_eager, draft_valid_eager, state, slots, gens, live, draft_tokens.clone(),
        start=0, runtime=None, session=None, coordinator=None, name="verify_fused.prop_e",
        seeds=seeds, offsets=offsets, tokens=draft_tokens.clone(), tile_masses=draft_tm_eager,
    )
    prop_e.prepare()
    prop_e()

    def _assert_bit_exact(actual, expected):
        for field_name in SpeculativeAcceptance.__dataclass_fields__:
            lhs = getattr(actual, field_name)
            rhs = getattr(expected, field_name)
            if lhs.is_floating_point():
                assert torch.equal(lhs.view(torch.int32), rhs.view(torch.int32)), field_name
            else:
                assert torch.equal(lhs, rhs), field_name

    # Test cases: (deferred, correction_block, point_mass, compact, inject_bad_phys)
    cases = (
        (True, 256, False, False, False),   # BLOCKS=3 > 1, deferred, greedy + stochastic
        (True, 1024, False, False, False),  # BLOCKS=1 direct store, deferred, greedy + stochastic
        (True, 256, True, True, True),      # BLOCKS=3 > 1, point_mass + compact + OOB bad_phys on row 3
        (False, 256, False, False, False),  # BLOCKS=3 > 1, eager non-deferred
    )
    for deferred, cb, point_mass, compact, inject_bad_phys in cases:
        live.fill_(batch)
        if compact:
            sample_limits = torch.tensor([4, 2, 3, 4, 4, 3], dtype=torch.int32)
            total_tokens = int(sample_limits.sum().item())
            sample_indices = torch.full((batch * width,), -1, dtype=torch.int64)
            compact_logits = torch.empty((total_tokens, vocab), dtype=torch.float32)
            cursor = total_tokens - 1
            for r in range(batch):
                for p in range(int(sample_limits[r].item())):
                    sample_indices[r * width + p] = cursor
                    compact_logits[cursor].copy_(expanded_target_logits[r, p])
                    cursor -= 1
            t_logits = compact_logits
        else:
            sample_indices = None
            sample_limits = None
            t_logits = expanded_target_logits

        t_probs = torch.empty_like(t_logits, dtype=torch.float32)
        t_valid = torch.empty((batch, width), dtype=torch.bool)
        t_ns = torch.empty((batch, width, vs.NORM_STATS_WORDS), dtype=torch.float32) if deferred else None
        t_tm = None if deferred else torch.empty((batch, width, 3), dtype=torch.float32)
        t_op = vs.PreparedVocabularySoftmax(
            t_logits, t_probs, t_valid, state, slots, gens, live, draft_tokens,
            start=0, runtime=None, session=None, coordinator=None, name=f"vf.t.{int(deferred)}.{cb}",
            norm_stats=t_ns, tile_masses=t_tm, token_limits=token_limits,
            sample_indices=sample_indices, sample_limits=sample_limits,
        )
        t_op.prepare()
        t_op()

        if compact and inject_bad_phys:
            # Corrupt row 3 pos 1 sample_index to out-of-bounds so Stage-2 bad_phys early exit is exercised.
            sample_indices[3 * width + 1] = int(t_logits.shape[0])

        live.fill_(4)  # Rows 4 and 5 inactive.
        rng = SpeculativeRngState.allocate("cpu", capacity=batch)
        rng.generation.fill_(7)
        rng.target_offset.fill_(64)

        dp_arg = None if point_mass else (draft_probs_def if deferred else draft_probs_eager)
        dns_arg = draft_ns if (deferred and not point_mass) else None
        dtm_arg = draft_tm_eager if (not deferred and not point_mass) else None

        ops = {}
        for fused in (False, True):
            v = vs.PreparedVocabularyBlockVerification(
                dp_arg, draft_tokens, t_probs, state, slots, gens, live,
                start=0, runtime=None, session=None, coordinator=None,
                name=f"vf.v.{int(deferred)}.{cb}.{int(fused)}",
                rng=rng, draft_valid=draft_valid, target_valid=t_valid,
                token_limits=token_limits,
                draft_norm_stats=dns_arg, target_norm_stats=t_ns,
                draft_tile_masses=dtm_arg, target_tile_masses=t_tm,
                sample_indices=sample_indices, sample_limits=sample_limits,
                point_mass_proposal=point_mass, correction_block=cb, fused_summary=fused,
            )
            v.prepare()
            for buf in v.scratch.values():
                buf.fill_(float("nan"))
            ops[fused] = v

        out_ref = ops[False]()
        out_fused = ops[True]()
        assert torch.equal(
            ops[True].scratch["residual_summary"].view(torch.int32),
            ops[False].scratch["residual_summary"].view(torch.int32),
        )
        assert (ops[True].arrival_counts == 0).all()
        _assert_bit_exact(out_fused, out_ref)
        # Verify expected greedy acceptance & bonus/correction tokens on rows 0 and 1.
        assert bool(out_fused.valid[0].item()) is True
        assert int(out_fused.accepted_drafts[0].item()) == 1
        assert out_fused.token_ids[0, :2].tolist() == [17, 590]
        assert bool(out_fused.valid[1].item()) is True
        assert int(out_fused.accepted_drafts[1].item()) == 1
        assert out_fused.token_ids[1, :2].tolist() == [400, 513]
        assert bool(out_fused.valid[2].item()) is True
        if compact and inject_bad_phys:
            assert bool(out_fused.valid[3].item()) is False
        assert not out_fused.valid[4:].any()

        # Verify functional() replay across live_rows change keeps arrival_counts == 0 and bit-exact parity.
        ops[False].functional()
        ops[True].functional()
        live.fill_(5)
        rng.target_offset.fill_(64 + ops[False].draw_reservation)
        f_ref = ops[False].run(
            dp_arg, draft_tokens, t_probs, draft_valid, t_valid,
            token_limits=token_limits, draft_norm_stats=dns_arg, target_norm_stats=t_ns,
            draft_tile_masses=dtm_arg, target_tile_masses=t_tm,
            sample_indices=sample_indices, sample_limits=sample_limits,
        )
        f_fused = ops[True].run(
            dp_arg, draft_tokens, t_probs, draft_valid, t_valid,
            token_limits=token_limits, draft_norm_stats=dns_arg, target_norm_stats=t_ns,
            draft_tile_masses=dtm_arg, target_tile_masses=t_tm,
            sample_indices=sample_indices, sample_limits=sample_limits,
        )
        assert (ops[True].arrival_counts == 0).all()
        _assert_bit_exact(f_fused, f_ref)
        assert bool(f_fused.valid[4].item()) is True
        assert bool(f_fused.valid[5].item()) is False


def test_triton_kernels_hygiene_and_cuda_compile_coherence():
    import triton.language as tl
    from hyperflare_recipes.components import vocabulary_sampling as vs

    src = Path(vs.__file__).read_text()
    assert "os.environ" not in src
    assert "\nimport os\n" not in src
    assert isinstance(vs._GUMBEL_COUNTER_DOMAIN, tl.constexpr)
    assert isinstance(vs._TARGET_DOMAIN, tl.constexpr)

    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available():
        return

    from hyperflare_recipes.components.markov_sampling import fp8_markov_head
    from hyperflare_recipes.components.speculation import DRAFT_RNG_DOMAIN, SpeculativeRngState
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda")
    vocab, width, depth, rank = 1024, 6, 5, 64
    batch = 32
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.status.fill_(RUNNING)
    state.generation.fill_(7)
    state.seed[:batch].copy_(torch.arange(batch, device=device, dtype=torch.int64) + 501)
    state.parameters[:batch].copy_(torch.tensor([0.8, 1.0, 0.0, 1.0, 0.0, 0.0], device=device))
    state.top_k.fill_(-1)
    slots = torch.arange(batch, device=device, dtype=torch.int32)
    gens = torch.full((batch,), 7, device=device, dtype=torch.int64)
    live = torch.tensor([batch], device=device, dtype=torch.int32)
    gen = torch.Generator(device="cpu").manual_seed(2026)
    emb = (torch.randn((vocab, rank), generator=gen) * 0.1).to(device, torch.bfloat16)
    head = fp8_markov_head((torch.randn((vocab, rank), generator=gen) * 0.1).to(device, torch.bfloat16))
    logits = torch.randn((batch, depth, vocab), generator=gen).to(device, torch.bfloat16)
    pending = torch.randint(0, vocab, (batch,), generator=gen, dtype=torch.int64).to(device)
    seeds = state.seed[:batch].view(torch.int64) ^ DRAFT_RNG_DOMAIN
    offsets = torch.full((batch,), 32, dtype=torch.int64, device=device)

    with RecordedPreparationSession(
        device=device,
        checkpoint="contracts-cuda-coherence",
        workload_schema="contracts-cuda-v1",
        numerical_policy="fp32",
        autotune_effort="off",
    ) as session:
        outputs = {}
        for fused in (False, True):
            probs = torch.empty((batch, depth, vocab), dtype=torch.float32, device=device)
            valid = torch.empty((batch, depth), dtype=torch.bool, device=device)
            tokens = torch.zeros((batch, depth), dtype=torch.int64, device=device)
            ns = torch.empty((batch, depth, vs.NORM_STATS_WORDS), dtype=torch.float32, device=device)
            op = vs.PreparedVocabularySoftmax(
                logits, probs, valid, state, slots, gens, live, tokens,
                start=0, runtime=None, session=session, coordinator=None,
                name=f"coherence.f{int(fused)}",
                pending=pending, seeds=seeds, offsets=offsets, tokens=tokens,
                embedding=emb, head=head, norm_stats=ns, fused_summary=fused,
            )
            op.prepare()
            op()
            torch.cuda.synchronize()
            ref_tok = tokens.clone()
            ref_ns = ns.clone()
            # Replay 4x inside a CUDA graph to confirm self-resetting atomic counters & GPU-scope coherence.
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                op()
            for _ in range(4):
                tokens.zero_()
                g.replay()
            torch.cuda.synchronize()
            assert torch.equal(tokens, ref_tok)
            torch.testing.assert_close(ns, ref_ns, rtol=0.0, atol=0.0)
            outputs[fused] = (ref_tok, ref_ns, valid.clone())

        assert torch.equal(outputs[True][0], outputs[False][0])
        assert torch.equal(outputs[True][2], outputs[False][2])
        torch.testing.assert_close(outputs[True][1], outputs[False][1], rtol=1e-6, atol=1e-6)

        # Verify multi-width (W=6) BlockVerification compiles cleanly on CUDA without constexpr errors.
        rng = SpeculativeRngState.allocate(device, capacity=batch)
        rng.generation.fill_(7)
        tp = torch.randn((batch, width, vocab), generator=gen).to(device, torch.float32)
        dp = torch.randn((batch, depth, vocab), generator=gen).to(device, torch.float32)
        tns = torch.zeros((batch, width, vs.NORM_STATS_WORDS), dtype=torch.float32, device=device)
        dns = torch.zeros((batch, depth, vs.NORM_STATS_WORDS), dtype=torch.float32, device=device)
        tns[..., 1] = 1.0
        tns[..., 2] = 1.0
        tns[..., 3] = -1.0
        dns[..., 1] = 1.0
        dns[..., 2] = 1.0
        dns[..., 3] = -1.0
        ver = vs.PreparedVocabularyBlockVerification(
            dp, outputs[True][0], tp, state, slots, gens, live,
            start=0, runtime=None, session=session, coordinator=None, name="coherence.verify",
            rng=rng,
            draft_valid=outputs[True][2],
            target_valid=torch.ones((batch, width), dtype=torch.bool, device=device),
            target_norm_stats=tns,
            draft_norm_stats=dns,
        )
        ver.prepare()
        res = ver()
        torch.cuda.synchronize()
        assert res.accepted_drafts.shape == (batch,)


def test_fused_summary_with_raw_lse_and_launch_op_contracts(monkeypatch):
    from hyperflare_recipes.components import vocabulary_sampling as vs
    from ignition.components.sampling import DeviceRequestState

    # 1. fused_summary stays enabled with raw_lse when apply_filters=False, disabled when apply_filters=True.
    batch, width, vocab = 2, 2, 4096
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=4)
    logits = torch.zeros((batch, width, vocab), dtype=torch.float32)
    probs = torch.empty_like(logits)
    valid = torch.empty((batch, width), dtype=torch.bool)
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.ones((batch,), dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    raw_lse = torch.empty((batch, width), dtype=torch.float32)
    logprob_req = torch.tensor([1, 0, 0, 0], dtype=torch.int32)

    op_fused = vs.PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, gens, live, None,
        start=0, runtime=None, session=None, coordinator=None, name="raw_lse.fused",
        raw_lse=raw_lse, logprob_requested=logprob_req, fused_summary=True,
    )
    assert op_fused.fused_summary is True
    assert op_fused.has_raw_lse is True
    # 4 <= B*W <= 16 with local >= 512 selects 512-wide score block (avoids TP4/TP8 under-occupancy).
    assert op_fused.block == 512

    op_filtered = vs.PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, gens, live, None,
        start=0, runtime=None, session=None, coordinator=None, name="raw_lse.filtered",
        raw_lse=raw_lse, apply_filters=True, fused_summary=True,
    )
    assert op_filtered.fused_summary is False
    assert op_filtered.block == vs._DEFAULT_BLOCK

    # B*W == 3 < 4 stays on default 256-wide block; B*W == 24 > 16 uses 2048-wide block.
    small_logits = torch.zeros((1, 3, vocab), dtype=torch.float32)
    op_small = vs.PreparedVocabularySoftmax(
        small_logits, torch.empty_like(small_logits), torch.empty((1, 3), dtype=torch.bool),
        state, torch.zeros((1,), dtype=torch.int32), torch.ones((1,), dtype=torch.int64),
        torch.tensor([1], dtype=torch.int32), None,
        start=0, runtime=None, session=None, coordinator=None, name="raw_lse.small",
        raw_lse=torch.empty((1, 3), dtype=torch.float32), fused_summary=True,
    )
    assert op_small.fused_summary is True
    assert op_small.block == vs._DEFAULT_BLOCK

    large_state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=4)
    large_logits = torch.zeros((4, 6, vocab), dtype=torch.float32)
    op_large = vs.PreparedVocabularySoftmax(
        large_logits, torch.empty_like(large_logits), torch.empty((4, 6), dtype=torch.bool),
        large_state, torch.arange(4, dtype=torch.int32), torch.ones((4,), dtype=torch.int64),
        torch.tensor([4], dtype=torch.int32), None,
        start=0, runtime=None, session=None, coordinator=None, name="raw_lse.large",
        raw_lse=torch.empty((4, 6), dtype=torch.float32), fused_summary=True,
    )
    assert op_large.fused_summary is True
    assert op_large.block == 2048

    # 2. _launch_op falls back cleanly to Triton JIT when op.compiled is None outside compilation,
    #    and fails closed if CUDA graph capture is active.
    invoked: list[tuple[object, tuple, dict]] = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _run(*args, **kwargs):
                invoked.append((grid, args, kwargs))
            return _run

    fake_op = SimpleNamespace(kernel=_FakeKernel(), compiled=None, grid=(4,), options={"num_warps": 4})
    vs._launch_op(fake_op, (1, 2))
    assert invoked == [((4,), (1, 2), {"num_warps": 4})]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="cannot lazily compile during CUDA graph capture"):
        vs._launch_op(fake_op, (1, 2))


if __name__ == "__main__":
    _run_interpreter_checks()
