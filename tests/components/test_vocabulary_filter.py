# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Exact distributed top-k, top-p, and min-p cutoffs and GLM-5.3 opt-in contracts on CPU."""

from dataclasses import replace
from functools import partial
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch


def test_vocabulary_filter_cpu():
    repo_root = str(Path(__file__).resolve().parents[2])
    prior = os.environ.get("PYTHONPATH")
    py_path = f"{repo_root}{os.pathsep}{prior}" if prior else repo_root
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve())], check=True, timeout=120,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", TRITON_INTERPRET="1", OMP_NUM_THREADS="1", PYTHONPATH=py_path),
    )


def test_sampling_policy_uses_filters():
    from ignition.declaration import SamplingDefaults, SamplingRange
    from hyperflare_recipes.components.vocabulary_sampling import sampling_policy_uses_filters
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE as DS41_RECIPE
    from hyperflare_recipes.recipes.glm53.recipe import RECIPE as GLM53_RECIPE

    assert sampling_policy_uses_filters(None) is False
    assert sampling_policy_uses_filters(DS41_RECIPE.sampling_defaults) is False
    assert sampling_policy_uses_filters(GLM53_RECIPE.sampling_defaults) is True
    base = SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1)
    assert sampling_policy_uses_filters(base) is False
    assert sampling_policy_uses_filters(replace(base, top_p=0.95)) is True
    assert sampling_policy_uses_filters(replace(base, top_k=50)) is True
    assert sampling_policy_uses_filters(replace(base, min_p=0.05)) is True
    assert sampling_policy_uses_filters(replace(base, ranges={"top_p": SamplingRange(0.95, 1.0)})) is True
    assert sampling_policy_uses_filters(replace(base, ranges={"min_p": SamplingRange(0.0, 0.1)})) is True
    assert sampling_policy_uses_filters(replace(base, ranges={"top_k": SamplingRange(-1, 50)})) is True


def test_glm53_vocabulary_parallel_sampling_flag_and_validation():
    from ignition import planning
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.glm53.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.glm53.recipe import Glm53Parameters, RECIPE
    from hyperflare_recipes.recipes.glm53.stack import DecoderScratch

    gib = 1 << 30

    def sm120(index, free_gib=140, host=None):
        g = planning.Gpu(
            index, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{index:04d}",
            free_gib * gib, free_gib * gib, (12, 0),
        )
        if host is not None:
            return SimpleNamespace(
                index=g.index, name=g.name, uuid=g.uuid,
                total_bytes=g.total_bytes, free_bytes=g.free_bytes,
                capability=g.capability, host=host,
            )
        return g

    # Default parameters stay 100% invariant (flag off, omitted from dict/manifest/repro).
    default_params = RECIPE.parameters
    assert default_params.vocabulary_parallel_sampling is False
    ctx4 = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], gpus=tuple(sm120(i) for i in range(4)), world_size=4)
    assert "vocabulary_parallel_sampling" not in default_params.to_dict(ctx4)["speculation"]
    assert all(k != "speculation.vocabulary_parallel_sampling" for k, _, _ in default_params.manifest_parameters(ctx4))
    assert "--vocabulary-parallel-sampling" not in default_params.reproduction_args(ctx4)

    # Opt-in flag activates cleanly on single-host SM120 TP2 and TP4 with positive MTP depth.
    vp_params = replace(default_params, vocabulary_parallel_sampling=True)
    assert vp_params.to_dict(ctx4)["speculation"]["vocabulary_parallel_sampling"] is True
    assert any(k == "speculation.vocabulary_parallel_sampling" and v is True
               for k, _, v in vp_params.manifest_parameters(ctx4))
    assert "--vocabulary-parallel-sampling" in vp_params.reproduction_args(ctx4)

    for tp in (2, 4):
        gpus = tuple(sm120(i, free_gib=140) for i in range(tp))
        plan = planning.plan(
            RECIPE, RECIPE.checkpoints[0], gpus, selected=tuple(range(tp)), parameters=vp_params,
        )
        assert plan.world_size == tp
        assert plan.parameters.vocabulary_parallel_sampling is True

    # Reject non-bool type.
    with pytest.raises(TypeError, match="boolean"):
        Glm53Parameters(vocabulary_parallel_sampling=1)  # type: ignore[arg-type]

    # Reject TP1.
    with pytest.raises(UsageError, match="not supported at TP1"):
        vp_params.validate(ParameterContext(
            recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], gpus=(sm120(0),), world_size=1,
        ))

    # Reject non-SM120 (SM121 / SM103).
    for cap in ((12, 1), (10, 3)):
        non_sm120 = tuple(
            planning.Gpu(i, "GPU", f"GPU-{i:04d}", 140 * gib, 140 * gib, cap) for i in range(4)
        )
        with pytest.raises(UsageError, match="requires SM120 GPUs"):
            vp_params.validate(ParameterContext(
                recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], gpus=non_sm120, world_size=4,
            ))

    # Reject disabled speculation / zero draft depth.
    with pytest.raises(UsageError, match="positive learned draft depth"):
        replace(vp_params, speculation=None).validate(ctx4)
    with pytest.raises(UsageError, match="positive learned draft depth"):
        replace(vp_params, speculation=replace(RECIPE.speculation, draft_tokens=0, mtp_only=False)).validate(ctx4)

    # Reject multi-host.
    multi_host = (sm120(0, host="h0"), sm120(1, host="h1"))
    with pytest.raises(UsageError, match="requires a single host"):
        vp_params.validate(ParameterContext(
            recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], gpus=multi_host, world_size=2,
        ))

    # PreparationConfig mirrors validation.
    cfg = PreparationConfig(parameters=vp_params, devices=(0, 1))
    assert cfg.vocabulary_parallel_sampling is True
    with pytest.raises(ValueError, match="TP2 or TP4"):
        PreparationConfig(parameters=vp_params, devices=(0,))
    with pytest.raises(ValueError, match="single host"):
        PreparationConfig(parameters=vp_params, devices=(0, 1), hosts=("h0", "h1"))
    with pytest.raises(ValueError, match="positive learned draft depth"):
        PreparationConfig(parameters=replace(vp_params, speculation=None), devices=(0, 1))

    # DecoderScratch trims declaration full-vocabulary logits when logit_rows < sample_rows.
    shard = TensorParallelShard(0, 2)
    trimmed = DecoderScratch.allocate(12, 1, "decode", "cpu", shard=shard, sample_rows=12, logit_rows=4)
    assert trimmed.local_logits.shape == (12, 154880 // 2)
    assert trimmed.logits.shape == (4, 154880)
    assert trimmed.rows(4, "decode", sample_rows=4).logits.shape == (4, 154880)
    assert trimmed.rows(12, "decode", sample_rows=12).logits.shape == (12, 154880 // 2)
    zero_full = DecoderScratch.allocate(12, 1, "decode", "cpu", shard=shard, sample_rows=12, logit_rows=0)
    assert zero_full.logits.data_ptr() == zero_full.local_logits.data_ptr()


def _reference(scores, k, p, minimum, temp=1.0):
    scores = scores.double()
    if temp <= 0.0:
        out = torch.zeros_like(scores)
        out[int(torch.argmax(scores).item())] = 1.0
        return out
    if 0 < k < scores.numel():
        scores = scores.masked_fill(scores < scores.topk(k).values[-1], -torch.inf)
    weights = (scores - scores.max()).exp()
    if p < 1:
        ordered = weights.sort(descending=True, stable=True).values
        last = torch.searchsorted(ordered.cumsum(0), p * weights.sum())
        weights[weights < ordered[last]] = 0
    weights[weights < weights.max() * minimum] = 0
    return weights / weights.sum()


def _rank(rank, world, pipe):
    from hyperflare_recipes.components import vocabulary_sampling as v
    from hyperflare_recipes.components.vocabulary_filter import filter_scores

    def exchange(packet, output=None, *, gate=None):
        assert packet.shape == (rows, 32) and packet.dtype == torch.float32
        # Only raw packet bytes cross the process boundary, never scores or probabilities.
        active = gate is None or bool(gate[0])
        pipe.send((active, packet.numpy()))
        data = pipe.recv()
        if data is None:
            assert output is not None
            return output
        result = torch.from_numpy(data)
        if output is not None:
            output.copy_(result)
            return output
        return result

    local = 267
    vocabulary = (world - 1) * local + 21
    # (top_k, top_p, min_p, temperature)
    policy = [
        (-1, .95, 0., 1.), (2, 0., 0., 1.), (-1, 1., 0., 1.), (70, .88, .12, 1.),
        (3, .75, 0., 1.), (0, .5, 0., 1.), (1, 1., 1., 1.), (12, .99, .5, 1.),
        (-1, 1e-12, 0., 1.), (vocabulary, .99999994, 0., 1.), (9, .5, 0., 1.),
        (3, .5, .1, 0.),          # temperature=0.0 with valid filters -> greedy one-hot
        (-1, -.1, 0., 0.),        # temperature=0.0 with invalid top_p -> row invalidated
        (-1, .95, 0., 1.),        # NaN logit -> row invalidated
    ]
    rows = len(policy)
    full = torch.randn((rows, vocabulary), generator=torch.Generator().manual_seed(987))
    full[1] = -1
    full[1, [2, local, -1]] = 0
    full[1, local] = -0.0
    full[2, :] = -80
    full[2, -1] = 0
    full[3, ::7] = 1.5
    full[4, :] = -torch.inf
    full[4, [2, local, -1, -2]] = torch.tensor([3., 2., 2., 2.])
    full[5, :] = -torch.inf
    full[5, [3, 4, local, -1]] = torch.tensor([1., 1., 1., 1.])
    full[6, [8, local]] = 10
    full[7, :] = -100
    full[7, [3, local, -1]] = torch.tensor([0., -.6, -.8])
    full[8, :local] = -torch.inf
    full[9, :] = torch.linspace(-40., 0., vocabulary)
    full[10, :] = -torch.inf
    full[10, [0, 1, local, -1]] = torch.tensor([1., 1., 0., 0.])
    full[11, :] = -5.0
    full[11, local + 5] = 4.25
    full[13, -1] = torch.nan
    start = rank * local
    n = min(local, vocabulary - start)
    raw = torch.full((rows, local), 1000.)
    raw[:, :n] = full[:, start:start + n]
    slots = torch.arange(rows - 1, -1, -1, dtype=torch.int32)
    epochs = torch.ones(rows, dtype=torch.int64)
    status = torch.ones(rows, dtype=torch.int32)
    live = torch.tensor([rows], dtype=torch.int32)
    offset = torch.tensor([start], dtype=torch.int32)
    params = torch.tensor([[t, p, m, 1., 0., 0.] for _, p, m, t in reversed(policy)])
    top_k = torch.tensor([k for k, _, _, _ in reversed(policy)], dtype=torch.int32)
    grammar = torch.zeros(rows, dtype=torch.int32)
    scores = torch.empty_like(raw)
    partials = torch.empty(rows, 5, 2)
    summary = torch.empty(rows, 32)
    valid = torch.zeros(rows, dtype=torch.bool)
    masses = torch.empty(rows, 2)
    v._score_tiles[(2, rows)](
        offset, raw, scores, partials, None, None, None, None, None, None,
        slots, epochs, live, epochs, status, params, None, None, grammar, None, None,
        None, None, None, None, local, local, vocabulary, 1,
        LOCAL=local, VOCAB=vocabulary, WIDTH=1, DRAFTS=0, PREFIX=0, BLOCKS=2, CAPACITY=rows,
        BATCH=rows, RUNNING=1, MARKOV=False, RANK=64, FP8=False, SAMPLE=False, STEP=0, BLOCK=256)
    v._softmax_records[(rows,)](partials, summary, None, None, None, None, None, BLOCKS=2, PAD=2)
    records = exchange(summary)
    records_before = records.clone()
    active_gate = filter_scores(scores, None, partials, records, slots, params, top_k, exchange,
                                width=1, vocabulary=vocabulary, world=world)
    assert bool(active_gate[0]) is True
    assert torch.equal(records.view(torch.int32), records_before.view(torch.int32))
    v._softmax_records[(rows,)](partials, summary, None, None, None, None, None, BLOCKS=2, PAD=2)
    post_records = exchange(summary, output=records, gate=active_gate)
    v._finish_distribution[(2, rows)](
        offset, scores, post_records, valid, None, masses, None, None, slots, epochs,
        live, epochs, status, params, None, None, None, None, None, LOCAL=local, VOCAB=vocabulary, WIDTH=1,
        STEP=0, WORLD=world, CAPACITY=rows, BATCH=rows, RUNNING=1, SAMPLE=False, BLOCK=256,
        BLOCKS=2, RANK_PAD=world, HAS_MASSES=True)
    assert valid.tolist() == [True] * (rows - 2) + [False, False]
    assert not scores[:, n:].any()
    for row, (k, p, minimum, temp) in enumerate(policy[:-2]):
        expected = _reference(full[row], k, p, minimum, temp=temp)[start:start + n]
        torch.testing.assert_close(scores[row, :n].double(), expected, rtol=3e-6, atol=1e-9)
        assert (scores[row, :n] > 0).equal(expected > 0)
        torch.testing.assert_close(masses[row, 0].double(), expected[:256].sum(), rtol=3e-6, atol=1e-9)
        torch.testing.assert_close(masses[row, 1].double(), expected[256:].sum(), rtol=3e-6, atol=1e-9)

    # All-unfiltered batch (including temperature=0 with valid filters): radix gates and active_gate are all 0,
    # so the post-filter collective is skipped and pre-filter records remain intact.
    unfiltered_params = torch.tensor([[1., 1., 0., 1., 0., 0.]] * (rows - 1) + [[0., .5, .1, 1., 0., 0.]])
    unfiltered_top_k = torch.full((rows,), -1, dtype=torch.int32)
    unfiltered_raw = raw.clone()
    unfiltered_raw[-1, :] = -2.0
    if start <= 3 < start + n:
        unfiltered_raw[-1, 3 - start] = 5.0
    v._score_tiles[(2, rows)](
        offset, unfiltered_raw, scores, partials, None, None, None, None, None, None,
        slots, epochs, live, epochs, status, unfiltered_params, None, None, grammar, None, None,
        None, None, None, None, local, local, vocabulary, 1,
        LOCAL=local, VOCAB=vocabulary, WIDTH=1, DRAFTS=0, PREFIX=0, BLOCKS=2, CAPACITY=rows,
        BATCH=rows, RUNNING=1, MARKOV=False, RANK=64, FP8=False, SAMPLE=False, STEP=0, BLOCK=256)
    v._softmax_records[(rows,)](partials, summary, None, None, None, None, None, BLOCKS=2, PAD=2)
    records = exchange(summary)
    records_before = records.clone()
    active_gate = filter_scores(scores, None, partials, records, slots, unfiltered_params, unfiltered_top_k,
                                exchange, width=1, vocabulary=vocabulary, world=world)
    assert bool(active_gate[0]) is False
    assert torch.equal(records.view(torch.int32), records_before.view(torch.int32))
    post_records = exchange(summary, output=records, gate=active_gate)
    assert torch.equal(post_records, records_before)


def _distributed(world):
    import numpy as np

    ctx = mp.get_context("spawn")
    pipes, workers = [], []
    for rank in range(world):
        parent, child = ctx.Pipe()
        worker = ctx.Process(target=_rank, args=(rank, world, child))
        worker.start()
        child.close()
        pipes.append(parent)
        workers.append(worker)
    try:
        # Pass 1 (filtered): 18 active gathers (initial + 16 radix + post-filter).
        for _ in range(18):
            packets = [parent.recv() for parent in pipes]
            assert all(gate for gate, _ in packets)
            records = np.concatenate([x for _, x in packets], axis=1)
            for parent in pipes:
                parent.send(records)
        # Pass 2 (all-unfiltered): 1 initial active gather + 17 gated-off (skipped) gathers!
        for idx in range(18):
            packets = [parent.recv() for parent in pipes]
            if idx == 0:
                assert all(gate for gate, _ in packets)
                records = np.concatenate([x for _, x in packets], axis=1)
                for parent in pipes:
                    parent.send(records)
            else:
                assert all(not gate for gate, _ in packets)
                for parent in pipes:
                    parent.send(None)
        for worker in workers:
            worker.join(20)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()


class _InterpreterLaunch:
    """Bind Triton's interpreter to the executable slot normally populated by warmup."""

    def __init__(self, operation):
        self.operation = operation

    def __getitem__(self, grid):
        return partial(self.operation.kernel[grid], **self.operation.options)


def _glm_target(width):
    from ignition.components.completion import CompletionOutputs
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.speculation import SpeculativeRngState
    from hyperflare_recipes.recipes.glm53.speculative import PreparedRound

    # Exercise GLM's real target construction (with precomputed tile_masses) and functional rebinding
    # with one complete shard. The multi-process cases test the same kernels split across ranks.
    b, vocab = 2, 97
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=b)
    state.generation.fill_(5)
    state.status.fill_(RUNNING)
    state.parameters[:] = torch.tensor([1., .95, 0., 1., 0., 0.])
    state.top_k.fill_(-1)
    limits = torch.tensor([width, 0], dtype=torch.int32)
    inputs = SimpleNamespace(row_slot_ids=torch.arange(b, dtype=torch.int32), query_lengths=limits,
                             row_generations=state.generation.clone(), live_rows=torch.tensor([1], dtype=torch.int32))
    op = PreparedRound.__new__(PreparedRound)
    op.owner = SimpleNamespace(requests=state, inputs=inputs, weights=SimpleNamespace(shard=TensorParallelShard(0, 1)),
        session=None, collectives={"coordinator": None}, sampling_runtime=None, logprob_runtime=None,
        rng=SpeculativeRngState.allocate("cpu", capacity=b), frame=torch.zeros(1, dtype=torch.int32),
        sequence=torch.zeros(1, dtype=torch.int64), completion=CompletionOutputs.allocate((2, b, 16 + width), device="cpu"))
    op.batch, op.width, op.columns, op.name = b, width, vocab, "glm"
    op.draft_logits = torch.zeros((b, vocab), dtype=torch.bfloat16)
    op.drafts = torch.zeros((b, width - 1), dtype=torch.int64)
    op.valid = torch.zeros_like(op.drafts, dtype=torch.bool)
    op.probabilities = torch.zeros((b, width - 1, vocab))
    op.candidates = torch.zeros((b, width), dtype=torch.int64)
    op.seed = op.base_offset = torch.zeros(b, dtype=torch.int64)
    op.decoder = SimpleNamespace(scratch=SimpleNamespace(local_logits=torch.zeros((b * width, vocab), dtype=torch.bfloat16)))
    target, _, verify, _ = op._prepare_sharded_sampling()
    assert target.has_masses is True
    assert verify.precomputed_masses is True
    for kernel in target.steps[0]:
        kernel.compiled = _InterpreterLaunch(kernel)
    target.functional(session=None)
    logits = torch.linspace(-3, 6, vocab).bfloat16().repeat(b, width, 1)
    original = logits.clone()
    drafts = torch.full_like(op.drafts, vocab - 1)
    tile_masses = torch.empty((b, width, 1), dtype=torch.float32)
    for k, p, minimum in ((-1, .95, 0.), (7, .9, .75), (-1, 1., 0.)):
        state.top_k.fill_(k)
        state.parameters[:, 1:3] = torch.tensor([p, minimum])
        state.parameters[:, 4] = 1.25
        probs, valid, _ = target.run(logits, drafts, tile_masses=tile_masses, token_limits=limits)
        assert valid[0].all() and not valid[1].any()
        assert torch.equal(logits, original)
        for step in range(width):
            scores = logits[0, step].float()
            if step:
                scores[-1] -= 1.25
            expected = _reference(scores, k, *state.parameters[0, 1:3].tolist())
            torch.testing.assert_close(probs[0, step].double(), expected, rtol=4e-6, atol=0.)
            torch.testing.assert_close(tile_masses[0, step, 0].double(), expected.sum(), rtol=4e-6, atol=0.)


def test_vocabulary_filter_validation():
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from hyperflare_recipes.components.vocabulary_filter import filter_scores
    from hyperflare_recipes.components.vocabulary_sampling import PreparedVocabularySoftmax

    b, width, vocab = 2, 1, 600
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=b)
    state.generation.fill_(1)
    state.status.fill_(RUNNING)
    slots = torch.arange(b, dtype=torch.int32)
    epochs = state.generation.clone()
    live = torch.tensor([b], dtype=torch.int32)
    logits = torch.zeros((b, width, vocab), dtype=torch.bfloat16)
    probs = torch.empty((b, width, vocab), dtype=torch.float32)
    valid = torch.empty((b, width), dtype=torch.bool)
    drafts = torch.empty((b, 0), dtype=torch.int64)

    with pytest.raises(ValueError, match="fused_summary"):
        PreparedVocabularySoftmax(
            logits, probs, valid, state, slots, epochs, live, drafts,
            start=0, runtime=None, session=None, coordinator=None,
            name="filtered.fused", apply_filters=True, fused_summary=True,
        )

    scores = torch.zeros((b, vocab), dtype=torch.float32)
    records = torch.zeros((b, 32), dtype=torch.float32)
    for bad_words in (4, 7):
        with pytest.raises(ValueError, match="5 or 6 words"):
            filter_scores(
                scores, None, torch.empty((b, bad_words, 1)), records, slots,
                state.parameters, state.top_k, lambda p, output=None, gate=None: p,
                width=width, vocabulary=vocab, world=1, block=2048,
            )
    with pytest.raises(ValueError, match="inconsistent"):
        filter_scores(
            scores, None, torch.empty((b, 5, 1)), records, slots,
            state.parameters, state.top_k, lambda p, output=None, gate=None: p,
            width=width, vocabulary=vocab, world=1, block=256,
        )


def _wide_filtered_target():
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from hyperflare_recipes.components.vocabulary_sampling import PreparedVocabularySoftmax

    # Exercise score_block=2048 (default verify block > 256) with multiple rows, columns > 256,
    # both partial-word layouts (5 without confidence, 6 with confidence), and multi-tile tile_masses.
    b, width, vocab = 2, 2, 600
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=b)
    state.generation.fill_(5)
    state.status.fill_(RUNNING)
    state.parameters[:] = torch.tensor([1., .5, 0., 1., 0., 0.])
    state.top_k.fill_(-1)
    slots = torch.arange(b, dtype=torch.int32)
    epochs = state.generation.clone()
    live = torch.tensor([b], dtype=torch.int32)
    logits = torch.full((b, width, vocab), -20.0, dtype=torch.bfloat16)
    logits[0, 0, [5, 255, 256, 400, 599]] = torch.tensor([2.0, 2.0, 4.0, 4.0, 3.0], dtype=torch.bfloat16)
    logits[0, 1, [10, 300, 512]] = torch.tensor([5.0, 5.0, 5.0], dtype=torch.bfloat16)
    logits[1, 0, [0, 350, 590]] = torch.tensor([1.0, 3.0, 3.0], dtype=torch.bfloat16)
    logits[1, 1, [20, 260, 520]] = torch.tensor([4.0, 4.0, 2.0], dtype=torch.bfloat16)
    drafts = torch.zeros((b, width - 1), dtype=torch.int64)
    tile_masses = torch.empty((b, width, 3), dtype=torch.float32)

    target = PreparedVocabularySoftmax(
        logits, torch.empty_like(logits, dtype=torch.float32),
        torch.empty((b, width), dtype=torch.bool), state, slots, epochs, live, drafts,
        start=0, runtime=None, session=None, coordinator=None,
        name="wide_target", apply_filters=True, score_block=2048, tile_masses=tile_masses,
    )
    target.prepare()
    assert target.scratch["partials"].shape == (b * width, 5, 1)
    for kernel in target.steps[0]:
        kernel.compiled = _InterpreterLaunch(kernel)
    target.functional(session=None)
    probs, valid, _ = target.run(logits, drafts, tile_masses=tile_masses)
    assert valid.all()
    for row in range(b):
        for step in range(width):
            expected = _reference(logits[row, step].float(), -1, .5, 0.)
            torch.testing.assert_close(probs[row, step].double(), expected, rtol=4e-6, atol=1e-9)
            assert (probs[row, step] > 0).equal(expected > 0)
            for tile_idx in range(3):
                lo, hi = tile_idx * 256, min((tile_idx + 1) * 256, vocab)
                torch.testing.assert_close(tile_masses[row, step, tile_idx].double(), expected[lo:hi].sum(), rtol=4e-6, atol=1e-9)

    confidence = torch.empty((b, 1), dtype=torch.float32)
    logits_conf = logits[:, :1, :].contiguous()
    drafts_conf = torch.zeros((b, 0), dtype=torch.int64)
    target_conf = PreparedVocabularySoftmax(
        logits_conf, torch.empty_like(logits_conf, dtype=torch.float32),
        torch.empty((b, 1), dtype=torch.bool), state, slots, epochs, live, drafts_conf,
        start=0, runtime=None, session=None, coordinator=None,
        name="wide_target_conf", apply_filters=True, score_block=512, confidence=confidence,
    )
    target_conf.prepare()
    assert target_conf.scratch["partials"].shape == (b, 6, 2)
    for kernel in target_conf.steps[0]:
        kernel.compiled = _InterpreterLaunch(kernel)
    target_conf.functional(session=None)
    probs_c, valid_c, _ = target_conf.run(logits_conf, drafts_conf, confidence=confidence)
    assert valid_c.all()
    for row in range(b):
        expected = _reference(logits_conf[row, 0].float(), -1, .5, 0.)
        torch.testing.assert_close(probs_c[row, 0].double(), expected, rtol=4e-6, atol=1e-9)
        torch.testing.assert_close(confidence[row, 0].double(), (expected * expected).sum(), rtol=4e-6, atol=1e-9)


if __name__ == "__main__":
    _distributed(2)
    _distributed(4)
    _glm_target(1)
    _glm_target(3)
    _wide_filtered_target()
