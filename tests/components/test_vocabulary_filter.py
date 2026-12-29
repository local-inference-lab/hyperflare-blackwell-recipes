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


def _run_interpreter(case: str | None = None):
    repo_root = str(Path(__file__).resolve().parents[2])
    prior = os.environ.get("PYTHONPATH")
    py_path = f"{repo_root}{os.pathsep}{prior}" if prior else repo_root
    cmd = [sys.executable, str(Path(__file__).resolve())]
    if case is not None:
        cmd.append(case)
    subprocess.run(
        cmd, check=True, timeout=120,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", TRITON_INTERPRET="1", OMP_NUM_THREADS="1", PYTHONPATH=py_path),
    )


def test_vocabulary_filter_cpu():
    _run_interpreter("core")


def test_vocabulary_filter_multitile_block_gt_256():
    _run_interpreter("multitile_block_gt_256")


def test_vocabulary_filter_confidence_partial_words():
    _run_interpreter("confidence_partial_words")


def test_filter_scores_validates_partial_words_and_block():
    from hyperflare_recipes.components.vocabulary_filter import filter_scores

    rows, local = 2, 600
    scores = torch.zeros((rows, local), dtype=torch.float32)
    records = torch.zeros((rows, 32), dtype=torch.float32)
    slots = torch.arange(rows, dtype=torch.int32)
    params = torch.tensor([[1.0, 0.9, 0.0, 1.0, 0.0, 0.0]] * rows, dtype=torch.float32)
    top_k = torch.full((rows,), -1, dtype=torch.int32)

    def _forbid_gather(*_args, **_kwargs):
        raise AssertionError("gather must not be called when filter_scores input validation fails")

    for bad_words in (4, 7):
        with pytest.raises(ValueError, match="partials must have 5 or 6 words"):
            filter_scores(
                scores, None, torch.empty((rows, bad_words, 2)), records, slots, params, top_k,
                _forbid_gather, width=1, vocabulary=local, world=1, block=512,
            )

    partials_2 = torch.empty((rows, 5, 2))
    for bad_block in (256, 1024, 300, 0, -256, 512.0, True):
        with pytest.raises(ValueError, match="does not match partials tiles"):
            filter_scores(
                scores, None, partials_2, records, slots, params, top_k,
                _forbid_gather, width=1, vocabulary=local, world=1, block=bad_block,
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


def _reference_weights(scores, k, p, minimum):
    scores = scores.double()
    if 0 < k < scores.numel():
        scores = scores.masked_fill(scores < scores.topk(k).values[-1], -torch.inf)
    weights = (scores - scores.max()).exp()
    if p < 1:
        ordered = weights.sort(descending=True, stable=True).values
        last = torch.searchsorted(ordered.cumsum(0), p * weights.sum())
        weights[weights < ordered[last]] = 0
    weights[weights < weights.max() * minimum] = 0
    return weights


def _reference(scores, k, p, minimum, temp=1.0):
    scores = scores.double()
    if temp <= 0.0:
        out = torch.zeros_like(scores)
        out[int(torch.argmax(scores).item())] = 1.0
        return out
    weights = _reference_weights(scores, k, p, minimum)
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
    # Words 6 to 31 of a record are never written here and can hold NaN, so compare bits.
    assert torch.equal(post_records.view(torch.int32), records_before.view(torch.int32))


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


def _single_rank_gather(packet, output=None, *, gate=None):
    if gate is not None and not bool(gate[0]):
        assert output is not None
        return output
    if output is not None:
        output.copy_(packet)
        return output
    return packet.clone()


def _multitile_large_block():
    """Verify multi-tile filtering when block > 256 and local > block (local=600, block=512, BLOCKS=2)."""
    from hyperflare_recipes.components import vocabulary_sampling as v
    from hyperflare_recipes.components.vocabulary_filter import filter_scores

    local, block, blocks = 600, 512, 2
    vocabulary = local
    policy = [
        (5, 1.0, 0.0, 1.0),     # top-k spanning <256, [256, 512), and [512, 600)
        (-1, 0.8, 0.0, 1.0),    # top-p spanning all three column regions
        (20, 0.9, 0.1, 1.0),    # combined top-k + top-p + min-p with winner in tile 1 (>= 512)
        (-1, 0.0, 0.0, 1.0),    # greedy via p=0 with winner in tile 1 (>= 512) and runner-up in [256, 512)
    ]
    rows = len(policy)
    raw = torch.randn((rows, local), generator=torch.Generator().manual_seed(43401)) * 0.5 - 2.0
    raw[0, [10, 300, 450, 520, 590]] = torch.tensor([4.0, 3.8, 3.6, 3.4, 3.2])
    raw[0, [260, 400, 515, 580]] = torch.tensor([2.9, 2.8, 2.7, 2.6])
    raw[1, [50, 310, 540]] = torch.tensor([3.5, 3.3, 3.1])
    raw[1, [270, 420, 560, 595]] = torch.tensor([1.2, 1.1, 1.0, 0.9])
    raw[2, [20, 300, 400, 550, 580]] = torch.tensor([2.5, 3.0, 2.0, 4.5, 2.8])
    raw[3, [350, 575]] = torch.tensor([3.0, 5.0])

    slots = torch.arange(rows, dtype=torch.int32)
    epochs = torch.ones(rows, dtype=torch.int64)
    status = torch.ones(rows, dtype=torch.int32)
    live = torch.tensor([rows], dtype=torch.int32)
    offset = torch.tensor([0], dtype=torch.int32)
    params = torch.tensor([[t, p, m, 1.0, 0.0, 0.0] for _, p, m, t in policy], dtype=torch.float32)
    top_k = torch.tensor([k for k, _, _, _ in policy], dtype=torch.int32)
    grammar = torch.zeros(rows, dtype=torch.int32)
    scores = torch.empty_like(raw)
    partials = torch.empty(rows, 5, blocks)
    summary = torch.empty(rows, 32)
    valid = torch.zeros(rows, dtype=torch.bool)
    finish_blocks = (local + 255) // 256
    masses = torch.empty(rows, finish_blocks)

    v._score_tiles[(blocks, rows)](
        offset, raw, scores, partials, None, None, None, None, None, None,
        slots, epochs, live, epochs, status, params, None, None, grammar, None, None,
        None, None, None, None, local, local, vocabulary, 1,
        LOCAL=local, VOCAB=vocabulary, WIDTH=1, DRAFTS=0, PREFIX=0, BLOCKS=blocks, CAPACITY=rows,
        BATCH=rows, RUNNING=1, MARKOV=False, RANK=64, FP8=False, SAMPLE=False, STEP=0, BLOCK=block,
    )
    v._softmax_records[(rows,)](partials, summary, None, None, None, None, None, BLOCKS=blocks, PAD=blocks)
    records = _single_rank_gather(summary)
    active_gate = filter_scores(
        scores, None, partials, records, slots, params, top_k, _single_rank_gather,
        width=1, vocabulary=vocabulary, world=1, block=block,
    )
    assert bool(active_gate[0]) is True

    # Verify columns >= 256 are properly masked and tallied in 512-wide tiles.
    for row, (k, p, minimum, _temp) in enumerate(policy):
        ref_weights = _reference_weights(raw[row], k, p, minimum)
        kept = ref_weights > 0
        assert (~kept[256:512]).any() and (~kept[512:]).any()
        assert torch.isneginf(scores[row, ~kept]).all()
        torch.testing.assert_close(scores[row, kept], raw[row, kept], rtol=0.0, atol=0.0)
        for tile_idx, (lo, hi) in enumerate(((0, block), (block, local))):
            tile_origin = raw[row, lo:hi].double().max()
            tile_kept = kept[lo:hi]
            expected_tile_mass = (raw[row, lo:hi].double()[tile_kept] - tile_origin).exp().sum()
            torch.testing.assert_close(partials[row, 1, tile_idx].double(), expected_tile_mass, rtol=3e-6, atol=1e-9)

    v._softmax_records[(rows,)](partials, summary, None, None, None, None, None, BLOCKS=blocks, PAD=blocks)
    post_records = _single_rank_gather(summary, output=records, gate=active_gate)
    v._finish_distribution[(finish_blocks, rows)](
        offset, scores, post_records, valid, None, masses, None, None, slots, epochs,
        live, epochs, status, params, None, None, None, None, None, LOCAL=local, VOCAB=vocabulary, WIDTH=1,
        STEP=0, WORLD=1, CAPACITY=rows, BATCH=rows, RUNNING=1, SAMPLE=False, BLOCK=256,
        BLOCKS=finish_blocks, RANK_PAD=1, HAS_MASSES=True,
    )
    assert valid.tolist() == [True] * rows
    for row, (k, p, minimum, temp) in enumerate(policy):
        expected = _reference(raw[row], k, p, minimum, temp=temp)
        torch.testing.assert_close(scores[row].double(), expected, rtol=3e-6, atol=1e-9)
        assert (scores[row] > 0).equal(expected > 0)
        torch.testing.assert_close(masses[row, 0].double(), expected[:256].sum(), rtol=3e-6, atol=1e-9)
        torch.testing.assert_close(masses[row, 1].double(), expected[256:512].sum(), rtol=3e-6, atol=1e-9)
        torch.testing.assert_close(masses[row, 2].double(), expected[512:].sum(), rtol=3e-6, atol=1e-9)


def _confidence_partial_words():
    """Verify PARTIAL_WORDS == 6 (HAS_CONFIDENCE=True) refreshes word-5 squared-weight sums in summary[:, 5]."""
    from hyperflare_recipes.components import vocabulary_sampling as v
    from hyperflare_recipes.components.vocabulary_filter import filter_scores

    local, block, blocks = 600, 512, 2
    vocabulary = local
    policy = [
        (5, 1.0, 0.0, 1.0),     # top-k across both tiles with different tile maxima
        (-1, 0.75, 0.05, 1.0),  # top-p + min-p across both tiles
        (3, 1.0, 0.0, 1.0),     # top-k concentrated in tile 0 so tile 1 empties after filtering
        (-1, 1.0, 0.0, 1.0),    # unfiltered row in a filtered batch preserves pre-filter word 5
    ]
    rows = len(policy)
    raw = torch.randn((rows, local), generator=torch.Generator().manual_seed(43402)) * 0.6 - 1.5
    raw[0, [15, 290, 520, 560, 590]] = torch.tensor([4.2, 3.6, 3.2, 2.9, 2.7])
    raw[1, [40, 310, 540, 570]] = torch.tensor([3.8, 3.4, 3.1, 2.6])
    raw[2, [10, 120, 350]] = torch.tensor([4.5, 4.1, 3.9])
    raw[2, 512:] = torch.linspace(-1.0, 1.5, local - 512)
    raw[3, [20, 550]] = torch.tensor([3.0, 2.4])

    slots = torch.arange(rows, dtype=torch.int32)
    epochs = torch.ones(rows, dtype=torch.int64)
    status = torch.ones(rows, dtype=torch.int32)
    live = torch.tensor([rows], dtype=torch.int32)
    offset = torch.tensor([0], dtype=torch.int32)
    params = torch.tensor([[t, p, m, 1.0, 0.0, 0.0] for _, p, m, t in policy], dtype=torch.float32)
    top_k = torch.tensor([k for k, _, _, _ in policy], dtype=torch.int32)
    grammar = torch.zeros(rows, dtype=torch.int32)
    scores = torch.empty_like(raw)
    partials = torch.empty(rows, 6, blocks)
    summary = torch.empty(rows, 32)
    valid = torch.zeros(rows, dtype=torch.bool)
    confidence = torch.empty(rows)
    finish_blocks = (local + 255) // 256

    v._score_tiles[(blocks, rows)](
        offset, raw, scores, partials, None, None, None, None, None, None,
        slots, epochs, live, epochs, status, params, None, None, grammar, None, None,
        None, None, None, None, local, local, vocabulary, 1,
        LOCAL=local, VOCAB=vocabulary, WIDTH=1, DRAFTS=0, PREFIX=0, BLOCKS=blocks, CAPACITY=rows,
        BATCH=rows, RUNNING=1, MARKOV=False, RANK=64, FP8=False, SAMPLE=False, STEP=0, BLOCK=block,
        HAS_CONFIDENCE=True,
    )
    v._softmax_records[(rows,)](
        partials, summary, None, None, None, None, None, BLOCKS=blocks, PAD=blocks, HAS_CONFIDENCE=True,
    )
    summary_before = summary.clone()
    records = _single_rank_gather(summary)
    active_gate = filter_scores(
        scores, None, partials, records, slots, params, top_k, _single_rank_gather,
        width=1, vocabulary=vocabulary, world=1, block=block,
    )
    assert bool(active_gate[0]) is True

    v._softmax_records[(rows,)](
        partials, summary, None, None, None, None, None, BLOCKS=blocks, PAD=blocks, HAS_CONFIDENCE=True,
    )
    assert partials[2, 5, 1].item() == 0.0
    for row, (k, p, minimum, _temp) in enumerate(policy):
        ref_weights = _reference_weights(raw[row], k, p, minimum)
        expected_mass = ref_weights.sum()
        expected_mass2 = (ref_weights * ref_weights).sum()
        torch.testing.assert_close(summary[row, 1].double(), expected_mass, rtol=3e-6, atol=1e-9)
        torch.testing.assert_close(summary[row, 5].double(), expected_mass2, rtol=3e-6, atol=1e-9)
        if row < 3:
            assert summary[row, 5].item() < summary_before[row, 5].item()
        else:
            torch.testing.assert_close(summary[row, 5], summary_before[row, 5], rtol=0.0, atol=0.0)

    post_records = _single_rank_gather(summary, output=records, gate=active_gate)
    v._finish_distribution[(finish_blocks, rows)](
        offset, scores, post_records, valid, None, None, confidence, None, slots, epochs,
        live, epochs, status, params, None, None, None, None, None, LOCAL=local, VOCAB=vocabulary, WIDTH=1,
        STEP=0, WORLD=1, CAPACITY=rows, BATCH=rows, RUNNING=1, SAMPLE=False, BLOCK=256,
        BLOCKS=finish_blocks, RANK_PAD=1, HAS_CONFIDENCE=True,
    )
    assert valid.tolist() == [True] * rows
    for row, (k, p, minimum, temp) in enumerate(policy):
        expected = _reference(raw[row], k, p, minimum, temp=temp)
        torch.testing.assert_close(confidence[row].double(), (expected * expected).sum(), rtol=3e-6, atol=1e-9)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode not in ("all", "core", "multitile_block_gt_256", "confidence_partial_words"):
        raise ValueError(f"unknown test mode: {mode}")
    if mode in ("all", "core"):
        _distributed(2)
        _distributed(4)
        _glm_target(1)
        _glm_target(3)
    if mode in ("all", "multitile_block_gt_256"):
        _multitile_large_block()
    if mode in ("all", "confidence_partial_words"):
        _confidence_partial_words()
