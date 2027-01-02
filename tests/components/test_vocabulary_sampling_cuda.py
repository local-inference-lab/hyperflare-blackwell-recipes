# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 vocabulary-parallel proposal consistency and block-rejection laws."""

import os
import math
import json

import pytest
import torch
import triton
import triton.language as tl

from ignition.components.sampling import DeviceRequestState, RUNNING
from hyperflare_recipes.components.speculation import DRAFT_RNG_DOMAIN, SpeculativeAcceptance, SpeculativeRngState
from hyperflare_recipes.components.vocabulary_sampling import PreparedVocabularySoftmax, PreparedVocabularyBlockVerification

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                               reason="requires an explicitly assigned CUDA device")


def fixture(batch=4, depth=3, vocab=8, rank=64, fp8=False):
    state = DeviceRequestState.allocate("cuda", vocab_size=vocab, capacity=batch)
    state.status.fill_(RUNNING)
    state.generation.fill_(7)
    state.seed.copy_(torch.arange(batch, device="cuda", dtype=torch.int64) + 7351)
    state.parameters.copy_(torch.tensor([1., 1., 0., 1., 0., 0.], device="cuda"))
    state.top_k.fill_(-1)
    slots = torch.arange(batch, device="cuda", dtype=torch.int32)
    epochs = torch.full((batch,), 7, device="cuda", dtype=torch.int64)
    live = torch.tensor([batch], device="cuda", dtype=torch.int32)
    embedding = torch.randn(vocab, rank, device="cuda", dtype=torch.bfloat16) / 8
    head = torch.randn_like(embedding) / 8
    if fp8:
        from hyperflare_recipes.components.markov_sampling import fp8_markov_head

        head = fp8_markov_head(head)
    logits = torch.randn(batch, depth, vocab, device="cuda", dtype=torch.bfloat16)
    tokens = torch.zeros(batch, depth, device="cuda", dtype=torch.int64)
    probabilities = torch.empty(batch, depth, vocab, device="cuda")
    valid = torch.empty(batch, depth, device="cuda", dtype=torch.bool)
    seeds = state.seed.view(torch.int64) ^ DRAFT_RNG_DOMAIN
    offsets = torch.full((batch,), 2**32 + 28, device="cuda", dtype=torch.int64)
    proposal = PreparedVocabularySoftmax(logits, probabilities, valid, state, slots, epochs, live, tokens,
        start=0, runtime=None, session=None, coordinator=None, name="proposal", embedding=embedding, head=head,
        pending=torch.zeros(batch, device="cuda", dtype=torch.int64), seeds=seeds, offsets=offsets, tokens=tokens)
    proposal.prepare()
    return proposal


@pytest.mark.parametrize("batch,depth,vocab", [(1, 1, 8), (4, 3, 1024), (1, 7, 129280)])
@pytest.mark.parametrize("fp8", [False, True])
def test_markov_scores_and_retained_q_share_fp32_math(batch, depth, vocab, fp8):
    op = fixture(batch, depth, vocab, fp8=fp8)
    op()
    previous = op.pending
    for step in range(depth):
        weight = op.head.double()
        if fp8:
            weight *= op.scale.double()[:, None]
        exact = op.logits[:, step].double() + op.embedding[previous].double() @ weight.T
        torch.testing.assert_close(op.probabilities[:, step].double(), exact.softmax(-1),
                                   rtol=3e-6, atol=1e-9)
        previous = op.tokens[:, step]
    assert op.valid.all()
    assert (op.probabilities.gather(-1, op.tokens[:, :, None]) > 0).all()


@pytest.mark.parametrize("case", ["inactive", "duplicate", "generation", "nan", "grammar"])
def test_proposal_row_and_grammar_contract(case):
    op = fixture()
    if case == "inactive":
        op.state.status.zero_()
    elif case == "duplicate":
        op.slots.zero_()
    elif case == "generation":
        op.generations.zero_()
    elif case == "nan":
        op.logits[:, :, 7] = float("nan")
    else:
        op.state.grammar_enabled.fill_(True)
        op.state.grammar_mask.zero_()
        op.state.grammar_mask[:, 0] = 1 << 3
    op()
    if case == "grammar":
        assert op.valid.all() and (op.tokens == 3).all()
    else:
        assert not op.valid.any()
        assert (op.tokens == 0).all()
        assert (op.probabilities[:, :, 0] == 1).all()
        assert (op.probabilities[:, :, 1:] == 0).all()


def verifier(op, p, *, limits=None):
    valid = torch.ones(p.shape[:2], device="cuda", dtype=torch.bool)
    rng = SpeculativeRngState.allocate("cuda", capacity=op.state.capacity)
    rng.generation.fill_(7)
    result = PreparedVocabularyBlockVerification(op.probabilities, op.tokens, p,
        op.state, op.slots, op.generations, op.live_rows, start=0, runtime=None, session=None,
        coordinator=None, name="verify", rng=rng, draft_valid=op.valid, target_valid=valid, token_limits=limits)
    result.prepare()
    return result


@pytest.mark.parametrize("depth,limit", [(3, 1), (3, 2), (3, 4), (7, 8), (15, 9), (15, 16)])
def test_identical_distributions_accept_every_offered_token(depth, limit):
    op = fixture(depth=depth)
    op()
    p = torch.cat((op.probabilities, op.probabilities[:, -1:]), 1)
    limits = torch.full((op.batch,), limit, device="cuda", dtype=torch.int32)
    verify = verifier(op, p, limits=limits)
    verify()
    assert verify.output.valid.all()
    assert (verify.output.accepted_drafts == limit - 1).all()
    assert (verify.output.proposed_count == limit).all()
    torch.testing.assert_close(verify.output.token_ids[:, :limit - 1], op.tokens[:, :limit - 1])
    assert (verify.output.token_ids[:, limit:] == -1).all()
    assert verify.output.survival[:, :limit - 1].eq(1).all()
    assert verify.output.survival[:, limit - 1:].eq(-1).all()


@pytest.mark.parametrize("depth", [1, 3, 7])
def test_block_rejection_first_token_target_law(depth):
    op = fixture(batch=64, depth=depth)
    op.embedding.zero_()
    op.head.zero_()
    op.logits.copy_(torch.tensor([2., 1., 0., -1., -.25, .75, -.5, -1.5], device="cuda"))
    expected = torch.tensor([.4, 1.2, -.8, .5, .2, -1.5, 0., -.3], device="cuda").softmax(0)
    p = expected.expand(op.batch, depth + 1, -1).contiguous()
    verify = verifier(op, p)
    op()
    verify()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op.offsets.add_(4 * depth)
        verify.rng.target_offset.add_(verify.draw_reservation)
        op()
        verify()
    samples = []
    for _ in range(1024):
        graph.replay()
        samples.append(verify.output.token_ids.clone())
    torch.cuda.synchronize()
    tokens = torch.cat(samples)
    observed = tokens[:, 0].bincount(minlength=8).double() / (1024 * op.batch)
    bound = math.sqrt(math.log(16 / 1e-7) / (2 * 1024 * op.batch))
    first_error = float((observed - expected.double()).abs().max())
    assert first_error < bound
    emitted = tokens[tokens >= 0]
    emitted_observed = emitted.bincount(minlength=8).double() / emitted.numel()
    emitted_error = float((emitted_observed - expected.double()).abs().max())
    assert emitted_error < bound
    print(json.dumps(dict(depth=depth, first_samples=1024 * op.batch, emitted_samples=emitted.numel(),
                         simultaneous_hoeffding_bound=bound, first_error=first_error, emitted_error=emitted_error)))


@pytest.mark.parametrize("filter_name", ["top_k", "top_p", "min_p"])
def test_target_rejects_unprepared_filter_policy(filter_name):
    op = fixture()
    op()
    logits = torch.randn(op.batch, op.width + 1, op.local, device="cuda")
    p = torch.empty_like(logits)
    valid = torch.empty(logits.shape[:2], device="cuda", dtype=torch.bool)
    if filter_name == "top_k":
        op.state.top_k.fill_(2)
    elif filter_name == "top_p":
        op.state.parameters[:, 1] = .9
    else:
        op.state.parameters[:, 2] = .1
    target = PreparedVocabularySoftmax(logits, p, valid, op.state, op.slots, op.generations,
        op.live_rows, op.tokens, start=0, runtime=None, session=None, coordinator=None, name="target")
    target.prepare()
    target()
    assert not valid.any()


def test_seed_offsets_and_batch_repacking_preserve_request_draws():
    op = fixture(batch=8)
    op()
    tokens, q = op.tokens.clone(), op.probabilities.clone()
    # Repack the same requests into different graph lanes. Every request-local
    # operand follows its slot, while request state remains in physical slots.
    order = torch.tensor([3, 0, 7, 2, 6, 1, 5, 4], device="cuda")
    for tensor in (op.logits, op.pending, op.slots, op.generations, op.seeds, op.offsets):
        tensor.copy_(tensor[order])
    op()
    torch.testing.assert_close(op.tokens, tokens[order])
    torch.testing.assert_close(op.probabilities, q[order])
    op.offsets.add_(2**32)
    op()
    assert (op.tokens != tokens[order]).any()


def test_compiled_native_replay_mutable_inputs_and_storage_lifetimes():
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.graphs import PreparedGraphBundle

    op = fixture(batch=4, depth=3, vocab=1024)
    p = torch.full((4, 4, 1024), 1 / 1024, device="cuda")
    verify = verifier(op, p)

    class Pipeline:
        def __call__(self):
            op()
            verify()

    pipeline = Pipeline()
    compiled = compile_forward(pipeline)
    compiled()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    bundle = PreparedGraphBundle(device=0, graphs={"sampling": graph}, buffers={}, resources=(op, verify, compiled))
    worker = bundle.start_worker()
    try:
        for iteration in range(8):
            op.offsets.add_(4 * op.width)
            verify.rng.target_offset.add_(verify.draw_reservation)
            op.logits.add_(.125)
            for tensor in op.scratch.values():
                tensor.fill_(float("nan"))
            op.probabilities.fill_(float("nan"))
            verify.scratch["partials"].fill_(float("nan"))
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
            ticket = worker.submit(0)
            result = worker.poll(10000)
            assert result is not None and result.error is None and result.ticket == ticket
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
            assert verify.output.valid.all()
            # Every reduction buffer is dead after normalization. Rejection
            # consumes only the retained probabilities and request state.
            tokens = verify.output.token_ids.clone()
            for tensor in op.scratch.values():
                tensor.fill_(float("nan"))
            verify()
            torch.testing.assert_close(verify.output.token_ids, tokens)
    finally:
        worker.close()
        graph.reset()


def test_target_penalties_temperature_and_grammar_follow_global_token_ids():
    op = fixture(batch=4)
    op()
    logits = torch.randn(4, 4, 8, device="cuda")
    p = torch.empty_like(logits)
    valid = torch.empty(4, 4, device="cuda", dtype=torch.bool)
    op.state.parameters.copy_(torch.tensor([.7, 1., 0., 1.2, .3, .1], device="cuda"))
    op.state.histogram[:, 3] = 2
    op.state.grammar_enabled.fill_(True)
    op.state.grammar_mask.zero_()
    op.state.grammar_mask[:, 0] = (1 << 3) | (1 << 5)
    target = PreparedVocabularySoftmax(logits, p, valid, op.state, op.slots, op.generations,
        op.live_rows, op.tokens, start=0, runtime=None, session=None, coordinator=None, name="target")
    target.prepare()
    target()
    assert valid.all()
    for step in range(4):
        count = op.state.histogram[:4].clone()
        for prior in range(step):
            count.scatter_add_(1, op.tokens[:, prior:prior + 1], torch.ones(4, 1, device="cuda", dtype=count.dtype))
        x = logits[:, step]
        x = torch.where(count > 0, torch.where(x > 0, x / 1.2, x * 1.2), x)
        x = (x - (count > 0).float() * .3 - count.float() * .1) / .7
        x[:, [0, 1, 2, 4, 6, 7]] = -float("inf")
        torch.testing.assert_close(p[:, step], x.softmax(-1), atol=1e-7, rtol=3e-6)



def test_zero_prefix_and_extreme_later_ratio_keep_finite_residuals():
    op = fixture(batch=1, depth=3)
    op.tokens.fill_(0)
    op.valid.fill_(True)
    op.probabilities.zero_()
    op.probabilities[:, :, 0] = 1e-40
    op.probabilities[:, :, 1] = 1.
    p = torch.zeros(1, 4, 8, device="cuda")
    p[:, :, 0] = 1.
    p[:, 0, 0] = 0.
    p[:, 0, 2] = 1.
    verify = verifier(op, p)
    verify()
    assert verify.output.valid.all()
    assert verify.output.token_ids[0, 0] == 2
    assert verify.output.accepted_drafts[0] == 0


@triton.jit
def _append_fixed_sequence(Tokens, Counts, Pending, Sequence, Proposed, Witness,
                            Selected, Residual, Seeds, Offsets,
                            DOMAIN: tl.constexpr):
    row = tl.program_id(0)
    count = tl.load(Counts + row)
    proposed = tl.load(Proposed + row)
    column = tl.arange(0, 4)
    token = tl.load(Tokens + row * 3 + column, column < 3, other=-1)
    tl.store(Sequence + row * 3 + count + column, token, (column < proposed) & (count + column < 3))
    if proposed > 0:
        tl.store(Pending + row, tl.load(Tokens + row * 3 + proposed - 1))
    tl.store(Counts + row, count + proposed)
    if count == 0:
        # Independently recover the first block decision from the compact
        # statistics, then count rounds that emit both drafts after rejecting it.
        p = tl.load(Selected + row * 32)
        q = tl.load(Selected + row * 32 + 8)
        prefix = tl.exp(tl.minimum(tl.log(p) - tl.log(q), 0.0))
        weight = tl.load(Residual + row * 32 + 1)
        denominator = weight + 1.0 - prefix
        h = tl.where(denominator > 0, weight / denominator, 1.0)
        seed = tl.load(Seeds + row).to(tl.int64) ^ DOMAIN
        draw = tl.load(Offsets + row).to(tl.uint64)
        bits, _, _, _ = tl.philox(seed, draw.to(tl.uint32), (draw >> 32).to(tl.uint32), 0, 0)
        u = (bits.to(tl.float32) + .5) * 2.3283064365386963e-10
        tl.atomic_add(Witness, ((u > h) & (proposed == 3)).to(tl.int32))


def test_conditional_block_rejection_joint_law_with_truncated_rounds():
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.triton import prepare_triton
    from hyperflare_recipes.components.speculation import TARGET_RNG_DOMAIN

    op = fixture(batch=64, depth=2, vocab=3)
    op.embedding.zero_()
    op.embedding[:, :3] = torch.eye(3, device="cuda", dtype=torch.bfloat16)
    # Every proposal row strongly favors a different successor. Markov features
    # select the predecessor row, so q changes after every accepted or corrected token.
    q = torch.tensor([[.05, .85, .10], [.75, .15, .10], [.10, .15, .75]], device="cuda")
    op.head.zero_()
    op.head[:, :3] = q.log().T.bfloat16()
    op.logits.zero_()
    target = torch.tensor([[.70, .20, .10], [.10, .25, .65], [.35, .60, .05]],
                          device="cuda", dtype=torch.float32)
    p = torch.empty(64, 3, 3, device="cuda")
    limits = torch.full((64,), 3, device="cuda", dtype=torch.int32)
    verify = verifier(op, p, limits=limits)
    counts = torch.zeros(64, device="cuda", dtype=torch.int32)
    sequence = torch.full((64, 3), -1, device="cuda", dtype=torch.int64)
    witness = torch.zeros(1, device="cuda", dtype=torch.int32)
    append = prepare_triton(_append_fixed_sequence, (verify.output.token_ids, counts, op.pending,
        sequence, verify.output.proposed_count, witness, verify.scratch["selected"],
        verify.scratch["residual"], op.state.seed, verify.rng.target_offset), (64, 1, 1),
        DOMAIN=TARGET_RNG_DOMAIN, num_warps=4, enable_fp_fusion=False)

    class ConditionalRounds:
        def __call__(self):
            counts.zero_()
            sequence.fill_(-1)
            op.pending.zero_()
            for _ in range(3):
                limits.copy_((3 - counts).clamp(0, 3))
                op()
                p[:, 0].copy_(target[op.pending])
                p[:, 1:].copy_(target[op.tokens])
                verify()
                append()
                op.offsets.add_((limits > 0).long() * 8)
                verify.rng.target_offset.add_(verify.output.rng_increment)

    compiled = compile_forward(ConditionalRounds())
    compiled()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    observed_sequences = []
    for _ in range(2048):
        graph.replay()
        observed_sequences.append(sequence.clone())
    torch.cuda.synchronize()
    observed_sequences = torch.cat(observed_sequences)
    assert (observed_sequences >= 0).all()
    assert (counts == 3).all()
    assert int(witness) > 0
    matrix = target.cpu().double()
    matrix /= matrix.sum(-1, keepdim=True)
    records = []
    for width in (2, 3):
        powers = 3 ** torch.arange(width - 1, -1, -1, device="cuda")
        code = (observed_sequences[:, :width] * powers).sum(-1)
        observed = code.bincount(minlength=3**width).cpu().double() / code.numel()
        expected = []
        import itertools
        for sequence_ids in itertools.product(range(3), repeat=width):
            probability, previous = 1., 0
            for token in sequence_ids:
                probability *= float(matrix[previous, token])
                previous = token
            expected.append(probability)
        error = float((observed - torch.tensor(expected, dtype=torch.float64)).abs().max())
        # A union bound covers all 9 two-token and 27 three-token events.
        bound = math.sqrt(math.log(2 * (9 + 27) / 1e-7) / (2 * code.numel()))
        assert error < bound
        records.append(dict(width=width, sequences=code.numel(), simultaneous_hoeffding_bound=bound,
                            max_joint_error=error))
    print(json.dumps(dict(conditional_joint_law=records, rejected_then_later_accepted_rounds=int(witness))))
    graph.reset()


def test_width_one_replays_target_only_with_empty_draft_storage():
    op = fixture(batch=4, depth=1, vocab=8)
    p = torch.zeros(4, 1, 8, device="cuda")
    p[:, :, 3] = 1
    rng = SpeculativeRngState.allocate("cuda", capacity=4)
    rng.generation.fill_(7)
    verification = PreparedVocabularyBlockVerification(
        torch.empty(4, 0, 8, device="cuda"), torch.empty(4, 0, dtype=torch.int64, device="cuda"), p,
        op.state, op.slots, op.generations, op.live_rows, start=0, runtime=None, session=None,
        coordinator=None, name="target-only", rng=rng,
        draft_valid=torch.empty(4, 0, dtype=torch.bool, device="cuda"),
        target_valid=torch.ones(4, 1, dtype=torch.bool, device="cuda"))
    verification.prepare()
    verification()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        verification()
    try:
        for token in (3, 1, 7, 0):
            p.zero_()
            p[:, :, token] = 1
            torch.cuda.synchronize()
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            assert verification.output.valid.all()
            assert (verification.output.token_ids == token).all()
            assert (verification.output.proposed_count == 1).all()
            assert (verification.output.accepted_drafts == 0).all()
            assert (verification.output.offered_drafts == 0).all()
            assert (verification.output.rng_increment == verification.draw_reservation).all()
            assert (verification.output.survival == -1).all()
    finally:
        graph.reset()


@pytest.mark.parametrize('fp8', [False, True])
def test_functional_distributions_and_verification_return_local_replay_values(fp8):
    from ignition.preparation.compilation import compile_forward

    proposal = fixture(batch=4, depth=3, vocab=1024, fp8=fp8)
    proposal()
    p = torch.full((4, 4, 1024), 1 / 1024, device='cuda')
    verification = verifier(proposal, p)
    verification()
    expected_q = proposal.probabilities.clone()
    expected_valid = proposal.valid.clone()
    expected_tokens = proposal.tokens.clone()
    expected = {name: getattr(verification.output, name).clone()
                for name in verification.output.__dataclass_fields__}
    logits, candidates, pending = proposal.logits, proposal.candidates, proposal.pending
    seeds, offsets = proposal.seeds, proposal.offsets
    target_valid = verification.target_valid
    proposal.functional(session=None)
    verification.functional(session=None)
    output_q = torch.empty_like(expected_q)
    output_valid = torch.empty_like(expected_valid)
    output_tokens = torch.empty_like(expected_tokens)
    actual = {name: torch.empty_like(value) for name, value in expected.items()}

    def forward():
        q, valid, tokens = proposal.run(logits, candidates, pending=pending, seeds=seeds, offsets=offsets)
        accepted = verification.run(q, tokens, p, valid, target_valid)
        output_q.copy_(q)
        output_valid.copy_(valid)
        output_tokens.copy_(tokens)
        for name in actual:
            actual[name].copy_(getattr(accepted, name))

    compiled = compile_forward(forward)
    compiled()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    for _ in range(3):
        output_q.fill_(float('nan'))
        output_tokens.fill_(-99)
        before = torch.cuda.memory_stats()
        graph.replay()
        torch.cuda.synchronize()
        after = torch.cuda.memory_stats()
        for key in ('allocation.all.allocated', 'allocation.all.freed',
                    'segment.all.allocated', 'segment.all.freed'):
            assert before[key] == after[key]
        torch.testing.assert_close(output_q, expected_q, rtol=0, atol=0)
        assert torch.equal(output_valid, expected_valid)
        assert torch.equal(output_tokens, expected_tokens)
        for name, value in expected.items():
            torch.testing.assert_close(actual[name], value, rtol=0, atol=0)
    assert proposal.scratch is None and verification.scratch is None
    graph.reset()


@pytest.mark.parametrize("compact", [False, True])
def test_target_filtered_sampling_parity_and_compiled_cuda_graph(compact):
    from ignition.preparation.compilation import compile_forward

    device = torch.device("cuda")
    b, w, vocab = 2, 3, 1025
    blocks = triton.cdiv(vocab, 256)
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=b)
    state.status.fill_(RUNNING)
    state.generation.fill_(7)
    state.seed.copy_(torch.arange(b, device=device, dtype=torch.int64) + 901)
    state.parameters.copy_(torch.tensor([1., 1., 0., 1., 0., 0.], device=device))
    state.top_k.fill_(-1)
    slots = torch.arange(b, device=device, dtype=torch.int32)
    epochs = torch.full((b,), 7, device=device, dtype=torch.int64)
    live = torch.tensor([b], device=device, dtype=torch.int32)
    drafts = torch.zeros((b, w - 1), device=device, dtype=torch.int64)
    gen = torch.Generator().manual_seed(2026)
    raw = torch.randn(b, w, vocab, generator=gen).to(device)
    # Inject exact boundary ties across tiles on row 0 step 1.
    raw[0, 1, :] = -4.0
    raw[0, 1, [3, 257, 513, 900]] = 2.0
    raw[0, 1, 257] = 2.0

    if compact:
        # Reversed physical row map exercises HAS_INDICES=True physical indexing.
        sample_indices = torch.arange(b * w - 1, -1, -1, device=device, dtype=torch.int64)
        sample_limits = torch.full((b,), w, device=device, dtype=torch.int32)
        logits = torch.empty((b * w, vocab), device=device)
        for logical in range(b * w):
            logits[int(sample_indices[logical].item())].copy_(raw[logical // w, logical % w])
        p = torch.empty((b * w, vocab), device=device)
        index_kwargs = dict(
            token_limits=sample_limits,
            sample_indices=sample_indices,
            sample_limits=sample_limits,
        )
    else:
        logits = raw.clone()
        p = torch.empty((b, w, vocab), device=device)
        index_kwargs = {}
    valid = torch.empty((b, w), device=device, dtype=torch.bool)
    tile_masses = torch.empty((b, w, blocks), device=device)

    graph = None
    try:
        target = PreparedVocabularySoftmax(
            logits, p, valid, state, slots, epochs, live, drafts,
            start=0, runtime=None, session=None, coordinator=None,
            name=f"target.filtered.{int(compact)}", apply_filters=True,
            tile_masses=tile_masses, **index_kwargs,
        )
        target.prepare()

        def forward():
            target()

        call = compile_forward(forward)
        call()
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            call()
        cases = [
            # (row0 (k, p, m, temp), row1 (k, p, m, temp))
            ((-1, 1.0, 0.0, 1.0), (-1, 1.0, 0.0, 1.0)),
            ((-1, 0.95, 0.0, 1.0), (-1, 0.95, 0.0, 1.0)),
            ((64, 0.85, 0.05, 1.0), (50, 1.0, 0.0, 1.0)),
            ((-1, 0.0, 0.0, 1.0), (-1, 1.0, 0.05, 1.0)),
            ((16, 0.5, 0.1, 0.0), (16, 0.5, 0.1, 0.0)),
            ((-1, -0.1, 0.0, 0.0), (-1, 0.95, 0.0, 1.0)),
        ]
        for r0, r1 in cases:
            for row_idx, (k, top_p, minimum, temp) in enumerate((r0, r1)):
                state.top_k[row_idx] = k
                state.parameters[row_idx, 0] = temp
                state.parameters[row_idx, 1] = top_p
                state.parameters[row_idx, 2] = minimum
            p.fill_(float("nan"))
            tile_masses.fill_(float("nan"))
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
            with torch.cuda.stream(stream):
                graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
            for row_idx, (k, top_p, minimum, temp) in enumerate((r0, r1)):
                ok = (0.0 <= top_p <= 1.0) and (0.0 <= minimum <= 1.0)
                assert valid[row_idx].tolist() == [ok] * w
                for step in range(w):
                    got = p[int(sample_indices[row_idx * w + step].item())] if compact else p[row_idx, step]
                    if not ok:
                        assert got[0].item() == 1.0 and not got[1:].any()
                        continue
                    scores = raw[row_idx, step].double()
                    if temp <= 0.0:
                        expected = torch.zeros_like(scores)
                        expected[int(torch.argmax(scores).item())] = 1.0
                    else:
                        if 0 < k < vocab:
                            scores = scores.masked_fill(scores < scores.topk(k).values[-1], -torch.inf)
                        expected = scores.softmax(-1)
                        if top_p < 1.0:
                            ordered = expected.sort(descending=True).values
                            last = (ordered.cumsum(-1) < top_p).sum(-1, keepdim=True)
                            expected = expected.masked_fill(expected < ordered.gather(-1, last), 0.0)
                        expected = expected.masked_fill(expected < minimum * expected.amax(-1, keepdim=True), 0.0)
                        expected = expected / expected.sum(-1, keepdim=True)
                    torch.testing.assert_close(got.double(), expected, rtol=3e-6, atol=1e-9)
                    for tile in range(blocks):
                        s0, s1 = tile * 256, min(vocab, (tile + 1) * 256)
                        torch.testing.assert_close(
                            tile_masses[row_idx, step, tile].double(), expected[s0:s1].sum(),
                            rtol=3e-6, atol=1e-9,
                        )
    finally:
        if graph is not None:
            graph.reset()


def _greedy_reference_scores(logits, embedding, head, pending, *, fp8=False, scale=None):
    """Return FP64 greedy argmax tokens, exact scores, and Simpson confidence per step."""
    batch, depth, vocab = logits.shape
    tokens = torch.empty((batch, depth), device=logits.device, dtype=torch.int64)
    scores = torch.empty((batch, depth, vocab), device=logits.device, dtype=torch.float64)
    confidence = torch.empty((batch, depth), device=logits.device, dtype=torch.float64)
    weight = None
    if head is not None:
        weight = head.double()
        if fp8:
            weight = weight * scale.double()[:, None]
    previous = pending
    for step in range(depth):
        step_scores = logits[:, step].double()
        if weight is not None:
            step_scores = step_scores + embedding[previous].double() @ weight.T
        scores[:, step] = step_scores
        tokens[:, step] = step_scores.argmax(dim=-1)
        confidence[:, step] = step_scores.softmax(dim=-1).square().sum(dim=-1)
        previous = tokens[:, step]
    return tokens, scores, confidence


@pytest.mark.parametrize(
    "markov,depth,fp8,deferred",
    [
        (False, 1, False, False),
        (False, 1, False, True),
        (False, 3, False, False),
        (True, 1, False, False),
        (True, 1, True, True),
        (True, 3, False, False),
        (True, 3, True, True),
    ],
)
@pytest.mark.parametrize("temperature", [0.0, -0.5])
def test_greedy_draft_single_request_deterministic_and_one_hot(markov, depth, fp8, deferred, temperature):
    """Single-request greedy proposals emit deterministic argmax tokens and one-hot Q."""
    from hyperflare_recipes.components.markov_sampling import fp8_markov_head
    from hyperflare_recipes.components.vocabulary_sampling import NORM_STATS_WORDS

    device = torch.device("cuda")
    batch, vocab, rank = 1, 1024, 64
    blocks = triton.cdiv(vocab, 256)
    gen = torch.Generator().manual_seed(4100 + depth * 13 + int(markov) * 7 + int(fp8))
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.status.fill_(RUNNING)
    state.generation.fill_(7)
    state.seed.fill_(101)
    state.parameters.copy_(torch.tensor([temperature, 1.0, 0.0, 1.0, 0.0, 0.0], device=device))
    state.top_k.fill_(-1)
    slots = torch.zeros((batch,), device=device, dtype=torch.int32)
    epochs = torch.full((batch,), 7, device=device, dtype=torch.int64)
    live = torch.tensor([batch], device=device, dtype=torch.int32)
    # Keep logits close enough that Gumbel noise regularly flips the winner if unsuppressed.
    logits = (torch.randn((batch, depth, vocab), generator=gen) * 0.25).to(device, torch.bfloat16)
    embedding = head = None
    if markov:
        embedding = (torch.randn((vocab, rank), generator=gen) / 8).to(device, torch.bfloat16)
        head = (torch.randn((vocab, rank), generator=gen) / 8).to(device, torch.bfloat16)
        if fp8:
            head = fp8_markov_head(head)
    else:
        # Inject an exact tie across tile boundaries on step 0 to check lowest-ID tie breaking.
        logits[0, 0, :] = -1.0
        logits[0, 0, [3, 259, 515]] = 1.5
    pending = torch.tensor([11], device=device, dtype=torch.int64)
    tokens = torch.zeros((batch, depth), device=device, dtype=torch.int64)
    probabilities = torch.empty((batch, depth, vocab), device=device, dtype=torch.float32)
    valid = torch.empty((batch, depth), device=device, dtype=torch.bool)
    confidence = torch.empty((batch, depth), device=device, dtype=torch.float32)
    tile_masses = None if deferred else torch.empty((batch, depth, blocks), device=device, dtype=torch.float32)
    norm_stats = torch.empty((batch, depth, NORM_STATS_WORDS), device=device, dtype=torch.float32) if deferred else None
    seeds = torch.tensor([101 ^ DRAFT_RNG_DOMAIN], device=device, dtype=torch.int64)
    offsets = torch.tensor([17], device=device, dtype=torch.int64)

    op = PreparedVocabularySoftmax(
        logits, probabilities, valid, state, slots, epochs, live, tokens,
        start=0, runtime=None, session=None, coordinator=None, name="greedy.single",
        embedding=embedding, head=head, pending=pending, seeds=seeds, offsets=offsets, tokens=tokens,
        tile_masses=tile_masses, norm_stats=norm_stats, confidence=confidence,
    )
    op.prepare()

    expected_tokens, _, expected_conf = _greedy_reference_scores(
        logits, embedding, op.head, pending, fp8=fp8, scale=op.scale,
    )
    if not markov:
        assert int(expected_tokens[0, 0].item()) == 3

    for seed_val, offset_val in ((101, 17), (987654321, 2**32 + 99), (42, 77777)):
        seeds.fill_(seed_val ^ DRAFT_RNG_DOMAIN)
        offsets.fill_(offset_val)
        probabilities.fill_(float("nan"))
        tokens.fill_(-1)
        valid.fill_(False)
        confidence.fill_(float("nan"))
        if tile_masses is not None:
            tile_masses.fill_(float("nan"))
        if norm_stats is not None:
            norm_stats.fill_(float("nan"))
        op()
        assert valid.all()
        assert torch.equal(tokens, expected_tokens)
        torch.testing.assert_close(confidence.double(), expected_conf, rtol=3e-5, atol=1e-6)
        if deferred:
            assert torch.equal(norm_stats[:, :, 2], torch.ones((batch, depth), device=device))
            assert torch.equal(norm_stats[:, :, 3].to(torch.int64), expected_tokens)
        else:
            expected_q = torch.zeros((batch, depth, vocab), device=device, dtype=torch.float32)
            expected_q.scatter_(-1, expected_tokens[:, :, None], 1.0)
            assert torch.equal(probabilities, expected_q)
            expected_masses = expected_q.view(batch, depth, blocks, 256).sum(dim=-1)
            assert torch.equal(tile_masses, expected_masses)


@pytest.mark.parametrize(
    "markov_batched_opt,deferred,fused_summary",
    [
        (0, False, False),
        (1, False, True),
        (2, False, False),
        (3, False, False),
        (3, False, True),
        (3, True, False),
        (3, True, True),
    ],
)
def test_greedy_draft_batched_markov_opts_and_mixed_temperatures(markov_batched_opt, deferred, fused_summary):
    """Batched Markov kernels support all-greedy and mixed greedy/stochastic batches without perturbing T > 0."""
    from hyperflare_recipes.components.markov_sampling import fp8_markov_head
    from hyperflare_recipes.components.vocabulary_sampling import NORM_STATS_WORDS

    device = torch.device("cuda")
    batch, depth, vocab, rank = 8, 3, 1024, 64
    blocks = triton.cdiv(vocab, 256)
    gen = torch.Generator().manual_seed(5200 + markov_batched_opt * 31 + int(deferred) * 11 + int(fused_summary))

    def make_state(temps):
        state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
        state.status.fill_(RUNNING)
        state.generation.fill_(9)
        state.seed.copy_(torch.arange(batch, device=device, dtype=torch.int64) + 2026)
        state.parameters.copy_(torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device))
        for r, temp in enumerate(temps):
            state.parameters[r, 0] = temp
        state.top_k.fill_(-1)
        return state

    slots = torch.arange(batch, device=device, dtype=torch.int32)
    epochs = torch.full((batch,), 9, device=device, dtype=torch.int64)
    live = torch.tensor([batch], device=device, dtype=torch.int32)
    embedding = (torch.randn((vocab, rank), generator=gen) / 8).to(device, torch.bfloat16)
    head = fp8_markov_head((torch.randn((vocab, rank), generator=gen) / 8).to(device, torch.bfloat16))
    logits = (torch.randn((batch, depth, vocab), generator=gen) * 0.25).to(device, torch.bfloat16)
    pending = torch.randint(0, vocab, (batch,), generator=gen, dtype=torch.int64).to(device)
    seeds = (torch.arange(batch, device=device, dtype=torch.int64) + 2026) ^ DRAFT_RNG_DOMAIN
    offsets = torch.full((batch,), 2**32 + 12, device=device, dtype=torch.int64)

    def make_op(state, name):
        tokens = torch.zeros((batch, depth), device=device, dtype=torch.int64)
        probs = torch.empty((batch, depth, vocab), device=device, dtype=torch.float32)
        valid = torch.empty((batch, depth), device=device, dtype=torch.bool)
        conf = torch.empty((batch, depth), device=device, dtype=torch.float32)
        tm = None if deferred else torch.empty((batch, depth, blocks), device=device, dtype=torch.float32)
        ns = torch.empty((batch, depth, NORM_STATS_WORDS), device=device, dtype=torch.float32) if deferred else None
        op = PreparedVocabularySoftmax(
            logits, probs, valid, state, slots, epochs, live, tokens,
            start=0, runtime=None, session=None, coordinator=None, name=name,
            embedding=embedding, head=head, pending=pending, seeds=seeds.clone(), offsets=offsets.clone(),
            tokens=tokens, tile_masses=tm, norm_stats=ns, confidence=conf,
            stage_rows=True, markov_batched_opt=markov_batched_opt, fused_summary=fused_summary,
        )
        assert op.use_batched_markov
        op.prepare()
        return op

    expected_tokens, _, expected_conf = _greedy_reference_scores(
        logits, embedding, head.values, pending, fp8=True, scale=head.scale,
    )

    # All-greedy batch exercises the zero-stochastic-row branch.
    all_greedy = make_op(make_state([0.0] * batch), "batched.all_greedy")
    for offset_shift in (0, 2**32 + 500):
        all_greedy.offsets.copy_(offsets + offset_shift)
        all_greedy.probabilities.fill_(float("nan"))
        all_greedy()
        assert all_greedy.valid.all()
        assert torch.equal(all_greedy.tokens, expected_tokens)
        torch.testing.assert_close(all_greedy.confidence.double(), expected_conf, rtol=3e-5, atol=1e-6)
        if deferred:
            assert torch.equal(all_greedy.norm_stats[:, :, 2], torch.ones((batch, depth), device=device))
            assert torch.equal(all_greedy.norm_stats[:, :, 3].to(torch.int64), expected_tokens)
        else:
            expected_q = torch.zeros((batch, depth, vocab), device=device, dtype=torch.float32)
            expected_q.scatter_(-1, expected_tokens[:, :, None], 1.0)
            assert torch.equal(all_greedy.probabilities, expected_q)
            assert torch.equal(all_greedy.tile_masses, expected_q.view(batch, depth, blocks, 256).sum(dim=-1))

    # Mixed batch: even rows greedy (T=0.0), odd rows stochastic (T=0.7).
    mixed_temps = [0.0 if r % 2 == 0 else 0.7 for r in range(batch)]
    mixed = make_op(make_state(mixed_temps), "batched.mixed")
    stoch_ref = make_op(make_state([0.7] * batch), "batched.stoch_ref")
    mixed()
    stoch_ref()
    assert mixed.valid.all() and stoch_ref.valid.all()
    even = [0, 2, 4, 6]
    odd = [1, 3, 5, 7]
    assert torch.equal(mixed.tokens[even], expected_tokens[even])
    if deferred:
        assert torch.equal(mixed.norm_stats[even, :, 2], torch.ones((len(even), depth), device=device))
        assert torch.equal(mixed.norm_stats[even, :, 3].to(torch.int64), expected_tokens[even])
        assert torch.equal(mixed.norm_stats[odd].view(torch.int32), stoch_ref.norm_stats[odd].view(torch.int32))
    else:
        expected_even_q = torch.zeros((len(even), depth, vocab), device=device, dtype=torch.float32)
        expected_even_q.scatter_(-1, expected_tokens[even, :, None], 1.0)
        assert torch.equal(mixed.probabilities[even], expected_even_q)
        assert torch.equal(mixed.probabilities[odd].view(torch.int32), stoch_ref.probabilities[odd].view(torch.int32))
        assert torch.equal(mixed.tile_masses[odd].view(torch.int32), stoch_ref.tile_masses[odd].view(torch.int32))
    assert torch.equal(mixed.tokens[odd], stoch_ref.tokens[odd])
    assert torch.equal(mixed.confidence[odd].view(torch.int32), stoch_ref.confidence[odd].view(torch.int32))

    # Advancing RNG offsets leaves greedy rows unchanged and changes stochastic rows.
    first_odd_tokens = mixed.tokens[odd].clone()
    mixed.offsets.add_(2**32 + 1234)
    mixed()
    assert torch.equal(mixed.tokens[even], expected_tokens[even])
    assert (mixed.tokens[odd] != first_odd_tokens).any()


@pytest.mark.parametrize("deferred", [False, True])
def test_greedy_draft_tiled_markov_batch_32(deferred):
    """Tiled FP8 Markov drafting (17 <= batch <= 32, stage_rows=True) honors T=0.0 determinism and one-hot Q."""
    from hyperflare_recipes.components.markov_sampling import fp8_markov_head
    from hyperflare_recipes.components.vocabulary_sampling import NORM_STATS_WORDS

    device = torch.device("cuda")
    batch, depth, vocab, rank = 32, 3, 512, 64
    blocks = triton.cdiv(vocab, 256)
    gen = torch.Generator().manual_seed(6100 + int(deferred))
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.status.fill_(RUNNING)
    state.generation.fill_(5)
    state.seed.copy_(torch.arange(batch, device=device, dtype=torch.int64) + 300)
    state.parameters.copy_(torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device))
    state.top_k.fill_(-1)
    slots = torch.arange(batch, device=device, dtype=torch.int32)
    epochs = torch.full((batch,), 5, device=device, dtype=torch.int64)
    live = torch.tensor([batch], device=device, dtype=torch.int32)
    embedding = (torch.randn((vocab, rank), generator=gen) / 8).to(device, torch.bfloat16)
    head = fp8_markov_head((torch.randn((vocab, rank), generator=gen) / 8).to(device, torch.bfloat16))
    logits = (torch.randn((batch, depth, vocab), generator=gen) * 0.25).to(device, torch.bfloat16)
    pending = torch.randint(0, vocab, (batch,), generator=gen, dtype=torch.int64).to(device)
    tokens = torch.zeros((batch, depth), device=device, dtype=torch.int64)
    probs = torch.empty((batch, depth, vocab), device=device, dtype=torch.float32)
    valid = torch.empty((batch, depth), device=device, dtype=torch.bool)
    tm = None if deferred else torch.empty((batch, depth, blocks), device=device, dtype=torch.float32)
    ns = torch.empty((batch, depth, NORM_STATS_WORDS), device=device, dtype=torch.float32) if deferred else None
    seeds = state.seed.view(torch.int64) ^ DRAFT_RNG_DOMAIN
    offsets = torch.full((batch,), 99, device=device, dtype=torch.int64)

    op = PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, epochs, live, tokens,
        start=0, runtime=None, session=None, coordinator=None, name="tiled.greedy",
        embedding=embedding, head=head, pending=pending, seeds=seeds, offsets=offsets, tokens=tokens,
        tile_masses=tm, norm_stats=ns, stage_rows=True,
    )
    assert op.use_tiled_markov
    op.prepare()
    expected_tokens, _, _ = _greedy_reference_scores(
        logits, embedding, head.values, pending, fp8=True, scale=head.scale,
    )
    for shift in (0, 2**32 + 777):
        offsets.fill_(99 + shift)
        op()
        assert valid.all()
        assert torch.equal(tokens, expected_tokens)
        if deferred:
            assert torch.equal(ns[:, :, 2], torch.ones((batch, depth), device=device))
            assert torch.equal(ns[:, :, 3].to(torch.int64), expected_tokens)
        else:
            expected_q = torch.zeros((batch, depth, vocab), device=device, dtype=torch.float32)
            expected_q.scatter_(-1, expected_tokens[:, :, None], 1.0)
            assert torch.equal(probs, expected_q)


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("batch,markov_batched_opt", [(1, 3), (4, 1), (4, 3)])
def test_greedy_draft_end_to_end_block_verification(deferred, batch, markov_batched_opt):
    """End-to-end greedy drafting and block verification accept matching prefixes and reject exact mismatches."""
    from hyperflare_recipes.components.markov_sampling import fp8_markov_head
    from hyperflare_recipes.components.vocabulary_sampling import NORM_STATS_WORDS

    device = torch.device("cuda")
    depth, vocab, rank = 3, 1024, 64
    width = depth + 1
    blocks = triton.cdiv(vocab, 256)
    gen = torch.Generator().manual_seed(7300 + batch * 19 + markov_batched_opt * 5 + int(deferred))

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.status.fill_(RUNNING)
    state.generation.fill_(11)
    state.seed.copy_(torch.arange(batch, device=device, dtype=torch.int64) + 500)
    state.parameters.copy_(torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device))
    state.top_k.fill_(-1)
    slots = torch.arange(batch, device=device, dtype=torch.int32)
    epochs = torch.full((batch,), 11, device=device, dtype=torch.int64)
    live = torch.tensor([batch], device=device, dtype=torch.int32)

    embedding = (torch.randn((vocab, rank), generator=gen) / 8).to(device, torch.bfloat16)
    head = fp8_markov_head((torch.randn((vocab, rank), generator=gen) / 8).to(device, torch.bfloat16))
    draft_logits = (torch.randn((batch, depth, vocab), generator=gen) * 0.25).to(device, torch.bfloat16)
    pending = torch.randint(0, vocab, (batch,), generator=gen, dtype=torch.int64).to(device)
    draft_tokens = torch.zeros((batch, depth), device=device, dtype=torch.int64)
    draft_probs = torch.empty((batch, depth, vocab), device=device, dtype=torch.float32)
    draft_valid = torch.empty((batch, depth), device=device, dtype=torch.bool)
    draft_tm = None if deferred else torch.empty((batch, depth, blocks), device=device, dtype=torch.float32)
    draft_ns = torch.empty((batch, depth, NORM_STATS_WORDS), device=device, dtype=torch.float32) if deferred else None
    seeds = state.seed.view(torch.int64) ^ DRAFT_RNG_DOMAIN
    offsets = torch.full((batch,), 2**32 + 24, device=device, dtype=torch.int64)

    proposal = PreparedVocabularySoftmax(
        draft_logits, draft_probs, draft_valid, state, slots, epochs, live, draft_tokens,
        start=0, runtime=None, session=None, coordinator=None, name="e2e.proposal",
        embedding=embedding, head=head, pending=pending, seeds=seeds, offsets=offsets, tokens=draft_tokens,
        tile_masses=draft_tm, norm_stats=draft_ns, markov_batched_opt=markov_batched_opt,
    )
    proposal.prepare()

    target_logits = torch.empty((batch, width, vocab), device=device, dtype=torch.float32)
    target_probs = torch.empty((batch, width, vocab), device=device, dtype=torch.float32)
    target_valid = torch.empty((batch, width), device=device, dtype=torch.bool)
    target_tm = None if deferred else torch.empty((batch, width, blocks), device=device, dtype=torch.float32)
    target_ns = torch.empty((batch, width, NORM_STATS_WORDS), device=device, dtype=torch.float32) if deferred else None
    target = PreparedVocabularySoftmax(
        target_logits, target_probs, target_valid, state, slots, epochs, live, draft_tokens,
        start=0, runtime=None, session=None, coordinator=None, name="e2e.target",
        tile_masses=target_tm, norm_stats=target_ns,
    )
    target.prepare()

    rng = SpeculativeRngState.allocate(device, capacity=batch)
    rng.generation.fill_(11)
    verify = PreparedVocabularyBlockVerification(
        draft_probs, draft_tokens, target_probs, state, slots, epochs, live,
        start=0, runtime=None, session=None, coordinator=None, name="e2e.verify",
        rng=rng, draft_valid=draft_valid, target_valid=target_valid,
        draft_tile_masses=draft_tm, target_tile_masses=target_tm,
        draft_norm_stats=draft_ns, target_norm_stats=target_ns,
    )
    verify.prepare()

    expected_draft_tokens, expected_draft_scores, _ = _greedy_reference_scores(
        draft_logits, embedding, head.values, pending, fp8=True, scale=head.scale,
    )
    bonus_logits = (torch.randn((batch, vocab), generator=gen) * 0.5).to(device, torch.float32)
    bonus_tokens = bonus_logits.argmax(dim=-1)

    # Case 1: target logits match effective draft scores -> 100% acceptance for all seeds/offsets.
    target_logits[:, :depth].copy_(expected_draft_scores.float())
    target_logits[:, depth].copy_(bonus_logits)
    for trial in range(4):
        seeds.copy_((torch.arange(batch, device=device, dtype=torch.int64) + 500 + trial * 97) ^ DRAFT_RNG_DOMAIN)
        offsets.fill_(2**32 + trial * 1000)
        rng.target_offset.fill_(trial * verify.draw_reservation)
        proposal()
        target()
        verify()
        assert draft_valid.all() and target_valid.all() and verify.output.valid.all()
        assert torch.equal(draft_tokens, expected_draft_tokens)
        assert (verify.output.accepted_drafts == depth).all()
        assert (verify.output.proposed_count == width).all()
        assert torch.equal(verify.output.token_ids[:, :depth], expected_draft_tokens)
        assert torch.equal(verify.output.token_ids[:, depth], bonus_tokens)
        assert verify.output.survival[:, :depth].eq(1.0).all()

    # Case 2: controlled first mismatch at position m per row -> exact rejection and target argmax replacement.
    mismatch_positions = [0] if batch == 1 else [0, 1, 2, 3]
    replacement_tokens = []
    for r, m in enumerate(mismatch_positions):
        if m < depth:
            wrong_tok = (int(expected_draft_tokens[r, m].item()) + 17) % vocab
            target_logits[r, m].fill_(-10.0)
            target_logits[r, m, wrong_tok] = 10.0
            replacement_tokens.append(wrong_tok)
        else:
            replacement_tokens.append(int(bonus_tokens[r].item()))
    for trial in range(4):
        seeds.copy_((torch.arange(batch, device=device, dtype=torch.int64) + 800 + trial * 53) ^ DRAFT_RNG_DOMAIN)
        offsets.fill_(trial * 4096 + 7)
        rng.target_offset.fill_(trial * verify.draw_reservation)
        proposal()
        target()
        verify()
        assert verify.output.valid.all()
        for r, m in enumerate(mismatch_positions):
            assert int(verify.output.accepted_drafts[r].item()) == m
            assert int(verify.output.proposed_count[r].item()) == m + 1
            if m > 0:
                assert torch.equal(verify.output.token_ids[r, :m], expected_draft_tokens[r, :m])
                assert verify.output.survival[r, :m].eq(1.0).all()
            assert int(verify.output.token_ids[r, m].item()) == replacement_tokens[r]
            if m < depth:
                assert verify.output.survival[r, m:depth].eq(0.0).all()
                assert (verify.output.token_ids[r, m + 1:] == -1).all()

    # Case 3: positive temperature remains stochastic and produces valid softmax Q and verification.
    state.parameters[:, 0] = 0.8
    target_logits[:, :depth].copy_(expected_draft_scores.float())
    offsets.fill_(11)
    proposal()
    target()
    verify()
    assert draft_valid.all() and target_valid.all() and verify.output.valid.all()
    if not deferred:
        torch.testing.assert_close(
            draft_probs[:, 0].double(), (expected_draft_scores[:, 0] / 0.8).softmax(dim=-1),
            rtol=3e-5, atol=1e-7,
        )
    first_stoch = draft_tokens.clone()
    offsets.fill_(2**32 + 9999)
    proposal()
    assert (draft_tokens != first_stoch).any()


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("batched_markov", [False, True])
def test_greedy_draft_sharded_local_mass_and_verification_across_ranks(deferred, batched_markov):
    """Two-shard (WORLD=2) greedy draft and verification emit exact shard masses and cross-shard replacements."""
    from hyperflare_recipes.components import vocabulary_sampling as vs
    from hyperflare_recipes.components.vocabulary_sampling import (
        NORM_STATS_WORDS,
        SUMMARY_WORDS,
        verification_summary_words,
    )

    device = torch.device("cuda")
    world, batch, depth, local, vocab, rank_dim = 2, 4, 2, 512, 1000, 64
    width = depth + 1
    blocks = triton.cdiv(local, 256)
    score_block = 128 if batched_markov else 256
    score_blocks = triton.cdiv(local, score_block)
    words = verification_summary_words(width)
    positions = min(width, 2)

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.status.fill_(RUNNING)
    state.generation.fill_(13)
    state.seed.copy_(torch.arange(batch, device=device, dtype=torch.int64) + 333)
    state.parameters.copy_(torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device))
    state.top_k.fill_(-1)
    slots = torch.arange(batch, device=device, dtype=torch.int32)
    epochs = torch.full((batch,), 13, device=device, dtype=torch.int64)
    live = torch.tensor([batch], device=device, dtype=torch.int32)
    rng = SpeculativeRngState.allocate(device, capacity=batch)
    rng.generation.fill_(13)
    rng.target_offset.fill_(16)

    # Row 0: both draft and target argmax on rank 1 (match at all steps, bonus on rank 0).
    # Row 1: draft argmax on rank 1, target argmax on rank 0 at step 0 (cross-shard mismatch).
    # Row 2: draft argmax on rank 0, target argmax on rank 1 at step 1 (cross-shard mismatch after step 0 match).
    # Row 3: draft and target argmax on rank 0 with a tie across ranks (rank 0 token 10 ties rank 1 token 600 -> 10 wins).
    draft_targets = [[700, 820], [650, 710], [120, 220], [10, 999]]
    target_targets = [[700, 820, 45], [55, 710, 800], [120, 900, 300], [10, 999, 512]]

    full_draft = torch.full((batch, depth, vocab), -1.0, device=device, dtype=torch.bfloat16)
    full_target = torch.full((batch, width, vocab), -1.0, device=device, dtype=torch.float32)
    for r in range(batch):
        for s in range(depth):
            full_draft[r, s, draft_targets[r][s]] = 2.0
        for s in range(width):
            full_target[r, s, target_targets[r][s]] = 2.0
    # Cross-rank tie on row 3 step 0: rank 0 token 10 and rank 1 token 600 both equal 2.0.
    full_draft[3, 0, 600] = 2.0
    full_target[3, 0, 600] = 2.0

    # Zero Markov weights keep effective scores identical to full_draft while exercising Markov kernels.
    embedding = torch.zeros((vocab, rank_dim), device=device, dtype=torch.bfloat16)
    pending = torch.zeros((batch,), device=device, dtype=torch.int64)
    seeds = state.seed.view(torch.int64) ^ DRAFT_RNG_DOMAIN
    offsets = torch.full((batch,), 2**32 + 40, device=device, dtype=torch.int64)

    def shard_tensor(full, rank_id, pad_val=1000.0):
        start = rank_id * local
        covered = min(local, vocab - start)
        out = torch.full((*full.shape[:-1], local), pad_val, device=device, dtype=full.dtype)
        out[..., :covered].copy_(full[..., start:start + covered])
        return out

    # Allocate per-rank buffers.
    rank_data = []
    for rank_id in range(world):
        start = rank_id * local
        rank_data.append(
            dict(
                offset=torch.tensor([start], device=device, dtype=torch.int32),
                draft_logits=shard_tensor(full_draft, rank_id),
                target_logits=shard_tensor(full_target, rank_id),
                head=torch.zeros((local, rank_dim), device=device, dtype=torch.bfloat16),
                q=torch.empty((batch, depth, local), device=device, dtype=torch.float32),
                p=torch.empty((batch, width, local), device=device, dtype=torch.float32),
                q_valid=torch.empty((batch, depth), device=device, dtype=torch.bool),
                p_valid=torch.empty((batch, width), device=device, dtype=torch.bool),
                tokens=torch.zeros((batch, depth), device=device, dtype=torch.int64),
                q_partials=torch.empty((batch, 5, score_blocks), device=device, dtype=torch.float32),
                p_partials=torch.empty((batch * width, 5, blocks), device=device, dtype=torch.float32),
                q_summary=torch.empty((batch, SUMMARY_WORDS), device=device, dtype=torch.float32),
                p_summary=torch.empty((batch * width, SUMMARY_WORDS), device=device, dtype=torch.float32),
                q_gathered_steps=torch.empty((depth, batch, world * SUMMARY_WORDS), device=device, dtype=torch.float32),
                q_tm=torch.empty((batch, depth, blocks), device=device, dtype=torch.float32),
                p_tm=torch.empty((batch, width, blocks), device=device, dtype=torch.float32),
                q_ns=torch.empty((batch, depth, NORM_STATS_WORDS), device=device, dtype=torch.float32),
                p_ns=torch.empty((batch, width, NORM_STATS_WORDS), device=device, dtype=torch.float32),
                sel_summary=torch.empty((batch, words), device=device, dtype=torch.float32),
                res_partials=torch.empty((batch, width, 3, blocks), device=device, dtype=torch.float32),
                res_summary=torch.empty((batch * width, words), device=device, dtype=torch.float32),
                out=SpeculativeAcceptance.allocate(batch, width, device),
            )
        )

    # Step 1: Score draft steps on both ranks, gather summaries, and finalize (eager or deferred).
    for step in range(depth):
        for r in range(world):
            d = rank_data[r]
            if batched_markov:
                vs._score_tiles_markov_batched_t[(score_blocks, 1, 1)](
                    d["offset"], d["draft_logits"], d["q"], d["q_partials"], embedding, d["head"], None,
                    pending, d["tokens"], state.histogram, slots, epochs, live, state.generation, state.status,
                    state.parameters, state.top_k, state.grammar_mask, state.grammar_enabled,
                    seeds, offsets, None, None, d["q_summary"], None,
                    d["draft_logits"].stride(0), d["draft_logits"].stride(1),
                    state.histogram.stride(0), state.grammar_mask.stride(0),
                    LOCAL=local, VOCAB=vocab, WIDTH=depth, DRAFTS=depth, PREFIX=step, BLOCKS=score_blocks,
                    CAPACITY=batch, BATCH=batch, RUNNING=RUNNING, MARKOV=True, RANK=rank_dim, FP8=False,
                    SAMPLE=True, STEP=step, BLOCK=score_block, ROWS_PER_CTA=batch,
                    FUSE_SUMMARY=False, SUMMARY_PAD=triton.next_power_of_2(score_blocks),
                    num_warps=8, enable_fp_fusion=False,
                )
            else:
                vs._score_tiles[(score_blocks, batch, 1)](
                    d["offset"], d["draft_logits"], d["q"], d["q_partials"], None, None, None,
                    None, d["tokens"], state.histogram, slots, epochs, live, state.generation, state.status,
                    state.parameters, state.top_k, state.grammar_mask, state.grammar_enabled,
                    seeds, offsets, None, None, None, None,
                    d["draft_logits"].stride(0), d["draft_logits"].stride(1),
                    state.histogram.stride(0), state.grammar_mask.stride(0),
                    LOCAL=local, VOCAB=vocab, WIDTH=depth, DRAFTS=depth, PREFIX=step, BLOCKS=score_blocks,
                    CAPACITY=batch, BATCH=batch, RUNNING=RUNNING, MARKOV=False, RANK=64, FP8=False,
                    SAMPLE=True, STEP=step, BLOCK=score_block,
                    num_warps=4, enable_fp_fusion=False,
                )
            vs._softmax_records[(batch, 1, 1)](
                d["q_partials"], d["q_summary"], None, None, None, None, None,
                BLOCKS=score_blocks, PAD=triton.next_power_of_2(score_blocks), num_warps=4,
            )
        gathered_step = torch.cat([rank_data[0]["q_summary"], rank_data[1]["q_summary"]], dim=1).contiguous()
        for r in range(world):
            d = rank_data[r]
            d["q_gathered_steps"][step].copy_(gathered_step)
            if batched_markov:
                if deferred or step + 1 < depth:
                    vs._extract_and_stage_markov[(batch, 1, 1)](
                        d["q_gathered_steps"][step], d["q_valid"], d["tokens"], d["tokens"], d["tokens"],
                        None, slots, epochs, live, state.generation, state.status, None,
                        d["offset"] if deferred else None, d["q_ns"] if deferred else None,
                        None, state.parameters if deferred else None,
                        VOCAB=vocab, WIDTH=depth, STEP=step, WORLD=world, CAPACITY=batch, BATCH=batch,
                        RUNNING=RUNNING, RANK_PAD=world, STAGE_NEXT=False, RANK=1, EMBED_PAD=1,
                        LOCAL=local, WRITE_NORM_STATS=deferred, PARAMETERS=state.parameters.shape[1],
                        num_warps=1,
                    )
            elif deferred:
                vs._finalize_distribution_stats[(batch, 1, 1)](
                    d["offset"], gathered_step, d["q_ns"], d["q_valid"], d["tokens"], None, None,
                    slots, epochs, live, state.generation, state.status, state.parameters, None, None, None, None,
                    LOCAL=local, VOCAB=vocab, WIDTH=depth, STEP=step, WORLD=world, CAPACITY=batch,
                    BATCH=batch, RUNNING=RUNNING, SAMPLE=True, RANK_PAD=world,
                    PARAMETERS=state.parameters.shape[1], num_warps=1, enable_fp_fusion=False,
                )
            else:
                vs._finish_distribution[(blocks, batch, 1)](
                    d["offset"], d["q"], gathered_step, d["q_valid"], d["tokens"], d["q_tm"], None, None,
                    slots, epochs, live, state.generation, state.status, state.parameters, None, None, None, None, None,
                    LOCAL=local, VOCAB=vocab, WIDTH=depth, STEP=step, WORLD=world, CAPACITY=batch,
                    BATCH=batch, RUNNING=RUNNING, SAMPLE=True, BLOCK=256, BLOCKS=blocks, RANK_PAD=world,
                    HAS_MASSES=True, PARAMETERS=state.parameters.shape[1], num_warps=4, enable_fp_fusion=False,
                )
    if batched_markov and not deferred:
        for r in range(world):
            d = rank_data[r]
            vs._finish_distribution_batched[(blocks, depth * batch, 1)](
                d["offset"], d["q"], d["q_gathered_steps"], d["q_valid"], d["tokens"], d["q_tm"], None, None,
                slots, epochs, live, state.generation, state.status, state.parameters, None, 0,
                LOCAL=local, WIDTH=depth, WORLD=world, CAPACITY=batch, BATCH=batch, RUNNING=RUNNING,
                BLOCK=256, BLOCKS=blocks, RANK_PAD=world, HAS_MASSES=True,
                PARAMETERS=state.parameters.shape[1], num_warps=4, enable_fp_fusion=False,
            )

    # Check exact shard masses and greedy one-hot Q on both ranks.
    expected_draft = torch.tensor(draft_targets, device=device, dtype=torch.int64)
    for r in range(world):
        d = rank_data[r]
        start = r * local
        in_shard = (expected_draft >= start) & (expected_draft < min(vocab, start + local))
        assert d["q_valid"].all()
        assert torch.equal(d["tokens"], expected_draft)
        if deferred:
            assert torch.equal(d["q_ns"][:, :, 2], in_shard.float())
            assert torch.equal(d["q_ns"][:, :, 3].to(torch.int64), expected_draft)
        else:
            expected_local_q = torch.zeros((batch, depth, local), device=device, dtype=torch.float32)
            for row_idx in range(batch):
                for s in range(depth):
                    tok = draft_targets[row_idx][s]
                    if start <= tok < min(vocab, start + local):
                        expected_local_q[row_idx, s, tok - start] = 1.0
            assert torch.equal(d["q"], expected_local_q)
            assert torch.equal(d["q_tm"], expected_local_q.view(batch, depth, blocks, 256).sum(dim=-1))

    # Step 2: Score target on both ranks, gather, finalize, and run two-rank block verification.
    for r in range(world):
        d = rank_data[r]
        vs._score_tiles[(blocks, batch * width, 1)](
            d["offset"], d["target_logits"], d["p"], d["p_partials"], None, None, None,
            None, d["tokens"], state.histogram, slots, epochs, live, state.generation, state.status,
            state.parameters, state.top_k, state.grammar_mask, state.grammar_enabled,
            None, None, None, None, None, None,
            d["target_logits"].stride(0), d["target_logits"].stride(1),
            state.histogram.stride(0), state.grammar_mask.stride(0),
            LOCAL=local, VOCAB=vocab, WIDTH=width, DRAFTS=depth, PREFIX=depth, BLOCKS=blocks,
            CAPACITY=batch, BATCH=batch, RUNNING=RUNNING, MARKOV=False, RANK=64, FP8=False,
            SAMPLE=False, STEP=0, BLOCK=256, num_warps=4, enable_fp_fusion=False,
        )
        vs._softmax_records[(batch * width, 1, 1)](
            d["p_partials"], d["p_summary"], None, None, None, None, None,
            BLOCKS=blocks, PAD=triton.next_power_of_2(blocks), num_warps=4,
        )
    p_gathered = torch.cat([rank_data[0]["p_summary"], rank_data[1]["p_summary"]], dim=1).contiguous()
    for r in range(world):
        d = rank_data[r]
        if deferred:
            vs._finalize_distribution_stats[(batch * width, 1, 1)](
                d["offset"], p_gathered, d["p_ns"], d["p_valid"], None, None, None,
                slots, epochs, live, state.generation, state.status, state.parameters, None, None, None, None,
                LOCAL=local, VOCAB=vocab, WIDTH=width, STEP=0, WORLD=world, CAPACITY=batch,
                BATCH=batch, RUNNING=RUNNING, SAMPLE=False, RANK_PAD=world,
                PARAMETERS=state.parameters.shape[1], num_warps=1, enable_fp_fusion=False,
            )
            vs._selected_records_deferred[(batch, 1, 1)](
                d["offset"], d["p"], d["q"], d["tokens"], d["p_ns"], d["q_ns"],
                d["p_valid"], d["q_valid"], state.parameters, slots, d["sel_summary"],
                None, None, None, CAPACITY=batch, LOCAL=local, WIDTH=width, WORDS=words,
                PARAMETERS=state.parameters.shape[1], num_warps=1, enable_fp_fusion=False,
            )
        else:
            vs._finish_distribution[(blocks, batch * width, 1)](
                d["offset"], d["p"], p_gathered, d["p_valid"], None, d["p_tm"], None, None,
                slots, epochs, live, state.generation, state.status, state.parameters, None, None, None, None, None,
                LOCAL=local, VOCAB=vocab, WIDTH=width, STEP=0, WORLD=world, CAPACITY=batch,
                BATCH=batch, RUNNING=RUNNING, SAMPLE=False, BLOCK=256, BLOCKS=blocks, RANK_PAD=world,
                HAS_MASSES=True, PARAMETERS=state.parameters.shape[1], num_warps=4, enable_fp_fusion=False,
            )
            vs._selected_records[(batch, 1, 1)](
                d["offset"], d["p"], d["q"], d["tokens"], None, d["p_tm"], d["q_tm"], d["sel_summary"],
                None, None, None, LOCAL=local, WIDTH=width, BLOCKS=blocks, PAD=triton.next_power_of_2(blocks),
                WORDS=words, PRECOMPUTED_MASSES=True, num_warps=4,
            )
    selected_gathered = torch.cat([rank_data[0]["sel_summary"], rank_data[1]["sel_summary"]], dim=1).contiguous()
    # Verify exact one-hot selected q and qmass across both shards (catching deferred q_prob omission).
    sel_view = selected_gathered.view(batch, world, words)
    for row_idx in range(batch):
        for s in range(depth):
            owner = draft_targets[row_idx][s] // local
            for r in range(world):
                expected_val = 1.0 if r == owner else 0.0
                assert float(sel_view[row_idx, r, words // 4 + s].item()) == expected_val
                assert float(sel_view[row_idx, r, 3 * (words // 4) + s].item()) == expected_val
    for r in range(world):
        d = rank_data[r]
        if deferred:
            vs._correction_tiles_deferred[(blocks, batch, triton.cdiv(width, positions))](
                d["offset"], d["p"], d["q"], d["p_ns"], d["q_ns"], d["p_valid"], d["q_valid"],
                state.parameters, selected_gathered, d["res_partials"], None,
                state.seed, rng.generation, rng.target_offset, slots, epochs, None, None, live,
                CAPACITY=batch, LOCAL=local, VOCAB=vocab, WIDTH=width, POS_PAD=positions,
                WORLD=world, RANK_PAD=world, BLOCKS=blocks, BLOCK=256, HAS_LIMITS=False,
                WORDS=words, PARAMETERS=state.parameters.shape[1], BATCH=batch, HAS_LIVE_ROWS=True,
                num_warps=4, enable_fp_fusion=False,
            )
        else:
            vs._correction_tiles[(blocks, batch, triton.cdiv(width, positions))](
                d["offset"], d["p"], d["q"], selected_gathered, d["res_partials"], None,
                state.seed, rng.generation, rng.target_offset, slots, epochs, None, None,
                CAPACITY=batch, LOCAL=local, VOCAB=vocab, WIDTH=width, POS_PAD=positions,
                WORLD=world, RANK_PAD=world, BLOCKS=blocks, BLOCK=256, HAS_LIMITS=False,
                WORDS=words, num_warps=4, enable_fp_fusion=False,
            )
        vs._correction_records[(batch * width, 1, 1)](
            d["res_partials"], d["res_summary"], BLOCKS=blocks, PAD=triton.next_power_of_2(blocks),
            WORDS=words, num_warps=4,
        )
    residual_gathered = torch.cat([rank_data[0]["res_summary"], rank_data[1]["res_summary"]], dim=1).contiguous()
    # Verify exact residual masses: 0.0 on matched draft positions, 1.0 on the first mismatching position.
    res_mass = residual_gathered.view(batch, width, world, words)[:, :, :, 0].sum(dim=2)
    assert res_mass[0, :depth].eq(0.0).all() and float(res_mass[0, depth].item()) == 1.0
    assert float(res_mass[1, 0].item()) == 1.0 and float(res_mass[1, 1].item()) == 0.0
    assert float(res_mass[2, 0].item()) == 0.0 and float(res_mass[2, 1].item()) == 1.0
    assert res_mass[3, :depth].eq(0.0).all() and float(res_mass[3, depth].item()) == 1.0
    for r in range(world):
        d = rank_data[r]
        out = d["out"]
        vs._complete_block[(batch, 1, 1)](
            selected_gathered, residual_gathered, d["tokens"], d["q_valid"], d["p_valid"], None,
            slots, epochs, live, state.generation, state.status, state.seed, rng.generation, rng.target_offset,
            out.token_ids, out.proposed_count, out.accepted_drafts, out.offered_drafts, out.valid,
            out.rng_increment, out.survival,
            WIDTH=width, WORLD=world, RANK_PAD=world, CAPACITY=batch, BATCH=batch, VOCAB=vocab,
            RUNNING=RUNNING, RESERVATION=4, HAS_LIMITS=False, WORDS=words,
            SURVIVAL=out.survival.shape[1], POSITIONS=triton.next_power_of_2(max(width, out.survival.shape[1])),
            num_warps=4, enable_fp_fusion=False,
        )
        assert out.valid.all()
        assert out.accepted_drafts.tolist() == [2, 0, 1, 2]
        assert out.proposed_count.tolist() == [3, 1, 2, 3]
        assert out.token_ids.tolist() == [
            [700, 820, 45],
            [55, -1, -1],
            [120, 900, -1],
            [10, 999, 512],
        ]


@pytest.mark.parametrize("deferred", [False, True])
def test_greedy_draft_functional_run_step_penalties_grammar_and_invalid_cudagraph(deferred):
    """Functional run_step under CUDAGraph preserves greedy penalties, grammar masking, and invalid fallbacks."""
    from hyperflare_recipes.components.markov_sampling import fp8_markov_head
    from hyperflare_recipes.components.vocabulary_sampling import NORM_STATS_WORDS

    device = torch.device("cuda")
    batch, depth, vocab, rank = 4, 3, 512, 64
    blocks = triton.cdiv(vocab, 256)

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.status.fill_(RUNNING)
    state.status[3] = 0  # Row 3 inactive.
    state.generation.fill_(17)
    state.seed.copy_(torch.arange(batch, device=device, dtype=torch.int64) + 900)
    # Row 0: T=0.0 with strong presence penalty (2.0) so repeated drafts switch deterministically.
    # Row 1: T=0.0 with grammar allowing only tokens {5, 300}.
    # Row 2: T=0.0 with grammar allowing no tokens (all masked -> invalid).
    # Row 3: T=0.0 inactive row -> invalid.
    state.parameters.copy_(torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device))
    state.parameters[0, 4] = 2.0  # presence penalty on row 0
    state.top_k.fill_(-1)
    state.grammar_enabled[1] = 1
    state.grammar_mask[1].zero_()
    state.grammar_mask[1, 5 // 32] = 1 << (5 % 32)
    state.grammar_mask[1, 300 // 32] = 1 << (300 % 32)
    state.grammar_enabled[2] = 1
    state.grammar_mask[2].zero_()

    slots = torch.arange(batch, device=device, dtype=torch.int32)
    epochs = torch.full((batch,), 17, device=device, dtype=torch.int64)
    live = torch.tensor([batch], device=device, dtype=torch.int32)
    embedding = torch.zeros((vocab, rank), device=device, dtype=torch.bfloat16)
    head = fp8_markov_head(torch.zeros((vocab, rank), device=device, dtype=torch.bfloat16))
    logits = torch.full((batch, depth, vocab), -2.0, device=device, dtype=torch.bfloat16)
    # Row 0: token 10 > token 20 > token 30 (margins < 2.0 so presence penalty forces 10 -> 20 -> 30).
    logits[0, :, 10] = 3.0
    logits[0, :, 20] = 2.5
    logits[0, :, 30] = 2.0
    # Row 1: disallowed token 40 has highest logit 9.0, allowed tokens 5 (1.0) and 300 (4.0) -> picks 300.
    logits[1, :, 40] = 9.0
    logits[1, :, 5] = 1.0
    logits[1, :, 300] = 4.0
    # Row 2 & 3: finite logits, invalidated by empty grammar / inactive status.
    logits[2:, :, 7] = 5.0

    pending = torch.zeros((batch,), device=device, dtype=torch.int64)
    tokens = torch.zeros((batch, depth), device=device, dtype=torch.int64)
    probs = torch.empty((batch, depth, vocab), device=device, dtype=torch.float32)
    valid = torch.empty((batch, depth), device=device, dtype=torch.bool)
    tm = None if deferred else torch.empty((batch, depth, blocks), device=device, dtype=torch.float32)
    ns = torch.empty((batch, depth, NORM_STATS_WORDS), device=device, dtype=torch.float32) if deferred else None
    seeds = state.seed.view(torch.int64) ^ DRAFT_RNG_DOMAIN
    offsets = torch.full((batch,), 2**32 + 5, device=device, dtype=torch.int64)

    op = PreparedVocabularySoftmax(
        logits, probs, valid, state, slots, epochs, live, tokens,
        start=0, runtime=None, session=None, coordinator=None, name="greedy.run_step",
        embedding=embedding, head=head, pending=pending, seeds=seeds, offsets=offsets, tokens=tokens,
        tile_masses=tm, norm_stats=ns, stage_rows=True,
    )
    op.prepare()
    op.functional(session=None)

    out_q = torch.empty((batch, depth, vocab), device=device, dtype=torch.float32)
    out_v = torch.empty((batch, depth), device=device, dtype=torch.bool)
    out_t = torch.empty((batch, depth), device=device, dtype=torch.int64)
    out_tm = None if deferred else torch.empty((batch, depth, blocks), device=device, dtype=torch.float32)
    out_ns = torch.empty((batch, depth, NORM_STATS_WORDS), device=device, dtype=torch.float32) if deferred else None
    staged = torch.empty((depth, batch, rank), device=device, dtype=torch.bfloat16)

    def run_all_steps():
        for step in range(depth):
            op.run_step(
                step, logits, out_t, pending=pending, seeds=seeds, offsets=offsets,
                probabilities=out_q, valid=out_v, tokens=out_t,
                tile_masses=out_tm, norm_stats=out_ns, staged=staged,
            )

    run_all_steps()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_all_steps()
    try:
        for shift in (0, 2**32 + 111):
            offsets.fill_(2**32 + 5 + shift)
            out_q.fill_(float("nan"))
            out_t.fill_(-1)
            out_v.fill_(True)
            if out_tm is not None:
                out_tm.fill_(float("nan"))
            if out_ns is not None:
                out_ns.fill_(float("nan"))
            torch.cuda.synchronize()
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            assert out_v[0].all() and out_v[1].all()
            assert not out_v[2].any() and not out_v[3].any()
            assert out_t[0].tolist() == [10, 20, 30]
            assert out_t[1].tolist() == [300, 300, 300]
            assert out_t[2].tolist() == [0, 0, 0]
            assert out_t[3].tolist() == [0, 0, 0]
            if deferred:
                assert torch.equal(out_ns[:, :, 2], torch.ones((batch, depth), device=device))
                assert torch.equal(out_ns[:2, :, 3].to(torch.int64), out_t[:2])
            else:
                expected_q = torch.zeros((batch, depth, vocab), device=device, dtype=torch.float32)
                expected_q.scatter_(-1, out_t[:, :, None], 1.0)
                assert torch.equal(out_q, expected_q)
                assert torch.equal(out_tm, expected_q.view(batch, depth, blocks, 256).sum(dim=-1))
    finally:
        graph.reset()


@pytest.mark.parametrize("vocab", [512, 8192])
@pytest.mark.parametrize("deferred", [False, True])
def test_fused_summary_raw_lse_parity_and_logprob_gate(vocab: int, deferred: bool):
    from hyperflare_recipes.components.vocabulary_sampling import NORM_STATS_WORDS

    device = torch.device("cuda")
    batch, width = 3, 2
    gen = torch.Generator(device="cpu").manual_seed(777 + vocab + int(deferred))
    logits = (torch.randn((batch, width, vocab), generator=gen, dtype=torch.float32) * 1.5).to(device)
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=4)
    state.status.fill_(RUNNING)
    state.generation.fill_(1)
    state.parameters.copy_(torch.tensor([0.8, 1.0, 0.0, 1.0, 0.0, 0.0], device=device))
    state.top_k.fill_(-1)
    slots = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    gens = torch.tensor([1, 1, 1], dtype=torch.int64, device=device)
    # Row 2 is inactive (live=2 < batch=3); row 0 is truncated by token_limits to width=1.
    live = torch.tensor([2], dtype=torch.int32, device=device)
    token_limits = torch.tensor([1, 2, 2], dtype=torch.int32, device=device)
    logprob_req = torch.tensor([1, 0, 1, 0], dtype=torch.int32, device=device)

    results = {}
    for fused in (False, True):
        probs = torch.empty_like(logits)
        valid = torch.empty((batch, width), dtype=torch.bool, device=device)
        raw_lse = torch.full((batch, width), -123.0, dtype=torch.float32, device=device)
        norm_stats = (
            torch.full((batch, width, NORM_STATS_WORDS), -77.0, dtype=torch.float32, device=device)
            if deferred
            else None
        )
        op = PreparedVocabularySoftmax(
            logits, probs, valid, state, slots, gens, live, None,
            start=0, runtime=None, session=None, coordinator=None,
            name=f"raw_lse_v{vocab}_d{int(deferred)}_f{int(fused)}",
            norm_stats=norm_stats, token_limits=token_limits,
            raw_lse=raw_lse, logprob_requested=logprob_req, fused_summary=fused,
        )
        assert op.fused_summary is fused
        assert op.block == 512
        if vocab == 512:
            assert op.blocks == 1
        else:
            assert op.blocks > 1
        op.prepare()
        op()
        torch.cuda.synchronize()
        results[fused] = (
            probs.clone(),
            valid.clone(),
            raw_lse.clone(),
            None if norm_stats is None else norm_stats.clone(),
        )
        if fused:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                op()
            try:
                for _ in range(3):
                    probs.zero_()
                    raw_lse.fill_(-99.0)
                    if norm_stats is not None:
                        norm_stats.fill_(-55.0)
                    g.replay()
                torch.cuda.synchronize()
                if not deferred:
                    torch.testing.assert_close(probs, results[True][0], rtol=0.0, atol=0.0)
                else:
                    torch.testing.assert_close(norm_stats, results[True][3], rtol=0.0, atol=0.0)
                torch.testing.assert_close(raw_lse, results[True][2], rtol=0.0, atol=0.0)
            finally:
                g.reset()

    if not deferred:
        torch.testing.assert_close(results[True][0], results[False][0], rtol=1e-5, atol=1e-5)
    else:
        torch.testing.assert_close(results[True][3], results[False][3], rtol=1e-5, atol=1e-5)
    assert torch.equal(results[True][1], results[False][1])
    torch.testing.assert_close(results[True][2], results[False][2], rtol=1e-5, atol=1e-5)
    # Row 0 col 0 requested logprobs -> exact logsumexp; Row 0 col 1 limit-truncated -> 0.0.
    expected_lse0 = torch.logsumexp(logits[0, 0].float(), dim=-1)
    torch.testing.assert_close(results[True][2][0, 0], expected_lse0, rtol=1e-5, atol=1e-5)
    assert results[True][2][0, 1].item() == 0.0
    # Row 1 not requested -> 0.0; Row 2 inactive -> 0.0.
    assert torch.equal(results[True][2][1], torch.zeros((width,), dtype=torch.float32, device=device))
    assert torch.equal(results[True][2][2], torch.zeros((width,), dtype=torch.float32, device=device))


@pytest.mark.parametrize("deferred", [False, True])
def test_fused_summary_raw_lse_blocks_gt_512_parity(deferred: bool):
    """Exercise multi-chunk BLOCKS > 512 RawPartials reduction in fused _score_tiles."""
    from hyperflare_recipes.components.vocabulary_sampling import NORM_STATS_WORDS

    device = torch.device("cuda")
    batch, width, vocab = 1, 1, 135168
    gen = torch.Generator(device="cpu").manual_seed(999 + int(deferred))
    logits = (torch.randn((batch, width, vocab), generator=gen, dtype=torch.float32) * 1.25).to(device)
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=2)
    state.status.fill_(RUNNING)
    state.generation.fill_(1)
    state.parameters.copy_(torch.tensor([0.9, 1.0, 0.0, 1.0, 0.0, 0.0], device=device))
    state.top_k.fill_(-1)
    slots = torch.tensor([0], dtype=torch.int32, device=device)
    gens = torch.tensor([1], dtype=torch.int64, device=device)
    live = torch.tensor([1], dtype=torch.int32, device=device)
    logprob_req = torch.tensor([1, 0], dtype=torch.int32, device=device)

    results = {}
    for fused in (False, True):
        probs = torch.empty_like(logits)
        valid = torch.empty((batch, width), dtype=torch.bool, device=device)
        raw_lse = torch.full((batch, width), -123.0, dtype=torch.float32, device=device)
        norm_stats = (
            torch.full((batch, width, NORM_STATS_WORDS), -77.0, dtype=torch.float32, device=device)
            if deferred
            else None
        )
        op = PreparedVocabularySoftmax(
            logits, probs, valid, state, slots, gens, live, None,
            start=0, runtime=None, session=None, coordinator=None,
            name=f"raw_lse_gt512_d{int(deferred)}_f{int(fused)}",
            norm_stats=norm_stats, raw_lse=raw_lse, logprob_requested=logprob_req,
            fused_summary=fused,
        )
        assert op.fused_summary is fused
        assert op.blocks == 528 and op.blocks > 512
        op.prepare()
        op()
        torch.cuda.synchronize()
        results[fused] = (
            probs.clone(),
            valid.clone(),
            raw_lse.clone(),
            None if norm_stats is None else norm_stats.clone(),
        )

    if not deferred:
        torch.testing.assert_close(results[True][0], results[False][0], rtol=1e-5, atol=1e-5)
    else:
        torch.testing.assert_close(results[True][3], results[False][3], rtol=1e-5, atol=1e-5)
    assert torch.equal(results[True][1], results[False][1])
    torch.testing.assert_close(results[True][2], results[False][2], rtol=1e-5, atol=1e-5)
    expected_lse = torch.logsumexp(logits[0, 0].float(), dim=-1)
    torch.testing.assert_close(results[True][2][0, 0], expected_lse, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("correction_block", [256, 512, 1024, 2048])
@pytest.mark.parametrize(
    "point_mass_proposal,compact",
    [(False, False), (False, True), (True, True)],
)
def test_deferred_block_verification_fused_summary_parity_and_cudagraph_replay(
    correction_block, point_mass_proposal, compact
):
    """Fused deferred block verification matches unfused summary reduction bit-for-bit under CUDAGraph replay."""
    from hyperflare_recipes.components.vocabulary_sampling import NORM_STATS_WORDS

    device = torch.device("cuda")
    batch, width, vocab = 8, 4, 4123
    depth = width - 1
    gen = torch.Generator().manual_seed(9100 + correction_block + 7 * int(point_mass_proposal) + 13 * int(compact))

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.status.fill_(RUNNING)
    state.generation.fill_(23)
    state.seed.copy_(torch.arange(batch, device=device, dtype=torch.int64) + 1700)
    state.parameters.copy_(torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device))
    # Mix greedy (temp=0.0) and stochastic (temp>0.0) across active and inactive rows.
    state.parameters[:, 0].copy_(torch.tensor([0.0, 0.0, 0.8, 0.7, 0.7, 0.0, 0.8, 0.0], device=device))
    state.top_k.fill_(-1)

    slots = torch.arange(batch, device=device, dtype=torch.int32)
    epochs = torch.full((batch,), 23, device=device, dtype=torch.int64)
    live = torch.tensor([batch], device=device, dtype=torch.int32)
    token_limits = torch.tensor([4, 2, 3, 4, 4 if compact else 1, 4, 3, 2], device=device, dtype=torch.int32)

    draft_logits = (torch.randn((batch, depth, vocab), generator=gen) * 0.5).to(device, torch.float32)
    draft_logits[0, 0].fill_(-5.0)
    draft_logits[0, 0, 17] = 5.0
    draft_logits[0, 1].fill_(-5.0)
    draft_logits[0, 1, 1500] = 5.0
    draft_logits[0, 2].fill_(-5.0)
    draft_logits[0, 2, 3900] = 5.0
    draft_logits[1, 0].fill_(-5.0)
    draft_logits[1, 0, 2050] = 5.0

    expanded_target_logits = (torch.randn((batch, width, vocab), generator=gen) * 0.5).to(device, torch.float32)
    # Row 0 (greedy, limit=4): match at pos 0, tail-tile mismatch at pos 1, zero prefix at pos 2, bonus at pos 3.
    expanded_target_logits[0, 0].fill_(-5.0)
    expanded_target_logits[0, 0, 17] = 5.0
    expanded_target_logits[0, 1].fill_(-5.0)
    expanded_target_logits[0, 1, 3905] = 5.0
    expanded_target_logits[0, 2].fill_(-5.0)
    expanded_target_logits[0, 2, 2100] = 5.0
    expanded_target_logits[0, 3].fill_(-5.0)
    expanded_target_logits[0, 3, vocab - 1] = 5.0
    # Row 1 (greedy, limit=2): match at pos 0, bonus at pos 1, positions [2, 3] beyond token_limits.
    expanded_target_logits[1, 0].fill_(-5.0)
    expanded_target_logits[1, 0, 2050] = 5.0
    expanded_target_logits[1, 1].fill_(-5.0)
    expanded_target_logits[1, 1, 513] = 5.0

    draft_tokens = torch.zeros((batch, depth), device=device, dtype=torch.int64)
    draft_probs = torch.empty((batch, depth, vocab), device=device, dtype=torch.float32)
    draft_valid = torch.empty((batch, depth), device=device, dtype=torch.bool)
    draft_ns = torch.empty((batch, depth, NORM_STATS_WORDS), device=device, dtype=torch.float32)
    seeds = state.seed.view(torch.int64) ^ DRAFT_RNG_DOMAIN
    offsets = torch.full((batch,), 2**32 + 17, device=device, dtype=torch.int64)

    proposal = PreparedVocabularySoftmax(
        draft_logits, draft_probs, draft_valid, state, slots, epochs, live, draft_tokens,
        start=0, runtime=None, session=None, coordinator=None, name="corr_parity.proposal",
        seeds=seeds, offsets=offsets, tokens=draft_tokens, norm_stats=draft_ns,
    )
    proposal.prepare()
    proposal()

    if compact:
        sample_limits = torch.tensor([4, 2, 3, 4, 2, 4, 3, 2], device=device, dtype=torch.int32)
        total_tokens = int(sample_limits.sum().item())
        sample_indices_cpu = torch.zeros((batch * width,), dtype=torch.int64)
        compact_logits = torch.empty((total_tokens, vocab), device=device, dtype=torch.float32)
        cursor = total_tokens - 1
        for r in range(batch):
            for p in range(int(sample_limits[r].item())):
                sample_indices_cpu[r * width + p] = cursor
                compact_logits[cursor].copy_(expanded_target_logits[r, p])
                cursor -= 1
        sample_indices = sample_indices_cpu.to(device)
        target_logits = compact_logits
    else:
        sample_indices = None
        sample_limits = None
        target_logits = expanded_target_logits

    target_probs = torch.empty_like(target_logits, dtype=torch.float32)
    target_valid = torch.empty((batch, width), device=device, dtype=torch.bool)
    target_ns = torch.empty((batch, width, NORM_STATS_WORDS), device=device, dtype=torch.float32)
    target = PreparedVocabularySoftmax(
        target_logits, target_probs, target_valid, state, slots, epochs, live, draft_tokens,
        start=0, runtime=None, session=None, coordinator=None, name="corr_parity.target",
        norm_stats=target_ns, token_limits=token_limits,
        sample_indices=sample_indices, sample_limits=sample_limits,
    )
    target.prepare()
    target()

    # Leave rows 5..7 inactive (live_rows < batch) for initial verification.
    live.fill_(5)
    rng = SpeculativeRngState.allocate(device, capacity=batch)
    rng.generation.fill_(23)
    rng.target_offset.fill_(32)

    draft_probs_arg = None if point_mass_proposal else draft_probs
    draft_ns_arg = None if point_mass_proposal else draft_ns

    def make_verify(*, fused_summary: bool, suffix: str):
        op = PreparedVocabularyBlockVerification(
            draft_probs_arg, draft_tokens, target_probs, state, slots, epochs, live,
            start=0, runtime=None, session=None, coordinator=None, name=f"corr_parity.{suffix}",
            rng=rng, draft_valid=draft_valid, target_valid=target_valid,
            token_limits=token_limits, draft_norm_stats=draft_ns_arg, target_norm_stats=target_ns,
            sample_indices=sample_indices, sample_limits=sample_limits,
            point_mass_proposal=point_mass_proposal, correction_block=correction_block,
            fused_summary=fused_summary,
        )
        op.prepare()
        return op

    ref_verify = make_verify(fused_summary=False, suffix="ref")
    fused_verify = make_verify(fused_summary=True, suffix="fused")
    assert ref_verify._corr_rec_op is not None and fused_verify._corr_rec_op is None
    assert len(fused_verify.kernels) == len(ref_verify.kernels) - 1

    def assert_acceptance_bit_exact(actual, expected):
        for field_name in SpeculativeAcceptance.__dataclass_fields__:
            lhs = getattr(actual, field_name)
            rhs = getattr(expected, field_name)
            if lhs.is_floating_point():
                assert torch.equal(lhs.view(torch.int32), rhs.view(torch.int32)), field_name
            else:
                assert torch.equal(lhs, rhs), field_name

    # Bound-mode CUDAGraph replay with NaN-poisoned partials and residual_summary scratch.
    ref_verify()
    fused_verify()
    torch.cuda.synchronize()
    bound_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(bound_graph):
        ref_verify()
        fused_verify()
    try:
        for shift in (0, ref_verify.draw_reservation):
            rng.target_offset.fill_(32 + shift)
            for op in (ref_verify, fused_verify):
                for buf in op.scratch.values():
                    buf.fill_(float("nan"))
            torch.cuda.synchronize()
            bound_graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(
                fused_verify.scratch["residual_summary"].view(torch.int32),
                ref_verify.scratch["residual_summary"].view(torch.int32),
            )
            assert (fused_verify.arrival_counts == 0).all()
            assert_acceptance_bit_exact(fused_verify.output, ref_verify.output)
            assert bool(fused_verify.output.valid[0].item()) is True
            assert int(fused_verify.output.accepted_drafts[0].item()) == 1
            assert int(fused_verify.output.proposed_count[0].item()) == 2
            assert fused_verify.output.token_ids[0, :2].tolist() == [17, 3905]
            assert bool(fused_verify.output.valid[1].item()) is True
            assert int(fused_verify.output.accepted_drafts[1].item()) == 1
            assert int(fused_verify.output.proposed_count[1].item()) == 2
            assert fused_verify.output.token_ids[1, :2].tolist() == [2050, 513]
            assert fused_verify.output.valid[2:4].all()
            assert bool(fused_verify.output.valid[4].item()) is (not compact)
            assert not fused_verify.output.valid[5:].any()
            assert (fused_verify.output.token_ids[5:] == -1).all()
    finally:
        bound_graph.reset()

    # Functional-mode CUDAGraph replay across changing live_rows and target_offset values.
    ref_verify.functional(session=None)
    fused_verify.functional(session=None)
    ref_out = SpeculativeAcceptance.allocate_empty(batch, width, device)
    fused_out = SpeculativeAcceptance.allocate_empty(batch, width, device)

    def run_functional():
        r_acc = ref_verify.run(
            draft_probs_arg, draft_tokens, target_probs, draft_valid, target_valid,
            token_limits=token_limits, draft_norm_stats=draft_ns_arg, target_norm_stats=target_ns,
            sample_indices=sample_indices, sample_limits=sample_limits,
        )
        f_acc = fused_verify.run(
            draft_probs_arg, draft_tokens, target_probs, draft_valid, target_valid,
            token_limits=token_limits, draft_norm_stats=draft_ns_arg, target_norm_stats=target_ns,
            sample_indices=sample_indices, sample_limits=sample_limits,
        )
        for field_name in SpeculativeAcceptance.__dataclass_fields__:
            getattr(ref_out, field_name).copy_(getattr(r_acc, field_name))
            getattr(fused_out, field_name).copy_(getattr(f_acc, field_name))

    run_functional()
    torch.cuda.synchronize()
    func_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(func_graph):
        run_functional()
    try:
        for live_val, offset_val in (
            (5, 32),
            (3, 32 + ref_verify.draw_reservation),
            (6, 32 + 2 * ref_verify.draw_reservation),
        ):
            live.fill_(live_val)
            rng.target_offset.fill_(offset_val)
            for out in (ref_out, fused_out):
                out.survival.fill_(float("nan"))
                out.token_ids.fill_(-99)
                out.valid.fill_(True)
            torch.cuda.synchronize()
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            func_graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            assert (fused_verify.arrival_counts == 0).all()
            assert_acceptance_bit_exact(fused_out, ref_out)
            assert not fused_out.valid[live_val:].any()
            assert (fused_out.token_ids[live_val:] == -1).all()
            assert fused_out.valid[:min(live_val, 4)].all()
            if live_val == 6:
                assert bool(fused_out.valid[5].item()) is True
    finally:
        func_graph.reset()


