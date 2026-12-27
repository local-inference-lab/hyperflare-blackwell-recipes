# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Direct draft-head/bias inputs preserve the canonical proposal and RNG outputs."""
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not (os.environ.get('FLARE_RUN_CUDA_TESTS') and torch.cuda.is_available()),
                                reason='set FLARE_RUN_CUDA_TESTS=1 on a CUDA host')


@pytest.mark.parametrize("size", [8192, 8179])
@pytest.mark.parametrize("bias_dtype", [None, torch.bfloat16])
@torch.no_grad()
def test_indexed_draft_scores_match_dense_replay(size, bias_dtype):
    from hyperflare_recipes.components.draft_sampling import PreparedDraftBlockBroadcast, PreparedDraftDistribution
    from ignition.components.sampling import DeviceRequestState, RUNNING

    device = torch.device("cuda:0")
    batch, vocab = 4, 262144
    gen = torch.Generator(device=device).manual_seed(1220)
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.generation.fill_(7)
    state.status.fill_(RUNNING)
    state.histogram.zero_()
    state.parameters.copy_(torch.tensor([.8, .9, .02, 1.2, .4, .15], device=device))
    state.top_k.fill_(17)
    state.grammar_mask.fill_(-1)
    state.grammar_enabled.zero_()
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    epochs = torch.full((batch,), 7, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    seed = slots.long() + 931
    offset = torch.zeros_like(seed)
    ids = torch.arange(size, device=device) * 31
    candidates = ids[:3].expand(batch, -1).contiguous()
    head = torch.randn((batch, 3, size), device=device, generator=gen)[:, 1]
    bias = None if bias_dtype is None else torch.randn(head.shape, device=device, generator=gen, dtype=bias_dtype)

    def operation():
        logits = torch.zeros((batch, 1, vocab), device=device)
        return PreparedDraftDistribution(logits, state, slots, epochs, live, candidates, prefix_offset=2,
                                         seed=seed, offset=offset, sampled=torch.zeros_like(seed))

    dense, indexed = operation(), operation()
    for bad in (ids.flip(0), ids.int(), ids * 0, ids + vocab, ids - 1):
        with pytest.raises(ValueError, match="ascending"):
            indexed.bind_logits(head, bias, token_ids=bad)
    with pytest.raises(ValueError, match="separate dense"):
        indexed.bind_logits(indexed.logits[:, 0, :size], token_ids=ids)
    indexed.bind_logits(head, bias, token_ids=ids)
    dense.prepare()
    indexed.prepare()
    indexed.logits.fill_(float("nan"))
    indexed.prepare_scores()
    expected = torch.full_like(indexed.logits[:, 0], -torch.inf)
    expected.index_copy_(1, ids, head if bias is None else head + bias.float())
    assert torch.equal(indexed.logits[:, 0], expected)
    released = operation()
    released.bind_logits(head, bias, token_ids=ids)
    released.prepare()
    released.release_scratch()
    work = {k: torch.empty(shape, dtype=dtype, device=device) for k, (shape, dtype) in released.layout.items()}
    narrow_stride = torch.empty_like(head.contiguous())
    streamed = operation()
    streamed.bind_logits(head, bias, token_ids=ids)
    streamed.prepare()
    tokens = torch.empty((batch, 1), device=device, dtype=torch.int64)
    sampled = torch.empty_like(seed)
    valid = torch.empty_like(tokens, dtype=torch.bool)
    probabilities = torch.empty_like(dense.probabilities)
    active = torch.ones_like(seed, dtype=torch.bool)
    limits = torch.full_like(slots, 2)
    broadcast = PreparedDraftBlockBroadcast([streamed], tokens, probabilities, valid, sampled, runtime=None,
                                            session=None, coordinator=None, name="indexed")
    streamed.functional()
    scratch = {k: torch.empty(shape, dtype=dtype, device=device) for k, (shape, dtype) in streamed.layout.items()}
    assert not streamed._write_dense
    for bad in (head[:, :-1], head[:1], head.bfloat16(), head[:, :1].expand_as(head), None):
        with pytest.raises(ValueError, match="runtime indexed"):
            streamed.run(scratch, source_logits=bad, source_bias=bias)
    with pytest.raises(ValueError, match="runtime indexed"):
        streamed.run(scratch, source_logits=head, source_bias=head if bias is None else bias[:, :-1])

    def draw():
        dense.logits[:, 0].fill_(-torch.inf).index_copy_(1, ids, head if bias is None else head + bias.float())
        dense()
        indexed()
        narrow_stride.copy_(head)
        work["probabilities"].fill_(float("nan"))
        released.run(work, source_logits=narrow_stride)
        state_out = broadcast.begin(device)
        scratch["support_ids"] = state_out["support_ids"][0]
        scratch["support_probabilities"] = state_out["support_probabilities"][0]
        streamed.run(scratch, source_logits=head, source_bias=bias, candidates=candidates,
                     seed=seed, offset=offset, sampled=sampled)
        broadcast.retain(state_out, 0, scratch, sampled)
        broadcast.finish(state_out, tokens, probabilities, valid, sampled, active, limits)

    draw()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        draw()
    for mode in ("random", "ties", "boundary", "penalties", "grammar", "masked", "inactive"):
        if mode == "ties":
            head.zero_()
            if bias is not None:
                bias.zero_()
        elif mode == "boundary":
            head[:, 120:420] = 1
            head[:, -7:] = 2
        elif mode == "penalties":
            state.top_k.zero_()
            state.histogram[:, ids[::3]] = 2
        elif mode == "grammar":
            state.grammar_enabled.fill_(1)
            state.grammar_mask.zero_()
            state.grammar_mask[:, 0] = 1
        elif mode == "masked":
            state.grammar_mask[0].zero_()
        elif mode == "inactive":
            live.fill_(1)
        indexed.probabilities.fill_(float("nan"))
        graph.replay()
        assert torch.equal(indexed.valid, dense.valid), mode
        assert torch.equal(indexed.sampled, dense.sampled), mode
        assert torch.equal(indexed.probabilities.view(torch.int32), dense.probabilities.view(torch.int32)), mode
        assert torch.equal(released.sampled, dense.sampled) and torch.equal(released.valid, dense.valid), mode
        assert torch.equal(work["probabilities"].view(torch.int32), dense.probabilities.view(torch.int32)), mode
        assert torch.equal(valid, dense.valid) and torch.equal(sampled, dense.sampled), mode
        assert torch.equal(probabilities.view(torch.int32), dense.probabilities.view(torch.int32)), mode
        if mode in ("ties", "boundary"):
            # Local tiles may retain different candidates. The second pass selects
            # only 64 keys from the pooled candidates before normalizing probabilities.
            chosen = torch.nonzero(probabilities[0, 0]).flatten()
            wanted = ids[2:66] if mode == "ties" else torch.cat((ids[120:177], ids[-7:]))
            assert torch.equal(chosen, wanted), (mode, chosen)


@pytest.mark.parametrize('batch,vocab,dtype,compiled,prefix', [
    (1, 17, torch.float32, False, 0),
    (4, 10000, torch.bfloat16, True, 3),
    (32, 129280, torch.bfloat16, True, 7),
    (64, 257, torch.float32, False, 7),
])
@pytest.mark.parametrize('bias_dtype', [None, torch.bfloat16, torch.float32])
@torch.no_grad()
def test_bound_inputs_match_canonical_native_replay(batch, vocab, dtype, compiled, prefix, bias_dtype):
    from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.graphs import PreparedGraphBundle

    generator = torch.Generator().manual_seed(881 + prefix)
    capacity = max(4, batch)
    state = DeviceRequestState.allocate('cuda:0', vocab_size=vocab, capacity=capacity)
    state.generation.fill_(7)
    state.status.fill_(RUNNING)
    state.histogram.copy_(torch.randint(0, 4, state.histogram.shape, generator=generator, dtype=torch.int32))
    state.parameters.copy_(torch.tensor([1., 1., 0., 1., 0., 0.], device='cuda'))
    state.top_k.zero_()
    slots = torch.arange(batch, dtype=torch.int32, device='cuda')
    epochs = torch.full((batch,), 7, dtype=torch.int64, device='cuda')
    live = torch.tensor([batch], dtype=torch.int32, device='cuda')
    candidates = torch.tensor([[7, 7, 0, 3, 4, 5, 6]] * batch, device='cuda')
    head = torch.randn((batch, 8, vocab), generator=generator).to(device='cuda', dtype=dtype)
    source = head[:, 2]
    bias = (torch.randn((batch, vocab), generator=generator).to(device='cuda', dtype=bias_dtype)
            if bias_dtype is not None else None)
    head_input = head.clone()
    bias_input = None if bias is None else bias.clone()
    source_input = head_input[:, 2]
    saved_head, saved_bias = head_input.clone(), None if bias_input is None else bias_input.clone()
    seed = torch.arange(batch, dtype=torch.int64, device='cuda') + 931
    offset = torch.zeros_like(seed)
    operations, calls, graphs = [], [], {}
    for bound in (False, True):
        logits = torch.zeros((batch, 1, vocab), device='cuda')
        op = PreparedDraftDistribution(logits, state, slots, epochs, live, candidates,
            seed=seed, offset=offset, sampled=torch.zeros_like(seed), prefix_offset=prefix)
        if bound:
            op.bind_logits(source, bias)
        op.prepare()
        def run(op=op, bound=bound):
            # The producer writes the full tensor; the fused reader holds its pre-created strided view.
            head.copy_(head_input)
            if bias is not None:
                bias.copy_(bias_input)
            if not bound:
                op.logits[:, 0].copy_(source.float())
                if bias is not None:
                    op.logits[:, 0].add_(bias)
            op()
        call = compile_forward(run) if compiled else run
        call()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        operations.append(op)
        calls.append(call)
        graphs[str(bound)] = graph
    bundle = PreparedGraphBundle(device=0, graphs=graphs, buffers={}, resources=(operations, calls, state, head, bias, head_input, bias_input))
    worker = bundle.start_worker()
    outputs = lambda op: (op.probabilities, op.sampled, op.valid, op.maximum,
                           op.packed_top_k, op.packed_top_p, op.proposal_candidates, op.proposal_selected)
    expected = [torch.empty_like(tensor) for tensor in outputs(operations[0])]
    modes = ('neutral', 'penalties', 'grammar', 'ties', 'signed_zero', 'tiny_temperature',
             'nonfinite', 'invalid_prefix', 'inactive', 'duplicate_or_stale', 'rng_wrap', 'neutral')
    try:
        for phase, mode in enumerate(modes):
            head_input.copy_(saved_head)
            if bias is not None:
                bias_input.copy_(saved_bias)
            state.status.fill_(RUNNING)
            state.parameters.copy_(torch.tensor([1., 1., 0., 1., 0., 0.], device='cuda'))
            state.top_k.copy_(torch.tensor([(-1, 0, 1, min(20, vocab), min(64, vocab))[i % 5]
                                           for i in range(capacity)], dtype=torch.int32, device='cuda'))
            state.grammar_enabled.zero_()
            slots.copy_(torch.arange(batch, dtype=torch.int32, device='cuda'))
            epochs.fill_(7)
            live.fill_(batch)
            candidates.copy_(torch.tensor([[7, 7, 0, 3, 4, 5, 6]] * batch, device='cuda'))
            expected_offset = phase * 4 + (2**32 if mode == 'rng_wrap' else 0)
            offset.fill_(expected_offset)
            if mode == 'penalties':
                state.parameters.copy_(torch.tensor([.7, .8, .1, 1.3, -.2, -.1], device='cuda'))
            if mode == 'grammar':
                state.grammar_enabled.fill_(1)
                state.grammar_mask.copy_(torch.randint(-2**31, 2**31-1, state.grammar_mask.shape,
                    generator=generator, dtype=torch.int64).to(torch.int32))
            if mode in ('ties', 'signed_zero'):
                source_input.zero_()
                source_input[:, 1::2] = -0. if mode == 'signed_zero' else 1.
                if bias is not None:
                    bias_input.zero_()
            if mode == 'signed_zero':
                state.parameters[:, 4] = -0.
                state.parameters[:, 5] = -0.
            if mode == 'tiny_temperature':
                state.parameters[:, 0] = torch.finfo(torch.float32).tiny
            if mode == 'nonfinite':
                source_input[:, :3] = torch.tensor([float('nan'), float('inf'), -float('inf')], device='cuda')
            if mode == 'invalid_prefix':
                candidates[:, 0] = -1
            if mode == 'inactive':
                live.fill_(batch // 2)
            if mode == 'duplicate_or_stale':
                epochs[-1] = 99
                if batch > 1:
                    slots[-1] = slots[0]
            for index, op in enumerate(operations):
                op.probabilities.fill_(float('nan'))
                op.block_max.fill_(float('nan'))
                op.proposal_candidates.fill_(71)
                op.proposal_selected.fill_(73)
                torch.cuda.synchronize()
                allocations = torch.cuda.memory_stats()['allocation.all.allocated']
                ticket = worker.submit(index)
                completed = worker.poll(timeout_ms=30000)
                assert completed is not None and completed.ticket == ticket and completed.error is None
                assert torch.cuda.memory_stats()['allocation.all.allocated'] == allocations
                if index == 0:
                    for destination, tensor in zip(expected, outputs(op), strict=True):
                        destination.copy_(tensor)
                else:
                    for actual, reference in zip(outputs(op), expected, strict=True):
                        if actual is op.maximum:
                            torch.testing.assert_close(actual, reference, rtol=0, atol=0, equal_nan=True)
                        else:
                            assert torch.equal(actual, reference), (mode, actual.shape)
            # The explicit score-inspection API remains materialized and bit exact.
            for op in operations:
                op.prepare_scores()
            valid = operations[0].valid[:, 0]
            assert torch.equal(operations[0].scores[valid].view(torch.int32),
                               operations[1].scores[valid].view(torch.int32))
            assert torch.equal(offset, torch.full_like(offset, expected_offset))
    finally:
        worker.close()
        for graph in graphs.values():
            graph.reset()


@pytest.mark.parametrize('markov_mode,bias_dtype', [
    (None, None),
    ('logit_dtype', torch.bfloat16),
    ('logits', torch.bfloat16),
    ('logit_dtype', torch.float32),
    ('default', torch.float32),
])
@pytest.mark.parametrize('selector', [False, True])
@torch.no_grad()
def test_parallel_draft_preparation_preserves_bias_and_selector_contract(markov_mode, bias_dtype, selector):
    from types import SimpleNamespace
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
    from ignition.components.sampling import DeviceRequestState, RUNNING

    batch, width, vocab, block = 2, 3, 257, 4
    state = DeviceRequestState.allocate('cuda:0', vocab_size=vocab, capacity=4)
    state.generation.fill_(7)
    state.status.fill_(RUNNING)
    state.parameters.copy_(torch.tensor([1., 1., 0., 1., 0., 0.], device='cuda'))
    inputs = SimpleNamespace(row_slot_ids=torch.arange(batch, dtype=torch.int32, device='cuda'),
        row_generations=torch.full((batch,), 7, dtype=torch.int64, device='cuda'),
        live_rows=torch.tensor([batch], dtype=torch.int32, device='cuda'))
    operation = PreparedParallelDraftRound.__new__(PreparedParallelDraftRound)
    operation.owner = SimpleNamespace(requests=state, inputs=inputs, logit_offset=1, session=None,
        weights=SimpleNamespace(draft=None),
        collectives=dict(vocabulary_runtime=None, coordinator=None))
    operation.batch, operation.width, operation.name = batch, width, 'bias-preparation'
    operation.proposal_only, operation.generate_proposals = True, True
    operation.vocabulary_parallel = False
    operation.operations, operation.full_proposal, operation.proposal_block = None, None, None
    operation.validator = SimpleNamespace(functional=lambda: None)
    operation.validation = SimpleNamespace(functional=lambda session=None: None)
    operation.context = None
    operation.draft_inputs = torch.zeros((batch, block), dtype=torch.int64, device='cuda')
    operation.draft = SimpleNamespace(logit_shape=(batch * block, vocab), logit_dtype=torch.bfloat16,
        release_outputs=lambda: None)
    if markov_mode is None:
        operation.markov = None
    elif markov_mode == 'logit_dtype':
        operation.markov = SimpleNamespace(logit_dtype=bias_dtype)
    elif markov_mode == 'logits':
        operation.markov = SimpleNamespace(logits=torch.empty((batch, vocab), dtype=bias_dtype, device='cuda'))
    else:
        operation.markov = SimpleNamespace()
    operation.selector = object() if selector else None
    operation.shortlisted_selector = None
    operation.logits = torch.zeros((batch, 1, vocab), device='cuda')
    operation.drafts = torch.zeros((batch, width - 1), dtype=torch.int64, device='cuda')
    operation.seed = torch.zeros(batch, dtype=torch.int64, device='cuda')
    operation.offset, operation.sampled = torch.zeros_like(operation.seed), torch.zeros_like(operation.seed)
    operation.prepare()
    generator = torch.Generator(device='cuda').manual_seed(941)
    draft_logits = torch.randn((batch, block, vocab), dtype=torch.bfloat16, device='cuda', generator=generator)
    bias = (None if bias_dtype is None else
            torch.randn((batch, vocab), dtype=bias_dtype, device='cuda', generator=generator))
    drafts = torch.zeros((batch, width - 1), dtype=torch.int64, device='cuda')
    seed = torch.zeros(batch, dtype=torch.int64, device='cuda')
    offset = torch.zeros_like(seed)
    sampled = torch.zeros_like(seed)
    for index, proposal in enumerate(operation.operations[1]):
        assert proposal.source_logits is None and proposal.source_bias is None
        scratch = {name: torch.empty(shape, dtype=dtype, device='cuda')
                   for name, (shape, dtype) in proposal.layout.items()}
        if selector:
            assert not proposal.has_source_logits
            assert proposal._candidate_kernels is None
            logits = draft_logits[:, index + 1].float()
            if bias is not None:
                logits = logits + bias.float()
            probs = proposal.run(scratch, logits.contiguous().view(batch, 1, vocab),
                candidates=drafts, seed=seed, offset=offset, sampled=sampled)
        else:
            assert proposal.has_source_logits
            assert proposal._candidate_kernels is not None
            score_kernel = proposal._candidate_kernels[0]
            arg_names = score_kernel.kernel.arg_names
            assert score_kernel.options['ADD_BIAS'] is (bias_dtype is not None)
            assert score_kernel.args[arg_names.index('logit_stride')] == block * vocab
            assert score_kernel.args[arg_names.index('bias_stride')] == (
                vocab if bias_dtype is not None else block * vocab
            )
            slot_names = {name for _, name in score_kernel.scratch_slots}
            assert ('source_bias' in slot_names) is (bias_dtype is not None)
            dummy_logits = torch.empty((batch, 1, vocab), dtype=torch.float32, device='cuda')
            probs = proposal.run(scratch, dummy_logits,
                source_logits=draft_logits[:, index + 1], source_bias=bias,
                candidates=drafts, seed=seed, offset=offset, sampled=sampled)
        assert torch.isfinite(probs).all()
        expected_scores = draft_logits[:, index + 1].float() + (0. if bias is None else bias.float())
        values, ids = expected_scores.double().topk(64, dim=-1)
        expected = torch.zeros((batch, vocab), dtype=torch.float64, device='cuda')
        expected.scatter_(1, ids, values.softmax(-1))
        torch.testing.assert_close(probs[:, 0].double(), expected, atol=1e-9, rtol=3e-6)
