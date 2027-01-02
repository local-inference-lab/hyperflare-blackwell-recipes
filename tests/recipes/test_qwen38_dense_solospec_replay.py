# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU numerical replay of a masked Qwen block and a fixed causal verification chain."""

from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule

from ignition.components.completion import CompletionOutputs
from ignition.components.sampling import DeviceRequestState, RequestAdmission
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata
from hyperflare_recipes.components.recurrent import DeltaMetadata
from hyperflare_recipes.components.speculation import PreparedSpeculativeStateCommit, SpeculativeAcceptance
from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig, PAGE_TOKENS
from hyperflare_recipes.recipes.qwen38_dense.decoder import PreparedDecoder, Scratch
from hyperflare_recipes.recipes.qwen38_dense.pool import ContinuationPool
from hyperflare_recipes.recipes.qwen38_dense.solospec import (
    DraftPass, LiteTree, PreparedSoloSpecDraft, SoloSpecPreparation,
)
from hyperflare_recipes.recipes.qwen38_dense.solospec_config import SoloSpecConfig
from hyperflare_recipes.recipes.qwen38_dense.solospec_weights import HEAD_SHAPES, SoloSpecWeights
from hyperflare_recipes.recipes.qwen38_dense.weights import ModelWeights


WIDTH, HIDDEN, VOCAB = 4, 4, 32
MASK = VOCAB - 1


@dataclass(frozen=True)
class Projection:
    weight: torch.Tensor

    def __call__(self, x):
        # Keep the reduction order identical across fresh prefill and short verify blocks.
        return torch.stack([self.weight.mv(row) for row in x])


def _preparation(decode_tokens):
    """Bind the masked-block owner to decode storage sized for ``decode_tokens`` tokens and rows."""
    rng = torch.Generator().manual_seed(138)

    def matrix(*shape):
        return torch.randn(shape, generator=rng) * 0.25

    text = dict(layer_types=("linear_attention", "full_attention"), num_key_value_heads=1, num_attention_heads=1,
                linear_num_key_heads=1, linear_num_value_heads=1,
                head_dim=HIDDEN, hidden_size=HIDDEN, vocab_size=VOCAB)
    config = ModelConfig(text, {}, draft=SoloSpecConfig({}, noise_token=MASK))
    tree = torch.nn.Module()
    tree.embed_tokens = torch.nn.Embedding.from_pretrained(matrix(VOCAB, HIDDEN))
    tree.register_buffer("conv", matrix(3 * HIDDEN, 4))
    projections = {key: Projection(matrix(HIDDEN, HIDDEN)) for key in ("out_proj", "o_proj")}
    projections["qkv"] = Projection(matrix(3 * HIDDEN, HIDDEN))
    factors = tuple((matrix(2, HIDDEN), matrix(HIDDEN, 2)) for _ in range(2))
    head = {name: torch.zeros((*shape[:-1], HIDDEN) if shape[-1] == 5120 else shape)
            for name, shape in HEAD_SHAPES.items()}
    head["T"][0, -1, 2] = 4
    head["T"][1, 2, 3] = 5
    weights = ModelWeights(config, tree, projections, Projection(matrix(VOCAB, HIDDEN)), 0,
                           draft=SoloSpecWeights(factors, head))
    return SoloSpecPreparation(weights, ContinuationPool.for_model(config, 3, 2, "cpu", mtp=True, verification_width=WIDTH),
                               DeviceRequestState.allocate("cpu", vocab_size=VOCAB, capacity=1),
                               BatchInputs.allocate(WIDTH, 2, "cpu", capacity=1),
                               Scratch.allocate(decode_tokens, decode_tokens, config, "cpu"),
                               completion=CompletionOutputs.allocate((2, 1, 16 + WIDTH), device="cpu"),
                               frame=torch.zeros(1, dtype=torch.int32), sequence=torch.ones(1, dtype=torch.int64),
                               session=None, workspace=None, verification_width=WIDTH)


@pytest.fixture(scope="module")
def owner():
    return _preparation(WIDTH)


def test_draft_scratch_holds_a_verification_block_wider_than_decode_storage():
    # A one-request round prepares the masked draft over block_size tokens and sampled rows
    # even when the decode graph catalog needs fewer tokens than the verification width.
    owner = _preparation(decode_tokens=1)
    assert owner.scratch.activations.shape[0] == owner.scratch.logits.shape[0] == 1
    block = owner.draft_scratch.rows(owner.block_size, owner.block_size)
    assert block.activations.shape[0] == WIDTH
    assert block.hidden.shape[0] == block.logits.shape[0] == WIDTH


def test_shortlist_mask_does_not_mutate_fp32_logits():
    logits = torch.randn(2, 3, VOCAB)
    before = logits.clone()
    _, ids = LiteTree({}, torch.empty(0), MASK).prepare_shortlists(logits)
    assert torch.equal(logits, before)
    assert not (ids == MASK).any()


def test_masked_draft_commit_requires_causal_verification_state():
    decoder = PreparedDecoder.__new__(PreparedDecoder)
    decoder.replay = None
    with pytest.raises(RuntimeError, match="causal verification"):
        decoder.commit(torch.zeros(1, dtype=torch.int32), records=(), metadata=object())


def test_frozen_target_and_draft_only_output_deltas(owner):
    target = owner.weights
    assert target.draft is None
    assert owner.selector.embedding is target.tree.embed_tokens.weight
    assert not owner.selector.embedding.requires_grad
    x = torch.arange(12, dtype=torch.float32).reshape(3, HIDDEN)
    for i, name in enumerate(("out_proj", "o_proj")):
        base = target.projections[name]
        before = base(x)
        draft = owner.draft_pass.projection(i, base)
        assert draft.base.weight.data_ptr() == base.weight.data_ptr()
        assert not base.weight.requires_grad
        delta = (x @ draft.a.T) @ draft.b.T
        torch.testing.assert_close(draft(x), before + 2 * delta)
        assert not torch.equal(draft(x), before)
        torch.testing.assert_close(base(x), before, atol=0, rtol=0)


def _metadata(start, ids, *, live=True):
    return Metadata.pack(torch.tensor([start]), torch.tensor([len(ids) if live else 0]), torch.tensor([2]),
                         torch.tensor([[1, -1]], dtype=torch.int32), torch.tensor([ids]), torch.tensor([int(live)]),
                         token_capacity=len(ids), sample_count=len(ids))


@pytest.mark.parametrize("start,live", [(0, True), (125, True), (127, True), (128, True), (127, False)])
def test_draft_never_needs_a_writable_target_page(start, live):
    cache = torch.arange(2 * PAGE_TOKENS, dtype=torch.uint8).view(2, PAGE_TOKENS, 1, 1)
    before = cache.clone()
    metadata = _metadata(start, [3, MASK, MASK, MASK], live=live)
    tail = DraftPass.tail(cache.view(torch.float8_e4m3fn), metadata).view(torch.uint8).flatten()
    slots = DraftPass.slots(metadata)
    count = start % PAGE_TOKENS if live else 0
    assert torch.equal(tail[:count], cache[1, :count].flatten())
    assert not tail[count:].any()
    if live:
        assert slots.tolist() == list(range(count, count + WIDTH))
        tail[slots] = 19
    else:
        assert slots.tolist() == [-1] * WIDTH
    assert torch.equal(cache, before)


@dataclass(frozen=True)
class Prefix:
    kv: torch.Tensor
    recurrent: torch.Tensor
    convolution: torch.Tensor


@dataclass(frozen=True)
class Verification:
    logits: torch.Tensor
    kv: torch.Tensor
    corrections: tuple
    history: torch.Tensor

    def commit(self, prefix, count):
        state = prefix.recurrent
        for decay, key, delta in self.corrections[:count]:
            state = state * decay + key[:, None] * delta[None, :]
        # The four-tap speculative convolution has already shifted by one root.
        staged = self.history[:, 1:]
        return Prefix(torch.cat((prefix.kv, self.kv[:count])), state, staged[:, count - 1:count + 2])


def _project(weights, ids, history):
    x = weights.tree.embed_tokens(torch.tensor(ids))
    history = torch.cat((history, weights.projections["qkv"](x).T), 1)
    mixed = torch.stack([(window * weights.tree.conv).sum(1) for window in history.unfold(1, 4, 1).unbind(1)])
    q, k, v = torch.stack([F.silu(row) for row in mixed]).chunk(3, -1)
    return x, history, F.normalize(q), F.normalize(k), v, -F.softplus(x[:, 0]), x[:, 1].sigmoid()


def _attend(weights, hidden, prefix, *, draft=None):
    query = hidden + (draft.projection(0, weights.projections["out_proj"]) if draft else
                      weights.projections["out_proj"])(hidden)
    kv = torch.stack((query, query.tanh()), 1)
    keys, values = torch.cat((prefix, kv)).unbind(1)
    rows = []
    for index, row in enumerate(query):
        end = len(keys) if draft else len(prefix) + index + 1
        scores = (keys[:end] * row).sum(1) * (HIDDEN ** -0.5)
        rows.append((scores.softmax(0)[:, None] * values[:end]).sum(0))
    output = weights.projections["o_proj"]
    if draft:
        output = draft.projection(1, output)
    hidden = query + output(torch.stack(rows))
    return hidden, weights.head(hidden), kv


def _prefill(weights, ids):
    """Independent Transformers recurrent scan over the entire committed prefix."""
    x, history, q, k, v, g, beta = _project(weights, ids, torch.zeros(3 * HIDDEN, 3))
    result, state = torch_recurrent_gated_delta_rule(
        q[None, :, None], k[None, :, None], v[None, :, None], g[None, :, None], beta[None, :, None],
        output_final_state=True)
    _, logits, kv = _attend(weights, x + result[0, :, 0], torch.empty(0, 2, HIDDEN))
    return Prefix(kv, state[0, 0], history[:, -3:]), logits[-1]


def _scan(weights, ids, prefix, *, draft=None):
    conv = prefix.convolution
    if draft:
        channels = conv.shape[0]
        history = torch.zeros(3, draft.convolution.shape[1], 3)
        history[2, :channels].copy_(conv)
        metadata = DeltaMetadata.allocate(1, "cpu", verification_columns=len(ids))
        metadata.convolution_slots.fill_(2)
        private = draft.stage_convolution(history, metadata)
        slot = private.convolution_slots.item()
        conv = draft.convolution[slot, :channels, :3].float()
    x, history, q, k, v, g, beta = _project(weights, ids, conv)
    if draft:
        draft.convolution[slot, :channels].copy_(history[:, 1:])
    state, records, rows = prefix.recurrent, [], []
    for query, key, value, log_decay, gate in zip(q, k, v, g, beta, strict=True):
        decay = log_decay.exp()
        state = state * decay
        delta = (value - (state * key[:, None]).sum(0)) * gate
        state = state + key[:, None] * delta[None, :]
        records.append((decay, key, delta))
        rows.append((state * (query[:, None] / HIDDEN ** 0.5)).sum(0))
    hidden, logits, kv = _attend(weights, x + torch.stack(rows), prefix.kv, draft=draft)
    return hidden, Verification(logits, kv, tuple(records), history)


def _draft(owner, prefix, pending):
    def masked_decoder(metadata):
        hidden, run = _scan(owner.weights, metadata.token_ids.tolist(), prefix, draft=owner.draft_pass)
        return hidden, run.logits, None, run.corrections

    metadata = _metadata(len(prefix.kv), [pending, MASK, MASK, MASK])
    (log_p, ids), scores = PreparedSoloSpecDraft(masked_decoder, owner.selector)(metadata)
    assert not (ids == MASK).any()
    chosen = []
    for position in range(WIDTH - 1):
        predecessor = torch.tensor([chosen[-1] if chosen else pending])
        row = owner.selector.score_shortlist(predecessor, position, scores, log_p, ids)
        chosen.append(ids[0, position, row.argmax()].item())
    assert chosen[:2] == [ids[0, 0, 2].item(), ids[0, 1, 3].item()]
    return chosen


def test_bidirectional_mask_and_predecessor_scores(owner):
    prefix, _ = _prefill(owner.weights, [4, 6, 8])
    left, right = [1, 2, 3, 4], [1, 2, 3, 7]
    for draft in (None, owner.draft_pass):
        a = _scan(owner.weights, left, prefix, draft=draft)[1]
        b = _scan(owner.weights, right, prefix, draft=draft)[1]
        assert torch.equal(a.logits[0], b.logits[0]) == (draft is None)
    first = _draft(owner, prefix, 1)
    owner.convolution.fill_(float("nan"))
    assert _draft(owner, prefix, 1) == first


def _commit(prompt, inputs, predictions, budget, eos):
    accepted = 0
    for proposed, prediction in zip(inputs[1:], predictions[:-1], strict=True):
        if proposed != prediction:
            break
        accepted += 1
    acceptance = SpeculativeAcceptance.allocate(1, len(inputs), "cpu")
    acceptance.token_ids.fill_(-1)
    acceptance.token_ids[0, :accepted + 1] = torch.tensor(predictions[:accepted + 1])
    acceptance.proposed_count.fill_(accepted + 1)
    acceptance.accepted_drafts.fill_(accepted)
    acceptance.offered_drafts.fill_(len(inputs) - 1)
    acceptance.valid.fill_(True)
    acceptance.rng_increment.zero_()
    requests = DeviceRequestState.allocate("cpu", capacity=1, vocab_size=VOCAB)
    requests.admit(0, RequestAdmission(1, 7, max_new_tokens=1 + budget, eos_token_ids=eos),
                   prompt, consumed_tokens=len(prompt))
    requests.pending_token[0] = inputs[0]
    requests.generated_tokens[0] = 1
    requests.histogram[0, inputs[0]] += 1
    commit = PreparedSpeculativeStateCommit(
        requests, acceptance, torch.tensor([inputs]), torch.tensor([0], dtype=torch.int32),
        torch.tensor([1]), torch.tensor([1], dtype=torch.int32), None, None, None, draft_context_lag=0)
    return requests, commit()


@pytest.mark.parametrize("accepted,budget,stop", [(0, 4, False), (1, 4, False), (2, 4, False),
                                                   (3, 4, False), (3, 2, False), (3, 4, True)])
def test_fixed_proposal_commits_only_the_causal_prefix(owner, accepted, budget, stop):
    prompt = [2, 7, 9, 11, 5]
    prefix, logits = _prefill(owner.weights, prompt)
    pending = logits.argmax().item()
    before = tuple(t.clone() for t in (prefix.recurrent, prefix.convolution, prefix.kv))
    proposal = _draft(owner, prefix, pending)
    assert all(torch.equal(x, y) for x, y in zip(before, (prefix.recurrent, prefix.convolution, prefix.kv), strict=True))

    # Force a particular rejection depth, leaving the rest of the masked draft intact.
    ar = []
    for _ in range(WIDTH):
        _, logits = _prefill(owner.weights, [*prompt, pending, *ar])
        ar.append(logits.argmax().item())
    proposal[:accepted] = ar[:accepted]
    if accepted < len(proposal):
        proposal[accepted] = (ar[accepted] + 1) % VOCAB
    inputs = [pending, *proposal]
    _, verify = _scan(owner.weights, inputs, prefix)
    eos = (ar[1],) if stop else ()
    requests, result = _commit(prompt, inputs, verify.logits.argmax(-1).tolist(), budget, eos)
    count = min(accepted + 1, budget, ar.index(eos[0]) + 1 if stop else WIDTH)
    assert result.emitted_count.item() == count
    assert result.accepted_drafts.item() == min(count, accepted)
    assert result.commit_column.item() == count - 1
    assert result.emitted_ids[0].tolist() == ar[:count] + [-1] * (WIDTH - count)
    assert result.committed_input_ids[0].tolist() == inputs[:count] + [-1] * (WIDTH - count)
    assert requests.pending_token.item() == ar[count - 1]
    assert requests.consumed_tokens.item() == len(prompt) + count
    assert requests.generated_tokens.item() == 1 + count
    assert torch.equal(requests.histogram[0], torch.bincount(torch.tensor([*prompt, pending, *ar[:count]]), minlength=VOCAB))

    committed = verify.commit(prefix, count)
    consumed = [*prompt, *inputs[:count]]
    fresh, expected = _prefill(owner.weights, consumed)
    for got, want in ((verify.logits[count - 1], expected), (committed.recurrent, fresh.recurrent),
                      (committed.convolution, fresh.convolution), (committed.kv, fresh.kv)):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    # The correction or bonus is pending. Consume it exactly once at width one.
    _, following = _scan(owner.weights, [requests.pending_token.item()], committed)
    _, expected = _prefill(owner.weights, [*consumed, ar[count - 1]])
    torch.testing.assert_close(following.logits[0], expected, rtol=0, atol=0)
