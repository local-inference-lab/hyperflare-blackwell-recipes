# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-request SoloSpec chains inside a complete speculative round."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.gdn_recovery import GDNLayerRecords
from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
from hyperflare_recipes.components.speculation import SpeculativeRngState

from .config import PAGE_TOKENS
from .decoder import PreparedDecoder, Scratch
from .solospec_config import ALPHA, DEPTH, RANK, TOP_K


@dataclass(frozen=True)
class LoRAProjection:
    base: object
    a: torch.Tensor
    b: torch.Tensor

    def __call__(self, source):
        output = self.base(source)
        delta = F.linear(F.linear(source.float(), self.a), self.b)
        return torch.add(output, delta, alpha=ALPHA / RANK).to(output.dtype)


@dataclass(frozen=True)
class DraftPass:
    """Only the draft decoder binds factors and private writable state."""

    factors: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    convolution: torch.Tensor

    def projection(self, layer, base):
        return LoRAProjection(base, *self.factors[layer])

    def stage_convolution(self, history, delta):
        # The verification kernel reads the recurrent row through state_indices, but
        # writes convolution through a separate slot. Reuse one slot across layers.
        slots = delta.convolution_slots
        self.convolution[1:2, :, :3].copy_(history[:, :, :3].index_select(0, slots.clamp_min(0)))
        return replace(delta, convolution_slots=torch.where(slots >= 0, 1, -1).to(slots.dtype))

    @staticmethod
    def slots(metadata):
        start = metadata.starts[0]
        return torch.where(metadata.positions >= 0, metadata.positions - start + start % PAGE_TOKENS, -1)

    @staticmethod
    def tail(cache, metadata):
        # The paged reader switches to private pages at floor(committed / page_size).
        # Never dereference an unfunded page on a boundary or an inactive lane.
        start = metadata.starts
        column = (start // PAGE_TOKENS).clamp(0, metadata.page_table.shape[1] - 1)
        page = metadata.page_table.gather(1, column[:, None]).flatten().long()
        prefix = torch.where(metadata.lengths > 0, start % PAGE_TOKENS, 0)
        page = torch.where(prefix > 0, page, 0)
        cache_bytes = cache.view(torch.uint8)
        tail = torch.zeros((2, *cache_bytes.shape[1:]), dtype=torch.uint8, device=cache.device)
        mask = torch.arange(PAGE_TOKENS, device=cache.device) < prefix
        tail[:1].copy_(torch.where(mask[None, :, None, None], cache_bytes.index_select(0, page), 0))
        return tail.view(cache.dtype)


def _rank(tokens, candidates):
    """Rank of each token in the neighboring shortlist, or K if absent."""
    ranks = torch.arange(TOP_K, device=tokens.device)
    return torch.where(tokens[..., None] == candidates[:, None], ranks, TOP_K).amin(-1)


class LiteTree:
    """Score the released predecessor lattice, sampling one chain rather than a branching tree."""

    top_k = TOP_K

    def __init__(self, head, embedding, mask_id):
        self.head = head
        self.embedding = embedding
        self.mask_id = mask_id

    def prepare_shortlists(self, logits, *, features=None):
        logits = logits.clone() if logits.dtype == torch.float32 else logits.float()
        logits[..., self.mask_id] = -torch.inf
        values, ids = logits.topk(TOP_K)
        return values - logits.logsumexp(-1, keepdim=True), ids

    def scores(self, root, hidden, log_p, ids):
        # Position j's parent slots are the preceding top-20 in rank order plus
        # the pending root. At j=0 the sampler always selects the root slot.
        w = self.head
        depth = ids.shape[0]
        slots = TOP_K + 1
        previous = F.pad(ids[:-1], (0, 0, 1, 0), value=-1)
        following = F.pad(ids[1:], (0, 0, 0, 1), value=-1)
        previous_lp = F.pad(log_p[:-1], (0, 0, 1, 0))
        parent_ids = torch.cat((torch.where(previous < 0, root, previous), root.expand(depth, 1)), -1)
        parent_rank = _rank(parent_ids, ids)
        next_bias, prev_bias = w["q.weight"][0].split(slots)
        neighbors = next_bias[_rank(ids, following)] + prev_bias[_rank(ids, previous)]
        other = (-torch.expm1(log_p.logsumexp(-1, keepdim=True).clamp_max(0))).clamp_min(1e-6).log()

        def normalized(x):
            return F.rms_norm(x.float(), (x.shape[-1],), eps=1e-5)

        # Project only the candidates, not a second vocabulary-sized embedding table.
        children = normalized(self.embedding[ids])
        parents = F.layer_norm(F.linear(normalized(self.embedding[parent_ids]), w["Wu.weight"]), (512,))
        hp = F.layer_norm(F.linear(normalized(hidden), w["Wh.weight"]), (512,))
        query = parents * (w["g"][:depth] + F.linear(hp, w["M.weight"]))[:, None]
        query = query + (w["gh"][:depth] * hp)[:, None]
        bilinear = torch.bmm(query, F.linear(children, w["Wv.weight"]).transpose(1, 2)) * (512 ** -0.5)

        # The first MLP takes row features, a depth indicator, parent slot,
        # parent log probability, parent rank in this row and hidden features.
        row, position, slot, parent_lp, rank, h = w["mlp.0.weight"].split((41, DEPTH, slots, 1, slots, 32), 1)
        context = F.linear(torch.cat((log_p, previous_lp, other), 1), row, w["mlp.0.bias"])
        context = context + position.T[:depth] + F.linear(F.linear(hp, w["Wm.weight"]), h)
        pre = context[:, None] + slot.T + F.pad(previous_lp, (0, 1))[..., None] * parent_lp.T + rank.T[parent_rank]
        output = F.linear(F.silu(pre), w["mlp.2.weight"], w["mlp.2.bias"])
        temperature = (w["log_a"][:depth, None] + output[..., -1]).exp()
        scores = temperature[..., None] * log_p[:, None] + output[..., :TOP_K] + w["T"][:depth]
        scores = scores + (neighbors + F.linear(children, w["w.weight"]).squeeze(-1))[:, None]
        scores = scores + w["eq"][:depth, None, None] * (parent_ids[..., None] == ids[:, None]) + bilinear
        outside = other + w["bn"][:depth, None] + output[..., TOP_K]
        return torch.cat((scores, outside[..., None]), -1).log_softmax(-1)[..., :TOP_K]

    def score_shortlist(self, predecessor, position, selector_features, unary, ids):
        scores = selector_features[:, position]
        if position == 0:
            return scores[:, TOP_K].contiguous()
        slot = _rank(predecessor[:, None], ids[:, position - 1])
        return scores.gather(1, slot[..., None].expand(-1, 1, TOP_K)).squeeze(1)


class PreparedSoloSpecDraft:
    shortlist_output = True
    logit_pre_sliced = True
    selector_pre_sliced = True

    def __init__(self, decoder, selector):
        self.decoder = decoder
        self.selector = selector

    def release_outputs(self):
        self.decoder.release_outputs()

    def __call__(self, metadata):
        hidden, logits, _, _ = self.decoder(metadata)
        # Unlike a causal LM head, the masked slot predicts its own token.
        lp, ids = self.selector.prepare_shortlists(logits[1:])
        scores = self.selector.scores(metadata.token_ids[:1], hidden[1:], lp, ids)
        return (lp[None], ids[None]), scores[None]


class SoloSpecPreparation:
    """Bind two decoder views of one frozen target to the stock learned-chain round."""

    page_tokens = PAGE_TOKENS
    logit_offset = 1
    tables = None
    markov_runtime = None
    block_proposal_broadcast = True

    def __init__(self, weights, pool, requests, inputs, scratch, *, completion, frame, sequence,
                 session, workspace, verification_width):
        if requests.capacity != 1 or not 2 <= verification_width <= 16:
            raise ValueError("SoloSpec requires one request and a verification width in [2,16]")
        self.weights = replace(weights, draft=None)
        self.pool, self.requests, self.inputs = pool, requests, inputs
        self.scratch = scratch
        self.block_size = verification_width
        self.session, self.workspace = session, workspace
        self.collectives = dict(runtime=None, vocabulary_runtime=None, coordinator=None)
        self.completion, self.frame, self.sequence = completion, frame, sequence
        device = pool.backing.device
        # The masked pass needs a token and a logit row at every position, even for packed targets.
        if min(scratch.activations.shape[0], scratch.logits.shape[0]) < verification_width:
            self.draft_scratch = Scratch.allocate(verification_width, verification_width, weights.config, device)
        else:
            self.draft_scratch = scratch
        self.rng = SpeculativeRngState.allocate(device, capacity=1)
        self.generation = torch.zeros_like(requests.generation)
        self.offset = torch.zeros_like(requests.generation)
        self.records = GDNLayerRecords.allocate(
            (i for i, kind in enumerate(weights.config.layers) if kind == "linear_attention"),
            1, device, key_heads=weights.config.gdn_key_heads, value_heads=weights.config.gdn_value_heads,
            width=verification_width)
        self.convolution = torch.zeros(
            (2, weights.config.gdn_conv_dim, verification_width + 2), dtype=torch.bfloat16, device=device)
        self.draft_pass = DraftPass(weights.draft.factors, self.convolution)
        self.selector = LiteTree(weights.draft.head, weights.tree.embed_tokens.weight, weights.config.draft.noise_token)
        self.forwards = SimpleNamespace(decoder=self.target, draft=self.proposer, context=None, markov=None)

    def target(self, weights, tables, scratch, metadata, pool, *, runtime, **kwargs):
        return PreparedDecoder(weights, scratch, metadata, pool, records=self.records, **kwargs)

    def proposer(self, weights, scratch, metadata, pool, *, runtime, **kwargs):
        decoder = PreparedDecoder(weights, scratch, metadata, pool, mode="verify", records=self.records,
                                  draft=self.draft_pass, **kwargs)
        return PreparedSoloSpecDraft(decoder, self.selector)

    def round(self, batch, width, name, *, target_token_capacity):
        operation = PreparedParallelDraftRound(self, batch, width, name, target_token_capacity=target_token_capacity)
        operation.prepare()
        return operation

    def release_examples(self):
        self.scratch = self.draft_scratch = self.records = None
