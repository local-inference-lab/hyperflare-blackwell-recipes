# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Three causal MTP predictors with accepted-prefix feedback and private proposal KV."""

from dataclasses import dataclass, replace

import torch

from hyperflare_recipes.components.collectives import PreparedAllReduceRMSNorm
from hyperflare_recipes.components.embedding import PreparedShardedEmbedding
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.rms_norm import PreparedPairedRMSNorm, PreparedRMSNorm
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.components.state import gather_rows, save_hidden

from .attention import PreparedAttention
from .decoder import PreparedDecoderLayer, PreparedFeedForward, Scratch


@dataclass(frozen=True)
class ProposalState:
    pending_count: torch.Tensor
    pending_hidden: torch.Tensor
    saved: tuple[torch.Tensor, ...]
    ids: torch.Tensor
    embedded: torch.Tensor
    output: torch.Tensor | None = None


class PreparedPredictor:
    def __init__(self, index, weights, scratch, metadata, pool, output, *, mode, runtime, embedding_runtime,
                 vocabulary_runtime, coordinator, session, workspace, name, logits=None, vision=None,
                 embedded=None, cache_only=False):
        self.vision = vision
        self.has_external_embedding = embedded is not None
        self.cache_only = bool(cache_only)
        w, c = weights.draft[index], weights.config
        self.embedding = (
            None if self.has_external_embedding else PreparedShardedEmbedding(
                weights.embedding, metadata.token_ids, scratch.local_embedding, scratch.embedding,
                runtime=embedding_runtime, coordinator=coordinator, session=session, name=name + ".embedding",
            ).functional(session=session, dynamic_inputs=True)
        )
        joined = torch.zeros((output.shape[0], 2 * c.hidden), dtype=torch.bfloat16, device=output.device)
        self.join = PreparedPairedRMSNorm(
            output, output, (w["enorm"], w["hnorm"]), joined, eps=c.text["rms_norm_eps"],
            session=session, name=name + ".norm_concat", zero_centered=True,
        ).functional()
        self.project = UnquantizedProjection(
            joined, w["projection"], scratch.embedding, session=session, name=name + ".eh"
        ).functional(session=session)
        layer = c.layers + index
        common = {"runtime": runtime, "coordinator": coordinator, "session": session, "workspace": workspace}
        fused = PreparedAllReduceRMSNorm.fits(runtime, scratch.partial)
        attention = PreparedAttention(
            layer, w["layer"], c, weights.shard, scratch.normalized, scratch.attention, metadata, pool,
            mode=mode, name=name + ".attention", first_position=index + 1,
            reduce_output=not fused, **common,
        )
        # FP8 activation rounding compounds through the predictor feedback chain.
        mlp = PreparedFeedForward(
            layer, w["layer"], c, scratch, name=name + ".mlp", overlap=False,
            activation_mode="a16", num_valid_tokens=metadata.live_counts[:1], **common,
        )
        self.layer = PreparedDecoderLayer(
            w["layer"], attention, mlp, scratch, c.text["rms_norm_eps"],
            session=session, name=name + ".layer", runtime=runtime, coordinator=coordinator,
        )
        self.head = self.norm = None
        if logits is not None:
            sampled = torch.zeros((logits.shape[0], c.hidden), dtype=output.dtype, device=output.device)
            normalized = torch.zeros_like(sampled)
            self.norm = PreparedRMSNorm(
                sampled, w["norm"], normalized, eps=c.text["rms_norm_eps"],
                session=session, name=name + ".norm", zero_centered=True,
            ).functional()
            local_logits = torch.zeros((logits.shape[0], w["head"].shape[0]), dtype=logits.dtype, device=output.device)
            self.head = PreparedVocabularyProjection(
                normalized, w["head"], local_logits, logits, runtime=vocabulary_runtime,
                coordinator=coordinator, session=session, name=name + ".head",
            ).functional(session=session)

    def __call__(self, previous, metadata, *, embedded=None):
        if not self.has_external_embedding:
            local = self.embedding.lookup(metadata.token_ids)
            if self.vision is not None:
                self.vision.inject(metadata, local)
            embedded = self.embedding.gather(local)
        elif embedded is None:
            raise ValueError("predictor prepared with external embeddings requires embedded tokens")
        joined = self.join(embedded, previous)
        residual = self.project(joined).float()
        if self.cache_only:
            self.layer.attention(self.layer.input_norm(residual), metadata, cache_only=True)
            return None, None, None
        update, record = self.layer(residual, metadata)
        residual.add_(update.float())
        output = torch.where((metadata.positions >= 0)[:, None], residual.bfloat16(), 0)
        logits = self.head(self.norm(output[metadata.sample_indices])) if self.head is not None else None
        return output, logits, record


class PreparedFeedback:
    """Teacher-force all predictors using each preceding level's shifted hidden states."""

    def __init__(self, weights, auxiliary, metadata, pool, *, scratch, runtime, embedding_runtime,
                 vocabulary_runtime, coordinator, session, name, workspace, vision=None):
        self.pool = pool
        self.tokens = int(auxiliary.shape[0])
        self.batch = int(metadata.starts.numel())
        self.hidden = weights.config.hidden
        self.flush = PreparedProposals(
            weights, pool, scratch, self.batch, 0, runtime=runtime, embedding_runtime=embedding_runtime,
            vocabulary_runtime=vocabulary_runtime, coordinator=coordinator, session=session,
            workspace=workspace, name=name + ".pending",
        )
        m = Metadata.allocate(
            self.tokens, self.batch, metadata.page_table.shape[1], auxiliary.device, samples=self.tokens
        )
        output = torch.zeros(auxiliary.shape, dtype=torch.bfloat16, device=auxiliary.device)
        self.histories = (
            pool.reserved_region("draft.target_hidden"),
            *(pool.reserved_region(f"draft{i}.hidden") for i in range(len(weights.draft) - 1)),
        )
        mode = "prefill" if self.batch == 1 and self.tokens > 1 else "decode"
        self.predictors = tuple(
            PreparedPredictor(
                i, weights, scratch, m, pool, output, mode=mode, runtime=runtime,
                embedding_runtime=embedding_runtime, vocabulary_runtime=vocabulary_runtime,
                coordinator=coordinator, session=session, workspace=workspace, name=f"{name}.{i}",
                vision=vision, cache_only=i == len(weights.draft) - 1,
            )
            for i in range(len(weights.draft))
        )
        self.flush.release_outputs()

    def functional(self):
        self.flush.release_outputs()
        return self

    def __call__(self, auxiliary, counts, metadata):
        device = auxiliary.device
        active = counts > 0
        flush_states = torch.where(active, metadata.state_rows, 0)
        flush_state = self.flush.begin(flush_states)
        self.flush.finish(flush_state, metadata.starts, flush_states, active)
        indices = torch.arange(self.tokens, device=device)
        offset = indices - metadata.query_start_loc[metadata.requests]
        token_active = (metadata.positions >= 0) & (offset < counts[metadata.requests])
        last = (metadata.query_start_loc[:-1] + counts - 1).clamp(0, self.tokens - 1).long()
        saved = []
        for history in self.histories:
            row = torch.empty((self.batch, self.hidden), dtype=torch.bfloat16, device=device)
            gather_rows(history, metadata.state_rows, row)
            saved.append(row)
        lengths = counts.to(metadata.lengths.dtype)
        previous = auxiliary
        for index, predictor in enumerate(self.predictors):
            step_metadata = replace(
                metadata,
                lengths=lengths,
                positions=torch.where(token_active & (metadata.positions >= index + 1), metadata.positions, -1),
            )
            shifted = torch.where(
                (offset == 0)[:, None],
                saved[index][metadata.requests],
                previous[(indices - 1).clamp_min(0)],
            )
            previous, _, _ = predictor(shifted, step_metadata)
            valid = active & (metadata.starts + counts > index + 1)
            if index + 1 < len(self.histories):
                save_hidden(previous[last], self.histories[index + 1], metadata.state_rows, valid)
        save_hidden(auxiliary[last], self.histories[0], metadata.state_rows, active)


class PreparedProposals:
    """Combine accepted teacher forcing and proposals in one packed pass per predictor.

    Continuations retain the accepted target rows not yet consumed by the draft.
    Each pass commits only those rows; candidate KV remains private until target
    verification supplies the accepted target states for the following round.
    """

    def __init__(self, weights, pool, scratch, batch, depth, *, runtime, embedding_runtime,
                 vocabulary_runtime, coordinator, session, workspace, name):
        self.batch, self.depth, self.pool = batch, depth, pool
        c, device = weights.config, pool.backing.device
        self.hidden = c.hidden
        self.pending_width = len(weights.draft) + 1
        self.pitch = self.pending_width + depth
        self.logit_shape = (batch, c.vocabulary)
        self.logit_dtype = torch.bfloat16
        tokens = batch * self.pitch
        if scratch.embedding.shape[0] < tokens:
            scratch = Scratch.allocate(c, weights.shard, tokens, tokens, 0, device)
        else:
            scratch = scratch.rows(tokens, tokens)
        self.embedding = None
        if depth > 0:
            last_tokens = torch.zeros((batch,), dtype=torch.int64, device=device)
            local_embedding = torch.zeros((batch, c.hidden // weights.shard.world_size), dtype=torch.bfloat16, device=device)
            last_embedding = torch.zeros((batch, c.hidden), dtype=torch.bfloat16, device=device)
            self.embedding = PreparedShardedEmbedding(
                weights.embedding, last_tokens, local_embedding, last_embedding,
                runtime=embedding_runtime, coordinator=coordinator, session=session, name=name + ".embedding",
            ).functional(session=session, dynamic_inputs=True)
        self.histories = (
            pool.reserved_region("draft.target_hidden"),
            *(pool.reserved_region(f"draft{i}.hidden") for i in range(len(weights.draft) - 1)),
        )
        output = torch.zeros((tokens, c.hidden), dtype=torch.bfloat16, device=device)
        embedded = torch.zeros((tokens, c.hidden), dtype=torch.bfloat16, device=device)
        logits = torch.zeros(self.logit_shape, dtype=self.logit_dtype, device=device)
        m = Metadata.allocate(tokens, batch, 1, device, samples=batch)
        self.predictors = tuple(
            PreparedPredictor(
                i, weights, scratch, m, pool, output, mode="verify", runtime=runtime,
                embedding_runtime=embedding_runtime, vocabulary_runtime=vocabulary_runtime,
                coordinator=coordinator, session=session, workspace=workspace, name=f"{name}.{i}",
                logits=logits if i < depth else None, embedded=embedded,
                cache_only=i == len(weights.draft) - 1 and i >= depth,
            )
            for i in range(len(weights.draft))
        )

    def release_outputs(self):
        return None

    def begin(self, states):
        device = states.device
        pending_count = torch.empty((self.batch, 1), dtype=torch.int32, device=device)
        pending_tokens = torch.empty((self.batch, self.pending_width), dtype=torch.int64, device=device)
        pending_hidden = torch.empty((self.batch, self.pending_width, self.hidden), dtype=torch.bfloat16, device=device)
        pending_embedding = torch.empty((self.batch, self.pending_width, self.hidden), dtype=torch.bfloat16, device=device)
        for destination, name in ((pending_count, "count"), (pending_tokens, "tokens"),
                                  (pending_hidden, "hidden"), (pending_embedding, "embedding")):
            gather_rows(self.pool.reserved_region("draft.pending_" + name), states, destination)
        saved = []
        for history in self.histories:
            row = torch.empty((self.batch, self.hidden), dtype=torch.bfloat16, device=device)
            gather_rows(history, states, row)
            saved.append(row)
        ids = torch.zeros((self.batch, self.pitch), dtype=torch.int64, device=device)
        ids[:, :self.pending_width].copy_(pending_tokens)
        embedded = torch.zeros((self.batch, self.pitch, self.hidden), dtype=torch.bfloat16, device=device)
        embedded[:, :self.pending_width].copy_(pending_embedding)
        return ProposalState(pending_count, pending_hidden, tuple(saved), ids, embedded)

    def _pass(self, state, index, before, states, active, proposing):
        predictor = self.predictors[index]
        device = before.device
        rows = torch.arange(self.batch, device=device)
        columns = torch.arange(self.pitch, device=device)
        count = torch.where(active, state.pending_count[:, 0], 0)
        starts = before - count
        lengths = count + torch.where(proposing, index + 1, 0)
        positions = starts[:, None] + columns
        valid = (columns[None] < lengths[:, None]) & (positions >= index + 1)
        request_ids = rows[:, None].expand(-1, self.pitch).reshape(-1).contiguous()
        pages = torch.full((self.batch, 1), -1, dtype=torch.int32, device=device)
        m = Metadata(
            state.ids.reshape(-1).to(torch.int64),
            (rows * self.pitch + (count + index).clamp_max(self.pitch - 1)).to(torch.int64),
            torch.arange(self.batch + 1, dtype=torch.int32, device=device) * self.pitch,
            torch.where(active, states, 0).to(torch.int64),
            starts.to(torch.int64),
            lengths.to(torch.int32),
            request_ids,
            torch.where(valid, positions, -1).reshape(-1).to(torch.int64),
            pages,
            pages.expand(self.batch * self.pitch, -1) if self.batch == 1 else pages[request_ids],
            torch.zeros(2, dtype=torch.int32, device=device),
            self.pitch,
        )
        preceding = state.pending_hidden if index == 0 else state.output.view(self.batch, self.pitch, -1)
        previous = torch.zeros((self.batch, self.pitch, self.hidden), dtype=torch.bfloat16, device=device)
        previous[:, 0].copy_(state.saved[index])
        if index == 0:
            previous[:, 1:self.pending_width + 1].copy_(preceding[:, :self.pitch - 1])
        else:
            previous[:, 1:].copy_(preceding[:, :-1])
        output, logits, record = predictor(previous.flatten(0, 1), m, embedded=state.embedded.flatten(0, 1))
        if not predictor.cache_only:
            predictor.layer.attention.commit(count, record, m)
        if index + 1 < len(self.histories):
            last = output.view(self.batch, self.pitch, -1)[rows, (count - 1).clamp_min(0).long()]
            save_hidden(last, self.histories[index + 1], states, (count > 0) & (before > index + 1))
        if index == len(self.predictors) - 1:
            target = state.pending_hidden[rows, (count - 1).clamp_min(0).long()]
            save_hidden(target, self.histories[0], states, count > 0)
            save_hidden(torch.zeros_like(state.pending_count), self.pool.reserved_region("draft.pending_count"), states, active)
        return logits, replace(state, output=output)

    def step(self, state, index, tokens, before, states, active, proposing=None):
        proposing = active if proposing is None else proposing
        device = before.device
        rows = torch.arange(self.batch, device=device)
        column = (state.pending_count[:, 0] + index).long()
        last_tokens = torch.where(proposing, tokens, 0)
        embedded_tokens = self.embedding(last_tokens)
        state.ids[rows, column] = last_tokens
        state.embedded[rows, column] = embedded_tokens
        return self._pass(state, index, before, states, active, proposing)

    def finish(self, state, before, states, active):
        inactive = torch.zeros_like(active)
        for index in range(self.depth, len(self.predictors)):
            _, state = self._pass(state, index, before, states, active, inactive)
        return state


class PreparedAcceptedContext:
    """Save accepted target rows for the next packed predictor passes."""

    def __init__(self, weights, metadata, pool):
        self.metadata, self.pool = metadata, pool
        self.width = len(weights.draft) + 1

    def functional(self):
        self.metadata = None
        return self

    def __call__(self, auxiliary, counts, metadata=None):
        hidden, embedded = auxiliary
        m = self.metadata if metadata is None else metadata
        columns = torch.arange(self.width, device=hidden.device)
        indices = (m.query_start_loc[:-1, None] + columns).clamp_max(hidden.shape[0] - 1).long()
        valid = columns[None] < counts[:, None]
        for name, source in (("tokens", m.token_ids), ("hidden", hidden), ("embedding", embedded)):
            values = source[indices]
            values = torch.where(valid if name == "tokens" else valid[..., None], values, 0).flatten(1)
            destination = self.pool.reserved_region("draft.pending_" + name)
            save_hidden(values, destination.view(destination.shape[0], -1), m.state_rows, counts > 0)
        save_hidden(counts[:, None], self.pool.reserved_region("draft.pending_count"), m.state_rows, counts > 0)
