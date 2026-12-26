# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inkling2 noncausal DSpark blocks and accepted target-feature context storage."""

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.linear import UnquantizedProjection, prepare_projection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.recurrent_proposal import PreparedRecurrentProposalHead
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.speculation import SpeculativeRngState
from ignition.components.state import gather_rows, save_hidden
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy, persistent_zeros

from .dspark_state import context_slots, mix_features, rotary, stage_paged_tail, stage_window


def inverse_frequencies(draft, device):
    return persistent_copy(1. / (draft.theta ** (torch.arange(0, draft.head_dim, 2,
        dtype=torch.float32, device=device) / draft.head_dim)))


def norm(source, weight, output, *, eps, session, name):
    return PreparedRMSNorm(source, weight, output, eps=eps, session=session, name=name).functional()


def select_sharded_rows(local_values, indices, *, shards):
    """Select global row indices from a rank's local row shard alongside an ownership mask."""
    local_idx = indices.long() - shards.offset
    owned = (local_idx >= 0) & (local_idx < shards.rows)
    return local_values.index_select(0, local_idx.clamp(0, shards.rows - 1)), owned


def reduce_owned_rows(values, owned, *, row_reduce, reduction_dtype):
    """Zero non-owned rows, reduce across ranks in ``reduction_dtype``, and return BF16."""
    masked = torch.where(owned[:, None], values, 0)
    if masked.dtype != reduction_dtype:
        masked = masked.to(reduction_dtype)
    reduced = row_reduce(masked)
    return reduced if reduced.dtype == torch.bfloat16 else reduced.to(torch.bfloat16)


class PreparedContext:
    """Overwrite accepted proposal positions with context projected from target taps.

    Supports optional row-sharded target taps (``row_shards`` + ``row_reduce``) so
    each rank runs ``mix_features`` on its local shard before gathering the five
    mixed context stages and reducing the active ``draft.rnn_context`` row.
    """

    def __init__(
        self,
        weights,
        auxiliary,
        metadata,
        pool,
        *,
        session,
        name,
        workspace=None,
        examples=None,
        row_shards=None,
        row_reduce=None,
        row_reduce_dtype=None,
        **kwargs,
    ):
        del metadata, workspace, kwargs
        d, draft = weights.config.draft, weights.draft
        self.pool, self.alpha, self.window = pool, draft.alpha, d.window
        self.eps = d.text["rms_norm_eps"]
        self.recurrent_norm = draft.recurrent.context_norm
        self.inverse = inverse_frequencies(d, auxiliary.device)
        self.row_shards = row_shards
        self.row_reduce = row_reduce
        self.row_reduce_dtype = torch.bfloat16 if row_reduce_dtype is None else row_reduce_dtype
        if row_shards is not None:
            if row_reduce is None:
                raise ValueError("sharded PreparedContext requires row_reduce")
            if auxiliary.shape[0] != row_shards.shards.rows:
                raise ValueError("sharded PreparedContext auxiliary rows must match row_shards")
            tokens = row_shards.shards.tokens
            if tokens != row_shards.shards.rows * row_shards.shards.world:
                raise ValueError("sharded PreparedContext total tokens must match row_shards geometry")
        else:
            tokens = auxiliary.shape[0]
        self.tokens = tokens
        hidden = weights.config.text["hidden_size"]
        kv_heads = d.kv_heads // weights.shard.world_size
        self.key_shape = (tokens, kv_heads, d.head_dim)
        device = auxiliary.device
        source = declaration_tensor(examples, "inkling.dspark.context.source", (tokens, hidden), torch.bfloat16, device)
        kv = declaration_tensor(examples, "inkling.dspark.context.kv", (tokens, 2 * kv_heads * d.head_dim), torch.bfloat16, device)
        key = declaration_tensor(examples, "inkling.dspark.context.key", self.key_shape, torch.bfloat16, device)
        slots = torch.full((tokens,), -1, dtype=torch.int64, device=device)
        self.stages = []
        for index, layer in enumerate(draft.layers):
            projection = UnquantizedProjection(source, layer.context_kv, kv,
                session=session, name=f"{name}.{index}.kv").functional(session=session)
            key_norm = norm(key.flatten(0, 1), layer.context_key_norm, key.flatten(0, 1),
                eps=self.eps, session=session, name=f"{name}.{index}.key_norm")
            local = index in d.local_layers
            caches = ((pool.reserved_region(f"draft{index}.key"), pool.reserved_region(f"draft{index}.value"))
                      if local else (pool.key(index, draft=True), pool.value(index, draft=True)))
            writer = PreparedPagedKVWriter(key, key, *caches, slots,
                session=session, name=f"{name}.{index}.write").functional()
            self.stages.append((projection, key_norm, layer.context_norm, writer, local))

    def functional(self):
        return self

    def __call__(self, auxiliary, counts, metadata):
        m = metadata
        full_slots = context_slots(m, counts)
        local_slots = context_slots(m, counts, window=self.window)
        for index, (projection, key_norm, context_norm, writer, local) in enumerate(self.stages):
            context = mix_features(auxiliary, self.alpha[index], context_norm, self.eps)
            if self.row_shards is not None:
                context = self.row_shards.gather(context)
            key, value = projection(context).chunk(2, -1)
            key = key_norm(key.contiguous().view(-1, self.key_shape[-1])).view(self.key_shape)
            writer(rotary(key, m.positions, self.inverse), value.contiguous().view(self.key_shape),
                local_slots if local else full_slots)
        indices = (m.query_start_loc[:-1].long() + counts.long() - 1).clamp(0, self.tokens - 1)
        if self.row_shards is not None:
            picked, owned = select_sharded_rows(auxiliary, indices, shards=self.row_shards.shards)
            local_ctx = mix_features(picked, self.alpha[-1], self.recurrent_norm, self.eps)
            context = reduce_owned_rows(
                local_ctx, owned, row_reduce=self.row_reduce, reduction_dtype=self.row_reduce_dtype
            )
        else:
            context = mix_features(auxiliary[indices], self.alpha[-1], self.recurrent_norm, self.eps)
        save_hidden(context, self.pool.reserved_region("draft.rnn_context"), m.state_rows, counts > 0)

    def scratch_tensors(self):
        return ()


@dataclass(frozen=True)
class DraftScratch:
    hidden: torch.Tensor
    anchor: torch.Tensor
    accumulator: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    attended: torch.Tensor
    partial: torch.Tensor
    mlp: MLPScratch
    local_logits: torch.Tensor
    block: int

    @classmethod
    def allocate(cls, config, shard, tokens, block, device):
        d, hidden = config.draft, config.text["hidden_size"]
        q, kv = d.heads // shard.world_size, d.kv_heads // shard.world_size
        start, end = shard.padded_partition(config.vocabulary, alignment=64)
        def empty(*shape, dtype=torch.bfloat16):
            return torch.empty(shape, dtype=dtype, device=device)
        return cls(empty(tokens, hidden), empty(tokens // block, hidden),
            empty(tokens, hidden, dtype=torch.float32),
            empty(tokens, (q + 2 * kv) * d.head_dim), empty(tokens, q, d.head_dim),
            empty(tokens, kv, d.head_dim), empty(tokens, q, d.head_dim), empty(tokens, hidden),
            MLPScratch.allocate(tokens, hidden, d.text["intermediate_size"] // shard.world_size, device),
            empty(tokens, end - start), block)

    def rows(self, tokens, samples):
        if samples != tokens:
            raise ValueError("Inkling2 DSpark projects every block position")
        return type(self)(
            self.hidden[:tokens],
            self.anchor[:tokens // self.block],
            self.accumulator[:tokens],
            self.qkv[:tokens],
            self.query[:tokens],
            self.key[:tokens],
            self.attended[:tokens],
            self.partial[:tokens],
            self.mlp.rows(tokens),
            self.local_logits[:tokens],
            self.block,
        )


class DraftAttention:
    def __init__(self, index, weights, config, scratch, metadata, pool, *, shard, runtime, coordinator,
                 session, name, workspace):
        d = config.draft
        self.query_shape, self.key_shape = tuple(scratch.query.shape), tuple(scratch.key.shape)
        self.window, self.local = d.window, index in d.local_layers
        self.inverse = inverse_frequencies(d, scratch.hidden.device)
        self.qkv = prepare_projection(scratch.hidden, weights.qkv, scratch.qkv,
            session=session, name=name + ".qkv", workspace=workspace,
            activation_mode="a16" if not isinstance(weights.qkv, torch.Tensor) else "auto").functional(session=session)
        self.query_norm = norm(scratch.query.flatten(0, 1), weights.query_norm, scratch.query.flatten(0, 1),
            eps=d.text["rms_norm_eps"], session=session, name=name + ".q_norm")
        self.key_norm = norm(scratch.key.flatten(0, 1), weights.key_norm, scratch.key.flatten(0, 1),
            eps=d.text["rms_norm_eps"], session=session, name=name + ".k_norm")
        self.pages_per_row = (d.window + d.block_size + 127) // 128
        rows = metadata.lengths.numel()
        if self.local:
            self.key_cache, self.value_cache = (pool.reserved_region(f"draft{index}.{role}") for role in ("key", "value"))
            self.pages = persistent_copy(torch.arange(rows * self.pages_per_row, device=scratch.hidden.device,
                dtype=torch.int32).view(rows, self.pages_per_row))
            shape = (rows * self.pages_per_row, 128, *self.key_shape[1:])
            key, value = (torch.empty(shape, dtype=self.key_cache.dtype, device=scratch.hidden.device) for _ in range(2))
            tail = {}
        else:
            self.key_cache, self.value_cache = pool.key(index, draft=True), pool.value(index, draft=True)
            self.pages = None
            key, value = self.key_cache, self.value_cache
            self.tail_pages = (key.shape[1] - 1 + d.block_size + key.shape[1] - 1) // key.shape[1]
            shape = (rows * self.tail_pages, key.shape[1], *self.key_shape[1:])
            tail = {role: torch.empty(shape, dtype=key.dtype, device=key.device)
                    for role in ("tail_key", "tail_value")}
        self.attention = PreparedPagedAttention(scratch.query, key, value,
            self.pages if self.local else metadata.page_table, metadata.lengths, metadata.query_start_loc,
            scratch.attended, mode="verify", width=d.block_size, window=-1, causal=False,
            session=session, workspace=workspace, name=name + ".attention", caller_owned_placeholders=True,
            **tail).functional(
                session=session, k_cache=None, v_cache=None, cache_seqlens=None, cu_seqlens_q=None,
                **({} if self.local else {"page_table": None, "tail_key": None, "tail_value": None}))
        heads = scratch.attended.flatten(1)
        self.output = prepare_projection(heads, weights.output, scratch.partial,
            session=session, name=name + ".output", workspace=workspace,
            activation_mode="a16" if not isinstance(weights.output, torch.Tensor) else "auto").functional(session=session)
        self.reduce = (None if runtime is None else PreparedAllReduce(scratch.partial, scratch.hidden, runtime=runtime,
            coordinator=coordinator, session=session, name=name + ".reduce").functional(session=session))

    def __call__(self, hidden, metadata):
        m = metadata
        q_width = self.query_shape[1] * self.query_shape[2]
        kv_width = self.key_shape[1] * self.key_shape[2]
        q, k, v = self.qkv(hidden).split((q_width, kv_width, kv_width), -1)
        q = self.query_norm(q.contiguous().view(-1, self.query_shape[-1])).view(self.query_shape)
        k = self.key_norm(k.contiguous().view(-1, self.key_shape[-1])).view(self.key_shape)
        q, k = rotary(q, m.positions, self.inverse), rotary(k, m.positions, self.inverse)
        v = v.contiguous().view(self.key_shape)
        if self.local:
            key = stage_window(self.key_cache, k, m, self.pages_per_row)
            value = stage_window(self.value_cache, v, m, self.pages_per_row)
            lengths = torch.where(m.lengths > 0, m.starts.clamp(max=self.window).int() + m.lengths, 0)
            tail = {}
        else:
            key, value = self.key_cache, self.value_cache
            tail = dict(tail_key=stage_paged_tail(key, k, m, self.tail_pages),
                        tail_value=stage_paged_tail(value, v, m, self.tail_pages))
            lengths = torch.where(m.lengths > 0, m.starts.int() + m.lengths, 0)
        attended = self.attention(q, k_cache=key, v_cache=value, cache_seqlens=lengths,
            cu_seqlens_q=m.query_start_loc, **tail, **({} if self.local else {"page_table": m.page_table}))
        projected = self.output(attended.flatten(1))
        return projected if self.reduce is None else self.reduce(projected)


class DraftLayer:
    def __init__(self, index, weights, owner, scratch, metadata, pool, *, session, name, workspace, runtime, coordinator):
        eps = owner.config.draft.text["rms_norm_eps"]
        source = scratch.hidden if index == 0 else scratch.accumulator
        self.input_norm = norm(source, weights.input_norm, scratch.hidden, eps=eps, session=session, name=name + ".input_norm")
        self.post_norm = norm(scratch.accumulator, weights.post_attention_norm, scratch.hidden,
            eps=eps, session=session, name=name + ".post_norm")
        self.attention = DraftAttention(index, weights, owner.config, scratch, metadata, pool, shard=owner.shard,
            runtime=runtime, coordinator=coordinator, session=session, name=name + ".attention", workspace=workspace)
        s = scratch.mlp
        self.mlp = PreparedMLP(scratch.hidden, weights.mlp, s.gate_up, s.intermediate, s.output,
            session=session, name=name + ".mlp", workspace=workspace, activation_mode="quantized",
            round_silu=False).functional(session=session)
        self.reduce = (None if runtime is None else PreparedAllReduce(s.output, scratch.hidden, runtime=runtime,
            coordinator=coordinator, session=session, name=name + ".mlp.reduce").functional(session=session))

    def __call__(self, hidden, residual, metadata):
        if residual is None:
            residual = hidden
        else:
            hidden = hidden.float() + residual.float()
            residual = hidden.bfloat16()
        attended = self.attention(self.input_norm(hidden), metadata)
        summed = attended.float() + residual.float()
        residual = summed.bfloat16()
        mlp_out = self.mlp(self.post_norm(summed))
        return (mlp_out if self.reduce is None else self.reduce(mlp_out)), residual


class PreparedDraft:
    """Predict positions one through seven from a normalized anchor and learned masks."""

    def __init__(self, weights, scratch, metadata, pool, *, runtime, coordinator, session, name, workspace,
                 vocabulary_parallel=True, logit_slice=None, **kwargs):
        d, device = weights.config.draft, scratch.hidden.device
        self.pool, self.block = pool, d.block_size
        self.recurrent_context = pool.reserved_region("draft.rnn_context")
        self.mask = weights.draft.mask_embedding
        self.logit_slice = logit_slice
        self.logit_pre_sliced = logit_slice is not None
        if logit_slice is not None:
            start, stop = logit_slice
            head_rows = metadata.lengths.numel() * (stop - start)
            head_source = scratch.hidden[:head_rows]
            head_output = scratch.local_logits[:head_rows]
        else:
            head_source = scratch.hidden
            head_output = scratch.local_logits
        self.local_logit_shape = self.logit_shape = tuple(head_output.shape)
        self.local_logit_dtype = self.logit_dtype = torch.bfloat16
        first, _ = weights.shard.padded_partition(weights.config.vocabulary, alignment=64)
        self.vocabulary_start = persistent_copy(torch.tensor([first], dtype=torch.int64, device=device))
        self.embedding_weight = weights.embedding
        ids = metadata.token_ids[::self.block].clamp(0, weights.embedding.shape[0] - 1)
        self.embedding = PreparedEmbedding(weights.embedding, ids, scratch.anchor, session=session,
            name=name + ".embed").functional(session=session, dynamic_inputs=True)
        self.embed_reduce = (None if runtime is None else PreparedAllReduce(scratch.anchor, scratch.anchor,
            runtime=runtime, coordinator=coordinator, session=session, name=name + ".embed.reduce").functional(session=session))
        self.embed_norm = norm(scratch.anchor, weights.embedding_norm, scratch.anchor,
            eps=d.text["rms_norm_eps"], session=session, name=name + ".embed.norm")
        self.layers = [DraftLayer(i, layer, weights, scratch, metadata, pool,
            runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.{i}", workspace=workspace)
            for i, layer in enumerate(weights.draft.layers)]
        self.norm = norm(scratch.accumulator, weights.draft.norm, scratch.hidden,
            eps=d.text["rms_norm_eps"], session=session, name=name + ".norm")
        draft_head = getattr(weights.draft, "draft_head", None)
        head_weight = draft_head if draft_head is not None else weights.head
        self.head = prepare_projection(head_source, head_weight, head_output,
            session=session, name=name + ".head", workspace=workspace,
            activation_mode="a16" if not isinstance(head_weight, torch.Tensor) else "auto").functional(session=session)
        max_steps = max(logit_slice[1] - logit_slice[0], 1) if logit_slice is not None else max(d.block_size - 1, 1)
        self.recurrent = PreparedRecurrentProposalHead(weights.draft.recurrent,
            torch.zeros(metadata.lengths.numel(), dtype=torch.int64, device=device),
            session=session, name=name + ".recurrent", workspace=workspace, max_steps=max_steps)

    def release_outputs(self):
        return self

    def __call__(self, metadata):
        ids = metadata.token_ids[::self.block] - self.vocabulary_start
        owned = (ids >= 0) & (ids < self.embedding_weight.shape[0])
        local = self.embedding(token_ids=ids.clamp(0, self.embedding_weight.shape[0] - 1))
        anchor = torch.where(owned[:, None], local, 0)
        if self.embed_reduce is not None:
            anchor = self.embed_reduce(anchor)
        anchor = self.embed_norm(anchor)
        b = anchor.shape[0]
        hidden = self.mask.view(1, 1, -1).expand(b, self.block, -1).clone()
        hidden[:, 0] = anchor
        hidden = hidden.reshape(b * self.block, -1)
        residual = None
        for layer in self.layers:
            hidden, residual = layer(hidden, residual, metadata)
        hidden = self.norm(hidden.float() + residual.float())[metadata.sample_indices]
        if self.logit_pre_sliced:
            start, stop = self.logit_slice
            head_in = hidden.view(b, self.block, -1)[:, start:stop].reshape(-1, hidden.shape[-1]).contiguous()
            logits = self.head(head_in)
        else:
            logits = self.head(hidden)
        context = torch.empty((metadata.state_rows.numel(), self.recurrent_context.shape[1]),
            dtype=self.recurrent_context.dtype, device=hidden.device)
        gather_rows(self.recurrent_context, metadata.state_rows, context)
        return logits, None, {"hidden": hidden, "recurrent_context": context}


@dataclass(frozen=True)
class DraftForwards:
    decoder: object
    context: object
    draft: object
    markov: object = None


class SpeculativePreparation:
    def __init__(self, weights, pool, requests, inputs, scratch, *, decoder, completion, frame, sequence,
                 session, workspace, collectives, draft_tokens=7, page_tokens=128,
                 sampling_runtime=None, logprob_runtime=None):
        if not 0 <= draft_tokens <= 7:
            raise ValueError("Inkling2 DSpark permits zero through seven proposals per eight-position block")
        self.weights, self.pool, self.requests, self.inputs, self.scratch = weights, pool, requests, inputs, scratch
        self.tables, self.page_tokens = None, page_tokens
        self.completion, self.frame, self.sequence = completion, frame, sequence
        self.session, self.workspace, self.collectives = session, workspace, collectives
        self.block_size, self.logit_offset = weights.config.draft.block_size, 1
        self.forwards = DraftForwards(decoder, PreparedContext, PreparedDraft)
        self.vocabulary_parallel_sampling, self.markov_runtime = True, None
        self.sampling_runtime, self.logprob_runtime = sampling_runtime, logprob_runtime
        self.rng = SpeculativeRngState.allocate(pool.backing.device, capacity=requests.capacity)
        self.generation, self.offset = (persistent_zeros(requests.generation.shape, requests.generation.dtype,
            requests.generation.device) for _ in range(2))
        self.draft_scratch = DraftScratch.allocate(weights.config, weights.shard,
            requests.capacity * self.block_size, self.block_size, pool.backing.device)

    def release_examples(self):
        self.scratch = self.draft_scratch = None
