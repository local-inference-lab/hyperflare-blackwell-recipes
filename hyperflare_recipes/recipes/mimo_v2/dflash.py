# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured DFlash context projections and noncausal parallel proposals."""

from dataclasses import dataclass
from functools import partial

import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm

from ignition.preparation.persistent import persistent_copy, persistent_zeros
from hyperflare_recipes.components.collectives import PreparedAllGather, PreparedAllReduce
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.speculation import SpeculativeRngState
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

from .attention import partial_rotary, stage_windows
from .decoder import PreparedDecoder, canonical_norm


def inverse_frequencies(geometry, device):
    return 1.0 / (geometry.theta ** (torch.arange(0, geometry.rotary_dim, 2,
        dtype=torch.float32, device=device) / geometry.rotary_dim))


class PreparedContext:
    """Project accepted target features once into all draft layers' context K/V."""

    def __init__(self, weights, auxiliary, metadata, pool, *, session, name, workspace, runtime, coordinator):
        self.pool = pool
        c, a = weights.config.draft, weights.config.draft.attention
        self.window = a.window
        self.value_scale = c.text["dflash_config"].get("attention_value_scale", 1.)
        tokens, device = auxiliary.shape[0], auxiliary.device
        heads, kv_heads = a.local(weights.shard)
        hidden = c.text["hidden_size"]
        # Declaration examples: the projections and gather read their shapes from
        # these tensors at preparation, and every invocation allocates its own
        # rows. Functionalization unbinds the members' outputs, so the examples
        # stay construction-only and are not retained on the context.
        local = torch.zeros((tokens, hidden // weights.shard.world_size), dtype=auxiliary.dtype, device=device)
        projected = torch.zeros((tokens, hidden), dtype=auxiliary.dtype, device=device)
        self.project = UnquantizedProjection(auxiliary, weights.draft.projection, local,
                                             session=session, name=name + ".project").functional(session=session)
        self.gather = PreparedAllGather(local, projected, runtime=runtime, coordinator=coordinator,
                                       session=session, name=name + ".gather").functional(session=session)
        self.norm = canonical_norm(Qwen3RMSNorm, weights.draft.hidden_norm, c.text["rms_norm_eps"])
        kv = torch.zeros((tokens, weights.draft.context_kv.shape[0]), dtype=auxiliary.dtype, device=device)
        self.project_kv = UnquantizedProjection(projected, weights.draft.context_kv, kv,
                                               session=session, name=name + ".kv").functional(session=session)
        self.key = torch.zeros((tokens, kv_heads, a.key_dim), dtype=auxiliary.dtype, device=device)
        self.value = torch.zeros((tokens, kv_heads, a.value_dim), dtype=auxiliary.dtype, device=device)
        self.slots = torch.full((tokens,), -1, dtype=torch.int64, device=device)
        # The rotary table is static across every call; persistent backing keeps
        # it out of the transient pool's retained segments.
        self.inverse = persistent_copy(inverse_frequencies(a, device))
        self.stages = []
        for index, layer in enumerate(weights.draft.layers):
            norm = canonical_norm(Qwen3RMSNorm, layer.key_norm, c.text["rms_norm_eps"])
            writer = PreparedPagedKVWriter(self.key, self.value, pool.reserved_region(f"draft{index}.key"),
                pool.reserved_region(f"draft{index}.value"), self.slots, session=session, name=f"{name}.{index}.write").functional()
            self.stages.append((norm, writer))

    def functional(self, *, session=None):
        """Return a context whose projected rows are invocation-local values.

        The cache-write slots stay explicit: they carry the draft window writes
        into the pool's reserved rows for the same invocation. The generation
        and speculative rounds functionalize the context without a session;
        the members unbind their outputs without one.
        """
        self.project.functional(session=session)
        self.gather.functional(session=session)
        self.project_kv.functional(session=session)
        return self

    def release_outputs(self, *, session=None):
        """Speculative rounds call this after preparing; functionalization is idempotent."""
        return self.functional(session=session)

    def __call__(self, auxiliary, counts, metadata):
        m = metadata
        offset = m.positions - m.starts[m.requests]
        count = counts[m.requests]
        live = (m.positions >= 0) & (offset < count) & (offset >= (count - self.window).clamp_min(0))
        self.slots.copy_(torch.where(live, m.state_rows[m.requests] * self.window + m.positions % self.window, -1))
        projected = self.norm(self.gather(self.project(auxiliary)))
        # The functionalized projection returns an invocation-local result; the
        # declaration example stays zeroed, so the chunk view must read the call's
        # own value.
        kv = self.project_kv(projected)
        width = self.key.shape[1] * self.key.shape[2]
        chunks = kv.view(kv.shape[0], len(self.stages), -1)
        for index, (norm, writer) in enumerate(self.stages):
            key = norm(chunks[:, index, :width].view_as(self.key))
            self.key.copy_(partial_rotary(key, m.positions, self.inverse))
            self.value.copy_(chunks[:, index, width:].view_as(self.value) * self.value_scale)
            writer(self.key, self.value, self.slots)

    def scratch_tensors(self):
        # The projection examples are construction-only; the retained staging
        # rows and slots are the per-call destinations the writers and the
        # speculative round read.
        return (self.key, self.value, self.slots)


@dataclass(frozen=True)
class DraftScratch:
    embedding: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attended: torch.Tensor
    partial: torch.Tensor
    output: torch.Tensor
    window_key: torch.Tensor
    window_value: torch.Tensor
    mlp: MLPScratch
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(cls, config, shard, tokens, device):
        a, c = config.attention, config.text
        heads, kv_heads = a.local(shard)
        rows = tokens // config.block_size
        pages = rows * ((a.window + config.block_size + 127) // 128)
        # Declaration examples only: DraftAttention and PreparedDraft allocate
        # their runtime temporaries locally and drop this scratch before tuning.
        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)
        hidden = c["hidden_size"]
        return cls(zeros(tokens, hidden), zeros(tokens, heads * a.key_dim + kv_heads * (a.key_dim + a.value_dim)),
            zeros(tokens, heads, a.key_dim), zeros(tokens, kv_heads, a.key_dim), zeros(tokens, kv_heads, a.value_dim),
            zeros(tokens, heads, a.value_dim), zeros(tokens, hidden), zeros(tokens, hidden),
            zeros(pages, 128, kv_heads, a.key_dim, dtype=torch.float8_e4m3fn),
            zeros(pages, 128, kv_heads, a.value_dim, dtype=torch.float8_e4m3fn),
            MLPScratch.allocate(tokens, hidden, c["intermediate_size"] // shard.world_size, device),
            zeros(tokens, hidden), zeros(tokens, c["vocab_size"] // shard.world_size), zeros(tokens, c["vocab_size"]))

    def rows(self, tokens, samples):
        if samples != tokens:
            raise ValueError("DFlash projects every block position")
        return type(self)(*(getattr(self, field) if field.startswith("window_")
                           else self.mlp.rows(tokens) if field == "mlp"
                           else getattr(self, field)[:tokens] for field in self.__dataclass_fields__))


class DraftAttention(torch.nn.Module):
    def __init__(self, index, weights, config, scratch, metadata, pool, *, runtime, coordinator, session, name, workspace):
        super().__init__()
        self.scratch = scratch
        a = config.attention
        # The draft scratch is rank-local: its query and KV head counts carry the
        # shard partition.
        self.heads, self.kv_heads = scratch.query.shape[1], scratch.key.shape[1]
        self.key_dim, self.value_dim = scratch.query.shape[2], scratch.value.shape[2]
        self.value_scale = config.text["dflash_config"].get("attention_value_scale", 1.)
        self.qkv = UnquantizedProjection(scratch.embedding, weights.qkv, scratch.qkv, session=session, name=name + ".qkv").functional(session=session)
        self.q_norm = canonical_norm(Qwen3RMSNorm, weights.query_norm, config.text["rms_norm_eps"])
        self.k_norm = canonical_norm(Qwen3RMSNorm, weights.key_norm, config.text["rms_norm_eps"])
        # The rotary table and page-table example are static across every call;
        # persistent backing keeps them out of the transient pool's retained
        # segments.
        self.inverse = persistent_copy(inverse_frequencies(a, scratch.embedding.device))
        self.key_cache, self.value_cache = (pool.reserved_region(f"draft{index}.{kind}") for kind in ("key", "value"))
        rows = metadata.lengths.numel()
        count = (a.window + config.block_size + 127) // 128
        staged_key = scratch.window_key[:rows * count]
        staged_value = scratch.window_value[:rows * count]
        self.staged_key_shape, self.staged_key_dtype = tuple(staged_key.shape), staged_key.dtype
        self.staged_value_shape, self.staged_value_dtype = tuple(staged_value.shape), staged_value.dtype
        self.pages = persistent_copy(
            torch.arange(rows * count, device=scratch.embedding.device, dtype=torch.int32).view(rows, count))
        lengths = torch.zeros_like(metadata.lengths)
        self.window = a.window
        query = torch.empty((scratch.embedding.shape[0], self.heads, self.key_dim),
                            dtype=torch.bfloat16, device=scratch.embedding.device)
        attended = torch.empty((scratch.embedding.shape[0], self.heads, self.value_dim),
                               dtype=torch.bfloat16, device=scratch.embedding.device)
        self.attention = PreparedPagedAttention(query, staged_key, staged_value, self.pages, lengths,
            metadata.query_start_loc, attended, sink=weights.sink, mode="verify", width=config.block_size,
            window=a.window - 1, causal=False, session=session, workspace=workspace, name=name + ".attention")
        # Staged window KV, cache lengths, and query offsets are invocation-local.
        self.attention = self.attention.functional(
            session=session, k_cache=None, v_cache=None, cache_seqlens=None, cu_seqlens_q=None,
        )
        # The o_proj weight spans hidden_size columns on every rank, so the
        # projection example and the all-reduce width follow the scratch, whose
        # width is hidden_size regardless of the rank's local head count.
        partial = scratch.partial
        self.output = UnquantizedProjection(attended.flatten(1), weights.output, partial,
                                            session=session, name=name + ".output").functional(session=session)
        reduced = torch.empty_like(partial)
        self.reduce = PreparedAllReduce(partial, reduced, runtime=runtime, coordinator=coordinator,
                                       session=session, name=name + ".reduce").functional(session=session)

    def functional(self, *, session):
        """Return attention whose temporaries are invocation-local values."""
        self.qkv.functional(session=session)
        self.output.functional(session=session)
        self.reduce.functional(session=session)
        self.scratch = None
        return self

    release_outputs = functional

    def forward(self, hidden_states, metadata):
        m = metadata
        projected = self.qkv(hidden_states)
        rows = hidden_states.shape[0]
        query = torch.empty((rows, self.heads, self.key_dim), dtype=torch.bfloat16, device=hidden_states.device)
        key = torch.empty((rows, self.kv_heads, self.key_dim), dtype=torch.bfloat16, device=hidden_states.device)
        value = torch.empty((rows, self.kv_heads, self.value_dim), dtype=torch.bfloat16, device=hidden_states.device)
        q_width = self.heads * self.key_dim
        kv_width = self.kv_heads * self.key_dim
        v_width = self.kv_heads * self.value_dim
        q, k, v = projected.split((q_width, kv_width, v_width), -1)
        query.copy_(partial_rotary(self.q_norm(q.view_as(query)), m.positions, self.inverse))
        key.copy_(partial_rotary(self.k_norm(k.view_as(key)), m.positions, self.inverse))
        value.copy_(v.view_as(value) * self.value_scale)
        device = hidden_states.device
        staged_key = torch.empty(self.staged_key_shape, dtype=self.staged_key_dtype, device=device)
        staged_value = torch.empty(self.staged_value_shape, dtype=self.staged_value_dtype, device=device)
        stage_windows(self.key_cache, key, staged_key, m)
        stage_windows(self.value_cache, value, staged_value, m)
        lengths = m.starts.clamp(max=self.window).int() + m.lengths
        attended = self.attention(
            query, k_cache=staged_key, v_cache=staged_value,
            cache_seqlens=lengths, cu_seqlens_q=m.query_start_loc,
        )
        return self.reduce(self.output(attended.flatten(1))), None


class DraftMLP(torch.nn.Module):
    def __init__(self, weights, scratch, *, runtime, coordinator, session, name, workspace):
        super().__init__()
        s = scratch.mlp
        self.mlp = PreparedMLP(scratch.embedding, weights, s.gate_up, s.intermediate, s.output,
                              session=session, workspace=workspace, name=name)
        self.reduce = PreparedAllReduce(s.output, scratch.output, runtime=runtime, coordinator=coordinator,
                                       session=session, name=name + ".reduce")

    def functional(self, *, session):
        """Return a draft MLP whose temporaries are invocation-local values."""
        self.mlp.functional(session=session)
        self.reduce.functional(session=session)
        return self

    def forward(self, hidden_states):
        return self.reduce(self.mlp(hidden_states))


class PreparedDraft:
    def __init__(self, weights, scratch, metadata, pool, *, runtime, vocabulary_runtime, coordinator,
                 session, name, workspace):
        self.weights, self.scratch = weights, scratch
        c = weights.config.draft
        self.tokens = scratch.embedding.shape[0]
        # The speculative round reads the draft logits' geometry at preparation and
        # compiles its proposal kernels for the dtype the head actually emits, so
        # both pairs must carry the scratch tensors' own shape and dtype.
        self.logit_shape, self.logit_dtype = tuple(scratch.logits.shape), scratch.logits.dtype
        self.local_logit_shape, self.local_logit_dtype = tuple(scratch.local_logits.shape), scratch.local_logits.dtype
        self.embedding = PreparedEmbedding(weights.embedding, metadata.token_ids, scratch.embedding,
            num_rows=metadata.live_counts[:1], session=session, name=name + ".embedding")
        self.layers = []
        for index, layer_weights in enumerate(weights.draft.layers):
            layer = Qwen3DecoderLayer.__new__(Qwen3DecoderLayer)
            torch.nn.Module.__init__(layer)
            layer.self_attn = DraftAttention(index, layer_weights, c, scratch, metadata, pool,
                runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.layer{index}.attention",
                workspace=workspace)
            layer.mlp = DraftMLP(layer_weights.mlp, scratch, runtime=runtime, coordinator=coordinator,
                                session=session, name=f"{name}.layer{index}.mlp", workspace=workspace)
            layer.input_layernorm = canonical_norm(Qwen3RMSNorm, layer_weights.input_norm, c.text["rms_norm_eps"])
            layer.post_attention_layernorm = canonical_norm(Qwen3RMSNorm, layer_weights.post_attention_norm,
                                                            c.text["rms_norm_eps"])
            self.layers.append(layer.eval())
        self.norm = canonical_norm(Qwen3RMSNorm, weights.draft.norm, c.text["rms_norm_eps"])
        self.head = PreparedVocabularyProjection(scratch.hidden, weights.head, scratch.local_logits, scratch.logits,
            runtime=vocabulary_runtime, coordinator=coordinator, session=session, name=name + ".head")

    def functional(self, *, session):
        """Return a draft whose temporaries are invocation-local values."""
        self.embedding.functional(session=session, dynamic_inputs=True)
        for layer in self.layers:
            layer.self_attn.functional(session=session)
            layer.mlp.functional(session=session)
        self.head.functional(session=session)
        self.scratch = None
        return self

    def release_outputs(self, *, session=None):
        """Speculative rounds call this after preparing; functionalization is idempotent."""
        return self.functional(session=session)

    def __call__(self, metadata, *, records=None):
        hidden = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        hidden = torch.where((metadata.token_ids == self.weights.config.draft.noise_token)[:, None],
                             self.weights.draft.mask_embedding, hidden)
        for layer in self.layers:
            residual = hidden
            hidden = layer.input_layernorm(hidden)
            attended, _ = layer.self_attn(hidden, metadata)
            hidden = residual + attended
            residual = hidden
            hidden = layer.post_attention_layernorm(hidden)
            hidden = residual + layer.mlp(hidden)
        # The speculative round unpacks the draft's call result as
        # (proposal logits, selector features) and reads one logits column slice
        # per draft position; the MiMo draft has no proposal selector.
        logits = self.head(self.norm(hidden[metadata.sample_indices]))
        return logits, None


@dataclass(frozen=True)
class DraftForwards:
    decoder: object
    context: object
    draft: object = PreparedDraft
    markov: object = None


class SpeculativePreparation:
    def __init__(self, weights, canonical, pool, requests, inputs, scratch, *, completion, frame, sequence,
                 session, workspace, runtime, vocabulary_runtime, context_runtime, coordinator):
        from .pool import PAGE_TOKENS

        self.page_tokens = PAGE_TOKENS
        self.weights, self.tables, self.pool = weights, canonical, pool
        self.requests, self.inputs, self.scratch = requests, inputs, scratch
        self.completion, self.frame, self.sequence = completion, frame, sequence
        self.session, self.workspace = session, workspace
        self.collectives = dict(runtime=runtime, vocabulary_runtime=vocabulary_runtime, coordinator=coordinator)
        self.markov_runtime = None
        self.forwards = DraftForwards(PreparedDecoder,
            partial(PreparedContext, runtime=context_runtime, coordinator=coordinator))
        # The speculative state backs captured graphs across the transient pool
        # exit, so its device tensors are persistent-backed.
        self.rng = SpeculativeRngState(
            persistent_zeros((requests.capacity,), torch.int64, pool.backing.device),
            persistent_zeros((requests.capacity,), torch.int64, pool.backing.device))
        self.generation = persistent_zeros(requests.generation.shape, torch.int64, pool.backing.device)
        self.offset = persistent_zeros(requests.generation.shape, torch.int64, pool.backing.device)
        self.block_size, self.logit_offset = weights.config.draft.block_size, 1
        self.draft_scratch = DraftScratch.allocate(weights.config.draft, weights.shard,
            requests.capacity * self.block_size, pool.backing.device)
